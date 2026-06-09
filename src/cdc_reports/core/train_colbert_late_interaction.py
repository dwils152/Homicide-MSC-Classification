#!/usr/bin/env python
import argparse
import json
import os
import random
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

from cdc_reports.core.calibration import (
    apply_platt_scaling_per_label,
    apply_temperature_scaling,
    apply_temperature_scaling_per_label,
    fit_platt_scaling_per_label,
    fit_temperature_scaling,
    fit_temperature_scaling_per_label,
)
from cdc_reports.core.batch_sizing import find_largest_fitting_batch
from cdc_reports.core.lr_schedulers import (
    SUPPORTED_LR_SCHEDULERS,
    build_lr_scheduler,
    optimizer_steps_per_epoch,
)
from cdc_reports.core.subset_selection import (
    random_subset_indices,
    stratified_subset_indices_from_labels,
)
from cdc_reports.core.thresholds import ThresholdSelectionConfig, select_per_label_thresholds
from cdc_reports.core.train_from_embeddings import (
    compute_threshold_free_metrics,
    compute_thresholded_metrics,
    get_git_hash,
    logits_to_probs,
    sanitize_label_for_filename,
    write_metrics_artifacts,
    save_metrics_file,
)
from cdc_reports.models.datasets import DEFAULT_LABEL_COLUMNS
from cdc_reports.models.structured_multilabel import apply_lora
from cdc_reports.utils.plot_pr_iso_f1 import (
    get_label_colors,
    plot_calibration_curves,
    plot_pr_with_iso_f1,
    plot_threshold_curves,
)


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = not bool(deterministic)
    torch.use_deterministic_algorithms(bool(deterministic))


def configure_cuda_speed_kernels(args) -> None:
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision(args.matmul_precision)
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = bool(args.allow_tf32)
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = bool(args.allow_tf32)
    print(
        "[speed] "
        f"deterministic_algorithms={args.deterministic_algorithms}, "
        f"allow_tf32={args.allow_tf32}, "
        f"matmul_precision={args.matmul_precision}",
        flush=True,
    )


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def is_colbert_model(model_name: str) -> bool:
    return "colbert" in model_name.lower()


def humanize_label_name(name: str) -> str:
    label = name[:-2] if name.endswith("_c") else name
    label = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", label)
    label = label.replace("_", " ")
    label = re.sub(r"\s+", " ", label)
    return label.strip()


def infer_label_columns(df: pd.DataFrame, provided: Optional[list[str]]) -> list[str]:
    if provided:
        return list(provided)
    cols = [c for c in DEFAULT_LABEL_COLUMNS if c in df.columns]
    if cols:
        return cols
    inferred = [c for c in df.columns if c.endswith("_c")]
    if not inferred:
        raise ValueError("Unable to infer label columns.")
    return inferred


def load_label_descriptions(label_names: Sequence[str], description_path: Optional[str]) -> list[str]:
    descriptions = {name: humanize_label_name(name) for name in label_names}
    if description_path:
        path = Path(description_path)
        if not path.exists():
            raise ValueError(f"Label description file not found: {path}")
        raw = json.loads(path.read_text())
        if not isinstance(raw, dict):
            raise ValueError("Label description file must be a JSON object keyed by label name.")
        for label in label_names:
            descriptions[label] = str(raw.get(label, descriptions[label]))
    return [descriptions[label] for label in label_names]


class SplitTextDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        tokenizer,
        text_column: str,
        label_columns: Sequence[str],
        max_length: int,
    ):
        self.df = frame.reset_index(drop=True).copy()
        self.tokenizer = tokenizer
        self.text_column = text_column
        self.label_columns = list(label_columns)
        self.max_length = int(max_length)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        text = str(row[self.text_column]) if pd.notna(row[self.text_column]) else ""
        encoded = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        labels = torch.tensor(row[self.label_columns].to_numpy(dtype=np.float32), dtype=torch.float32)
        return {
            "input_ids": encoded["input_ids"][0],
            "attention_mask": encoded["attention_mask"][0],
            "labels": labels,
        }


class ColBERTLateInteractionClassifier(nn.Module):
    def __init__(
        self,
        model_name: str,
        projection_dim: int = 128,
        freeze_encoder: bool = True,
        use_peft: bool = False,
        peft_rank: int = 8,
        peft_alpha: int = 16,
        peft_dropout: float = 0.05,
        peft_target_modules: Optional[Sequence[str]] = None,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.hidden_size = int(self.encoder.config.hidden_size)
        self.use_peft = bool(use_peft)
        if self.use_peft:
            self.encoder = apply_lora(
                self.encoder,
                model_type=getattr(self.encoder.config, "model_type", ""),
                rank=peft_rank,
                alpha=peft_alpha,
                dropout=peft_dropout,
                target_modules=peft_target_modules,
            )
        self.projection = nn.Linear(self.hidden_size, projection_dim, bias=False)
        self.freeze_encoder = bool(freeze_encoder and not self.use_peft)
        if self.freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

    def encode_hidden(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.freeze_encoder:
            with torch.no_grad():
                outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        else:
            outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state

    def encode_tokens(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden_state = self.encode_hidden(input_ids, attention_mask)
        hidden = self.projection(hidden_state)
        return torch.nn.functional.normalize(hidden, p=2, dim=-1)

    def forward(
        self,
        doc_input_ids: torch.Tensor,
        doc_attention_mask: torch.Tensor,
        query_input_ids: torch.Tensor,
        query_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        doc_tokens = self.encode_tokens(doc_input_ids, doc_attention_mask)
        query_tokens = self.encode_tokens(query_input_ids, query_attention_mask)

        scores = torch.einsum("btd,lqd->blqt", doc_tokens, query_tokens)
        doc_mask = doc_attention_mask[:, None, None, :].bool()
        scores = scores.masked_fill(~doc_mask, -1e4)
        maxsim = scores.max(dim=-1).values
        query_mask = query_attention_mask[None, :, :].to(maxsim.dtype)
        logits = (maxsim * query_mask).sum(dim=-1)
        return logits


@dataclass
class TrainState:
    best_step: int = -1
    best_eval_auprc_macro: float = float("-inf")
    eval_calls: int = 0
    early_stop_triggered: bool = False


def _is_oom_error(err: BaseException) -> bool:
    msg = str(err).lower()
    return any(sig in msg for sig in ("out of memory", "cuda out of memory", "cublas_status_alloc_failed", "cudnn_status_alloc_failed"))


def _can_fit_batch(model, dataset, query_batch, batch_size, device) -> bool:
    subset = torch.utils.data.Subset(dataset, list(range(min(len(dataset), batch_size))))
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0)
    batch = next(iter(loader))
    batch = {k: v.to(device) for k, v in batch.items()}
    q_ids, q_mask = query_batch
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    try:
        logits = model(batch["input_ids"], batch["attention_mask"], q_ids, q_mask)
        loss = loss_fn(logits, batch["labels"])
        loss.backward()
        return True
    except RuntimeError as err:
        if _is_oom_error(err):
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return False
        raise
    finally:
        model.zero_grad(set_to_none=True)


def resolve_microbatch_size(target_batch: int, model, dataset, query_batch, device) -> tuple[int, int]:
    if device.type != "cuda" or target_batch <= 0:
        return target_batch, 1
    micro_batch = find_largest_fitting_batch(
        target_batch,
        lambda candidate: _can_fit_batch(model, dataset, query_batch, candidate, device),
    )
    if micro_batch <= 0:
        raise RuntimeError(f"Unable to fit even batch_size=1 on device {device}.")
    return micro_batch, max(1, target_batch // micro_batch)


@torch.no_grad()
def predict_logits(model, loader, query_batch, device):
    model.eval()
    loss_fn = nn.BCEWithLogitsLoss(reduction="mean")
    q_ids, q_mask = query_batch
    all_logits = []
    all_labels = []
    losses = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(batch["input_ids"], batch["attention_mask"], q_ids, q_mask)
        loss = loss_fn(logits, batch["labels"]).item()
        all_logits.append(logits.detach().cpu().numpy())
        all_labels.append(batch["labels"].detach().cpu().numpy())
        losses.append(loss)
    return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0), float(np.mean(losses))


def eval_metrics(prefix: str, labels: np.ndarray, logits: np.ndarray, loss: float, label_names: list[str]) -> dict:
    probs = logits_to_probs(logits)
    tf = compute_threshold_free_metrics(labels, probs, label_names)
    out = {f"{prefix}_loss": loss}
    for k, v in tf.items():
        out[f"{prefix}_{k}"] = v
    return out


def train_eval_test_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if "split" not in df.columns:
        raise ValueError("Expected a split column in the training CSV.")
    train_df = df[df["split"] == "train"].copy()
    eval_df = df[df["split"].isin(["eval", "val"])].copy()
    test_df = df[df["split"] == "test"].copy()
    if train_df.empty or eval_df.empty:
        raise ValueError("Training CSV must contain non-empty train and eval/val splits.")
    return train_df, eval_df, test_df


def build_query_batch(tokenizer, label_texts: Sequence[str], max_length: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    encoded = tokenizer(
        list(label_texts),
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )
    return encoded["input_ids"].to(device), encoded["attention_mask"].to(device)


def main(args) -> None:
    if not is_colbert_model(args.model_name):
        raise ValueError(f"This trainer only supports ColBERT-style models, got: {args.model_name}")
    set_seed(int(args.var_seed), deterministic=args.deterministic_algorithms)
    configure_cuda_speed_kernels(args)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    df = pd.read_csv(args.data_path)
    if args.text_col not in df.columns:
        raise ValueError(f"{args.text_col} not found in {args.data_path}")
    label_names = infer_label_columns(df, args.label_columns)
    label_texts = load_label_descriptions(label_names, args.label_description_path)
    train_df, eval_df, test_df = train_eval_test_split(df)
    original_train_size = int(len(train_df))
    train_subset_size = original_train_size
    train_subset_mode = "full"
    if args.train_subset_frac < 1.0:
        n_keep = max(1, int(round(original_train_size * args.train_subset_frac)))
        labels_np = train_df[label_names].astype(int).to_numpy()
        if args.train_subset_stratified:
            subset_idx = stratified_subset_indices_from_labels(
                labels=labels_np,
                fraction=args.train_subset_frac,
                seed=int(args.train_seed),
                use_pairwise=True,
            )
            train_subset_mode = "iterative_pairwise"
        else:
            subset_idx = random_subset_indices(
                n_total=original_train_size,
                n_keep=n_keep,
                seed=int(args.train_seed),
            )
            train_subset_mode = "random"
        train_df = train_df.iloc[subset_idx].reset_index(drop=True)
        train_subset_size = int(len(train_df))
        print(
            f"[subset] train_fraction={args.train_subset_frac:.3f} "
            f"({train_subset_size}/{original_train_size}), "
            f"stratified={args.train_subset_stratified}, "
            f"subset_mode={train_subset_mode}",
            flush=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    train_ds = SplitTextDataset(train_df, tokenizer, args.text_col, label_names, args.doc_max_length)
    eval_ds = SplitTextDataset(eval_df, tokenizer, args.text_col, label_names, args.doc_max_length)
    test_ds = SplitTextDataset(test_df, tokenizer, args.text_col, label_names, args.doc_max_length) if args.run_test and not test_df.empty else None

    model = ColBERTLateInteractionClassifier(
        args.model_name,
        projection_dim=args.colbert_dim,
        freeze_encoder=args.freeze_encoder,
        use_peft=args.use_peft,
        peft_rank=args.peft_rank,
        peft_alpha=args.peft_alpha,
        peft_dropout=args.peft_dropout,
        peft_target_modules=args.peft_target_modules,
    ).to(device)
    if args.use_peft:
        print("[model] PEFT/LoRA enabled for ColBERT encoder.")
        if hasattr(model.encoder, "print_trainable_parameters"):
            model.encoder.print_trainable_parameters()
    query_batch = build_query_batch(tokenizer, label_texts, args.query_max_length, device)

    configured_batch = int(args.batch_size)
    if args.auto_batch_size and device.type == "cuda":
        auto_cap = max(1, int(args.auto_batch_size_max))
        raw_target_batch = find_largest_fitting_batch(
            auto_cap,
            lambda candidate: _can_fit_batch(model, train_ds, query_batch, candidate, device),
        )
        if raw_target_batch <= 0:
            raise RuntimeError(f"Unable to fit even batch_size=1 on device {device}.")
        safety_factor = min(1.0, max(0.1, float(args.auto_batch_size_safety_factor)))
        target_batch = max(1, int(raw_target_batch * safety_factor))
        print(
            f"[batch] auto_batch_size enabled: configured_batch={configured_batch} "
            f"auto_cap={auto_cap} raw_fitting_batch_size={raw_target_batch} "
            f"safety_factor={safety_factor:.2f} selected_batch_size={target_batch}"
        )
        micro_batch = target_batch
        grad_accum_steps = 1
    else:
        target_batch = configured_batch
        if args.auto_batch_size:
            print("[batch] auto_batch_size requested but CUDA is unavailable; using configured batch size.")
        micro_batch, grad_accum_steps = resolve_microbatch_size(target_batch, model, train_ds, query_batch, device)
    external_grad_accum = max(1, int(args.gradient_accumulation_steps))
    total_grad_accum_steps = grad_accum_steps * external_grad_accum
    if micro_batch != target_batch:
        print(f"[batch] target={target_batch} -> micro_batch={micro_batch} with gradient_accumulation_steps={total_grad_accum_steps}")
    else:
        print(f"[batch] target={target_batch} micro_batch={micro_batch} gradient_accumulation_steps={total_grad_accum_steps}")

    loader_generator = torch.Generator()
    loader_generator.manual_seed(int(args.var_seed))
    train_loader = DataLoader(train_ds, batch_size=micro_batch, shuffle=True, num_workers=args.num_workers, worker_init_fn=seed_worker, generator=loader_generator)
    eval_loader = DataLoader(eval_ds, batch_size=micro_batch, shuffle=False, num_workers=args.num_workers, worker_init_fn=seed_worker, generator=loader_generator)
    test_loader = DataLoader(test_ds, batch_size=micro_batch, shuffle=False, num_workers=args.num_workers, worker_init_fn=seed_worker, generator=loader_generator) if test_ds is not None else None

    trainable_params = [param for param in model.parameters() if param.requires_grad]
    frozen_param_count = int(sum(param.numel() for param in model.parameters() if not param.requires_grad))
    trainable_param_count = int(sum(param.numel() for param in trainable_params))
    if not trainable_params:
        raise ValueError("ColBERT trainer found no trainable parameters.")
    print(
        f"[params] freeze_encoder={bool(args.freeze_encoder)} "
        f"trainable_params={trainable_param_count} frozen_params={frozen_param_count}"
    )
    optimizer = torch.optim.AdamW(trainable_params, lr=float(args.learning_rate), weight_decay=float(args.weight_decay))
    total_training_steps = optimizer_steps_per_epoch(len(train_loader), total_grad_accum_steps) * int(args.epochs)
    scheduler = build_lr_scheduler(
        optimizer=optimizer,
        scheduler_type=args.lr_scheduler_type,
        warmup_steps=args.warmup_steps,
        total_training_steps=total_training_steps,
    )
    loss_fn = nn.BCEWithLogitsLoss(reduction="mean")
    train_state = TrainState()
    best_state_dict = None
    global_step = 0
    micro_step = 0
    patience_counter = 0
    eval_steps = int(args.eval_steps) if args.eval_steps and int(args.eval_steps) > 0 else None
    logging_steps = int(args.logging_steps) if args.logging_steps and int(args.logging_steps) > 0 else 0

    model.train()
    for epoch in range(int(args.epochs)):
        for batch in train_loader:
            micro_step += 1
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(batch["input_ids"], batch["attention_mask"], query_batch[0], query_batch[1])
            raw_loss = loss_fn(logits, batch["labels"])
            loss = raw_loss / float(total_grad_accum_steps)
            loss.backward()

            if micro_step % total_grad_accum_steps == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if logging_steps and global_step % logging_steps == 0:
                    print(f"[train] step={global_step} epoch={epoch+1} loss={raw_loss.item():.6f}")
                if eval_steps is not None and global_step % eval_steps == 0:
                    train_state.eval_calls += 1
                    eval_logits, eval_labels_np, eval_loss = predict_logits(model, eval_loader, query_batch, device)
                    eval_stats = eval_metrics("eval", eval_labels_np, eval_logits, eval_loss, label_names)
                    eval_auprc_macro = float(eval_stats.get("eval_auprc_macro", float("-inf")))
                    print(f"[eval] call={train_state.eval_calls} step={global_step} eval_loss={eval_loss:.6f} eval_auprc_macro={eval_auprc_macro:.6f}")
                    if eval_auprc_macro > train_state.best_eval_auprc_macro:
                        train_state.best_eval_auprc_macro = eval_auprc_macro
                        train_state.best_step = global_step
                        best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        patience_counter = 0
                    else:
                        patience_counter += 1
                        if patience_counter >= int(args.early_stopping_patience):
                            train_state.early_stop_triggered = True
                            print(f"[early_stop] triggered at step={global_step}")
                            break
        if train_state.early_stop_triggered:
            break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
    model.eval()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_eval_loader = DataLoader(train_ds, batch_size=micro_batch, shuffle=False, num_workers=args.num_workers, worker_init_fn=seed_worker, generator=loader_generator)
    train_logits_np, train_labels_np, train_loss = predict_logits(model, train_eval_loader, query_batch, device)
    eval_logits_np, eval_labels_np, eval_loss = predict_logits(model, eval_loader, query_batch, device)
    train_metrics = eval_metrics("train", train_labels_np, train_logits_np, train_loss, label_names)
    train_eval_metrics = eval_metrics("train_eval", train_labels_np, train_logits_np, train_loss, label_names)
    val_metrics = eval_metrics("eval", eval_labels_np, eval_logits_np, eval_loss, label_names)

    eval_probs = logits_to_probs(eval_logits_np)
    np.save(out_dir / "eval_logits.npy", eval_logits_np)
    np.save(out_dir / "eval_probs.npy", eval_probs)
    np.save(out_dir / "eval_labels.npy", eval_labels_np)

    calibration_summary = {
        "enabled": bool(args.calibrate),
        "method": "none",
        "temperature": 1.0,
        "loss": None,
        "num_examples": int(eval_labels_np.shape[0]),
        "label_count": int(eval_labels_np.shape[1]),
        "source_split": "eval",
        "max_iter": int(args.calibration_max_iter),
        "learning_rate": float(args.calibration_lr),
    }
    temperature = 1.0
    temperatures = None
    platt_scales = None
    platt_biases = None
    eval_probs_cal = eval_probs
    if args.calibrate:
        method = str(args.calibration_method).lower()
        if method == "temperature":
            temperature, calibration_loss = fit_temperature_scaling(eval_logits_np, eval_labels_np, max_iter=int(args.calibration_max_iter), lr=float(args.calibration_lr))
            eval_probs_cal = logits_to_probs(apply_temperature_scaling(eval_logits_np, temperature))
            calibration_summary.update({"method": method, "temperature": float(temperature), "loss": float(calibration_loss)})
        elif method == "temperature_per_label":
            temperatures, calibration_loss, per_label_loss = fit_temperature_scaling_per_label(eval_logits_np, eval_labels_np, max_iter=int(args.calibration_max_iter), lr=float(args.calibration_lr))
            eval_probs_cal = logits_to_probs(apply_temperature_scaling_per_label(eval_logits_np, temperatures))
            calibration_summary.update({"method": method, "temperatures": [float(x) for x in temperatures.tolist()], "loss": float(calibration_loss), "per_label_loss": [float(x) for x in per_label_loss], "temperature": None})
        elif method == "platt_per_label":
            platt_scales, platt_biases, calibration_loss, per_label_loss = fit_platt_scaling_per_label(eval_logits_np, eval_labels_np, max_iter=int(args.calibration_max_iter), lr=float(args.calibration_lr))
            eval_probs_cal = logits_to_probs(apply_platt_scaling_per_label(eval_logits_np, platt_scales, platt_biases))
            calibration_summary.update({"method": method, "platt_scales": [float(x) for x in platt_scales.tolist()], "platt_biases": [float(x) for x in platt_biases.tolist()], "loss": float(calibration_loss), "per_label_loss": [float(x) for x in per_label_loss], "temperature": None})
        else:
            raise ValueError(f"Unsupported calibration method: {args.calibration_method}")
    np.save(out_dir / "eval_probs_cal.npy", eval_probs_cal)
    (out_dir / "calibration.json").write_text(json.dumps(calibration_summary, indent=2), encoding="utf-8")

    policy = args.threshold_policy.lower()
    beta = 1.0 if policy == "per_label_f1" else float(args.threshold_beta)
    threshold_config = ThresholdSelectionConfig(objective="f_beta", beta=beta, threshold_min=float(args.threshold_min), threshold_max=float(args.threshold_max), threshold_step=float(args.threshold_grid_step))
    thresholds, threshold_metadata = select_per_label_thresholds(probs=eval_probs_cal, labels=eval_labels_np, config=threshold_config, label_names=label_names)
    eval_threshold_free_metrics = compute_threshold_free_metrics(eval_labels_np, eval_probs_cal, label_names)
    eval_thresholded_metrics = compute_thresholded_metrics(eval_labels_np, eval_probs_cal, thresholds, label_names)
    val_metrics.update({"eval_f1_macro": float(eval_thresholded_metrics["f1_macro"]), "eval_f1_micro": float(eval_thresholded_metrics["f1_micro"])})
    threshold_metadata["policy"] = args.threshold_policy
    threshold_metadata["source_split"] = "eval"
    threshold_metadata["created_at"] = datetime.utcnow().isoformat() + "Z"
    threshold_metadata["thresholds"] = {label: float(thresholds[idx]) for idx, label in enumerate(label_names)}
    for idx, label in enumerate(label_names):
        entry = threshold_metadata.setdefault("per_label", {}).setdefault(label, {})
        entry["threshold"] = float(thresholds[idx])
        entry["metrics_eval"] = eval_thresholded_metrics["per_label"][label]
        entry["prevalence"] = float(np.mean(eval_labels_np[:, idx]))
    (out_dir / "thresholds.json").write_text(json.dumps(threshold_metadata, indent=2), encoding="utf-8")

    plot_dir = out_dir / args.plot_dir if args.plot_pr else None
    label_colors = get_label_colors(label_names) if args.plot_pr else None
    if args.plot_pr and plot_dir is not None:
        plot_dir.mkdir(parents=True, exist_ok=True)
        plot_threshold_curves(eval_labels_np, eval_probs_cal, label_names, thresholds, plot_dir / "threshold_curves_eval.png", beta=beta, threshold_min=float(args.threshold_min), threshold_max=float(args.threshold_max), threshold_step=float(args.threshold_grid_step), label_colors=label_colors)
        plot_calibration_curves(eval_labels_np, eval_probs_cal, label_names, plot_dir / "calibration_eval.png", label_colors=label_colors)
        for idx, label in enumerate(label_names):
            per_label_metrics = eval_thresholded_metrics["per_label"][label]
            operating_point = {"precision": per_label_metrics["precision"], "recall": per_label_metrics["recall"]}
            auprc_label = plot_pr_with_iso_f1(label, eval_labels_np[:, idx], eval_probs_cal[:, idx], thresholds[idx], plot_dir / f"per_label_pr_{sanitize_label_for_filename(label)}.png", beta=beta, operating_point=operating_point, curve_color=label_colors.get(label) if label_colors else None)
            threshold_metadata["per_label"][label]["auprc_eval"] = auprc_label
        (out_dir / "thresholds.json").write_text(json.dumps(threshold_metadata, indent=2), encoding="utf-8")

    write_metrics_artifacts(out_dir, "metrics_eval", {"threshold_free": eval_threshold_free_metrics, "thresholded": eval_thresholded_metrics})

    test_metrics_summary = None
    if args.run_test and test_loader is not None:
        test_logits_np, test_labels_np, test_loss = predict_logits(model, test_loader, query_batch, device)
        test_probs = logits_to_probs(test_logits_np)
        np.save(out_dir / "test_logits.npy", test_logits_np)
        np.save(out_dir / "test_probs.npy", test_probs)
        np.save(out_dir / "test_labels.npy", test_labels_np)
        if args.calibrate:
            method = str(args.calibration_method).lower()
            if method == "temperature":
                test_probs_cal = logits_to_probs(apply_temperature_scaling(test_logits_np, temperature))
            elif method == "temperature_per_label":
                test_probs_cal = logits_to_probs(apply_temperature_scaling_per_label(test_logits_np, temperatures))
            elif method == "platt_per_label":
                test_probs_cal = logits_to_probs(apply_platt_scaling_per_label(test_logits_np, platt_scales, platt_biases))
            else:
                raise ValueError(f"Unsupported calibration method: {args.calibration_method}")
        else:
            test_probs_cal = test_probs
        np.save(out_dir / "test_probs_cal.npy", test_probs_cal)
        if args.plot_pr and plot_dir is not None:
            plot_calibration_curves(test_labels_np, test_probs_cal, label_names, plot_dir / "calibration_test.png", label_colors=label_colors)
        test_threshold_free_metrics = compute_threshold_free_metrics(test_labels_np, test_probs_cal, label_names)
        test_thresholded_metrics = compute_thresholded_metrics(test_labels_np, test_probs_cal, thresholds, label_names)
        write_metrics_artifacts(out_dir, "metrics_test", {"threshold_free": test_threshold_free_metrics, "thresholded": test_thresholded_metrics})
        test_metrics_summary = eval_metrics("test", test_labels_np, test_logits_np, test_loss, label_names)
        test_metrics_summary.update({"test_f1_macro": float(test_thresholded_metrics["f1_macro"]), "test_f1_micro": float(test_thresholded_metrics["f1_micro"])})

    model_path = out_dir / "model.pt"
    torch.save(model.state_dict(), model_path)
    model_cfg = {
        "model_type": "colbert_late_interaction",
        "finetuning_scope": (
            "lora_adapter_plus_projection"
            if bool(args.use_peft)
            else ("projection_only" if bool(args.freeze_encoder) else "full_encoder")
        ),
        "base_model_name": args.model_name,
        "projection_dim": int(args.colbert_dim),
        "freeze_encoder": bool(args.freeze_encoder),
        "use_peft": bool(args.use_peft),
        "peft_rank": int(args.peft_rank),
        "peft_alpha": int(args.peft_alpha),
        "peft_dropout": float(args.peft_dropout),
        "peft_target_modules": list(args.peft_target_modules) if args.peft_target_modules else None,
        "trainable_param_count": trainable_param_count,
        "frozen_param_count": frozen_param_count,
        "query_max_length": int(args.query_max_length),
        "doc_max_length": int(args.doc_max_length),
        "num_labels": len(label_names),
        "label_names": label_names,
        "label_texts": label_texts,
        "learning_rate": float(args.learning_rate),
        "weight_decay": float(args.weight_decay),
        "lr_scheduler_type": str(args.lr_scheduler_type),
        "warmup_steps": int(args.warmup_steps),
        "deterministic_algorithms": bool(args.deterministic_algorithms),
        "allow_tf32": bool(args.allow_tf32),
        "matmul_precision": str(args.matmul_precision),
        "total_training_steps": int(total_training_steps),
        "best_step": int(train_state.best_step),
        "best_eval_auprc_macro": float(train_state.best_eval_auprc_macro),
        "train_subset_frac": float(args.train_subset_frac),
        "train_subset_stratified": bool(args.train_subset_stratified),
        "train_subset_mode": train_subset_mode,
        "train_subset_size": int(train_subset_size),
        "original_train_size": int(original_train_size),
    }
    (out_dir / "model_config.json").write_text(json.dumps(model_cfg, indent=2), encoding="utf-8")

    run_manifest = {
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "data_path": str(Path(args.data_path).resolve()),
        "model_name": args.model_name,
        "finetuning_scope": (
            "lora_adapter_plus_projection"
            if bool(args.use_peft)
            else ("projection_only" if bool(args.freeze_encoder) else "full_encoder")
        ),
        "text_col": args.text_col,
        "label_columns": label_names,
        "label_description_path": str(Path(args.label_description_path).resolve()) if args.label_description_path else None,
        "query_max_length": int(args.query_max_length),
        "doc_max_length": int(args.doc_max_length),
        "projection_dim": int(args.colbert_dim),
        "freeze_encoder": bool(args.freeze_encoder),
        "use_peft": bool(args.use_peft),
        "peft_rank": int(args.peft_rank),
        "peft_alpha": int(args.peft_alpha),
        "peft_dropout": float(args.peft_dropout),
        "peft_target_modules": list(args.peft_target_modules) if args.peft_target_modules else None,
        "trainable_param_count": trainable_param_count,
        "frozen_param_count": frozen_param_count,
        "train_seed": int(args.train_seed),
        "var_seed": int(args.var_seed),
        "learning_rate": float(args.learning_rate),
        "weight_decay": float(args.weight_decay),
        "lr_scheduler_type": str(args.lr_scheduler_type),
        "warmup_steps": int(args.warmup_steps),
        "total_training_steps": int(total_training_steps),
        "batch_size": int(target_batch),
        "micro_batch_size": int(micro_batch),
        "gradient_accumulation_steps": int(total_grad_accum_steps),
        "auto_batch_size": bool(args.auto_batch_size),
        "auto_batch_size_max": int(args.auto_batch_size_max),
        "auto_batch_size_safety_factor": float(args.auto_batch_size_safety_factor),
        "epochs": int(args.epochs),
        "eval_steps": int(args.eval_steps),
        "num_workers": int(args.num_workers),
        "train_subset_frac": float(args.train_subset_frac),
        "train_subset_stratified": bool(args.train_subset_stratified),
        "train_subset_mode": train_subset_mode,
        "train_subset_size": int(train_subset_size),
        "original_train_size": int(original_train_size),
        "calibration": calibration_summary,
        "threshold_policy": args.threshold_policy,
        "threshold_beta": float(beta),
        "metrics_eval_file": str((out_dir / "metrics_eval.json").resolve()),
        "metrics_test_file": str((out_dir / "metrics_test.json").resolve()) if args.run_test and test_loader is not None else None,
    }
    git_hash = get_git_hash()
    if git_hash:
        run_manifest["git_hash"] = git_hash
    (out_dir / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")

    save_metrics_file(out_dir, label_names, train_metrics=train_metrics, train_eval_metrics=train_eval_metrics, val_metrics=val_metrics, test_metrics=test_metrics_summary, threshold_description="per-label thresholds from eval split (see thresholds.json)")
    (out_dir / "final_model_dir.txt").write_text(str(out_dir.resolve()), encoding="utf-8")
    print(f"Final model directory path emitted to {out_dir / 'final_model_dir.txt'}")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a ColBERT-style late interaction multilabel classifier.")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--text_col", type=str, default="NarrativeConcat")
    parser.add_argument("--label_columns", nargs="*", default=None)
    parser.add_argument("--label_description_path", type=str, default=None)
    parser.add_argument("--query_max_length", type=int, default=64)
    parser.add_argument("--doc_max_length", type=int, default=512)
    parser.add_argument("--colbert_dim", type=int, default=128)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument(
        "--lr_scheduler_type",
        type=str,
        default="linear",
        choices=SUPPORTED_LR_SCHEDULERS,
    )
    parser.add_argument("--warmup_steps", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--freeze_encoder", action="store_true", default=False,
                        help="Freeze the encoder weights (default: False for E2E fine-tuning).")
    parser.add_argument("--use_peft", action="store_true", help="Enable LoRA/PEFT on the ColBERT encoder.")
    parser.add_argument("--peft_rank", type=int, default=8)
    parser.add_argument("--peft_alpha", type=int, default=16)
    parser.add_argument("--peft_dropout", type=float, default=0.05)
    parser.add_argument("--peft_target_modules", nargs="*", default=None)
    parser.add_argument("--train_seed", type=int, default=0)
    parser.add_argument("--var_seed", type=int, default=0)
    parser.add_argument(
        "--deterministic_algorithms",
        dest="deterministic_algorithms",
        action="store_true",
        help="Use deterministic PyTorch/CUDA algorithms for reproducibility.",
    )
    parser.add_argument(
        "--no_deterministic_algorithms",
        dest="deterministic_algorithms",
        action="store_false",
        help="Allow non-deterministic CUDA kernels when they are faster.",
    )
    parser.set_defaults(deterministic_algorithms=True)
    parser.add_argument("--allow_tf32", action="store_true", help="Allow TF32 matmul/cuDNN kernels on Ampere+ GPUs.")
    parser.add_argument(
        "--matmul_precision",
        choices=["highest", "high", "medium"],
        default="highest",
        help="Float32 matmul precision hint passed to torch.set_float32_matmul_precision.",
    )
    parser.add_argument("--logging_steps", type=int, default=50)
    parser.add_argument("--eval_steps", type=int, default=250)
    parser.add_argument("--early_stopping_patience", type=int, default=3)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument(
        "--auto_batch_size",
        action="store_true",
        help="Probe the current ColBERT model/GPU and use the largest fitting batch size.",
    )
    parser.add_argument(
        "--auto_batch_size_max",
        type=int,
        default=256,
        help="Upper bound for --auto_batch_size probing.",
    )
    parser.add_argument(
        "--auto_batch_size_safety_factor",
        type=float,
        default=0.8,
        help="Fraction of the largest probed fitting batch to use for runtime headroom.",
    )
    parser.add_argument("--train_subset_frac", type=float, default=1.0)
    parser.add_argument(
        "--train_subset_stratified",
        action="store_true",
        help="Use iterative pairwise stratification for train_subset_frac < 1.0.",
    )
    parser.add_argument("--output_dir", type=str, default="checkpoints")
    parser.add_argument("--run_test", action="store_true")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--calibration_method", type=str, default="temperature")
    parser.add_argument("--calibration_max_iter", type=int, default=500)
    parser.add_argument("--calibration_lr", type=float, default=0.01)
    parser.add_argument("--threshold_policy", type=str, default="per_label_f1")
    parser.add_argument("--threshold_grid_step", type=float, default=0.01)
    parser.add_argument("--threshold_min", type=float, default=0.0)
    parser.add_argument("--threshold_max", type=float, default=1.0)
    parser.add_argument("--threshold_beta", type=float, default=1.0)
    parser.add_argument("--plot_pr", dest="plot_pr", action="store_true")
    parser.add_argument("--no_plot_pr", dest="plot_pr", action="store_false")
    parser.set_defaults(plot_pr=True)
    parser.add_argument("--plot_dir", type=str, default="eval_pr_curves")
    return parser


if __name__ == "__main__":
    main(build_argparser().parse_args())
