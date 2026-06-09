#!/usr/bin/env python
"""
train_from_embeddings.py

Train a lightweight multilabel classifier directly on precomputed narrative embeddings.

This script is designed to mirror the behavior and artifacts of
`cdc_reports/core/train.py` as closely as practical, while replacing the
Hugging Face text model with a configurable classifier head trained on fixed embeddings.

Typical usage (explicit split inputs):
  python train_from_embeddings.py \
      --train_embeddings train_embeddings.npy --train_labels train_labels.npy --train_ids train_ids.txt \
      --eval_embeddings eval_embeddings.npy   --eval_labels eval_labels.npy   --eval_ids eval_ids.txt \
      --test_embeddings test_embeddings.npy   --test_labels test_labels.npy   --test_ids test_ids.txt \
      --train_seed 12345 --var_seed 0 --learning_rate 1e-3 --weight_decay 0.0 \
      --epochs 50 --batch_size 128 --eval_steps 200 --output_dir final_model \
      --calibrate --run_test

Label names:
- If --label_columns is provided, those are used.
- Else, if --train_csv is provided, label columns are inferred as columns ending with "_c".
- Else, labels are named label_0, label_1, ...

Outputs (under --output_dir):
- metrics.txt (human-friendly summary)
- metrics_eval.json / metrics_eval.tsv
- thresholds.json
- calibration.json
- eval_logits.npy, eval_probs.npy, eval_probs_cal.npy
- (if --run_test) test_logits.npy, test_probs.npy, test_probs_cal.npy, metrics_test.json/tsv
- (optional) PR/calibration plots under --plot_dir
- model.pt + model_config.json
- final_model_dir.txt
"""

import argparse
import json
import os
import random
import re
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

# Ensure deterministic cuBLAS behavior before importing torch.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset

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
from cdc_reports.core.subset_selection import stratified_subset_indices_from_labels
from cdc_reports.core.thresholds import (
    ThresholdSelectionConfig,
    select_global_threshold,
    select_per_label_thresholds,
)
from cdc_reports.utils.plot_pr_iso_f1 import (
    get_label_colors,
    plot_calibration_curves,
    plot_pr_with_iso_f1,
    plot_threshold_curves,
)


# -------------------------
# Metrics helpers (mirrors train.py)
# -------------------------

def _safe_roc_auc(labels: np.ndarray, probs: np.ndarray, average: str):
    try:
        return roc_auc_score(labels, probs, average=average)
    except ValueError:
        return float("nan")


def _safe_auprc(labels: np.ndarray, probs: np.ndarray, average):
    try:
        return average_precision_score(labels, probs, average=average)
    except ValueError:
        return float("nan")


def logits_to_probs(logits: np.ndarray) -> np.ndarray:
    tensor = torch.as_tensor(logits, dtype=torch.float32)
    return torch.sigmoid(tensor).cpu().numpy()


def compute_threshold_free_metrics(
    labels: np.ndarray,
    probs: np.ndarray,
    label_names: Optional[list[str]] = None,
) -> dict:
    metrics = {
        "auroc_micro": _safe_roc_auc(labels, probs, average="micro"),
        "auroc_macro": _safe_roc_auc(labels, probs, average="macro"),
        "auprc_micro": _safe_auprc(labels, probs, average="micro"),
        "auprc_macro": _safe_auprc(labels, probs, average="macro"),
    }

    if label_names:
        per_label_auprc = _safe_auprc(labels, probs, average=None)
        for i, label in enumerate(label_names):
            if per_label_auprc is not None and i < len(per_label_auprc):
                metrics[f"auprc_label__{label}"] = per_label_auprc[i]
    return metrics


def compute_thresholded_metrics(
    labels: np.ndarray,
    probs: np.ndarray,
    thresholds: np.ndarray,
    label_names: Sequence[str],
) -> dict:
    thresholds = np.asarray(thresholds).reshape(1, -1)
    binary_preds = (probs >= thresholds).astype(int)
    metrics = {
        "precision_micro": precision_score(labels, binary_preds, average="micro", zero_division=0),
        "precision_macro": precision_score(labels, binary_preds, average="macro", zero_division=0),
        "recall_micro": recall_score(labels, binary_preds, average="micro", zero_division=0),
        "recall_macro": recall_score(labels, binary_preds, average="macro", zero_division=0),
        "f1_micro": f1_score(labels, binary_preds, average="micro", zero_division=0),
        "f1_macro": f1_score(labels, binary_preds, average="macro", zero_division=0),
        "hamming": hamming_loss(labels, binary_preds),
    }

    per_label: dict[str, dict[str, float]] = {}
    for idx, label in enumerate(label_names):
        per_label[label] = {
            "precision": precision_score(labels[:, idx], binary_preds[:, idx], zero_division=0),
            "recall": recall_score(labels[:, idx], binary_preds[:, idx], zero_division=0),
            "f1": f1_score(labels[:, idx], binary_preds[:, idx], zero_division=0),
            "hamming": hamming_loss(labels[:, idx], binary_preds[:, idx]),
            "support": int(labels[:, idx].sum()),
        }

    metrics["per_label"] = per_label
    return metrics


def _flatten_dict(data: dict, parent_key: str = "") -> dict:
    items: dict[str, float | str] = {}
    for key, value in data.items():
        new_key = f"{parent_key}.{key}" if parent_key else key
        if isinstance(value, dict):
            items.update(_flatten_dict(value, new_key))
        else:
            items[new_key] = value
    return items


def write_metrics_artifacts(output_dir: Path, name: str, metrics: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{name}.json"
    json_path.write_text(json.dumps(metrics, indent=2, sort_keys=False))

    tsv_path = output_dir / f"{name}.tsv"
    flat_metrics = _flatten_dict(metrics)
    with open(tsv_path, "w", encoding="utf-8") as f:
        f.write("metric\tvalue\n")
        for key in sorted(flat_metrics.keys()):
            f.write(f"{key}\t{flat_metrics[key]}\n")


def save_metrics_file(
    output_dir: Path,
    label_names: Sequence[str],
    train_metrics: Optional[dict] = None,
    train_eval_metrics: Optional[dict] = None,
    val_metrics: Optional[dict] = None,
    test_metrics: Optional[dict] = None,
    threshold_description: str | float | None = None,
) -> None:
    def _format(section: str, metrics: Optional[dict]) -> list[str]:
        ordered: list[str] = []
        if not metrics:
            return ordered
        for key, value in sorted(metrics.items()):
            if isinstance(value, (int, float, np.floating)):
                ordered.append(f"{key}: {value:.4f}")
        if not ordered:
            ordered.append("No numeric metrics captured.")
        return [section] + ordered

    lines: list[str] = []
    if threshold_description is not None:
        lines.append(f"Decision threshold: {threshold_description}")
    if train_metrics:
        lines.extend(_format("Training metrics (end of training):", train_metrics))
    if train_eval_metrics:
        lines.extend(_format("Train-set evaluation metrics (end of training):", train_eval_metrics))
    if val_metrics:
        lines.extend(_format("Validation metrics:", val_metrics))
    if test_metrics:
        lines.extend(_format("Test metrics:", test_metrics))
    lines.append("Label order: " + ", ".join(label_names))

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.txt").write_text("\n".join(lines), encoding="utf-8")


def sanitize_label_for_filename(label: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_")
    return sanitized or "label"


def get_git_hash() -> str | None:
    try:
        repo_root = Path(__file__).resolve().parents[2]
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root).decode().strip()
    except Exception:
        return None


# -------------------------
# Data + model
# -------------------------

class EmbeddingDataset(Dataset):
    def __init__(self, embeddings: np.ndarray, labels: np.ndarray):
        if embeddings.ndim != 2:
            raise ValueError(f"Embeddings must be 2D (N,D), got shape {embeddings.shape}")
        if labels.ndim != 2:
            raise ValueError(f"Labels must be 2D (N,L), got shape {labels.shape}")
        if embeddings.shape[0] != labels.shape[0]:
            raise ValueError(
                f"Embeddings and labels must have same N. "
                f"embeddings={embeddings.shape}, labels={labels.shape}"
            )
        self.x = torch.as_tensor(embeddings, dtype=torch.float32)
        self.y = torch.as_tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx]


class LinearMultilabel(nn.Module):
    def __init__(self, in_dim: int, num_labels: int, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout) if dropout and dropout > 0 else None
        self.classifier = nn.Linear(in_dim, num_labels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dropout is not None:
            x = self.dropout(x)
        return self.classifier(x)


class MLPResidualMultilabel(nn.Module):
    def __init__(
        self,
        in_dim: int,
        num_labels: int,
        hidden_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dropout = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()
        self.hidden = nn.Linear(in_dim, hidden_dim)
        self.hidden_norm = nn.LayerNorm(hidden_dim)
        self.hidden_activation = nn.GELU()
        self.hidden_dropout = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()
        self.residual_projection = nn.Linear(in_dim, hidden_dim) if hidden_dim != in_dim else nn.Identity()
        self.classifier = nn.Linear(hidden_dim, num_labels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_dropout(x)
        residual = self.residual_projection(x)
        hidden = self.hidden(x)
        hidden = self.hidden_norm(hidden)
        hidden = self.hidden_activation(hidden)
        hidden = self.hidden_dropout(hidden)
        hidden = hidden + residual
        return self.classifier(hidden)


def build_classifier(
    classifier_type: str,
    in_dim: int,
    num_labels: int,
    dropout: float,
    mlp_hidden_dim: int,
) -> nn.Module:
    classifier_type = classifier_type.lower()
    if classifier_type == "linear":
        return LinearMultilabel(in_dim=in_dim, num_labels=num_labels, dropout=dropout)
    if classifier_type == "mlp":
        return MLPResidualMultilabel(
            in_dim=in_dim,
            num_labels=num_labels,
            hidden_dim=mlp_hidden_dim,
            dropout=dropout,
        )
    raise ValueError(f"Unsupported classifier_type '{classifier_type}'.")


@dataclass
class TrainState:
    best_step: int = -1
    best_eval_auprc_micro: float = float("-inf")
    eval_calls: int = 0
    early_stop_triggered: bool = False


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def _is_oom_error(err: BaseException) -> bool:
    msg = str(err).lower()
    oom_signatures = (
        "out of memory",
        "cuda out of memory",
        "cublas_status_alloc_failed",
        "cudnn_status_alloc_failed",
    )
    return any(sig in msg for sig in oom_signatures)


def _can_fit_embedding_batch(
    model: nn.Module,
    embeddings: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> bool:
    if embeddings.shape[0] == 0:
        return False
    x = torch.as_tensor(embeddings[:batch_size], dtype=torch.float32, device=device)
    y = torch.as_tensor(labels[:batch_size], dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(reduction="mean")
    model.train()
    try:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        logits = model(x)
        loss = loss_fn(logits, y)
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


def resolve_microbatch_size(
    target_batch: int,
    model: nn.Module,
    embeddings: np.ndarray,
    labels: np.ndarray,
    device: torch.device,
) -> tuple[int, int]:
    if device.type != "cuda" or target_batch <= 0:
        return target_batch, 1
    micro_batch = find_largest_fitting_batch(
        target_batch,
        lambda candidate: _can_fit_embedding_batch(model, embeddings, labels, candidate, device),
    )
    if micro_batch <= 0:
        raise RuntimeError(f"Unable to fit even batch_size=1 on device {device}.")
    grad_accum = max(1, target_batch // micro_batch)
    return micro_batch, grad_accum


def stratified_subset_indices(
    labels: np.ndarray,
    fraction: float,
    seed: int,
) -> np.ndarray:
    return stratified_subset_indices_from_labels(
        labels,
        fraction=fraction,
        seed=seed,
        use_pairwise=True,
    )


@torch.no_grad()
def _predict_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    all_logits = []
    all_labels = []
    losses = []

    loss_fn = nn.BCEWithLogitsLoss(reduction="mean")
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        logits = model(xb)
        loss = loss_fn(logits, yb).item()
        losses.append(loss)
        all_logits.append(logits.detach().cpu().numpy())
        all_labels.append(yb.detach().cpu().numpy())

    logits_np = np.concatenate(all_logits, axis=0) if all_logits else np.zeros((0, 0), dtype=np.float32)
    labels_np = np.concatenate(all_labels, axis=0) if all_labels else np.zeros((0, 0), dtype=np.float32)
    mean_loss = float(np.mean(losses)) if losses else float("nan")
    return logits_np, labels_np, mean_loss


def _eval_metrics(prefix: str, labels: np.ndarray, logits: np.ndarray, loss: float, label_names: list[str]) -> dict:
    probs = logits_to_probs(logits)
    tf = compute_threshold_free_metrics(labels, probs, label_names)
    out = {f"{prefix}_loss": loss}
    for k, v in tf.items():
        out[f"{prefix}_{k}"] = v
    return out


def infer_label_names(train_csv: Optional[str], label_columns: Optional[list[str]], labels_npy_path: str) -> list[str]:
    if label_columns:
        return list(label_columns)

    if train_csv:
        try:
            import pandas as pd
            cols = pd.read_csv(train_csv, nrows=1).columns.tolist()
            inferred = [c for c in cols if c.endswith("_c")]
            if inferred:
                return inferred
        except Exception:
            pass

    # Fallback: label_0..label_{L-1}
    labels = np.load(labels_npy_path, mmap_mode="r")
    L = int(labels.shape[1]) if labels.ndim == 2 else 0
    return [f"label_{i}" for i in range(L)]


def main(args) -> None:
    set_seed(int(args.var_seed))

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    # Load splits
    train_emb = np.load(args.train_embeddings)
    train_lab = np.load(args.train_labels)
    eval_emb = np.load(args.eval_embeddings)
    eval_lab = np.load(args.eval_labels)

    if train_emb.shape[0] == 0 or eval_emb.shape[0] == 0:
        raise ValueError("Train/eval embeddings are empty; cannot train or tune.")

    if args.run_test:
        if not (args.test_embeddings and args.test_labels):
            raise ValueError("--run_test requires --test_embeddings and --test_labels.")
        test_emb = np.load(args.test_embeddings)
        test_lab = np.load(args.test_labels)
    else:
        test_emb, test_lab = None, None

    label_names = infer_label_names(args.train_csv, args.label_columns, args.train_labels)
    num_labels = int(train_lab.shape[1])
    if len(label_names) != num_labels:
        # Keep alignment with arrays; use generic names if mismatch.
        label_names = [f"label_{i}" for i in range(num_labels)]

    original_train_size = int(train_emb.shape[0])
    train_subset_size = original_train_size
    if args.train_subset_frac < 1.0:
        if args.train_subset_stratified:
            keep_idx = stratified_subset_indices(train_lab, args.train_subset_frac, int(args.train_seed))
        else:
            rng = np.random.default_rng(int(args.train_seed))
            n_keep = max(1, int(round(original_train_size * args.train_subset_frac)))
            keep_idx = rng.choice(original_train_size, size=n_keep, replace=False).astype(int)
        train_emb = train_emb[keep_idx]
        train_lab = train_lab[keep_idx]
        train_subset_size = int(train_emb.shape[0])
        print(
            f"[subset] train_fraction={args.train_subset_frac:.3f} "
            f"({train_subset_size}/{original_train_size}), "
            f"stratified={args.train_subset_stratified}, "
            f"subset_mode={'iterative_pairwise' if args.train_subset_stratified else 'random'}"
        )

    # Datasets
    train_ds = EmbeddingDataset(train_emb, train_lab)
    eval_ds = EmbeddingDataset(eval_emb, eval_lab)

    in_dim = int(train_emb.shape[1])
    model = build_classifier(
        classifier_type=str(args.classifier_type),
        in_dim=in_dim,
        num_labels=num_labels,
        dropout=float(args.dropout),
        mlp_hidden_dim=int(args.mlp_hidden_dim),
    ).to(device)

    target_batch = int(args.batch_size)
    micro_batch, grad_accum_steps = resolve_microbatch_size(
        target_batch=target_batch,
        model=model,
        embeddings=train_emb,
        labels=train_lab,
        device=device,
    )
    if micro_batch != target_batch:
        print(
            f"[batch] target={target_batch} -> micro_batch={micro_batch} "
            f"with gradient_accumulation_steps={grad_accum_steps}"
        )

    loader_generator = torch.Generator()
    loader_generator.manual_seed(int(args.var_seed))
    train_loader = DataLoader(
        train_ds,
        batch_size=micro_batch,
        shuffle=True,
        num_workers=args.num_workers,
        worker_init_fn=seed_worker,
        generator=loader_generator,
    )
    eval_loader = DataLoader(
        eval_ds,
        batch_size=micro_batch,
        shuffle=False,
        num_workers=args.num_workers,
        worker_init_fn=seed_worker,
        generator=loader_generator,
    )

    if args.run_test and test_emb is not None and test_lab is not None:
        test_ds = EmbeddingDataset(test_emb, test_lab)
        test_loader = DataLoader(
            test_ds,
            batch_size=micro_batch,
            shuffle=False,
            num_workers=args.num_workers,
            worker_init_fn=seed_worker,
            generator=loader_generator,
        )
    else:
        test_loader = None

    # Optimizer/loss
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.learning_rate), weight_decay=float(args.weight_decay))
    total_training_steps = optimizer_steps_per_epoch(len(train_loader), grad_accum_steps) * int(args.epochs)
    scheduler = build_lr_scheduler(
        optimizer=optimizer,
        scheduler_type=args.lr_scheduler_type,
        warmup_steps=args.warmup_steps,
        total_training_steps=total_training_steps,
    )
    loss_fn = nn.BCEWithLogitsLoss(reduction="mean")

    # Training loop with eval_steps + early stopping (similar intent to HF Trainer config)
    train_state = TrainState()
    global_step = 0
    best_state_dict = None

    eval_steps = int(args.eval_steps) if args.eval_steps and int(args.eval_steps) > 0 else None
    logging_steps = int(args.logging_steps) if args.logging_steps and int(args.logging_steps) > 0 else 0
    patience = int(args.early_stopping_patience)
    micro_step = 0
    patience_counter = 0

    model.train()
    for epoch in range(int(args.epochs)):
        for xb, yb in train_loader:
            micro_step += 1
            xb = xb.to(device)
            yb = yb.to(device)

            logits = model(xb)
            raw_loss = loss_fn(logits, yb)
            loss = raw_loss / float(grad_accum_steps)
            loss.backward()

            if micro_step % grad_accum_steps == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if logging_steps and global_step % logging_steps == 0:
                    print(f"[train] step={global_step} epoch={epoch+1} loss={raw_loss.item():.6f}")

                should_eval = (eval_steps is not None and global_step % eval_steps == 0)
                if should_eval:
                    train_state.eval_calls += 1
                    eval_logits, eval_labels_np, eval_loss = _predict_logits(model, eval_loader, device)
                    eval_metrics = _eval_metrics("eval", eval_labels_np, eval_logits, eval_loss, label_names)
                    eval_auprc_micro = float(eval_metrics.get("eval_auprc_micro", float("-inf")))

                    print(
                        f"[eval] call={train_state.eval_calls} step={global_step} "
                        f"eval_loss={eval_loss:.6f} eval_auprc_micro={eval_auprc_micro:.6f}"
                    )

                    improved = eval_auprc_micro > train_state.best_eval_auprc_micro
                    if improved:
                        train_state.best_eval_auprc_micro = eval_auprc_micro
                        train_state.best_step = global_step
                        best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        train_state.early_stop_triggered = False
                        patience_counter = 0
                    else:
                        patience_counter += 1
                        if patience_counter >= patience:
                            train_state.early_stop_triggered = True
                            print(f"[early_stop] triggered at step={global_step} after {patience} eval calls with no improvement.")
                            break

        if train_state.early_stop_triggered:
            break

        if micro_step % grad_accum_steps != 0:
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

    # Restore best model
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
    model.eval()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Final eval on train + eval splits (end-of-training)
    train_eval_loader = DataLoader(
        train_ds,
        batch_size=micro_batch,
        shuffle=False,
        num_workers=args.num_workers,
        worker_init_fn=seed_worker,
        generator=loader_generator,
    )
    train_logits_np, train_labels_np, train_loss = _predict_logits(model, train_eval_loader, device)
    eval_logits_np, eval_labels_np, eval_loss = _predict_logits(model, eval_loader, device)

    train_metrics = _eval_metrics("train", train_labels_np, train_logits_np, train_loss, label_names)
    train_eval_metrics = _eval_metrics("train_eval", train_labels_np, train_logits_np, train_loss, label_names)
    val_metrics = _eval_metrics("eval", eval_labels_np, eval_logits_np, eval_loss, label_names)

    # Save eval artifacts (pre-calibration)
    eval_probs = logits_to_probs(eval_logits_np)
    np.save(out_dir / "eval_logits.npy", eval_logits_np)
    np.save(out_dir / "eval_probs.npy", eval_probs)
    np.save(out_dir / "eval_labels.npy", eval_labels_np)

    # Calibration (temperature scaling) on eval split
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
            temperature, calibration_loss = fit_temperature_scaling(
                logits=eval_logits_np,
                labels=eval_labels_np,
                max_iter=int(args.calibration_max_iter),
                lr=float(args.calibration_lr),
            )
            eval_logits_cal = apply_temperature_scaling(eval_logits_np, temperature)
            eval_probs_cal = logits_to_probs(eval_logits_cal)
            np.save(out_dir / "eval_probs_cal.npy", eval_probs_cal)
            calibration_summary.update(
                {"method": method, "temperature": float(temperature), "loss": float(calibration_loss)}
            )
        elif method == "temperature_per_label":
            temperatures, calibration_loss, per_label_loss = fit_temperature_scaling_per_label(
                logits=eval_logits_np,
                labels=eval_labels_np,
                max_iter=int(args.calibration_max_iter),
                lr=float(args.calibration_lr),
            )
            eval_logits_cal = apply_temperature_scaling_per_label(eval_logits_np, temperatures)
            eval_probs_cal = logits_to_probs(eval_logits_cal)
            np.save(out_dir / "eval_probs_cal.npy", eval_probs_cal)
            calibration_summary.update(
                {
                    "method": method,
                    "temperatures": [float(x) for x in temperatures.tolist()],
                    "loss": float(calibration_loss),
                    "per_label_loss": [float(x) for x in per_label_loss],
                }
            )
            calibration_summary["temperature"] = None
        elif method == "platt_per_label":
            platt_scales, platt_biases, calibration_loss, per_label_loss = fit_platt_scaling_per_label(
                logits=eval_logits_np,
                labels=eval_labels_np,
                max_iter=int(args.calibration_max_iter),
                lr=float(args.calibration_lr),
            )
            eval_logits_cal = apply_platt_scaling_per_label(eval_logits_np, platt_scales, platt_biases)
            eval_probs_cal = logits_to_probs(eval_logits_cal)
            np.save(out_dir / "eval_probs_cal.npy", eval_probs_cal)
            calibration_summary.update(
                {
                    "method": method,
                    "platt_scales": [float(x) for x in platt_scales.tolist()],
                    "platt_biases": [float(x) for x in platt_biases.tolist()],
                    "loss": float(calibration_loss),
                    "per_label_loss": [float(x) for x in per_label_loss],
                }
            )
            calibration_summary["temperature"] = None
        else:
            raise ValueError(f"Unsupported calibration method: {args.calibration_method}")
    else:
        np.save(out_dir / "eval_probs_cal.npy", eval_probs_cal)
    (out_dir / "calibration.json").write_text(json.dumps(calibration_summary, indent=2), encoding="utf-8")

    # Threshold selection on calibrated eval probs (faithful to train.py)
    eval_threshold_free_metrics = compute_threshold_free_metrics(eval_labels_np, eval_probs_cal, label_names)

    policy = args.threshold_policy.lower()
    if policy not in {"per_label_f1", "per_label_fbeta", "global_f1", "global_fbeta"}:
        raise ValueError(f"Unsupported threshold_policy '{args.threshold_policy}'.")
    beta = 1.0 if policy in {"per_label_f1", "global_f1"} else float(args.threshold_beta)

    threshold_config = ThresholdSelectionConfig(
        objective="f_beta",
        beta=beta,
        threshold_min=float(args.threshold_min),
        threshold_max=float(args.threshold_max),
        threshold_step=float(args.threshold_grid_step),
    )
    if policy.startswith("global_"):
        thresholds, threshold_metadata = select_global_threshold(
            probs=eval_probs_cal,
            labels=eval_labels_np,
            config=threshold_config,
            label_names=label_names,
        )
    else:
        thresholds, threshold_metadata = select_per_label_thresholds(
            probs=eval_probs_cal,
            labels=eval_labels_np,
            config=threshold_config,
            label_names=label_names,
        )
    threshold_metadata["policy"] = args.threshold_policy
    threshold_metadata["source_split"] = "eval"
    threshold_metadata["created_at"] = datetime.utcnow().isoformat() + "Z"

    eval_thresholded_metrics = compute_thresholded_metrics(eval_labels_np, eval_probs_cal, thresholds, label_names)
    # Expose calibrated-threshold F1 metrics for downstream aggregation
    if val_metrics is not None:
        val_metrics.update(
            {
                "eval_f1_macro": float(eval_thresholded_metrics["f1_macro"]),
                "eval_f1_micro": float(eval_thresholded_metrics["f1_micro"]),
            }
        )
    threshold_metadata.setdefault("per_label", {})
    for idx, label in enumerate(label_names):
        entry = threshold_metadata["per_label"].setdefault(label, {})
        entry["threshold"] = float(thresholds[idx])
        entry["metrics_eval"] = eval_thresholded_metrics["per_label"][label]
        entry.setdefault("prevalence", float(np.mean(eval_labels_np[:, idx])))
    threshold_metadata["thresholds"] = {label: float(thresholds[idx]) for idx, label in enumerate(label_names)}
    (out_dir / "thresholds.json").write_text(json.dumps(threshold_metadata, indent=2), encoding="utf-8")

    # Plots (optional; mirrors train.py behavior)
    plot_dir = out_dir / args.plot_dir if args.plot_pr else None
    label_colors = get_label_colors(label_names) if args.plot_pr else None
    if args.plot_pr and plot_dir is not None:
        plot_dir.mkdir(parents=True, exist_ok=True)
        plot_threshold_curves(
            labels=eval_labels_np,
            probs=eval_probs_cal,
            label_names=label_names,
            thresholds=thresholds,
            out_path=plot_dir / "threshold_curves_eval.png",
            beta=beta,
            threshold_min=float(args.threshold_min),
            threshold_max=float(args.threshold_max),
            threshold_step=float(args.threshold_grid_step),
            label_colors=label_colors,
        )
        plot_calibration_curves(
            labels=eval_labels_np,
            probs=eval_probs_cal,
            label_names=label_names,
            out_path=plot_dir / "calibration_eval.png",
            label_colors=label_colors,
        )
        for idx, label in enumerate(label_names):
            per_label_metrics = eval_thresholded_metrics["per_label"][label]
            operating_point = {"precision": per_label_metrics["precision"], "recall": per_label_metrics["recall"]}
            plot_path = plot_dir / f"per_label_pr_{sanitize_label_for_filename(label)}.png"
            auprc_label = plot_pr_with_iso_f1(
                label_name=label,
                labels=eval_labels_np[:, idx],
                probs=eval_probs_cal[:, idx],
                threshold=thresholds[idx],
                out_path=plot_path,
                beta=beta,
                operating_point=operating_point,
                curve_color=label_colors.get(label) if label_colors else None,
            )
            threshold_metadata["per_label"][label]["auprc_eval"] = auprc_label
        (out_dir / "thresholds.json").write_text(json.dumps(threshold_metadata, indent=2), encoding="utf-8")

    # metrics_eval artifacts (faithful structure)
    metrics_eval = {
        "threshold_free": eval_threshold_free_metrics,
        "thresholded": eval_thresholded_metrics,
    }
    write_metrics_artifacts(out_dir, "metrics_eval", metrics_eval)

    # Test evaluation
    test_metrics_summary = None
    if args.run_test and test_loader is not None:
        test_logits_np, test_labels_np, test_loss = _predict_logits(model, test_loader, device)
        test_probs = logits_to_probs(test_logits_np)
        np.save(out_dir / "test_logits.npy", test_logits_np)
        np.save(out_dir / "test_probs.npy", test_probs)
        np.save(out_dir / "test_labels.npy", test_labels_np)

        if args.calibrate:
            method = str(args.calibration_method).lower()
            if method == "temperature":
                test_logits_cal = apply_temperature_scaling(test_logits_np, temperature)
            elif method == "temperature_per_label":
                if temperatures is None:
                    raise ValueError("Per-label calibration selected but temperatures were not fitted.")
                test_logits_cal = apply_temperature_scaling_per_label(test_logits_np, temperatures)
            elif method == "platt_per_label":
                if platt_scales is None or platt_biases is None:
                    raise ValueError("Per-label Platt scaling selected but parameters were not fitted.")
                test_logits_cal = apply_platt_scaling_per_label(test_logits_np, platt_scales, platt_biases)
            else:
                raise ValueError(f"Unsupported calibration method: {args.calibration_method}")
            test_probs_cal = logits_to_probs(test_logits_cal)
        else:
            test_probs_cal = test_probs
        np.save(out_dir / "test_probs_cal.npy", test_probs_cal)

        if args.plot_pr and plot_dir is not None:
            plot_calibration_curves(
                labels=test_labels_np,
                probs=test_probs_cal,
                label_names=label_names,
                out_path=plot_dir / "calibration_test.png",
                label_colors=label_colors,
            )

        test_threshold_free_metrics = compute_threshold_free_metrics(test_labels_np, test_probs_cal, label_names)
        test_thresholded_metrics = compute_thresholded_metrics(test_labels_np, test_probs_cal, thresholds, label_names)
        metrics_test = {"threshold_free": test_threshold_free_metrics, "thresholded": test_thresholded_metrics}
        write_metrics_artifacts(out_dir, "metrics_test", metrics_test)

        # For metrics.txt summary, mirror Trainer-style prefixes
        test_metrics_summary = _eval_metrics("test", test_labels_np, test_logits_np, test_loss, label_names)
        test_metrics_summary.update(
            {
                "test_f1_macro": float(test_thresholded_metrics["f1_macro"]),
                "test_f1_micro": float(test_thresholded_metrics["f1_micro"]),
            }
        )

    # Save model artifacts
    model_path = out_dir / "model.pt"
    torch.save(model.state_dict(), model_path)
    model_cfg = {
        "model_type": f"{args.classifier_type}_multilabel",
        "in_dim": in_dim,
        "num_labels": num_labels,
        "classifier_type": str(args.classifier_type),
        "mlp_hidden_dim": int(args.mlp_hidden_dim),
        "dropout": float(args.dropout),
        "trained_epochs": int(args.epochs),
        "learning_rate": float(args.learning_rate),
        "weight_decay": float(args.weight_decay),
        "lr_scheduler_type": str(args.lr_scheduler_type),
        "warmup_steps": int(args.warmup_steps),
        "total_training_steps": int(total_training_steps),
        "best_step": int(train_state.best_step),
        "best_eval_auprc_micro": float(train_state.best_eval_auprc_micro),
    }
    (out_dir / "model_config.json").write_text(json.dumps(model_cfg, indent=2), encoding="utf-8")

    # Run manifest (similar spirit to train.py)
    run_manifest = {
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "train_embeddings": str(Path(args.train_embeddings).resolve()),
        "train_labels": str(Path(args.train_labels).resolve()),
        "eval_embeddings": str(Path(args.eval_embeddings).resolve()),
        "eval_labels": str(Path(args.eval_labels).resolve()),
        "test_embeddings": str(Path(args.test_embeddings).resolve()) if args.test_embeddings else None,
        "test_labels": str(Path(args.test_labels).resolve()) if args.test_labels else None,
        "train_seed": int(args.train_seed),
        "var_seed": int(args.var_seed),
        "train_subset_frac": float(args.train_subset_frac),
        "train_subset_stratified": bool(args.train_subset_stratified),
        "train_subset_mode": "iterative_pairwise" if args.train_subset_stratified else "random",
        "train_subset_size": int(train_subset_size),
        "learning_rate": float(args.learning_rate),
        "weight_decay": float(args.weight_decay),
        "lr_scheduler_type": str(args.lr_scheduler_type),
        "warmup_steps": int(args.warmup_steps),
        "total_training_steps": int(total_training_steps),
        "classifier_type": str(args.classifier_type),
        "mlp_hidden_dim": int(args.mlp_hidden_dim),
        "batch_size": int(target_batch),
        "micro_batch_size": int(micro_batch),
        "gradient_accumulation_steps": int(grad_accum_steps),
        "epochs": int(args.epochs),
        "calibration": calibration_summary,
        "threshold_policy": args.threshold_policy,
        "threshold_beta": float(beta),
        "thresholds_file": str((out_dir / "thresholds.json").resolve()),
        "calibration_file": str((out_dir / "calibration.json").resolve()),
        "metrics_eval_file": str((out_dir / "metrics_eval.json").resolve()),
        "metrics_test_file": str((out_dir / "metrics_test.json").resolve()) if args.run_test and test_loader is not None else None,
    }
    git_hash = get_git_hash()
    if git_hash:
        run_manifest["git_hash"] = git_hash
    (out_dir / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")

    # metrics.txt (for Nextflow sweeping + human readability)
    threshold_description = (
        "global threshold from eval split (see thresholds.json)"
        if policy.startswith("global_")
        else "per-label thresholds from eval split (see thresholds.json)"
    )
    save_metrics_file(
        output_dir=out_dir,
        label_names=label_names,
        train_metrics=train_metrics,
        train_eval_metrics=train_eval_metrics,
        val_metrics=val_metrics,
        test_metrics=test_metrics_summary,
        threshold_description=threshold_description,
    )

    # Emit final model directory for downstream use
    final_model_dir_path = out_dir.resolve()
    (out_dir / "final_model_dir.txt").write_text(str(final_model_dir_path), encoding="utf-8")
    print(f"Final model directory path emitted to {out_dir / 'final_model_dir.txt'}")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a configurable multilabel classifier on precomputed embeddings."
    )

    # Split inputs (produced by embed_narratives.nf)
    parser.add_argument("--train_embeddings", type=str, required=True)
    parser.add_argument("--train_labels", type=str, required=True)
    parser.add_argument("--train_ids", type=str, default=None)

    parser.add_argument("--eval_embeddings", type=str, required=True)
    parser.add_argument("--eval_labels", type=str, required=True)
    parser.add_argument("--eval_ids", type=str, default=None)

    parser.add_argument("--test_embeddings", type=str, default=None)
    parser.add_argument("--test_labels", type=str, default=None)
    parser.add_argument("--test_ids", type=str, default=None)

    # Optional metadata for label names
    parser.add_argument("--train_csv", type=str, default=None, help="Optional train CSV used to infer label column names.")
    parser.add_argument("--label_columns", nargs="*", default=None, help="Optional explicit label column names (order must match labels.npy).")

    # Training HPs (mirrors train.py)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument(
        "--lr_scheduler_type",
        type=str,
        default="linear",
        choices=SUPPORTED_LR_SCHEDULERS,
        help="Learning-rate schedule applied after each optimizer update.",
    )
    parser.add_argument(
        "--warmup_steps",
        type=int,
        default=0,
        help="Number of optimizer updates used for linear LR warmup.",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument(
        "--classifier_type",
        type=str,
        default="mlp",
        choices=["linear", "mlp"],
        help="Classifier head over fixed embeddings.",
    )
    parser.add_argument(
        "--mlp_hidden_dim",
        type=int,
        default=512,
        help="Hidden width for the MLP classifier head.",
    )
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available.")
    parser.add_argument(
        "--train_subset_frac",
        type=float,
        default=1.0,
        help="Optional fraction of the train split to use (for sweeps).",
    )
    parser.add_argument(
        "--train_subset_stratified",
        action="store_true",
        help="If set, use multilabel stratified sampling for the train subset.",
    )

    # Seeds
    parser.add_argument("--train_seed", type=int, default=0, help="Seed controlling data splitting upstream (kept for manifest parity).")
    parser.add_argument("--var_seed", type=int, default=0, help="Seed for model init + training stochasticity.")

    # Logging / eval cadence
    parser.add_argument("--logging_steps", type=int, default=50)
    parser.add_argument("--eval_steps", type=int, default=250)
    parser.add_argument("--early_stopping_patience", type=int, default=3)

    # Outputs
    parser.add_argument("--output_dir", type=str, default="checkpoints")
    parser.add_argument("--run_test", action="store_true", help="Evaluate on test embeddings if provided.")

    # Calibration (faithful to train.py)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument(
        "--calibration_method",
        type=str,
        default="temperature",
        help="Calibration method to use: 'temperature', 'temperature_per_label', or 'platt_per_label'.",
    )
    parser.add_argument("--calibration_max_iter", type=int, default=500)
    parser.add_argument("--calibration_lr", type=float, default=0.01)

    # Thresholding (faithful to train.py)
    parser.add_argument(
        "--threshold_policy",
        type=str,
        default="per_label_f1",
        help="Threshold policy: per_label_f1, per_label_fbeta, global_f1, or global_fbeta.",
    )
    parser.add_argument("--threshold_grid_step", type=float, default=0.01)
    parser.add_argument("--threshold_min", type=float, default=0.0)
    parser.add_argument("--threshold_max", type=float, default=1.0)
    parser.add_argument("--threshold_beta", type=float, default=1.0)

    # Plotting
    parser.add_argument("--plot_pr", dest="plot_pr", action="store_true")
    parser.add_argument("--no_plot_pr", dest="plot_pr", action="store_false")
    parser.set_defaults(plot_pr=True)
    parser.add_argument("--plot_dir", type=str, default="eval_pr_curves")

    return parser


if __name__ == "__main__":
    args = build_argparser().parse_args()
    main(args)
