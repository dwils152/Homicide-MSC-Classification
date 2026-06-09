import argparse
import json
import os
import random
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence

# Ensure deterministic cuBLAS behavior before importing torch.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score
)
from torch.utils.data import Subset, random_split
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    default_data_collator,
    EvalPrediction
)

from cdc_reports.core.calibration import (
    apply_platt_scaling_per_label,
    apply_temperature_scaling,
    apply_temperature_scaling_per_label,
    fit_platt_scaling_per_label,
    fit_temperature_scaling,
    fit_temperature_scaling_per_label,
)
from cdc_reports.core.batch_sizing import find_largest_fitting_batch
from cdc_reports.core.lr_schedulers import SUPPORTED_LR_SCHEDULERS
from cdc_reports.core.penalized_losses import (
    TrainLabelStatistics,
    compute_penalized_loss,
    compute_train_label_statistics,
)
from cdc_reports.core.subset_selection import stratified_subset_indices_from_labels
from cdc_reports.core.thresholds import ThresholdSelectionConfig, select_per_label_thresholds
from cdc_reports.models.datasets import NarrativeMultilabelDataset
from cdc_reports.models.structured_multilabel import (
    build_structured_model,
    combine_label_graph_sources,
)
from cdc_reports.utils.plot_pr_iso_f1 import (
    plot_pr_with_iso_f1,
    plot_calibration_curves,
    plot_threshold_curves,
    get_label_colors,
)


def _safe_roc_auc(labels, probs, average):
    """Safely compute ROC AUC, returning NaN on error."""
    try:
        return roc_auc_score(labels, probs, average=average)
    except ValueError:
        return float("nan")


def _safe_auprc(labels, probs, average):
    """Safely compute AUPRC, returning NaN on error."""
    try:
        return average_precision_score(labels, probs, average=average)
    except ValueError:
        return float("nan")


def logits_to_probs(logits: np.ndarray) -> np.ndarray:
    """Convert logits to probabilities via sigmoid."""
    tensor = torch.as_tensor(logits, dtype=torch.float32)
    return torch.sigmoid(tensor).cpu().numpy()


def compute_threshold_free_metrics(
    labels: np.ndarray,
    probs: np.ndarray,
    label_names: Optional[list[str]] = None,
) -> dict:
    """Compute threshold-free metrics (AUPRC/AUROC)."""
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


def compute_metrics(p: EvalPrediction, label_names: Optional[list[str]] = None):
    """Adapter for the Trainer compute_metrics hook."""
    logits = p.predictions
    labels = p.label_ids
    probs = logits_to_probs(logits)
    return compute_threshold_free_metrics(labels, probs, label_names)


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Set random seeds for reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = not bool(deterministic)
    torch.use_deterministic_algorithms(bool(deterministic))


def configure_cuda_speed_kernels(args) -> None:
    if args.cudagraph_skip_dynamic_graphs:
        try:
            torch._inductor.config.triton.cudagraph_skip_dynamic_graphs = True
        except Exception as exc:
            print(f"[speed] Unable to set cudagraph_skip_dynamic_graphs=True ({exc}).")
    if args.cudagraph_dynamic_shape_warn_limit is not None:
        try:
            torch._inductor.config.triton.cudagraph_dynamic_shape_warn_limit = args.cudagraph_dynamic_shape_warn_limit
        except Exception as exc:
            print(f"[speed] Unable to set cudagraph_dynamic_shape_warn_limit ({exc}).")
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
        f"matmul_precision={args.matmul_precision}, "
        f"attn_implementation={args.attn_implementation or 'default'}, "
        f"torch_compile={args.torch_compile}, "
        f"cudagraph_skip_dynamic_graphs={args.cudagraph_skip_dynamic_graphs}"
    )


def _is_oom_error(err: BaseException) -> bool:
    msg = str(err).lower()
    oom_signatures = (
        "out of memory",
        "cuda out of memory",
        "cublas_status_alloc_failed",
        "cudnn_status_alloc_failed",
    )
    return any(sig in msg for sig in oom_signatures)


def _extract_loss_from_outputs(
    outputs,
    labels: torch.Tensor,
) -> torch.Tensor:
    if hasattr(outputs, "loss") and outputs.loss is not None:
        return outputs.loss
    logits = outputs.logits if hasattr(outputs, "logits") else outputs["logits"]
    return torch.nn.functional.binary_cross_entropy_with_logits(
        logits,
        labels.float(),
        reduction="mean",
    )


def _probe_subset_for_batch(dataset, batch_size: int):
    """Build a stress-test subset using the longest available narratives."""
    batch_size = int(batch_size)
    if batch_size <= 0:
        return Subset(dataset, [])

    base_dataset = dataset
    candidate_indices = list(range(len(dataset)))
    if isinstance(dataset, Subset):
        base_dataset = dataset.dataset
        candidate_indices = list(dataset.indices)

    if (
        hasattr(base_dataset, "df")
        and hasattr(base_dataset, "text_column")
        and len(candidate_indices) > 0
    ):
        text_col = base_dataset.text_column
        scored_indices = []
        for idx in candidate_indices:
            text = base_dataset.df.iloc[int(idx)].get(text_col, "")
            length = 0 if pd.isna(text) else len(str(text))
            scored_indices.append((length, int(idx)))
        selected_indices = [
            idx
            for _, idx in sorted(scored_indices, key=lambda item: item[0], reverse=True)[:batch_size]
        ]
        return Subset(base_dataset, selected_indices)

    return Subset(dataset, candidate_indices[: min(len(candidate_indices), batch_size)])


def _can_fit_batch(
    model: torch.nn.Module,
    dataset,
    batch_size: int,
    device: torch.device,
    use_fp16: bool,
    use_bf16: bool,
    data_collator,
) -> bool:
    subset = _probe_subset_for_batch(dataset, batch_size)
    loader = torch.utils.data.DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=data_collator,
    )
    batch = next(iter(loader))
    batch = {k: v.to(device) for k, v in batch.items()}
    model.train()
    try:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        if device.type == "cuda" and (use_fp16 or use_bf16):
            autocast_dtype = torch.float16 if use_fp16 else torch.bfloat16
            with torch.autocast(device_type="cuda", dtype=autocast_dtype):
                outputs = model(**batch)
                loss = _extract_loss_from_outputs(outputs, batch["labels"])
            loss.backward()
        else:
            outputs = model(**batch)
            loss = _extract_loss_from_outputs(outputs, batch["labels"])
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
    model: torch.nn.Module,
    dataset,
    device: torch.device,
    use_fp16: bool,
    use_bf16: bool,
    data_collator,
) -> tuple[int, int]:
    if device.type != "cuda" or target_batch <= 0:
        return target_batch, 1
    micro_batch = find_largest_fitting_batch(
        target_batch,
        lambda candidate: _can_fit_batch(
            model, dataset, candidate, device, use_fp16, use_bf16, data_collator
        ),
    )
    if micro_batch <= 0:
        raise RuntimeError(f"Unable to fit even batch_size=1 on device {device}.")
    grad_accum = max(1, target_batch // micro_batch)
    return micro_batch, grad_accum

def split_dataset(
    dataset: NarrativeMultilabelDataset,
    seed: int,
    val_fraction: float,
    test_fraction: float,
) -> tuple[Subset, Subset, Subset]:
    """Return train/val/test subsets either from a split column or random split."""
    # If a 'split' column exists, respect it.
    if "split" in dataset.df.columns:
        print("Found 'split' column in dataset. Using pre-defined splits.")
        # Filter indices by split name
        train_indices = dataset.df.index[dataset.df["split"] == "train"].tolist()
        val_indices = dataset.df.index[dataset.df["split"].isin(["val", "eval"])].tolist()
        test_indices = dataset.df.index[dataset.df["split"] == "test"].tolist()

        if not train_indices:
             raise ValueError("Pre-defined split found but no 'train' rows.")
        
        # If val or test are missing in the file, they will be empty subsets,
        # which is handled downstream (e.g. len(val_subset) check).
        return (
            Subset(dataset, train_indices),
            Subset(dataset, val_indices),
            Subset(dataset, test_indices)
        )

    # Fallback: random split
    total_size = len(dataset)

    val_size = int(total_size * val_fraction)
    test_size = int(total_size * test_fraction)
    train_size = total_size - val_size - test_size
    generator = torch.Generator().manual_seed(seed)
    return random_split(dataset, [train_size, val_size, test_size], generator=generator)


def stratified_subset_indices(
    df: pd.DataFrame,
    label_columns: Sequence[str],
    fraction: float,
    seed: int,
) -> list[int]:
    labels = df[list(label_columns)].to_numpy(dtype=int)
    keep_idx = stratified_subset_indices_from_labels(
        labels,
        fraction=fraction,
        seed=seed,
        use_pairwise=True,
    )
    return df.index.values[keep_idx].tolist()


def subset_split(
    dataset: NarrativeMultilabelDataset,
    subset: Subset,
    label_columns: Sequence[str],
    fraction: float,
    seed: int,
    stratified: bool,
    split_name: str,
) -> Subset:
    if fraction >= 1.0:
        return subset
    if fraction <= 0.0:
        raise ValueError(f"{split_name}_subset_frac must be greater than 0.")
    indices = list(subset.indices)
    if not indices:
        return subset
    split_df = dataset.df.loc[indices]
    if stratified:
        keep_indices = stratified_subset_indices(
            df=split_df,
            label_columns=label_columns,
            fraction=fraction,
            seed=seed,
        )
    else:
        rng = np.random.default_rng(seed)
        n_keep = max(1, int(round(len(indices) * fraction)))
        keep_indices = rng.choice(indices, size=n_keep, replace=False).tolist()
    print(
        f"[subset] {split_name}_fraction={fraction:.3f} "
        f"({len(keep_indices)}/{len(indices)}), "
        f"stratified={stratified}, "
        f"subset_mode={'iterative_pairwise' if stratified else 'random'}"
    )
    return Subset(dataset, keep_indices)


def subset_to_label_matrix(
    dataset: NarrativeMultilabelDataset,
    subset: Subset,
    label_names: Sequence[str],
) -> np.ndarray:
    if not hasattr(subset, "indices"):
        raise ValueError("Expected subset with explicit indices for label statistics.")
    return dataset.df.iloc[list(subset.indices)][list(label_names)].to_numpy(dtype=np.float32)


def write_class_weight_summary(output_dir: Path, stats: TrainLabelStatistics) -> Path:
    rows = []
    for idx, label in enumerate(stats.label_names):
        rows.append(
            {
                "label": label,
                "positive_count": float(stats.positive_counts[idx]),
                "negative_count": float(stats.negative_counts[idx]),
                "prevalence": float(stats.prevalence[idx]),
                "pos_weight": None if stats.pos_weight is None else float(stats.pos_weight[idx]),
                "focal_alpha": float(stats.focal_alpha[idx]),
            }
        )
    out_path = output_dir / "class_weight_summary.tsv"
    pd.DataFrame(rows).to_csv(out_path, sep="\t", index=False)
    return out_path


def write_cooccurrence_summary(output_dir: Path, stats: TrainLabelStatistics) -> Path:
    out_path = output_dir / "train_label_cooccurrence.tsv"
    pd.DataFrame(stats.cooccurrence, index=stats.label_names, columns=stats.label_names).to_csv(
        out_path,
        sep="\t",
    )
    return out_path


def write_conditional_summary(output_dir: Path, stats: TrainLabelStatistics) -> Path:
    out_path = output_dir / "train_label_conditionals.tsv"
    pd.DataFrame(stats.conditional, index=stats.label_names, columns=stats.label_names).to_csv(
        out_path,
        sep="\t",
    )
    return out_path


def write_label_correlation_summary(output_dir: Path, stats: TrainLabelStatistics) -> Path:
    out_path = output_dir / "train_label_correlation.tsv"
    pd.DataFrame(
        stats.label_correlation,
        index=stats.label_names,
        columns=stats.label_names,
    ).to_csv(
        out_path,
        sep="\t",
    )
    return out_path


def write_label_matrix_summary(
    output_dir: Path,
    label_names: Sequence[str],
    matrix: np.ndarray | torch.Tensor,
    filename: str,
) -> Path:
    out_path = output_dir / filename
    matrix_np = matrix.detach().cpu().numpy() if isinstance(matrix, torch.Tensor) else np.asarray(matrix)
    pd.DataFrame(matrix_np, index=label_names, columns=label_names).to_csv(
        out_path,
        sep="\t",
    )
    return out_path


class PenalizedMultilabelTrainer(Trainer):
    def __init__(
        self,
        *args,
        loss_type: str,
        focal_gamma: float,
        focal_alpha: float | torch.Tensor,
        focal_use_pos_weight: bool,
        asymmetric_gamma_neg: float,
        asymmetric_gamma_pos: float,
        asymmetric_clip: float,
        crf_lambda: float,
        conditional_lambda: float,
        pairwise_lambda: float = 0.0,
        crf_interaction_matrix: Optional[torch.Tensor] = None,
        conditional_matrix: Optional[torch.Tensor] = None,
        correlation_lambda: float = 0.0,
        label_correlation: Optional[torch.Tensor] = None,
        pairwise_cooccurrence: Optional[torch.Tensor] = None,
        pos_weight: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.loss_type = loss_type
        self.focal_gamma = float(focal_gamma)
        self.focal_alpha = focal_alpha
        self.focal_use_pos_weight = bool(focal_use_pos_weight)
        self.asymmetric_gamma_neg = float(asymmetric_gamma_neg)
        self.asymmetric_gamma_pos = float(asymmetric_gamma_pos)
        self.asymmetric_clip = float(asymmetric_clip)
        self.crf_lambda = float(crf_lambda)
        self.conditional_lambda = float(conditional_lambda)
        self.crf_interaction_matrix = crf_interaction_matrix
        self.conditional_matrix = conditional_matrix
        self.correlation_lambda = float(correlation_lambda)
        self.label_correlation = label_correlation
        self.pairwise_lambda = float(pairwise_lambda)
        self.pairwise_cooccurrence = pairwise_cooccurrence
        self.pos_weight = pos_weight
        self._last_component_log_step = -1

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss, components = compute_penalized_loss(
            logits=logits,
            targets=labels,
            loss_type=self.loss_type,
            pos_weight=self.pos_weight.to(logits.device) if self.pos_weight is not None else None,
            focal_gamma=self.focal_gamma,
            focal_alpha=self.focal_alpha,
            apply_pos_weight_to_focal=self.focal_use_pos_weight,
            asymmetric_gamma_neg=self.asymmetric_gamma_neg,
            asymmetric_gamma_pos=self.asymmetric_gamma_pos,
            asymmetric_clip=self.asymmetric_clip,
            crf_lambda=self.crf_lambda,
            crf_interaction_matrix=(
                self.crf_interaction_matrix.to(logits.device)
                if self.crf_interaction_matrix is not None
                else None
            ),
            conditional_lambda=self.conditional_lambda,
            conditional_matrix=(
                self.conditional_matrix.to(logits.device)
                if self.conditional_matrix is not None
                else None
            ),
            correlation_lambda=self.correlation_lambda,
            label_correlation=(
                self.label_correlation.to(logits.device)
                if self.label_correlation is not None
                else None
            ),
            pairwise_lambda=self.pairwise_lambda,
            pairwise_cooccurrence=(
                self.pairwise_cooccurrence.to(logits.device)
                if self.pairwise_cooccurrence is not None
                else None
            ),
        )
        logging_steps = int(getattr(self.args, "logging_steps", 0) or 0)
        current_step = int(getattr(self.state, "global_step", 0) or 0)
        should_log_components = (
            model.training
            and logging_steps > 0
            and current_step > 0
            and current_step % logging_steps == 0
            and current_step != self._last_component_log_step
        )
        if should_log_components:
            self._last_component_log_step = current_step
            self.log(
                {
                    "train_base_loss_component": components["base_loss"],
                    "train_pairwise_term_component": components["pairwise_term"],
                    "train_crf_term_component": components["crf_term"],
                    "train_conditional_term_component": components["conditional_term"],
                    "train_correlation_term_component": components["correlation_term"],
                }
            )
        return (loss, outputs) if return_outputs else loss

def save_metrics_file(
    output_dir: Path,
    label_names: Sequence[str],
    train_metrics: Optional[dict] = None,
    train_eval_metrics: Optional[dict] = None,
    val_metrics: Optional[dict] = None,
    test_metrics: Optional[dict] = None,
    threshold_description: str | float | None = None,
) -> None:
    """Write a human-friendly metrics.txt summarizing validation/test results."""
    def _format(section: str, metrics: dict) -> list[str]:
        ordered = []
        if metrics is None:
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


def compute_thresholded_metrics(
    labels: np.ndarray,
    probs: np.ndarray,
    thresholds: np.ndarray,
    label_names: Sequence[str],
) -> dict:
    """Compute thresholded metrics and per-label summaries."""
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
    """Persist metrics as JSON and TSV for reproducibility."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{name}.json"
    json_path.write_text(json.dumps(metrics, indent=2, sort_keys=False))

    tsv_path = output_dir / f"{name}.tsv"
    flat_metrics = _flatten_dict(metrics)
    with open(tsv_path, "w") as f:
        f.write("metric\tvalue\n")
        for key in sorted(flat_metrics.keys()):
            f.write(f"{key}\t{flat_metrics[key]}\n")


def sanitize_label_for_filename(label: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_")
    return sanitized or "label"


def get_git_hash() -> str | None:
    """Return the current git hash if available."""
    try:
        repo_root = Path(__file__).resolve().parents[2]
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root).decode().strip()
    except Exception:
        return None


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    total = 0
    trainable = 0
    for param in model.parameters():
        total += int(param.numel())
        if param.requires_grad:
            trainable += int(param.numel())
    return total, trainable


def main(args) -> None:
    set_seed(args.var_seed, deterministic=args.deterministic_algorithms)
    configure_cuda_speed_kernels(args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.fp16 and args.bf16:
        raise ValueError("Choose at most one of --fp16 or --bf16.")
    if args.pairwise_mode != "cooccurrence_reward":
        raise ValueError(f"Unsupported pairwise_mode '{args.pairwise_mode}'.")
    if args.pairwise_source != "train_empirical":
        raise ValueError(f"Unsupported pairwise_source '{args.pairwise_source}'.")
    if args.conditional_lambda < 0.0:
        raise ValueError(f"Expected --conditional_lambda >= 0, got {args.conditional_lambda}.")
    if args.correlation_lambda < 0.0:
        raise ValueError(f"Expected --correlation_lambda >= 0, got {args.correlation_lambda}.")
    if args.crf_lambda < 0.0:
        raise ValueError(f"Expected --crf_lambda >= 0, got {args.crf_lambda}.")

    use_fp16 = args.fp16
    use_bf16 = args.bf16
    if "deberta" in args.model_name and args.fp16:
        print("DeBERTa models have issues with fp16 training. Disabling fp16.")
        use_fp16 = False
    dynamic_padding = bool(args.dynamic_padding or args.use_peft)
    if dynamic_padding:
        print("[data] Dynamic padding enabled for speed/memory efficiency.")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        use_fast=True,
        model_max_length=args.max_length,
    )
    if "xlnet" in args.model_name.lower():
        tokenizer.padding_side = "left"
    dataset = NarrativeMultilabelDataset(
        datapath=Path(args.data_path),
        tokenizer=tokenizer,
        max_length=args.max_length,
        text_column=args.text_column,
        label_columns=args.label_columns,
        pad_to_max_length=not dynamic_padding,
        cache_tokenization=args.cache_tokenization,
    )
    if args.cache_tokenization:
        print("[data] Tokenization cache enabled.")
    label_names: List[str] = list(dataset.label_columns)
    data_collator = (
        DataCollatorWithPadding(tokenizer=tokenizer, padding="longest")
        if dynamic_padding
        else default_data_collator
    )

    train_subset, val_subset, test_subset = split_dataset(
        dataset=dataset,
        seed=args.train_seed,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
    )
    train_subset = subset_split(
        dataset=dataset,
        subset=train_subset,
        label_columns=label_names,
        fraction=args.train_subset_frac,
        seed=args.train_seed,
        stratified=args.train_subset_stratified,
        split_name="train",
    )
    val_subset = subset_split(
        dataset=dataset,
        subset=val_subset,
        label_columns=label_names,
        fraction=args.eval_subset_frac,
        seed=args.train_seed + 100_000,
        stratified=args.eval_subset_stratified,
        split_name="eval",
    )
    train_subset_size = len(train_subset)
    eval_subset_size = len(val_subset)
    if len(val_subset) == 0:
        raise ValueError("Validation split is empty; please set --val_fraction > 0 to enable eval-only tuning.")

    train_label_matrix = subset_to_label_matrix(dataset, train_subset, label_names)
    train_label_stats = compute_train_label_statistics(
        labels=train_label_matrix,
        label_names=label_names,
        class_weight_mode=args.class_weight_mode,
        focal_alpha_mode=args.focal_alpha_mode,
        focal_alpha_scalar=args.focal_alpha,
        focal_alpha_clip_min=args.focal_alpha_clip_min,
        focal_alpha_clip_max=args.focal_alpha_clip_max,
        pairwise_norm=args.pairwise_norm,
    )
    class_weight_summary_path = write_class_weight_summary(output_dir, train_label_stats)
    cooccurrence_summary_path = write_cooccurrence_summary(output_dir, train_label_stats)
    conditional_summary_path = write_conditional_summary(output_dir, train_label_stats)
    label_correlation_summary_path = write_label_correlation_summary(output_dir, train_label_stats)
    pos_weight_tensor = (
        None
        if train_label_stats.pos_weight is None
        else torch.as_tensor(train_label_stats.pos_weight, dtype=torch.float32)
    )
    focal_alpha_tensor = torch.as_tensor(train_label_stats.focal_alpha, dtype=torch.float32)
    conditional_matrix_tensor = torch.as_tensor(train_label_stats.conditional, dtype=torch.float32)
    label_correlation_tensor = torch.as_tensor(train_label_stats.label_correlation, dtype=torch.float32)
    if (
        args.loss_type in {"focal", "focal_pairwise"}
        and pos_weight_tensor is not None
        and not args.focal_use_pos_weight
    ):
        print("[loss] Focal variants will ignore inverse-prevalence pos_weight unless --focal_use_pos_weight is set.")
    if args.loss_type in {"focal", "focal_pairwise"}:
        alpha_summary = ", ".join(
            f"{label}={train_label_stats.focal_alpha[idx]:.3f}"
            for idx, label in enumerate(label_names)
        )
        print(f"[loss] Focal alpha mode={args.focal_alpha_mode}; per-label alpha={alpha_summary}")
    if args.loss_type == "asymmetric" and pos_weight_tensor is not None:
        print("[loss] Asymmetric loss ignores inverse-prevalence pos_weight and uses only its gamma/clip asymmetry controls.")
    if args.loss_type == "conditional_bce":
        print(
            "[loss] Conditional BCE uses the train-empirical label-conditional matrix "
            f"with conditional_lambda={args.conditional_lambda:.4f}."
        )
    if args.correlation_lambda > 0.0:
        print(
            "[loss] Label-correlation regularization is active with "
            f"correlation_lambda={args.correlation_lambda:.4f}."
        )
    pairwise_cooccurrence_tensor = torch.as_tensor(train_label_stats.cooccurrence, dtype=torch.float32)

    use_structured_model = (
        args.use_peft
        or args.model_architecture != "linear"
        or args.loss_type == "crf_style"
        or args.crf_lambda > 0.0
    )
    semantic_similarity_tensor = None
    graph_edge_matrix_tensor = None
    chain_orders = None
    label_texts = None
    semantic_similarity_path = None
    graph_edge_matrix_path = None
    crf_interaction_path = None
    if use_structured_model:
        model, model_artifacts = build_structured_model(
            model_name=args.model_name,
            num_labels=len(label_names),
            architecture=args.model_architecture,
            label_names=label_names,
            tokenizer=tokenizer,
            label_prevalence=train_label_stats.prevalence,
            label_description_path=args.label_description_path,
            chain_order_mode=args.chain_order_mode,
            chain_ensemble_size=args.chain_ensemble_size,
            chain_seed=args.var_seed,
            graph_edge_mode=args.graph_edge_mode,
            cooccurrence=pairwise_cooccurrence_tensor,
            conditional=conditional_matrix_tensor,
            correlation=label_correlation_tensor,
            classifier_dropout=args.classifier_dropout,
            graph_num_layers=args.graph_num_layers,
            graph_dropout=args.graph_dropout,
            use_peft=args.use_peft,
            peft_rank=args.peft_rank,
            peft_alpha=args.peft_alpha,
            peft_dropout=args.peft_dropout,
            peft_target_modules=args.peft_target_modules,
            attn_implementation=args.attn_implementation,
        )
        chain_orders = model_artifacts.chain_orders
        label_texts = model_artifacts.label_texts
        semantic_similarity_tensor = model_artifacts.semantic_similarity
        if semantic_similarity_tensor is not None:
            semantic_similarity_path = write_label_matrix_summary(
                output_dir=output_dir,
                label_names=label_names,
                matrix=semantic_similarity_tensor,
                filename="train_label_semantic_similarity.tsv",
            )
        if model_artifacts.edge_matrix is not None:
            graph_edge_matrix_tensor = model_artifacts.edge_matrix
            graph_edge_matrix_path = write_label_matrix_summary(
                output_dir=output_dir,
                label_names=label_names,
                matrix=graph_edge_matrix_tensor,
                filename="train_label_graph_edges.tsv",
            )
    else:
        config_kwargs = {
            "num_labels": len(label_names),
            "problem_type": "multi_label_classification",
        }
        model_kwargs = {"ignore_mismatched_sizes": True}
        if args.attn_implementation:
            config_kwargs["attn_implementation"] = args.attn_implementation
            model_kwargs["attn_implementation"] = args.attn_implementation
        config = AutoConfig.from_pretrained(args.model_name, **config_kwargs)
        try:
            model = AutoModelForSequenceClassification.from_pretrained(
                args.model_name,
                config=config,
                **model_kwargs,
            )
        except Exception as exc:
            if not args.attn_implementation:
                raise
            print(
                f"[speed] Attention implementation '{args.attn_implementation}' was not usable "
                f"for {args.model_name} ({exc}); falling back to the model default."
            )
            config_kwargs.pop("attn_implementation", None)
            model_kwargs.pop("attn_implementation", None)
            config = AutoConfig.from_pretrained(args.model_name, **config_kwargs)
            model = AutoModelForSequenceClassification.from_pretrained(
                args.model_name,
                config=config,
                **model_kwargs,
            )

    crf_interaction_tensor = None
    if args.loss_type == "crf_style" or args.crf_lambda > 0.0:
        if semantic_similarity_tensor is None and "semantic" in args.crf_edge_mode:
            raise ValueError(
                "Semantic CRF edges require the structured model path. "
                "Enable --use_peft or keep the default structured builder for CRF runs."
            )
        crf_interaction_tensor = combine_label_graph_sources(
            mode=args.crf_edge_mode,
            cooccurrence=pairwise_cooccurrence_tensor,
            conditional=conditional_matrix_tensor,
            correlation=label_correlation_tensor,
            semantic_similarity=semantic_similarity_tensor,
        )
        crf_interaction_path = write_label_matrix_summary(
            output_dir=output_dir,
            label_names=label_names,
            matrix=crf_interaction_tensor,
            filename="train_label_crf_edges.tsv",
        )
        print(
            "[loss] CRF-style label interaction is active with "
            f"crf_lambda={args.crf_lambda:.4f}, edge_mode={args.crf_edge_mode}."
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        use_fp16 = False
        use_bf16 = False
    model.to(device)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        print("[model] Gradient checkpointing enabled.")
    if args.use_peft:
        print("[model] PEFT/LoRA enabled.")
        if hasattr(model, "print_trainable_parameters"):
            model.print_trainable_parameters()
    total_params, trainable_params = count_parameters(model)
    print(
        f"[model] architecture={args.model_architecture}; "
        f"trainable_params={trainable_params:,}; total_params={total_params:,}"
    )

    configured_batch = int(args.batch_size)
    if args.auto_batch_size and device.type == "cuda":
        auto_cap = max(1, int(args.auto_batch_size_max))
        raw_target_batch = find_largest_fitting_batch(
            auto_cap,
            lambda candidate: _can_fit_batch(
                model,
                train_subset,
                candidate,
                device,
                use_fp16,
                use_bf16,
                data_collator,
            ),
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
        micro_batch, grad_accum_steps = resolve_microbatch_size(
            target_batch=target_batch,
            model=model,
            dataset=train_subset,
            device=device,
            use_fp16=use_fp16,
            use_bf16=use_bf16,
            data_collator=data_collator,
        )
    if micro_batch != target_batch:
        print(
            f"[batch] target={target_batch} -> micro_batch={micro_batch} "
            f"with gradient_accumulation_steps={grad_accum_steps}"
        )

    training_args_kwargs = dict(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=micro_batch,
        per_device_eval_batch_size=micro_batch,
        dataloader_num_workers=args.num_workers,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        load_best_model_at_end=True,
        metric_for_best_model="eval_auprc_macro",
        greater_is_better=True,
        logging_dir=args.logging_dir,
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        report_to=["tensorboard"],
        seed=args.var_seed,
        label_names=["labels"],
        fp16=use_fp16,
        gradient_accumulation_steps=grad_accum_steps * args.gradient_accumulation_steps,
    )
    if "lr_scheduler_type" in TrainingArguments.__init__.__code__.co_varnames:
        training_args_kwargs["lr_scheduler_type"] = args.lr_scheduler_type
    if "data_seed" in TrainingArguments.__init__.__code__.co_varnames:
        training_args_kwargs["data_seed"] = args.var_seed
    if "bf16" in TrainingArguments.__init__.__code__.co_varnames:
        training_args_kwargs["bf16"] = use_bf16
    if "eval_accumulation_steps" in TrainingArguments.__init__.__code__.co_varnames:
        training_args_kwargs["eval_accumulation_steps"] = 1 if device.type == "cuda" else None
    if "dataloader_pin_memory" in TrainingArguments.__init__.__code__.co_varnames:
        training_args_kwargs["dataloader_pin_memory"] = (device.type == "cuda")
    if "dataloader_persistent_workers" in TrainingArguments.__init__.__code__.co_varnames:
        training_args_kwargs["dataloader_persistent_workers"] = bool(args.num_workers > 0)
    if "group_by_length" in TrainingArguments.__init__.__code__.co_varnames:
        training_args_kwargs["group_by_length"] = bool(args.group_by_length and dynamic_padding)
    if "save_total_limit" in TrainingArguments.__init__.__code__.co_varnames:
        training_args_kwargs["save_total_limit"] = args.save_total_limit
    if args.torch_compile:
        if "torch_compile" in TrainingArguments.__init__.__code__.co_varnames:
            training_args_kwargs["torch_compile"] = True
        if "torch_compile_backend" in TrainingArguments.__init__.__code__.co_varnames:
            training_args_kwargs["torch_compile_backend"] = args.torch_compile_backend
        if "torch_compile_mode" in TrainingArguments.__init__.__code__.co_varnames:
            training_args_kwargs["torch_compile_mode"] = args.torch_compile_mode
    training_args = TrainingArguments(**training_args_kwargs)

    def trainer_compute_metrics(p: EvalPrediction):
        return compute_metrics(p, label_names=label_names)

    trainer = PenalizedMultilabelTrainer(
        model=model,
        args=training_args,
        train_dataset=train_subset,
        eval_dataset=val_subset if len(val_subset) > 0 else None,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=trainer_compute_metrics,
        loss_type=args.loss_type,
        focal_gamma=args.focal_gamma,
        focal_alpha=focal_alpha_tensor,
        focal_use_pos_weight=args.focal_use_pos_weight,
        asymmetric_gamma_neg=args.asymmetric_gamma_neg,
        asymmetric_gamma_pos=args.asymmetric_gamma_pos,
        asymmetric_clip=args.asymmetric_clip,
        crf_lambda=args.crf_lambda,
        crf_interaction_matrix=crf_interaction_tensor,
        conditional_lambda=args.conditional_lambda,
        conditional_matrix=conditional_matrix_tensor,
        correlation_lambda=args.correlation_lambda,
        label_correlation=label_correlation_tensor,
        pairwise_lambda=args.pairwise_lambda,
        pairwise_cooccurrence=pairwise_cooccurrence_tensor,
        pos_weight=pos_weight_tensor,
    )

    if len(val_subset) > 0:
        trainer.add_callback(
            EarlyStoppingCallback(
                early_stopping_patience=args.early_stopping_patience,
                early_stopping_threshold=0.0,
            )
        )

    train_result = trainer.train()
    train_metrics = train_result.metrics
    trainer.remove_callback(EarlyStoppingCallback)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    trainer.save_metrics("train", train_metrics)
    trainer.log_metrics("train", train_metrics)
    trainer.save_state()

    # Compute metrics (including F1) on the training set at the end of training
    train_eval_metrics = trainer.evaluate(eval_dataset=train_subset, metric_key_prefix="train_eval")
    if train_eval_metrics:
        trainer.log_metrics("train_eval", train_eval_metrics)
        trainer.save_metrics("train_eval", train_eval_metrics)

    val_metrics = trainer.evaluate(eval_dataset=val_subset) if len(val_subset) > 0 else None
    if val_metrics:
        # Log to TensorBoard / JSON via Trainer utilities
        trainer.log_metrics("eval", val_metrics)
        trainer.save_metrics("eval", val_metrics)
        # Explicitly print eval loss for easier monitoring
        if "eval_loss" in val_metrics:
            print(f"[eval] eval_loss={val_metrics['eval_loss']:.4f}")

    test_metrics = None
    test_predictions = None
    if args.run_test and len(test_subset) > 0:
        test_metrics = trainer.evaluate(eval_dataset=test_subset, metric_key_prefix="test")
        test_predictions = trainer.predict(test_subset)
    if test_metrics:
        trainer.log_metrics("test", test_metrics)
        trainer.save_metrics("test", test_metrics)
        if "test_loss" in test_metrics:
            print(f"[test] test_loss={test_metrics['test_loss']:.4f}")

    eval_predictions = trainer.predict(val_subset)
    eval_logits = eval_predictions.predictions
    eval_labels = eval_predictions.label_ids
    eval_probs = logits_to_probs(eval_logits)
    np.save(output_dir / "eval_logits.npy", eval_logits)
    np.save(output_dir / "eval_probs.npy", eval_probs)
    # Save ground-truth labels for downstream plotting/analysis
    np.save(output_dir / "eval_labels.npy", eval_labels)

    # Save IDs aligned to eval order when available (best-effort)
    try:
        # val_subset.indices correspond to rows in dataset.df
        if hasattr(val_subset, "indices") and args.id_column in dataset.df.columns:
            eval_ids = dataset.df.iloc[val_subset.indices][args.id_column].to_numpy()
            np.save(output_dir / "eval_ids.npy", eval_ids)
    except Exception:
        pass

    calibration_summary = {
        "enabled": bool(args.calibrate),
        "method": "none",
        "temperature": 1.0,
        "loss": None,
        "num_examples": int(eval_labels.shape[0]),
        "label_count": int(eval_labels.shape[1]),
        "source_split": "eval",
        "max_iter": int(args.calibration_max_iter),
        "learning_rate": float(args.calibration_lr),
    }
    eval_probs_cal = eval_probs
    temperature = 1.0
    temperatures = None
    platt_scales = None
    platt_biases = None
    if args.calibrate:
        method = str(args.calibration_method).lower()
        if method == "temperature":
            temperature, calibration_loss = fit_temperature_scaling(
                logits=eval_logits,
                labels=eval_labels,
                max_iter=args.calibration_max_iter,
                lr=args.calibration_lr,
            )
            eval_logits_cal = apply_temperature_scaling(eval_logits, temperature)
            eval_probs_cal = logits_to_probs(eval_logits_cal)
            np.save(output_dir / "eval_probs_cal.npy", eval_probs_cal)
            calibration_summary.update(
                {
                    "method": method,
                    "temperature": float(temperature),
                    "loss": float(calibration_loss),
                }
            )
        elif method == "temperature_per_label":
            temperatures, calibration_loss, per_label_loss = fit_temperature_scaling_per_label(
                logits=eval_logits,
                labels=eval_labels,
                max_iter=args.calibration_max_iter,
                lr=args.calibration_lr,
            )
            eval_logits_cal = apply_temperature_scaling_per_label(eval_logits, temperatures)
            eval_probs_cal = logits_to_probs(eval_logits_cal)
            np.save(output_dir / "eval_probs_cal.npy", eval_probs_cal)
            calibration_summary.update(
                {
                    "method": method,
                    "temperatures": [float(x) for x in temperatures.tolist()],
                    "loss": float(calibration_loss),
                    "per_label_loss": [float(x) for x in per_label_loss],
                }
            )
            # Keep a scalar temperature field for backward compatibility
            calibration_summary["temperature"] = None
        elif method == "platt_per_label":
            platt_scales, platt_biases, calibration_loss, per_label_loss = fit_platt_scaling_per_label(
                logits=eval_logits,
                labels=eval_labels,
                max_iter=args.calibration_max_iter,
                lr=args.calibration_lr,
            )
            eval_logits_cal = apply_platt_scaling_per_label(eval_logits, platt_scales, platt_biases)
            eval_probs_cal = logits_to_probs(eval_logits_cal)
            np.save(output_dir / "eval_probs_cal.npy", eval_probs_cal)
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
        np.save(output_dir / "eval_probs_cal.npy", eval_probs_cal)

    (output_dir / "calibration.json").write_text(json.dumps(calibration_summary, indent=2), encoding="utf-8")

    eval_threshold_free_metrics = compute_threshold_free_metrics(eval_labels, eval_probs_cal, label_names)

    policy = args.threshold_policy.lower()
    if policy not in {"per_label_f1", "per_label_fbeta"}:
        raise ValueError(f"Unsupported threshold_policy '{args.threshold_policy}'.")
    beta = 1.0 if policy == "per_label_f1" else args.threshold_beta
    threshold_config = ThresholdSelectionConfig(
        objective="f_beta",
        beta=beta,
        threshold_min=args.threshold_min,
        threshold_max=args.threshold_max,
        threshold_step=args.threshold_grid_step,
    )
    thresholds, threshold_metadata = select_per_label_thresholds(
        probs=eval_probs_cal,
        labels=eval_labels,
        config=threshold_config,
        label_names=label_names,
    )
    threshold_metadata["policy"] = args.threshold_policy
    threshold_metadata["source_split"] = "eval"
    threshold_metadata["created_at"] = datetime.utcnow().isoformat() + "Z"
    eval_thresholded_metrics = compute_thresholded_metrics(eval_labels, eval_probs_cal, thresholds, label_names)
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
        entry.setdefault("prevalence", float(np.mean(eval_labels[:, idx])))
    threshold_metadata["thresholds"] = {label: float(thresholds[idx]) for idx, label in enumerate(label_names)}
    (output_dir / "thresholds.json").write_text(json.dumps(threshold_metadata, indent=2), encoding="utf-8")

    plot_dir = output_dir / args.plot_dir if args.plot_pr else None
    label_colors = get_label_colors(label_names) if args.plot_pr else None

    if args.plot_pr and plot_dir is not None:
        plot_dir.mkdir(parents=True, exist_ok=True)
        iso_beta = beta
        plot_threshold_curves(
            labels=eval_labels,
            probs=eval_probs_cal,
            label_names=label_names,
            thresholds=thresholds,
            out_path=plot_dir / "threshold_curves_eval.png",
            beta=beta,
            threshold_min=args.threshold_min,
            threshold_max=args.threshold_max,
            threshold_step=args.threshold_grid_step,
            label_colors=label_colors,
        )
        plot_calibration_curves(
            labels=eval_labels,
            probs=eval_probs_cal,
            label_names=label_names,
            out_path=plot_dir / "calibration_eval.png",
            label_colors=label_colors,
            n_bins=args.calibration_plot_bins,
            binning=args.calibration_binning,
            min_bin_size=args.calibration_min_bin_size,
            annotate_counts=args.calibration_annotate_counts,
        )
        for idx, label in enumerate(label_names):
            per_label_metrics = eval_thresholded_metrics["per_label"][label]
            operating_point = {
                "precision": per_label_metrics["precision"],
                "recall": per_label_metrics["recall"],
            }
            plot_path = plot_dir / f"per_label_pr_{sanitize_label_for_filename(label)}.png"
            auprc_label = plot_pr_with_iso_f1(
                label_name=label,
                labels=eval_labels[:, idx],
                probs=eval_probs_cal[:, idx],
                threshold=thresholds[idx],
                out_path=plot_path,
                beta=iso_beta,
                operating_point=operating_point,
                curve_color=label_colors.get(label) if label_colors else None,
            )
            threshold_metadata["per_label"][label]["auprc_eval"] = auprc_label
        (output_dir / "thresholds.json").write_text(json.dumps(threshold_metadata, indent=2), encoding="utf-8")

    metrics_eval = {
        "threshold_free": eval_threshold_free_metrics,
        "thresholded": eval_thresholded_metrics,
    }
    write_metrics_artifacts(output_dir, "metrics_eval", metrics_eval)

    if test_predictions is not None:
        test_logits = test_predictions.predictions
        test_labels = test_predictions.label_ids
        test_probs = logits_to_probs(test_logits)
        np.save(output_dir / "test_logits.npy", test_logits)
        np.save(output_dir / "test_probs.npy", test_probs)
        # Save ground-truth labels for downstream plotting/analysis
        np.save(output_dir / "test_labels.npy", test_labels)

        # Save IDs aligned to test order when available (best-effort)
        try:
            if hasattr(test_subset, "indices") and args.id_column in dataset.df.columns:
                test_ids = dataset.df.iloc[test_subset.indices][args.id_column].to_numpy()
                np.save(output_dir / "test_ids.npy", test_ids)
        except Exception:
            pass

        if args.calibrate:
            method = str(args.calibration_method).lower()
            if method == "temperature":
                test_logits_cal = apply_temperature_scaling(test_logits, temperature)
            elif method == "temperature_per_label":
                if temperatures is None:
                    raise ValueError("Per-label calibration selected but temperatures were not fitted.")
                test_logits_cal = apply_temperature_scaling_per_label(test_logits, temperatures)
            elif method == "platt_per_label":
                if platt_scales is None or platt_biases is None:
                    raise ValueError("Per-label Platt scaling selected but parameters were not fitted.")
                test_logits_cal = apply_platt_scaling_per_label(test_logits, platt_scales, platt_biases)
            else:
                raise ValueError(f"Unsupported calibration method: {args.calibration_method}")
            test_probs_cal = logits_to_probs(test_logits_cal)
        else:
            test_probs_cal = test_probs
        np.save(output_dir / "test_probs_cal.npy", test_probs_cal)
        if args.plot_pr and plot_dir is not None:
            plot_calibration_curves(
                labels=test_labels,
                probs=test_probs_cal,
                label_names=label_names,
                out_path=plot_dir / "calibration_test.png",
                label_colors=label_colors,
                n_bins=args.calibration_plot_bins,
                binning=args.calibration_binning,
                min_bin_size=args.calibration_min_bin_size,
                annotate_counts=args.calibration_annotate_counts,
            )

        test_threshold_free_metrics = compute_threshold_free_metrics(test_labels, test_probs_cal, label_names)
        test_thresholded_metrics = compute_thresholded_metrics(test_labels, test_probs_cal, thresholds, label_names)
        if test_metrics is not None:
            test_metrics.update(
                {
                    "test_f1_macro": float(test_thresholded_metrics["f1_macro"]),
                    "test_f1_micro": float(test_thresholded_metrics["f1_micro"]),
                }
            )
        test_metrics_artifacts = {
            "threshold_free": test_threshold_free_metrics,
            "thresholded": test_thresholded_metrics,
        }
        write_metrics_artifacts(output_dir, "metrics_test", test_metrics_artifacts)
    else:
        test_metrics_artifacts = None

    run_manifest = {
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "data_path": args.data_path,
        "model_name": args.model_name,
        "train_seed": args.train_seed,
        "var_seed": args.var_seed,
        "train_subset_frac": float(args.train_subset_frac),
        "train_subset_stratified": bool(args.train_subset_stratified),
        "train_subset_mode": "iterative_pairwise" if args.train_subset_stratified else "random",
        "train_subset_size": int(train_subset_size),
        "eval_subset_frac": float(args.eval_subset_frac),
        "eval_subset_stratified": bool(args.eval_subset_stratified),
        "eval_subset_mode": "iterative_pairwise" if args.eval_subset_stratified else "random",
        "eval_subset_size": int(eval_subset_size),
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "lr_scheduler_type": args.lr_scheduler_type,
        "warmup_steps": int(args.warmup_steps),
        "loss_type": args.loss_type,
        "class_weight_mode": args.class_weight_mode,
        "focal_gamma": float(args.focal_gamma),
        "focal_alpha": float(args.focal_alpha),
        "focal_alpha_mode": args.focal_alpha_mode,
        "focal_alpha_clip_min": float(args.focal_alpha_clip_min),
        "focal_alpha_clip_max": float(args.focal_alpha_clip_max),
        "focal_use_pos_weight": bool(args.focal_use_pos_weight),
        "asymmetric_gamma_neg": float(args.asymmetric_gamma_neg),
        "asymmetric_gamma_pos": float(args.asymmetric_gamma_pos),
        "asymmetric_clip": float(args.asymmetric_clip),
        "crf_lambda": float(args.crf_lambda),
        "crf_edge_mode": args.crf_edge_mode,
        "conditional_lambda": float(args.conditional_lambda),
        "correlation_lambda": float(args.correlation_lambda),
        "pairwise_lambda": float(args.pairwise_lambda),
        "pairwise_mode": args.pairwise_mode,
        "pairwise_source": args.pairwise_source,
        "pairwise_norm": args.pairwise_norm,
        "model_architecture": args.model_architecture,
        "label_description_path": str(Path(args.label_description_path).resolve()) if args.label_description_path else None,
        "chain_order_mode": args.chain_order_mode,
        "chain_ensemble_size": int(args.chain_ensemble_size),
        "chain_orders": chain_orders,
        "graph_edge_mode": args.graph_edge_mode,
        "graph_num_layers": int(args.graph_num_layers),
        "graph_dropout": float(args.graph_dropout),
        "dynamic_padding": bool(dynamic_padding),
        "group_by_length": bool(args.group_by_length and dynamic_padding),
        "cache_tokenization": bool(args.cache_tokenization),
        "deterministic_algorithms": bool(args.deterministic_algorithms),
        "allow_tf32": bool(args.allow_tf32),
        "matmul_precision": args.matmul_precision,
        "attn_implementation": args.attn_implementation,
        "torch_compile": bool(args.torch_compile),
        "torch_compile_backend": args.torch_compile_backend if args.torch_compile else None,
        "torch_compile_mode": args.torch_compile_mode if args.torch_compile else None,
        "use_peft": bool(args.use_peft),
        "peft_rank": int(args.peft_rank),
        "peft_alpha": int(args.peft_alpha),
        "peft_dropout": float(args.peft_dropout),
        "peft_target_modules": list(args.peft_target_modules) if args.peft_target_modules else None,
        "trainable_parameters": int(trainable_params),
        "total_parameters": int(total_params),
        "batch_size": int(target_batch),
        "micro_batch_size": int(micro_batch),
        "memory_gradient_accumulation_steps": int(grad_accum_steps),
        "external_gradient_accumulation_steps": int(args.gradient_accumulation_steps),
        "gradient_accumulation_steps": int(grad_accum_steps * args.gradient_accumulation_steps),
        "auto_batch_size": bool(args.auto_batch_size),
        "auto_batch_size_max": int(args.auto_batch_size_max),
        "auto_batch_size_safety_factor": float(args.auto_batch_size_safety_factor),
        "epochs": int(args.epochs),
        "eval_steps": int(args.eval_steps),
        "save_total_limit": int(args.save_total_limit),
        "num_workers": int(args.num_workers),
        "calibration": calibration_summary,
        "threshold_policy": args.threshold_policy,
        "threshold_beta": beta,
        "class_weight_summary_file": str(class_weight_summary_path.resolve()),
        "train_cooccurrence_file": str(cooccurrence_summary_path.resolve()),
        "train_conditionals_file": str(conditional_summary_path.resolve()),
        "train_label_correlation_file": str(label_correlation_summary_path.resolve()),
        "train_label_semantic_similarity_file": str(semantic_similarity_path.resolve()) if semantic_similarity_path else None,
        "train_label_graph_edges_file": str(graph_edge_matrix_path.resolve()) if graph_edge_matrix_path else None,
        "train_label_crf_edges_file": str(crf_interaction_path.resolve()) if crf_interaction_path else None,
        "label_prevalence": {label: float(train_label_stats.prevalence[idx]) for idx, label in enumerate(label_names)},
        "positive_counts": {label: float(train_label_stats.positive_counts[idx]) for idx, label in enumerate(label_names)},
        "pos_weight": None if train_label_stats.pos_weight is None else {
            label: float(train_label_stats.pos_weight[idx]) for idx, label in enumerate(label_names)
        },
        "focal_alpha_by_label": {
            label: float(train_label_stats.focal_alpha[idx]) for idx, label in enumerate(label_names)
        },
        "label_conditionals": {
            anchor_label: {
                label_names[row_idx]: float(train_label_stats.conditional[row_idx, col_idx])
                for row_idx in range(len(label_names))
            }
            for col_idx, anchor_label in enumerate(label_names)
        },
        "label_correlation": {
            label: {
                label_names[col_idx]: float(train_label_stats.label_correlation[row_idx, col_idx])
                for col_idx in range(len(label_names))
            }
            for row_idx, label in enumerate(label_names)
        },
        "semantic_label_texts": {
            label: label_texts[idx]
            for idx, label in enumerate(label_names)
        } if label_texts is not None else None,
        "thresholds_file": str((output_dir / "thresholds.json").resolve()),
        "calibration_file": str((output_dir / "calibration.json").resolve()),
        "metrics_eval_file": str((output_dir / "metrics_eval.json").resolve()),
        "metrics_test_file": str((output_dir / "metrics_test.json").resolve()) if test_predictions is not None else None,
    }
    git_hash = get_git_hash()
    if git_hash:
        run_manifest["git_hash"] = git_hash
    (output_dir / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")

    save_metrics_file(
        output_dir=output_dir,
        label_names=label_names,
        train_metrics=train_metrics,
        train_eval_metrics=train_eval_metrics,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        threshold_description="per-label thresholds from eval split (see thresholds.json)",
    )

    # Emit the final model directory for downstream use
    final_model_dir_path = Path(args.output_dir).resolve()
    with open(Path(args.output_dir) / "final_model_dir.txt", "w", encoding="utf-8") as f:
        f.write(str(final_model_dir_path))
    print(f"Final model directory path emitted to {Path(args.output_dir) / 'final_model_dir.txt'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train a Hugging Face transformer for multilabel classification with optional penalized losses."
    )
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Path to the training data CSV.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="distilbert-base-uncased",
        help="Model name within the Hugging Face ecosystem.",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=512,
        help="Maximum sequence length for each narrative.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=5e-5,
        help="Learning rate for the optimizer.",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.0,
        help="Weight decay for AdamW.",
    )
    parser.add_argument(
        "--lr_scheduler_type",
        type=str,
        default="linear",
        choices=SUPPORTED_LR_SCHEDULERS,
        help="Learning-rate schedule used by the Hugging Face Trainer.",
    )
    parser.add_argument(
        "--loss_type",
        type=str,
        default="baseline_bce",
        help="Loss to optimize: baseline_bce, weighted_bce_pairwise, focal, focal_pairwise, asymmetric, conditional_bce, or crf_style.",
    )
    parser.add_argument(
        "--model_architecture",
        type=str,
        default="linear",
        help="Prediction head: linear, classifier_chain, classifier_chains, or label_graph.",
    )
    parser.add_argument(
        "--label_description_path",
        type=str,
        default=None,
        help="Optional JSON file mapping label names to descriptions for semantic graph edges.",
    )
    parser.add_argument(
        "--chain_order_mode",
        type=str,
        default="dataset",
        help="Classifier-chain ordering strategy: dataset, prevalence_desc, prevalence_asc, alphabetical, or ensemble.",
    )
    parser.add_argument(
        "--chain_ensemble_size",
        type=int,
        default=3,
        help="Number of chain orders to average when model_architecture=classifier_chains.",
    )
    parser.add_argument(
        "--graph_edge_mode",
        type=str,
        default="cooccurrence",
        help="Label-graph edge source: cooccurrence, conditional, correlation, semantic_similarity, cooccurrence_plus_semantic, conditional_plus_semantic, or all.",
    )
    parser.add_argument(
        "--graph_num_layers",
        type=int,
        default=2,
        help="Number of message-passing layers for label_graph models.",
    )
    parser.add_argument(
        "--graph_dropout",
        type=float,
        default=0.1,
        help="Dropout rate inside the label-graph head.",
    )
    parser.add_argument(
        "--classifier_dropout",
        type=float,
        default=0.1,
        help="Dropout applied before classification heads.",
    )
    parser.add_argument(
        "--use_peft",
        action="store_true",
        help="Enable LoRA/PEFT on the encoder to reduce trainable parameters and memory use.",
    )
    parser.add_argument(
        "--peft_rank",
        type=int,
        default=8,
        help="LoRA rank when --use_peft is enabled.",
    )
    parser.add_argument(
        "--peft_alpha",
        type=int,
        default=16,
        help="LoRA alpha when --use_peft is enabled.",
    )
    parser.add_argument(
        "--peft_dropout",
        type=float,
        default=0.05,
        help="LoRA dropout when --use_peft is enabled.",
    )
    parser.add_argument(
        "--peft_target_modules",
        nargs="*",
        default=None,
        help="Optional explicit LoRA target module names; otherwise inferred from the encoder family.",
    )
    parser.add_argument(
        "--class_weight_mode",
        type=str,
        default="inverse_prevalence",
        help="Class-weighting scheme for positive labels: inverse_prevalence or none.",
    )
    parser.add_argument(
        "--focal_gamma",
        type=float,
        default=2.0,
        help="Gamma parameter for focal loss variants.",
    )
    parser.add_argument(
        "--focal_alpha",
        type=float,
        default=0.25,
        help="Scalar alpha fallback for focal loss; ignored when --focal_alpha_mode inverse_prevalence is used.",
    )
    parser.add_argument(
        "--focal_alpha_mode",
        type=str,
        default="inverse_prevalence",
        help="How to set focal alpha: scalar or inverse_prevalence (clipped 1-prevalence by label).",
    )
    parser.add_argument(
        "--focal_alpha_clip_min",
        type=float,
        default=0.05,
        help="Lower clip bound for inverse-prevalence focal alpha.",
    )
    parser.add_argument(
        "--focal_alpha_clip_max",
        type=float,
        default=0.95,
        help="Upper clip bound for inverse-prevalence focal alpha.",
    )
    parser.add_argument(
        "--focal_use_pos_weight",
        action="store_true",
        help="Apply inverse-prevalence pos_weight inside focal variants. Disabled by default to avoid stacking two positive-class reweighting schemes.",
    )
    parser.add_argument(
        "--asymmetric_gamma_neg",
        type=float,
        default=4.0,
        help="Negative-example focusing gamma for asymmetric loss.",
    )
    parser.add_argument(
        "--asymmetric_gamma_pos",
        type=float,
        default=1.0,
        help="Positive-example focusing gamma for asymmetric loss.",
    )
    parser.add_argument(
        "--asymmetric_clip",
        type=float,
        default=0.05,
        help="Negative-probability clipping margin for asymmetric loss.",
    )
    parser.add_argument(
        "--crf_lambda",
        type=float,
        default=0.0,
        help="Weight assigned to the CRF-style pairwise label-interaction penalty.",
    )
    parser.add_argument(
        "--crf_edge_mode",
        type=str,
        default="cooccurrence",
        help="Edge source for CRF-style interactions: cooccurrence, conditional, correlation, semantic_similarity, cooccurrence_plus_semantic, conditional_plus_semantic, or all.",
    )
    parser.add_argument(
        "--conditional_lambda",
        type=float,
        default=0.0,
        help="Weight assigned to the train-empirical conditional-label penalty.",
    )
    parser.add_argument(
        "--correlation_lambda",
        type=float,
        default=0.0,
        help="Weight assigned to the train-empirical label-correlation regularizer.",
    )
    parser.add_argument(
        "--pairwise_lambda",
        type=float,
        default=0.1,
        help="Weight assigned to the pairwise dependency regularizer.",
    )
    parser.add_argument(
        "--pairwise_mode",
        type=str,
        default="cooccurrence_reward",
        help="Pairwise regularizer form. Only cooccurrence_reward is currently supported.",
    )
    parser.add_argument(
        "--pairwise_source",
        type=str,
        default="train_empirical",
        help="Source of the pairwise matrix. Only train_empirical is currently supported.",
    )
    parser.add_argument(
        "--pairwise_norm",
        type=str,
        default="cosine",
        help="Normalization for the train co-occurrence matrix: cosine or count.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of epochs to train the model.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size for training and evaluation.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=8,
        help="Number of worker processes for the DataLoader.",
    )
    parser.add_argument(
        "--warmup_steps",
        type=int,
        default=0,
        help="Number of warmup steps.",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Use mixed precision (fp16) training if supported by the GPU.",
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Use mixed precision (bf16) training if supported by the GPU.",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Enable gradient checkpointing to reduce GPU memory at the cost of speed.",
    )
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
    parser.add_argument(
        "--allow_tf32",
        action="store_true",
        help="Allow TF32 matmul/cuDNN kernels on Ampere+ GPUs.",
    )
    parser.add_argument(
        "--matmul_precision",
        choices=["highest", "high", "medium"],
        default="highest",
        help="Float32 matmul precision hint passed to torch.set_float32_matmul_precision.",
    )
    parser.add_argument(
        "--attn_implementation",
        choices=["eager", "sdpa", "flash_attention_2"],
        default=None,
        help="Optional Hugging Face attention implementation to request when supported by the model.",
    )
    parser.add_argument(
        "--torch_compile",
        action="store_true",
        help="Enable torch.compile through Hugging Face TrainingArguments when supported.",
    )
    parser.add_argument(
        "--torch_compile_backend",
        default="inductor",
        help="Backend for torch.compile when enabled.",
    )
    parser.add_argument(
        "--torch_compile_mode",
        default="reduce-overhead",
        help="Mode for torch.compile when enabled.",
    )
    parser.add_argument(
        "--cudagraph_skip_dynamic_graphs",
        action="store_true",
        help="When torch.compile is enabled, skip CUDA graph capture for dynamic-shape batches.",
    )
    parser.add_argument(
        "--cudagraph_dynamic_shape_warn_limit",
        type=int,
        default=None,
        help="Optional Inductor warning limit for dynamic-shape CUDA graph captures.",
    )
    parser.add_argument(
        "--dynamic_padding",
        action="store_true",
        help="Use per-batch dynamic padding instead of padding every example to max_length.",
    )
    parser.add_argument(
        "--cache_tokenization",
        dest="cache_tokenization",
        action="store_true",
        help="Pre-tokenize dataset examples once at startup to reduce per-epoch CPU overhead.",
    )
    parser.add_argument(
        "--no_cache_tokenization",
        dest="cache_tokenization",
        action="store_false",
        help="Tokenize examples lazily in __getitem__ instead of caching them.",
    )
    parser.set_defaults(cache_tokenization=True)
    parser.add_argument(
        "--group_by_length",
        action="store_true",
        help="Bucket examples by sequence length when dynamic padding is enabled.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of gradient accumulation steps (multiplied with memory-based accumulation).",
    )
    parser.add_argument(
        "--auto_batch_size",
        action="store_true",
        help="Probe the current model/GPU and use the largest fitting batch size.",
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
    parser.add_argument(
        "--val_fraction",
        type=float,
        default=0.1,
        help="Fraction of data to use for validation.",
    )
    parser.add_argument(
        "--test_fraction",
        type=float,
        default=0.1,
        help="Fraction of data to use for test.",
    )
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
    parser.add_argument(
        "--eval_subset_frac",
        type=float,
        default=1.0,
        help="Optional fraction of the validation/eval split to use.",
    )
    parser.add_argument(
        "--eval_subset_stratified",
        action="store_true",
        help="If set, use multilabel stratified sampling for the eval subset.",
    )
    parser.add_argument(
        "--text_column",
        type=str,
        default=None,
        help="Optional text column to use (defaults to NarrativeConcat then CME/LE).",
    )
    parser.add_argument(
        "--label_columns",
        nargs="*",
        default=None,
        help="Optional explicit label columns (multi-hot, defaults to known *_c columns).",
    )
    parser.add_argument(
        "--id_column",
        type=str,
        default="IncidentID",
        help="Optional ID column name to save aligned eval/test IDs (default: IncidentID).",
    )
    parser.add_argument(
        "--train_seed",
        type=int,
        default=0,
        help="Random seed for data splitting (controls train/val/test partition).",
    )
    parser.add_argument(
        "--var_seed",
        type=int,
        default=0,
        help="Random seed for model initialization and other stochastic training operations.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="checkpoints",
        help="Directory to save checkpoints and the final model.",
    )
    parser.add_argument(
        "--logging_dir",
        type=str,
        default="runs",
        help="Directory for TensorBoard logs.",
    )
    parser.add_argument(
        "--logging_steps",
        type=int,
        default=50,
        help="Logging interval (in steps) for TensorBoard.",
    )
    parser.add_argument(
        "--eval_steps",
        type=int,
        default=250,
        help="Evaluation/checkpoint interval in steps (if None, evaluate each epoch).",
    )
    parser.add_argument(
        "--save_total_limit",
        type=int,
        default=2,
        help="Maximum number of Trainer checkpoints to keep.",
    )
    parser.add_argument(
        "--early_stopping_patience",
        type=int,
        default=3,
        help="Number of evaluation calls with no improvement after which training will be stopped.",
    )
    parser.add_argument(
        "--run_test",
        action="store_true",
        help="If set, evaluate the trained model on the test split.",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Enable evaluation-time calibration (temperature scaling) on the eval split.",
    )
    parser.add_argument(
        "--calibration_method",
        type=str,
        default="temperature",
        help=(
            "Calibration method to use: 'temperature' (global), "
            "'temperature_per_label', or 'platt_per_label'."
        ),
    )
    parser.add_argument(
        "--calibration_max_iter",
        type=int,
        default=500,
        help="Maximum optimization steps for calibration.",
    )
    parser.add_argument(
        "--calibration_lr",
        type=float,
        default=0.01,
        help="Learning rate for calibration optimization.",
    )
    parser.add_argument(
        "--threshold_policy",
        type=str,
        default="per_label_f1",
        help="Policy for choosing decision thresholds (per_label_f1 or per_label_fbeta).",
    )
    parser.add_argument(
        "--threshold_grid_step",
        type=float,
        default=0.01,
        help="Step size for the threshold grid search.",
    )
    parser.add_argument(
        "--threshold_min",
        type=float,
        default=0.0,
        help="Minimum threshold to consider during threshold search.",
    )
    parser.add_argument(
        "--threshold_max",
        type=float,
        default=1.0,
        help="Maximum threshold to consider during threshold search.",
    )
    parser.add_argument(
        "--threshold_beta",
        type=float,
        default=1.0,
        help="Beta parameter for F-beta scoring when threshold_policy=per_label_fbeta.",
    )
    parser.add_argument(
        "--plot_pr",
        dest="plot_pr",
        action="store_true",
        help="Enable per-label PR curve plotting with iso-F overlays.",
    )
    parser.add_argument(
        "--no_plot_pr",
        dest="plot_pr",
        action="store_false",
        help="Disable PR curve plotting.",
    )
    parser.set_defaults(plot_pr=True)
    parser.add_argument(
        "--plot_dir",
        type=str,
        default="eval_pr_curves",
        help="Relative directory (under output_dir) to store per-label PR plots.",
    )
    parser.add_argument(
        "--calibration_plot_bins",
        type=int,
        default=10,
        help="Number of bins for calibration curves (adjusted per label by min_bin_size).",
    )
    parser.add_argument(
        "--calibration_binning",
        type=str,
        default="quantile",
        help="Calibration curve binning strategy: quantile or uniform.",
    )
    parser.add_argument(
        "--calibration_min_bin_size",
        type=int,
        default=50,
        help="Minimum samples per calibration bin; reduces bin count for small splits.",
    )
    parser.add_argument(
        "--calibration_annotate_counts",
        action="store_true",
        help="Annotate calibration curve bins with sample counts.",
    )

    args = parser.parse_args()
    main(args)
