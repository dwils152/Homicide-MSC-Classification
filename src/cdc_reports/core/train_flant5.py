#!/usr/bin/env python
"""
Fine-tunes Flan-T5 for multilabel classification.

Legacy per-label mode: each narrative × label pair becomes one training example:
  Input:  task-specific violent-death circumstance coding instruction prompt
           conditioned on one label definition and one narrative
  Target: "yes" or "no"

Default narrative-vector mode: each narrative becomes one training example whose target
is a fixed-order binary vector over the modeled labels.

The constrained decoder log-odds serve as logits, making these outputs compatible
with the same calibration + thresholding pipeline used by every other model in
this study.
"""
import argparse
import json
import os
import random
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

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
    save_metrics_file,
    write_metrics_artifacts,
)
from cdc_reports.models.datasets import (
    DEFAULT_FLAN_HARD_LABELS,
    DEFAULT_FLAN_PROMPT_VARIANT,
    DEFAULT_LABEL_COLUMNS,
    FlanT5NarrativeVectorDataset,
    FlanT5PerLabelDataset,
    PREFERRED_TEXT_COLUMNS,
)
from cdc_reports.models.structured_multilabel import apply_lora
from cdc_reports.utils.plot_pr_iso_f1 import (
    get_label_colors,
    plot_calibration_curves,
    plot_pr_with_iso_f1,
    plot_threshold_curves,
)


# ── helpers ───────────────────────────────────────────────────────────────────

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


def unwrap_model(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def resolve_data_parallel_device_ids(requested_gpus: int, visible_gpus: int) -> list[int]:
    requested = max(1, int(requested_gpus))
    if visible_gpus <= 0 or requested <= 1:
        return []
    return list(range(min(requested, int(visible_gpus))))


def maybe_wrap_data_parallel(model, args, device: torch.device):
    if device.type != "cuda":
        if int(args.data_parallel_gpus) > 1:
            print("[multi_gpu] CUDA unavailable; running on CPU without DataParallel.", flush=True)
        return model, []

    visible_gpus = torch.cuda.device_count()
    device_ids = resolve_data_parallel_device_ids(args.data_parallel_gpus, visible_gpus)
    if not device_ids:
        if int(args.data_parallel_gpus) > 1:
            print(
                f"[multi_gpu] requested_gpus={args.data_parallel_gpus} "
                f"visible_gpus={visible_gpus}; running single-GPU.",
                flush=True,
            )
        return model, []

    print(
        f"[multi_gpu] DataParallel enabled: requested_gpus={args.data_parallel_gpus} "
        f"visible_gpus={visible_gpus} device_ids={device_ids}",
        flush=True,
    )
    return torch.nn.DataParallel(model, device_ids=device_ids), device_ids


def scalar_loss(loss: torch.Tensor) -> torch.Tensor:
    return loss.mean() if loss.dim() > 0 else loss


def _safe_auprc(labels: np.ndarray, probs: np.ndarray, average):
    from sklearn.metrics import average_precision_score
    try:
        score = average_precision_score(labels, probs, average=average)
        if isinstance(score, np.ndarray):
            return score.astype(float)
        return float(score)
    except ValueError:
        if average is None:
            return np.full(labels.shape[1], np.nan, dtype=float)
        return float("nan")


def _safe_array_stat(values: np.ndarray, reducer) -> float:
    if values.size == 0:
        return float("nan")
    return float(reducer(values))


def _write_tsv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, sep="\t", index=False)


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes:d}m{secs:02d}s"
    return f"{secs:d}s"


def should_report_progress(current: int, total: int, interval: int) -> bool:
    if interval <= 0:
        return False
    return current == 1 or current == total or current % interval == 0


def progress_eta(start_time: float, current: int, total: int) -> str:
    elapsed = time.time() - start_time
    if current <= 0:
        return "unknown"
    remaining = elapsed * max(total - current, 0) / current
    return format_duration(remaining)


def aggregate_pair_log_odds(
    item_log_odds: np.ndarray,
    pair_indices: np.ndarray,
    num_pairs: int,
) -> np.ndarray:
    aggregated = np.full(int(num_pairs), -np.inf, dtype=np.float32)
    np.maximum.at(aggregated, pair_indices.astype(np.int64), item_log_odds.astype(np.float32))
    return aggregated


def build_positive_boost_pair_weights(labels: np.ndarray) -> np.ndarray:
    pos_counts = labels.sum(axis=0).astype(np.float32)
    neg_counts = (labels.shape[0] - pos_counts).astype(np.float32)
    pos_weights = np.clip(
        np.sqrt(neg_counts / np.maximum(pos_counts, 1.0)),
        1.0,
        6.0,
    )
    weights = np.ones_like(labels, dtype=np.float32)
    positive_mask = labels == 1
    weights[positive_mask] = np.broadcast_to(pos_weights, labels.shape)[positive_mask]
    return weights.reshape(-1)


def build_positive_boost_narrative_weights(labels: np.ndarray) -> np.ndarray:
    pos_counts = labels.sum(axis=0).astype(np.float32)
    neg_counts = (labels.shape[0] - pos_counts).astype(np.float32)
    pos_weights = np.clip(
        np.sqrt(neg_counts / np.maximum(pos_counts, 1.0)),
        1.0,
        6.0,
    )
    weights = np.ones(labels.shape[0], dtype=np.float32)
    positive_mask = labels == 1
    if positive_mask.any():
        per_label_weights = np.broadcast_to(pos_weights, labels.shape)
        positive_weights = np.where(positive_mask, per_label_weights, 1.0)
        weights = positive_weights.max(axis=1).astype(np.float32)
    return weights


def build_positive_boost_summary(
    labels: np.ndarray,
    label_names: Sequence[str],
) -> dict:
    pos_counts = labels.sum(axis=0).astype(np.float32)
    neg_counts = (labels.shape[0] - pos_counts).astype(np.float32)
    pos_weights = np.clip(
        np.sqrt(neg_counts / np.maximum(pos_counts, 1.0)),
        1.0,
        6.0,
    )
    return {
        label_name: {
            "positive_count": int(pos_counts[idx]),
            "negative_count": int(neg_counts[idx]),
            "positive_weight": float(pos_weights[idx]),
        }
        for idx, label_name in enumerate(label_names)
    }


def build_input_length_diagnostics(
    datasets: dict[str, FlanT5PerLabelDataset],
) -> pd.DataFrame:
    rows = []
    for split_name, dataset in datasets.items():
        pair_over_budget = dataset.pair_over_budget.reshape(dataset.num_narratives, dataset.num_labels)
        pair_chunked = dataset.pair_chunked.reshape(dataset.num_narratives, dataset.num_labels)
        pair_chunk_counts = dataset.pair_chunk_counts.reshape(dataset.num_narratives, dataset.num_labels)
        for label_idx, label_name in enumerate(dataset.label_names):
            rows.append(
                {
                    "split": split_name,
                    "label_name": label_name,
                    "prompt_mode": getattr(dataset, "prompt_mode", dataset.prompt_variant),
                    "prompt_variant": dataset.prompt_variant,
                    "include_label_name": bool(dataset.include_label_name),
                    "requested_max_input_length": int(dataset.requested_max_input_length),
                    "effective_max_input_length": int(dataset.max_input_length),
                    "narrative_max_length": (
                        int(dataset.narrative_max_length)
                        if dataset.narrative_max_length is not None
                        else np.nan
                    ),
                    "prompt_overhead_tokens": int(
                        dataset.prompt_overhead_tokens_by_label[label_name]
                    ),
                    "chunk_long_narratives": bool(dataset.chunk_long_narratives),
                    "chunk_stride_tokens": (
                        int(dataset.chunk_stride_tokens)
                        if dataset.chunk_stride_tokens is not None
                        else np.nan
                    ),
                    "max_chunks_per_pair": int(dataset.max_chunks_per_pair),
                    "narrative_budget_tokens": int(
                        dataset.narrative_token_budget_by_label[label_name]
                    ),
                    "num_pairs": int(dataset.num_narratives),
                    "num_examples_after_chunking": int(pair_chunk_counts[:, label_idx].sum()),
                    "over_budget_pairs": int(pair_over_budget[:, label_idx].sum()),
                    "truncation_rate_before_chunking": float(
                        pair_over_budget[:, label_idx].mean()
                    ),
                    "chunked_pairs": int(pair_chunked[:, label_idx].sum()),
                    "chunk_usage_rate": float(pair_chunked[:, label_idx].mean()),
                    "mean_chunks_per_pair": float(pair_chunk_counts[:, label_idx].mean()),
                    "max_chunks_for_pair": int(pair_chunk_counts[:, label_idx].max()),
                }
            )
    return pd.DataFrame(rows)


def build_probability_view_diagnostics(
    *,
    label_names: Sequence[str],
    eval_labels: np.ndarray,
    eval_probs_raw: np.ndarray,
    eval_probs_cal: np.ndarray,
    eval_thresholds_raw: np.ndarray,
    eval_thresholds_cal: np.ndarray,
    test_labels: Optional[np.ndarray],
    test_probs_raw: Optional[np.ndarray],
    test_probs_cal: Optional[np.ndarray],
    focus_labels: Sequence[str],
) -> pd.DataFrame:
    views = [
        (
            "eval",
            "raw",
            eval_labels,
            eval_probs_raw,
            eval_thresholds_raw,
            compute_thresholded_metrics(eval_labels, eval_probs_raw, eval_thresholds_raw, label_names),
        ),
        (
            "eval",
            "calibrated",
            eval_labels,
            eval_probs_cal,
            eval_thresholds_cal,
            compute_thresholded_metrics(eval_labels, eval_probs_cal, eval_thresholds_cal, label_names),
        ),
    ]
    if test_labels is not None and test_probs_raw is not None and test_probs_cal is not None:
        views.extend(
            [
                (
                    "test",
                    "raw",
                    test_labels,
                    test_probs_raw,
                    eval_thresholds_raw,
                    compute_thresholded_metrics(
                        test_labels,
                        test_probs_raw,
                        eval_thresholds_raw,
                        label_names,
                    ),
                ),
                (
                    "test",
                    "calibrated",
                    test_labels,
                    test_probs_cal,
                    eval_thresholds_cal,
                    compute_thresholded_metrics(
                        test_labels,
                        test_probs_cal,
                        eval_thresholds_cal,
                        label_names,
                    ),
                ),
            ]
        )

    focus_labels = [label for label in focus_labels if label in label_names]
    rows = []
    for split_name, calibration_view, labels, probs, thresholds, thresholded in views:
        per_label_auprc = _safe_auprc(labels, probs, average=None)
        rows.extend(
            [
                {
                    "split": split_name,
                    "probability_view": calibration_view,
                    "label_name": "__macro__",
                    "auprc": _safe_auprc(labels, probs, average="macro"),
                    "f1": float(thresholded["f1_macro"]),
                    "threshold": np.nan,
                },
                {
                    "split": split_name,
                    "probability_view": calibration_view,
                    "label_name": "__micro__",
                    "auprc": _safe_auprc(labels, probs, average="micro"),
                    "f1": float(thresholded["f1_micro"]),
                    "threshold": np.nan,
                },
            ]
        )
        for label_name in focus_labels:
            idx = label_names.index(label_name)
            rows.append(
                {
                    "split": split_name,
                    "probability_view": calibration_view,
                    "label_name": label_name,
                    "auprc": float(per_label_auprc[idx]),
                    "f1": float(thresholded["per_label"][label_name]["f1"]),
                    "threshold": float(thresholds[idx]),
                }
            )
    return pd.DataFrame(rows)


def build_score_separation_diagnostics(
    *,
    label_names: Sequence[str],
    labels: Optional[np.ndarray],
    probs_raw: Optional[np.ndarray],
    probs_cal: Optional[np.ndarray],
    thresholds_raw: np.ndarray,
    thresholds_cal: np.ndarray,
    focus_labels: Sequence[str],
) -> pd.DataFrame:
    if labels is None or probs_raw is None or probs_cal is None:
        return pd.DataFrame(
            columns=[
                "label_name",
                "raw_threshold",
                "calibrated_threshold",
                "raw_positive_mean_score",
                "raw_negative_mean_score",
                "raw_positive_median_score",
                "raw_negative_p95_score",
                "calibrated_positive_mean_score",
                "calibrated_negative_mean_score",
                "calibrated_positive_median_score",
                "calibrated_negative_p95_score",
            ]
        )

    rows = []
    for label_name in focus_labels:
        if label_name not in label_names:
            continue
        idx = label_names.index(label_name)
        pos_raw = probs_raw[labels[:, idx] == 1, idx]
        neg_raw = probs_raw[labels[:, idx] == 0, idx]
        pos_cal = probs_cal[labels[:, idx] == 1, idx]
        neg_cal = probs_cal[labels[:, idx] == 0, idx]
        rows.append(
            {
                "label_name": label_name,
                "raw_threshold": float(thresholds_raw[idx]),
                "calibrated_threshold": float(thresholds_cal[idx]),
                "raw_positive_mean_score": _safe_array_stat(pos_raw, np.mean),
                "raw_negative_mean_score": _safe_array_stat(neg_raw, np.mean),
                "raw_positive_median_score": _safe_array_stat(pos_raw, np.median),
                "raw_negative_p95_score": _safe_array_stat(
                    neg_raw,
                    lambda x: np.percentile(x, 95),
                ),
                "calibrated_positive_mean_score": _safe_array_stat(pos_cal, np.mean),
                "calibrated_negative_mean_score": _safe_array_stat(neg_cal, np.mean),
                "calibrated_positive_median_score": _safe_array_stat(pos_cal, np.median),
                "calibrated_negative_p95_score": _safe_array_stat(
                    neg_cal,
                    lambda x: np.percentile(x, 95),
                ),
            }
        )
    return pd.DataFrame(rows)


def resolve_text_column(df: pd.DataFrame, requested: Optional[str]) -> str:
    if requested and requested in df.columns:
        return requested
    for col in PREFERRED_TEXT_COLUMNS:
        if col in df.columns:
            return col
    raise ValueError("Could not find a text column. Pass --text_col explicitly.")


def resolve_label_columns(df: pd.DataFrame, provided: Optional[List[str]]) -> List[str]:
    if provided:
        missing = [c for c in provided if c not in df.columns]
        if missing:
            raise ValueError(f"Label columns not found: {missing}")
        return provided
    present = [c for c in DEFAULT_LABEL_COLUMNS if c in df.columns]
    if present:
        return present
    raise ValueError("Could not infer label columns. Pass --label_columns explicitly.")


def load_label_descriptions(label_names: List[str], path: Optional[str]) -> dict:
    if path and Path(path).exists():
        with open(path) as f:
            raw = json.load(f)
        return {k: raw.get(k, k.replace("_c", "").replace("_", " ")) for k in label_names}
    return {k: k.replace("_c", "").replace("_", " ") for k in label_names}


def split_df(df: pd.DataFrame, val_frac: float, test_frac: float, seed: int):
    """Split DataFrame into (train, val, test) at the narrative level."""
    if "split" in df.columns:
        train_df = df[df["split"] == "train"].reset_index(drop=True)
        val_df = df[df["split"].isin(["eval", "val"])].reset_index(drop=True)
        test_df = df[df["split"] == "test"].reset_index(drop=True)
        if train_df.empty or val_df.empty:
            raise ValueError("Training CSV must contain non-empty train and eval/val splits.")
        return train_df, val_df, test_df
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))
    n_test = int(len(df) * test_frac)
    n_val = int(len(df) * val_frac)
    return (
        df.iloc[idx[n_test + n_val:]].reset_index(drop=True),
        df.iloc[idx[n_test:n_test + n_val]].reset_index(drop=True),
        df.iloc[idx[:n_test]].reset_index(drop=True),
    )


def allow_prompt_plus_narrative_context(tokenizer, args) -> dict:
    original_model_max = getattr(tokenizer, "model_max_length", None)
    if args.narrative_max_length is None:
        return {
            "original_model_max_length": original_model_max,
            "effective_model_max_length": getattr(tokenizer, "model_max_length", None),
            "expanded_for_prompt_plus_narrative": False,
        }

    requested_floor = max(
        int(args.max_length),
        int(args.narrative_max_length) + 2048,
    )
    try:
        current_model_max = int(original_model_max)
    except (TypeError, ValueError, OverflowError):
        current_model_max = 0

    if current_model_max < requested_floor:
        tokenizer.model_max_length = requested_floor

    return {
        "original_model_max_length": original_model_max,
        "effective_model_max_length": getattr(tokenizer, "model_max_length", None),
        "expanded_for_prompt_plus_narrative": current_model_max < requested_floor,
    }


# ── inference ─────────────────────────────────────────────────────────────────

def predict_logits_and_probs(
    model,
    dataset: FlanT5PerLabelDataset | FlanT5NarrativeVectorDataset,
    batch_size: int,
    device: torch.device,
    *,
    progress_label: Optional[str] = None,
    progress_interval: int = 0,
) -> tuple:
    """
    Return (logits, probs) each shaped (N_narratives, N_labels).

    logits = yes_logit - no_logit  (log-odds; used by calibration functions)
    probs  = sigmoid(logits)       = P(yes | yes or no)
    """
    if isinstance(dataset, FlanT5NarrativeVectorDataset):
        return predict_narrative_vector_logits_and_probs(
            model=model,
            dataset=dataset,
            batch_size=batch_size,
            device=device,
            progress_label=progress_label,
            progress_interval=progress_interval,
        )

    model.eval()
    base_model = unwrap_model(model)
    dec_start_id = base_model.config.decoder_start_token_id
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=dataset.collate_fn,
    )
    all_log_odds: List[np.ndarray] = []
    all_pair_indices: List[np.ndarray] = []
    total_batches = len(loader)
    start_time = time.time()

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attn_mask = batch["attention_mask"].to(device)
            dec_ids = torch.full(
                (input_ids.size(0), 1), dec_start_id, dtype=torch.long, device=device
            )
            out = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                decoder_input_ids=dec_ids,
            )
            first_pos = out.logits[:, 0, :]  # (batch, vocab)
            log_odds = (
                first_pos[:, dataset.yes_token_id] - first_pos[:, dataset.no_token_id]
            )
            all_log_odds.append(log_odds.cpu().float().numpy())
            all_pair_indices.append(batch["pair_index"].cpu().numpy())
            if progress_label and should_report_progress(batch_idx, total_batches, progress_interval):
                print(
                    f"[predict] split={progress_label} batches={batch_idx}/{total_batches} "
                    f"eta={progress_eta(start_time, batch_idx, total_batches)}",
                    flush=True,
                )

    flat = np.concatenate(all_log_odds)  # (N_examples,)
    pair_indices = np.concatenate(all_pair_indices)
    pair_logits = aggregate_pair_log_odds(flat, pair_indices, dataset.num_pairs)
    logits_mat = pair_logits.reshape(dataset.num_narratives, dataset.num_labels)
    probs_mat = torch.sigmoid(torch.tensor(logits_mat)).numpy()
    return logits_mat, probs_mat


def predict_narrative_vector_logits_and_probs(
    model,
    dataset: FlanT5NarrativeVectorDataset,
    batch_size: int,
    device: torch.device,
    *,
    progress_label: Optional[str] = None,
    progress_interval: int = 0,
) -> tuple:
    """
    Constrained autoregressive scoring for one-prompt-per-narrative FLAN.

    At each decoder step, the next token is forced to either ``1`` or ``0`` by
    comparing their logits. The saved log-odds remain shaped
    (N_narratives, N_labels), so calibration and thresholding can reuse the
    same downstream code as the per-label prompt mode.
    """
    model.eval()
    base_model = unwrap_model(model)
    dec_start_id = base_model.config.decoder_start_token_id
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=dataset.collate_fn,
    )
    aggregated = np.full(
        (dataset.num_narratives, dataset.num_labels),
        -np.inf,
        dtype=np.float32,
    )
    total_batches = len(loader)
    start_time = time.time()

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attn_mask = batch["attention_mask"].to(device)
            narrative_indices = batch["narrative_index"].cpu().numpy()
            dec_ids = torch.full(
                (input_ids.size(0), 1),
                dec_start_id,
                dtype=torch.long,
                device=device,
            )
            decoder_input_ids = dec_ids
            past_key_values = None
            batch_log_odds: List[torch.Tensor] = []
            if isinstance(model, torch.nn.DataParallel):
                for _ in range(dataset.num_labels):
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        decoder_input_ids=decoder_input_ids,
                        use_cache=False,
                    )
                    next_logits = out.logits[:, -1, :]
                    positive_logits = next_logits[:, dataset.positive_token_id]
                    negative_logits = next_logits[:, dataset.negative_token_id]
                    log_odds = positive_logits - negative_logits
                    batch_log_odds.append(log_odds)
                    next_token = torch.where(
                        log_odds >= 0,
                        torch.full_like(dec_ids[:, -1], dataset.positive_token_id),
                        torch.full_like(dec_ids[:, -1], dataset.negative_token_id),
                    )
                    dec_ids = torch.cat([dec_ids, next_token.unsqueeze(1)], dim=1)
                    decoder_input_ids = dec_ids
            else:
                encoder = base_model.get_encoder()
                encoder_outputs = encoder(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    return_dict=True,
                )
                for _ in range(dataset.num_labels):
                    out = model(
                        encoder_outputs=encoder_outputs,
                        attention_mask=attn_mask,
                        decoder_input_ids=decoder_input_ids,
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                    next_logits = out.logits[:, -1, :]
                    positive_logits = next_logits[:, dataset.positive_token_id]
                    negative_logits = next_logits[:, dataset.negative_token_id]
                    log_odds = positive_logits - negative_logits
                    batch_log_odds.append(log_odds)
                    next_token = torch.where(
                        log_odds >= 0,
                        torch.full_like(dec_ids[:, -1], dataset.positive_token_id),
                        torch.full_like(dec_ids[:, -1], dataset.negative_token_id),
                    )
                    if out.past_key_values is not None:
                        past_key_values = out.past_key_values
                        decoder_input_ids = next_token.unsqueeze(1)
                    else:
                        dec_ids = torch.cat([dec_ids, next_token.unsqueeze(1)], dim=1)
                        decoder_input_ids = dec_ids
            log_odds_mat = torch.stack(batch_log_odds, dim=1).cpu().float().numpy()
            for row_idx, narrative_idx in enumerate(narrative_indices):
                aggregated[narrative_idx] = np.maximum(
                    aggregated[narrative_idx],
                    log_odds_mat[row_idx],
                )
            if progress_label and should_report_progress(batch_idx, total_batches, progress_interval):
                print(
                    f"[predict] split={progress_label} batches={batch_idx}/{total_batches} "
                    f"eta={progress_eta(start_time, batch_idx, total_batches)}",
                    flush=True,
                )

    probs_mat = torch.sigmoid(torch.tensor(aggregated)).numpy()
    return aggregated, probs_mat


def build_flan_dataset(
    *,
    args,
    df: pd.DataFrame,
    tokenizer,
    label_names: List[str],
    label_descriptions: dict,
    text_col: str,
    split_name: str,
) -> FlanT5PerLabelDataset | FlanT5NarrativeVectorDataset:
    if args.prompt_mode == "narrative_vector":
        return FlanT5NarrativeVectorDataset(
            df,
            tokenizer,
            label_names,
            label_descriptions,
            text_col,
            args.max_length,
            narrative_max_length=args.narrative_max_length,
            chunk_long_narratives=args.chunk_long_narratives,
            chunk_stride_tokens=args.chunk_stride_tokens,
            max_chunks_per_pair=args.max_chunks_per_pair,
            split_name=split_name,
            progress_interval_narratives=args.progress_interval_narratives,
            cache_tokenization=args.cache_tokenization,
            prompt_text_column=args.prompt_text_col,
            prompt_text_max_length=args.prompt_text_max_length,
            prompt_variant=args.prompt_variant,
        )
    if args.prompt_text_col:
        raise ValueError("--prompt_text_col is only supported with --prompt_mode narrative_vector.")
    return FlanT5PerLabelDataset(
        df,
        tokenizer,
        label_names,
        label_descriptions,
        text_col,
        args.max_length,
        prompt_variant=args.prompt_variant,
        include_label_name=args.include_label_name,
        chunk_long_narratives=args.chunk_long_narratives,
        chunk_stride_tokens=args.chunk_stride_tokens,
        max_chunks_per_pair=args.max_chunks_per_pair,
        narrative_max_length=args.narrative_max_length,
        split_name=split_name,
        progress_interval_narratives=args.progress_interval_narratives,
        cache_tokenization=args.cache_tokenization,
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


def _can_fit_flan_batch(
    model,
    dataset: FlanT5PerLabelDataset | FlanT5NarrativeVectorDataset,
    batch_size: int,
    device: torch.device,
) -> bool:
    subset_indices = list(range(min(len(dataset), int(batch_size))))
    subset = torch.utils.data.Subset(dataset, subset_indices)
    loader = DataLoader(
        subset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=0,
        collate_fn=dataset.collate_fn,
    )
    batch = next(iter(loader))
    model_batch = {
        k: v.to(device)
        for k, v in batch.items()
        if k not in {"pair_index", "narrative_index"}
    }
    model.train()
    try:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        outputs = model(**model_batch)
        scalar_loss(outputs.loss).backward()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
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
    model,
    dataset: FlanT5PerLabelDataset | FlanT5NarrativeVectorDataset,
    device: torch.device,
) -> tuple[int, int]:
    if device.type != "cuda" or target_batch <= 0:
        return target_batch, 1
    micro_batch = find_largest_fitting_batch(
        target_batch,
        lambda candidate: _can_fit_flan_batch(model, dataset, candidate, device),
    )
    if micro_batch <= 0:
        raise RuntimeError(f"Unable to fit even batch_size=1 on device {device}.")
    grad_accum = max(1, target_batch // micro_batch)
    return micro_batch, grad_accum


# ── main ──────────────────────────────────────────────────────────────────────

def main(args) -> None:
    set_seed(args.var_seed, deterministic=args.deterministic_algorithms)
    configure_cuda_speed_kernels(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(args.data_path)
    text_col = resolve_text_column(df, getattr(args, "text_col", None))
    label_names = resolve_label_columns(df, getattr(args, "label_columns", None))
    label_descriptions = load_label_descriptions(
        label_names, getattr(args, "label_description_path", None)
    )

    train_df, val_df, test_df = split_df(df, args.val_fraction, args.test_fraction, args.train_seed)

    original_train_size = int(len(train_df))
    train_subset_size = original_train_size
    if args.train_subset_frac < 1.0:
        n_keep = max(1, int(round(original_train_size * args.train_subset_frac)))
        if args.train_subset_stratified:
            labels = train_df[label_names].to_numpy(dtype=int)
            keep_idx = stratified_subset_indices_from_labels(
                labels,
                fraction=args.train_subset_frac,
                seed=args.train_seed,
                use_pairwise=True,
            )
        else:
            keep_idx = random_subset_indices(original_train_size, n_keep, args.train_seed)
        keep_idx = sorted(np.asarray(keep_idx, dtype=int).tolist())
        train_df = train_df.iloc[keep_idx].reset_index(drop=True)
        train_subset_size = int(len(train_df))
        print(
            f"[subset] train_fraction={args.train_subset_frac:.3f} "
            f"({train_subset_size}/{original_train_size}), "
            f"stratified={args.train_subset_stratified}, "
            f"subset_mode={'iterative_pairwise' if args.train_subset_stratified else 'random'}"
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer_context_summary = allow_prompt_plus_narrative_context(tokenizer, args)
    model_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name, torch_dtype=model_dtype)
    if args.use_peft:
        model = apply_lora(
            model,
            model_type=getattr(model.config, "model_type", ""),
            rank=args.peft_rank,
            alpha=args.peft_alpha,
            dropout=args.peft_dropout,
            target_modules=args.peft_target_modules,
            task_type_name="SEQ_2_SEQ_LM",
        )
        print("[model] PEFT/LoRA enabled for Flan-T5.")
        if hasattr(model, "print_trainable_parameters"):
            model.print_trainable_parameters()
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        print("[model] Gradient checkpointing enabled.")
    model.to(device)
    model, data_parallel_device_ids = maybe_wrap_data_parallel(model, args, device)
    if args.cache_tokenization:
        print("[data] Flan prompt tokenization cache enabled.", flush=True)

    print("[dataset] building split=train", flush=True)
    train_ds = build_flan_dataset(
        args=args,
        df=train_df,
        tokenizer=tokenizer,
        label_names=label_names,
        label_descriptions=label_descriptions,
        text_col=text_col,
        split_name="train",
    )
    print("[dataset] building split=eval", flush=True)
    val_ds = build_flan_dataset(
        args=args,
        df=val_df,
        tokenizer=tokenizer,
        label_names=label_names,
        label_descriptions=label_descriptions,
        text_col=text_col,
        split_name="eval",
    )
    test_ds = (
        (print("[dataset] building split=test", flush=True) or build_flan_dataset(
            args=args,
            df=test_df,
            tokenizer=tokenizer,
            label_names=label_names,
            label_descriptions=label_descriptions,
            text_col=text_col,
            split_name="test",
        ))
        if args.run_test and not test_df.empty
        else None
    )
    print(
        "[length] "
        f"requested_max_input_length={args.max_length} "
        f"effective_max_input_length={train_ds.max_input_length} "
        f"narrative_max_length={args.narrative_max_length} "
        f"tokenizer_model_max_length={tokenizer.model_max_length}"
    )

    external_grad_accum = max(1, int(args.gradient_accumulation_steps))
    configured_batch = int(args.batch_size)
    if args.auto_batch_size and device.type == "cuda":
        auto_cap = max(1, int(args.auto_batch_size_max))
        raw_micro_batch = find_largest_fitting_batch(
            auto_cap,
            lambda candidate: _can_fit_flan_batch(model, train_ds, candidate, device),
        )
        if raw_micro_batch <= 0:
            raise RuntimeError(f"Unable to fit even batch_size=1 on device {device}.")
        safety_factor = min(1.0, max(0.1, float(args.auto_batch_size_safety_factor)))
        target_micro_batch = max(1, int(raw_micro_batch * safety_factor))
        print(
            f"[batch] auto_batch_size enabled: configured_batch={configured_batch} "
            f"auto_cap={auto_cap} raw_fitting_micro_batch={raw_micro_batch} "
            f"safety_factor={safety_factor:.2f} selected_micro_batch={target_micro_batch} "
            f"effective_batch_size={target_micro_batch * external_grad_accum}"
        )
        micro_batch = target_micro_batch
        auto_grad_accum = 1
    else:
        target_micro_batch = max(1, configured_batch // external_grad_accum)
        if args.auto_batch_size:
            print("[batch] auto_batch_size requested but CUDA is unavailable; using configured batch size.")
        micro_batch, auto_grad_accum = resolve_microbatch_size(
            target_batch=target_micro_batch,
            model=model,
            dataset=train_ds,
            device=device,
        )
    grad_accum = external_grad_accum * auto_grad_accum
    if micro_batch != target_micro_batch:
        print(
            f"[batch] cap={args.batch_size} target_micro_batch={target_micro_batch} "
            f"-> micro_batch={micro_batch} gradient_accumulation_steps={grad_accum}"
        )
    else:
        print(
            f"[batch] cap={args.batch_size} micro_batch={micro_batch} "
            f"gradient_accumulation_steps={grad_accum}"
        )

    loader_gen = torch.Generator().manual_seed(int(args.var_seed))
    sampler_summary = {
        "mode": args.sampler_mode,
        "label_weights": None,
        "num_examples": int(len(train_ds)),
    }
    train_loader_kwargs = {
        "dataset": train_ds,
        "batch_size": micro_batch,
        "num_workers": args.num_workers,
        "collate_fn": train_ds.collate_fn,
    }
    if args.sampler_mode == "positive_boost":
        if isinstance(train_ds, FlanT5NarrativeVectorDataset):
            narrative_weights = build_positive_boost_narrative_weights(train_ds.ground_truth)
            per_example_weights = (
                narrative_weights / np.maximum(
                    train_ds.pair_chunk_counts.reshape(
                        train_ds.num_narratives, train_ds.num_labels
                    ).max(axis=1),
                    1.0,
                )
            )[train_ds.item_to_narrative_index]
        else:
            pair_weights = build_positive_boost_pair_weights(train_ds.ground_truth)
            per_example_weights = (
                pair_weights / np.maximum(train_ds.pair_chunk_counts, 1.0)
            )[train_ds.item_to_pair_index]
        sampler_summary["label_weights"] = build_positive_boost_summary(
            train_ds.ground_truth,
            label_names,
        )
        sampler_summary["sample_weight_min"] = float(np.min(per_example_weights))
        sampler_summary["sample_weight_max"] = float(np.max(per_example_weights))
        train_loader = DataLoader(
            sampler=WeightedRandomSampler(
                weights=torch.as_tensor(per_example_weights, dtype=torch.double),
                num_samples=len(per_example_weights),
                replacement=True,
            ),
            shuffle=False,
            **train_loader_kwargs,
        )
    elif args.sampler_mode == "uniform":
        train_loader = DataLoader(
            shuffle=True,
            generator=loader_gen,
            **train_loader_kwargs,
        )
    else:
        raise ValueError(
            f"Unsupported sampler_mode {args.sampler_mode!r}. "
            "Expected 'uniform' or 'positive_boost'."
        )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
    )

    total_training_steps = optimizer_steps_per_epoch(len(train_loader), grad_accum) * int(args.epochs)
    scheduler = build_lr_scheduler(
        optimizer=optimizer,
        scheduler_type=args.lr_scheduler_type,
        warmup_steps=args.warmup_steps,
        total_training_steps=total_training_steps,
    )

    eval_steps = int(args.eval_steps) if args.eval_steps and int(args.eval_steps) > 0 else None
    logging_steps = int(args.logging_steps) if args.logging_steps and int(args.logging_steps) > 0 else 0
    progress_steps = int(args.progress_steps)
    predict_progress_batches = (
        int(args.predict_progress_batches)
        if args.predict_progress_batches and int(args.predict_progress_batches) > 0
        else 0
    )
    best_eval_auprc = float("-inf")
    best_state_dict = None
    best_val_metrics: dict = {}
    patience_counter = 0
    global_step = 0
    micro_step = 0
    early_stop = False

    model.train()
    train_start = time.time()
    for epoch in range(int(args.epochs)):
        if early_stop:
            break
        epoch_start = time.time()
        print(
            f"[train] epoch={epoch + 1}/{int(args.epochs)} "
            f"batches={len(train_loader)} optimizer_steps_total={total_training_steps}",
            flush=True,
        )
        for batch_idx, batch in enumerate(train_loader, start=1):
            micro_step += 1
            model_batch = {
                k: v.to(device)
                for k, v in batch.items()
                if k not in {"pair_index", "narrative_index"}
            }
            outputs = model(**model_batch)
            batch_loss = scalar_loss(outputs.loss)
            loss = batch_loss / grad_accum
            loss.backward()

            if micro_step % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if logging_steps and global_step % logging_steps == 0:
                    print(
                        f"[train] step={global_step} epoch={epoch + 1} "
                        f"loss={batch_loss.item():.6f}",
                        flush=True,
                    )
                if should_report_progress(global_step, total_training_steps, progress_steps):
                    pct = 100.0 * global_step / max(total_training_steps, 1)
                    print(
                        f"[progress] train_step={global_step}/{total_training_steps} "
                        f"epoch={epoch + 1}/{int(args.epochs)} batch={batch_idx}/{len(train_loader)} "
                        f"complete={pct:.1f}% elapsed={format_duration(time.time() - train_start)} "
                        f"eta={progress_eta(train_start, global_step, total_training_steps)}",
                        flush=True,
                    )

                if eval_steps is not None and global_step % eval_steps == 0:
                    _, val_probs = predict_logits_and_probs(
                        model,
                        val_ds,
                        micro_batch,
                        device,
                        progress_label="eval_intermediate",
                        progress_interval=predict_progress_batches,
                    )
                    auprc_macro = _safe_auprc(val_ds.ground_truth, val_probs, "macro")
                    auprc_micro = _safe_auprc(val_ds.ground_truth, val_probs, "micro")
                    print(
                        f"[eval] step={global_step} "
                        f"eval_auprc_macro={auprc_macro:.6f} "
                        f"eval_auprc_micro={auprc_micro:.6f}",
                        flush=True,
                    )
                    if auprc_macro > best_eval_auprc:
                        best_eval_auprc = auprc_macro
                        best_val_metrics = {
                            "eval_auprc_macro": auprc_macro,
                            "eval_auprc_micro": auprc_micro,
                        }
                        best_state_dict = {
                            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                        }
                        patience_counter = 0
                    else:
                        patience_counter += 1
                        if patience_counter >= int(args.early_stopping_patience):
                            print(f"[early_stop] triggered at step={global_step}", flush=True)
                            early_stop = True
                            break
                    model.train()
        print(
            f"[train] epoch={epoch + 1}/{int(args.epochs)} complete "
            f"elapsed={format_duration(time.time() - epoch_start)}",
            flush=True,
        )

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
    model.eval()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Final validation metrics
    print("[eval] running final validation prediction", flush=True)
    eval_logits_np, eval_probs = predict_logits_and_probs(
        model,
        val_ds,
        micro_batch,
        device,
        progress_label="eval_final",
        progress_interval=predict_progress_batches,
    )
    eval_labels_np = val_ds.ground_truth
    np.save(out_dir / "eval_logits.npy", eval_logits_np)
    np.save(out_dir / "eval_probs.npy", eval_probs)
    np.save(out_dir / "eval_labels.npy", eval_labels_np)

    if best_state_dict is None:
        best_eval_auprc = _safe_auprc(eval_labels_np, eval_probs, "macro")
        best_val_metrics = {
            "eval_auprc_macro": best_eval_auprc,
            "eval_auprc_micro": _safe_auprc(eval_labels_np, eval_probs, "micro"),
        }

    val_tf = compute_threshold_free_metrics(eval_labels_np, eval_probs, label_names)
    val_metrics = {f"eval_{k}": v for k, v in val_tf.items()}

    # Calibration (logits = log-odds; fully compatible with temperature/Platt scaling)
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
    platt_scales = platt_biases = None
    eval_probs_cal = eval_probs

    if args.calibrate:
        method = str(args.calibration_method).lower()
        print(f"[calibration] method={method}", flush=True)
        if method == "temperature":
            temperature, cal_loss = fit_temperature_scaling(
                eval_logits_np, eval_labels_np,
                max_iter=int(args.calibration_max_iter), lr=float(args.calibration_lr),
            )
            eval_probs_cal = logits_to_probs(apply_temperature_scaling(eval_logits_np, temperature))
            calibration_summary.update(
                {"method": method, "temperature": float(temperature), "loss": float(cal_loss)}
            )
        elif method == "temperature_per_label":
            temperatures, cal_loss, per_label_loss = fit_temperature_scaling_per_label(
                eval_logits_np, eval_labels_np,
                max_iter=int(args.calibration_max_iter), lr=float(args.calibration_lr),
            )
            eval_probs_cal = logits_to_probs(
                apply_temperature_scaling_per_label(eval_logits_np, temperatures)
            )
            calibration_summary.update({
                "method": method,
                "temperatures": [float(x) for x in temperatures.tolist()],
                "loss": float(cal_loss),
                "per_label_loss": [float(x) for x in per_label_loss],
                "temperature": None,
            })
        elif method == "platt_per_label":
            platt_scales, platt_biases, cal_loss, per_label_loss = fit_platt_scaling_per_label(
                eval_logits_np, eval_labels_np,
                max_iter=int(args.calibration_max_iter), lr=float(args.calibration_lr),
            )
            eval_probs_cal = logits_to_probs(
                apply_platt_scaling_per_label(eval_logits_np, platt_scales, platt_biases)
            )
            calibration_summary.update({
                "method": method,
                "platt_scales": [float(x) for x in platt_scales.tolist()],
                "platt_biases": [float(x) for x in platt_biases.tolist()],
                "loss": float(cal_loss),
                "per_label_loss": [float(x) for x in per_label_loss],
                "temperature": None,
            })
        else:
            raise ValueError(f"Unsupported calibration method: {args.calibration_method}")

    np.save(out_dir / "eval_probs_cal.npy", eval_probs_cal)
    (out_dir / "calibration.json").write_text(
        json.dumps(calibration_summary, indent=2), encoding="utf-8"
    )

    # Thresholding
    beta = 1.0 if args.threshold_policy.lower() == "per_label_f1" else float(args.threshold_beta)
    threshold_config = ThresholdSelectionConfig(
        objective="f_beta", beta=beta,
        threshold_min=float(args.threshold_min),
        threshold_max=float(args.threshold_max),
        threshold_step=float(args.threshold_grid_step),
    )
    raw_thresholds, _ = select_per_label_thresholds(
        probs=eval_probs,
        labels=eval_labels_np,
        config=threshold_config,
        label_names=label_names,
    )
    thresholds, threshold_metadata = select_per_label_thresholds(
        probs=eval_probs_cal, labels=eval_labels_np,
        config=threshold_config, label_names=label_names,
    )
    eval_threshold_free = compute_threshold_free_metrics(eval_labels_np, eval_probs_cal, label_names)
    eval_thresholded_raw = compute_thresholded_metrics(
        eval_labels_np,
        eval_probs,
        raw_thresholds,
        label_names,
    )
    eval_thresholded = compute_thresholded_metrics(
        eval_labels_np, eval_probs_cal, thresholds, label_names
    )
    val_metrics.update({
        "eval_f1_macro": float(eval_thresholded["f1_macro"]),
        "eval_f1_micro": float(eval_thresholded["f1_micro"]),
    })

    threshold_metadata["policy"] = args.threshold_policy
    threshold_metadata["source_split"] = "eval"
    threshold_metadata["created_at"] = datetime.utcnow().isoformat() + "Z"
    threshold_metadata["thresholds"] = {
        label: float(thresholds[idx]) for idx, label in enumerate(label_names)
    }
    for idx, label in enumerate(label_names):
        entry = threshold_metadata.setdefault("per_label", {}).setdefault(label, {})
        entry["threshold"] = float(thresholds[idx])
        entry["metrics_eval"] = eval_thresholded["per_label"][label]
        entry["prevalence"] = float(np.mean(eval_labels_np[:, idx]))
    (out_dir / "thresholds.json").write_text(
        json.dumps(threshold_metadata, indent=2), encoding="utf-8"
    )

    # PR plots
    label_colors = get_label_colors(label_names) if args.plot_pr else None
    plot_dir = out_dir / args.plot_dir if args.plot_pr else None
    if args.plot_pr and plot_dir is not None:
        plot_dir.mkdir(parents=True, exist_ok=True)
        plot_threshold_curves(
            eval_labels_np, eval_probs_cal, label_names, thresholds,
            plot_dir / "threshold_curves_eval.png", beta=beta,
            threshold_min=float(args.threshold_min), threshold_max=float(args.threshold_max),
            threshold_step=float(args.threshold_grid_step), label_colors=label_colors,
        )
        plot_calibration_curves(
            eval_labels_np, eval_probs_cal, label_names,
            plot_dir / "calibration_eval.png", label_colors=label_colors,
        )
        for idx, label in enumerate(label_names):
            per_lm = eval_thresholded["per_label"][label]
            auprc_label = plot_pr_with_iso_f1(
                label, eval_labels_np[:, idx], eval_probs_cal[:, idx], thresholds[idx],
                plot_dir / f"per_label_pr_{sanitize_label_for_filename(label)}.png",
                beta=beta, operating_point={"precision": per_lm["precision"], "recall": per_lm["recall"]},
                curve_color=label_colors.get(label) if label_colors else None,
            )
            threshold_metadata["per_label"][label]["auprc_eval"] = auprc_label
        (out_dir / "thresholds.json").write_text(
            json.dumps(threshold_metadata, indent=2), encoding="utf-8"
        )

    write_metrics_artifacts(
        out_dir, "metrics_eval",
        {"threshold_free": eval_threshold_free, "thresholded": eval_thresholded},
    )

    # Test set
    test_metrics_summary = None
    test_logits_np = test_probs = test_labels_np = test_probs_cal = None
    test_thresholded_raw = None
    if args.run_test and test_ds is not None:
        print("[test] running final test prediction", flush=True)
        test_logits_np, test_probs = predict_logits_and_probs(
            model,
            test_ds,
            micro_batch,
            device,
            progress_label="test",
            progress_interval=predict_progress_batches,
        )
        test_labels_np = test_ds.ground_truth
        np.save(out_dir / "test_logits.npy", test_logits_np)
        np.save(out_dir / "test_probs.npy", test_probs)
        np.save(out_dir / "test_labels.npy", test_labels_np)

        if args.calibrate:
            method = str(args.calibration_method).lower()
            if method == "temperature":
                test_probs_cal = logits_to_probs(
                    apply_temperature_scaling(test_logits_np, temperature)
                )
            elif method == "temperature_per_label":
                test_probs_cal = logits_to_probs(
                    apply_temperature_scaling_per_label(test_logits_np, temperatures)
                )
            elif method == "platt_per_label":
                test_probs_cal = logits_to_probs(
                    apply_platt_scaling_per_label(test_logits_np, platt_scales, platt_biases)
                )
            else:
                test_probs_cal = test_probs
        else:
            test_probs_cal = test_probs
        np.save(out_dir / "test_probs_cal.npy", test_probs_cal)

        test_threshold_free = compute_threshold_free_metrics(
            test_labels_np, test_probs_cal, label_names
        )
        test_thresholded_raw = compute_thresholded_metrics(
            test_labels_np, test_probs, raw_thresholds, label_names
        )
        test_thresholded = compute_thresholded_metrics(
            test_labels_np, test_probs_cal, thresholds, label_names
        )
        test_metrics_summary = {f"test_{k}": v for k, v in test_threshold_free.items()}
        test_metrics_summary.update({
            "test_f1_macro": float(test_thresholded["f1_macro"]),
            "test_f1_micro": float(test_thresholded["f1_micro"]),
        })
        write_metrics_artifacts(
            out_dir, "metrics_test",
            {"threshold_free": test_threshold_free, "thresholded": test_thresholded},
        )

        if args.plot_pr and plot_dir is not None:
            plot_threshold_curves(
                test_labels_np, test_probs_cal, label_names, thresholds,
                plot_dir / "threshold_curves_test.png", beta=beta,
                threshold_min=float(args.threshold_min), threshold_max=float(args.threshold_max),
                threshold_step=float(args.threshold_grid_step), label_colors=label_colors,
            )
            plot_calibration_curves(
                test_labels_np, test_probs_cal, label_names,
                plot_dir / "calibration_test.png", label_colors=label_colors,
            )
            for idx, label in enumerate(label_names):
                per_lm = test_thresholded["per_label"][label]
                plot_pr_with_iso_f1(
                    label, test_labels_np[:, idx], test_probs_cal[:, idx], thresholds[idx],
                    plot_dir / f"test_per_label_pr_{sanitize_label_for_filename(label)}.png",
                    beta=beta,
                    operating_point={"precision": per_lm["precision"], "recall": per_lm["recall"]},
                    curve_color=label_colors.get(label) if label_colors else None,
                )

    focus_labels = [label for label in DEFAULT_FLAN_HARD_LABELS if label in label_names]
    input_length_df = build_input_length_diagnostics(
        {
            "train": train_ds,
            "eval": val_ds,
            **({"test": test_ds} if test_ds is not None else {}),
        }
    )
    _write_tsv(input_length_df, out_dir / "diagnostics_input_lengths.tsv")

    raw_vs_cal_df = build_probability_view_diagnostics(
        label_names=label_names,
        eval_labels=eval_labels_np,
        eval_probs_raw=eval_probs,
        eval_probs_cal=eval_probs_cal,
        eval_thresholds_raw=raw_thresholds,
        eval_thresholds_cal=thresholds,
        test_labels=test_labels_np,
        test_probs_raw=test_probs,
        test_probs_cal=test_probs_cal,
        focus_labels=focus_labels,
    )
    _write_tsv(raw_vs_cal_df, out_dir / "diagnostics_raw_vs_calibrated.tsv")

    score_separation_df = build_score_separation_diagnostics(
        label_names=label_names,
        labels=test_labels_np,
        probs_raw=test_probs,
        probs_cal=test_probs_cal,
        thresholds_raw=raw_thresholds,
        thresholds_cal=thresholds,
        focus_labels=focus_labels,
    )
    _write_tsv(score_separation_df, out_dir / "diagnostics_score_separation.tsv")

    # Save model + tokenizer
    unwrap_model(model).save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    # Run manifest
    run_manifest = {
        "model_type": (
            "flan_t5_narrative_vector_prompting"
            if args.prompt_mode == "narrative_vector"
            else "flan_t5_per_label_prompting"
        ),
        "finetuning_scope": "lora_adapter" if bool(args.use_peft) else "full_model",
        "use_peft": bool(args.use_peft),
        "peft_rank": int(args.peft_rank),
        "peft_alpha": int(args.peft_alpha),
        "peft_dropout": float(args.peft_dropout),
        "peft_target_modules": list(args.peft_target_modules) if args.peft_target_modules else None,
        "prompt_mode": args.prompt_mode,
        "response_constraint": (
            "fixed_order_binary_vector"
            if args.prompt_mode == "narrative_vector"
            else "yes_no_only"
        ),
        "base_model_name": args.model_name,
        "learning_rate": float(args.learning_rate),
        "weight_decay": float(args.weight_decay),
        "lr_scheduler_type": str(args.lr_scheduler_type),
        "warmup_steps": int(args.warmup_steps),
        "total_training_steps": int(total_training_steps),
        "train_seed": int(args.train_seed),
        "var_seed": int(args.var_seed),
        "train_subset_frac": float(args.train_subset_frac),
        "train_subset_stratified": bool(args.train_subset_stratified),
        "train_subset_mode": "iterative_pairwise" if args.train_subset_stratified else "random",
        "train_subset_size": int(train_subset_size),
        "label_names": label_names,
        "label_descriptions": label_descriptions,
        "label_texts": train_ds.label_texts,
        "text_column": text_col,
        "requested_max_input_length": int(args.max_length),
        "max_input_length": int(train_ds.max_input_length),
        "narrative_max_length": (
            int(args.narrative_max_length) if args.narrative_max_length is not None else None
        ),
        "tokenizer_context_summary": tokenizer_context_summary,
        "prompt_overhead_tokens_by_label": train_ds.prompt_overhead_tokens_by_label,
        "prompt_variant": args.prompt_variant,
        "include_label_name": bool(args.include_label_name),
        "prompt_template": train_ds.prompt_template_rendered,
        "prompt_text_column": args.prompt_text_col,
        "prompt_text_max_length": (
            int(args.prompt_text_max_length) if args.prompt_text_max_length is not None else None
        ),
        "chunk_long_narratives": bool(args.chunk_long_narratives),
        "chunk_stride_tokens": (
            int(args.chunk_stride_tokens) if args.chunk_stride_tokens is not None else None
        ),
        "max_chunks_per_pair": int(args.max_chunks_per_pair),
        "sampler_mode": args.sampler_mode,
        "sampler_summary": sampler_summary,
        "cache_tokenization": bool(args.cache_tokenization),
        "split_chunking_summary": {
            "train": train_ds.chunking_summary,
            "eval": val_ds.chunking_summary,
            "test": test_ds.chunking_summary if test_ds is not None else None,
        },
        "yes_token_id": int(val_ds.yes_token_id),
        "no_token_id": int(val_ds.no_token_id),
        "gradient_checkpointing": bool(args.gradient_checkpointing),
        "data_parallel_gpus_requested": int(args.data_parallel_gpus),
        "data_parallel_gpus_visible": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "data_parallel_device_ids": [int(idx) for idx in data_parallel_device_ids],
        "batch_size_cap": int(args.batch_size),
        "target_micro_batch_size": int(target_micro_batch),
        "micro_batch_size": int(micro_batch),
        "external_gradient_accumulation_steps": int(external_grad_accum),
        "auto_gradient_accumulation_steps": int(auto_grad_accum),
        "gradient_accumulation_steps": int(grad_accum),
        "auto_batch_size": bool(args.auto_batch_size),
        "auto_batch_size_max": int(args.auto_batch_size_max),
        "auto_batch_size_safety_factor": float(args.auto_batch_size_safety_factor),
        "eval_steps": int(args.eval_steps),
        "deterministic_algorithms": bool(args.deterministic_algorithms),
        "allow_tf32": bool(args.allow_tf32),
        "matmul_precision": str(args.matmul_precision),
        "progress_steps": int(args.progress_steps),
        "predict_progress_batches": int(args.predict_progress_batches),
        "progress_interval_narratives": int(args.progress_interval_narratives),
        "best_eval_auprc_macro": float(best_eval_auprc),
        "best_eval_metrics": best_val_metrics,
        "diagnostics_files": {
            "input_lengths_tsv": str((out_dir / "diagnostics_input_lengths.tsv").resolve()),
            "raw_vs_calibrated_tsv": str((out_dir / "diagnostics_raw_vs_calibrated.tsv").resolve()),
            "score_separation_tsv": str((out_dir / "diagnostics_score_separation.tsv").resolve()),
        },
        "git_hash": get_git_hash(),
        "created_at": datetime.utcnow().isoformat() + "Z",
    }
    (out_dir / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2), encoding="utf-8"
    )

    save_metrics_file(
        output_dir=out_dir,
        label_names=label_names,
        val_metrics=val_metrics,
        test_metrics=test_metrics_summary,
    )

    print(f"[done] eval_auprc_macro={val_metrics.get('eval_auprc_macro', float('nan')):.4f}")
    if test_metrics_summary:
        print(f"[done] test_auprc_macro={test_metrics_summary.get('test_auprc_macro', float('nan')):.4f}")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fine-tune Flan-T5 for multilabel classification via narrative-level prompting."
    )
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--text_col", type=str, default=None)
    parser.add_argument("--label_columns", nargs="*", default=None)
    parser.add_argument("--label_description_path", type=str, default=None)
    parser.add_argument(
        "--prompt_mode",
        type=str,
        default="narrative_vector",
        choices=["per_label", "narrative_vector"],
        help=(
            "FLAN prompting strategy. 'per_label' creates one yes/no prompt per "
            "narrative-label pair; 'narrative_vector' creates one prompt per "
            "narrative and predicts a fixed-order binary label vector."
        ),
    )
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument(
        "--narrative_max_length",
        type=int,
        default=None,
        help=(
            "Optional narrative-only token budget. When set, the encoder input "
            "length is computed as prompt overhead plus this narrative budget."
        ),
    )
    parser.add_argument(
        "--prompt_variant",
        type=str,
        default=DEFAULT_FLAN_PROMPT_VARIANT,
        choices=[
            "legacy",
            "compact_definition",
            "compact_label_definition",
            "narrative_vector",
            "narrative_vector_yes_no",
        ],
    )
    parser.add_argument(
        "--include_label_name",
        dest="include_label_name",
        action="store_true",
    )
    parser.add_argument(
        "--exclude_label_name",
        dest="include_label_name",
        action="store_false",
    )
    parser.set_defaults(include_label_name=True)
    parser.add_argument("--chunk_long_narratives", action="store_true")
    parser.add_argument("--chunk_stride_tokens", type=int, default=None)
    parser.add_argument("--max_chunks_per_pair", type=int, default=8)
    parser.add_argument(
        "--prompt_text_col",
        type=str,
        default=None,
        help=(
            "Optional column containing fully rendered Flan narrative-vector prompts. "
            "When set, the trainer uses this text directly as encoder input."
        ),
    )
    parser.add_argument(
        "--prompt_text_max_length",
        type=int,
        default=None,
        help="Maximum encoder length for --prompt_text_col inputs; defaults to --max_length.",
    )
    parser.add_argument(
        "--sampler_mode",
        type=str,
        default="uniform",
        choices=["uniform", "positive_boost"],
    )
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument(
        "--lr_scheduler_type",
        type=str,
        default="linear",
        choices=SUPPORTED_LR_SCHEDULERS,
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument(
        "--auto_batch_size",
        action="store_true",
        help="Probe the current Flan-T5 model/GPU and use the largest fitting micro-batch size.",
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
        help="Fraction of the largest probed fitting micro-batch to use for runtime headroom.",
    )
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument(
        "--data_parallel_gpus",
        type=int,
        default=1,
        help=(
            "Use torch.nn.DataParallel across this many visible CUDA devices. "
            "Nextflow/Slurm must request the same number of GPUs."
        ),
    )
    parser.add_argument(
        "--cache_tokenization",
        dest="cache_tokenization",
        action="store_true",
        help="Pre-tokenize rendered Flan prompts once at dataset construction.",
    )
    parser.add_argument(
        "--no_cache_tokenization",
        dest="cache_tokenization",
        action="store_false",
        help="Tokenize rendered Flan prompts in the collate function.",
    )
    parser.set_defaults(cache_tokenization=True)
    parser.add_argument("--use_peft", action="store_true", help="Enable LoRA/PEFT on the seq2seq model.")
    parser.add_argument("--peft_rank", type=int, default=8)
    parser.add_argument("--peft_alpha", type=int, default=16)
    parser.add_argument("--peft_dropout", type=float, default=0.05)
    parser.add_argument("--peft_target_modules", nargs="*", default=None)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--warmup_steps", type=int, default=0)
    parser.add_argument("--logging_steps", type=int, default=50)
    parser.add_argument("--eval_steps", type=int, default=50)
    parser.add_argument(
        "--progress_steps",
        type=int,
        default=25,
        help="Optimizer-step interval for progress/ETA logs. Set 0 to disable.",
    )
    parser.add_argument(
        "--predict_progress_batches",
        type=int,
        default=25,
        help="Prediction batch interval for progress/ETA logs. Set 0 to disable.",
    )
    parser.add_argument(
        "--progress_interval_narratives",
        type=int,
        default=500,
        help="Narrative interval for dataset-construction progress logs. Set 0 to disable.",
    )
    parser.add_argument("--early_stopping_patience", type=int, default=3)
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
    parser.add_argument("--val_fraction", type=float, default=0.1)
    parser.add_argument("--test_fraction", type=float, default=0.1)
    parser.add_argument("--train_subset_frac", type=float, default=1.0)
    parser.add_argument(
        "--train_subset_stratified",
        action="store_true",
        help="If set, select the train subset with iterative-pairwise stratification.",
    )
    parser.add_argument("--output_dir", type=str, default="checkpoints")
    parser.add_argument("--logging_dir", type=str, default="runs")  # accepted but unused
    parser.add_argument("--run_test", action="store_true")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--calibration_method", type=str, default="platt_per_label")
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
