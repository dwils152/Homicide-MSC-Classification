#!/usr/bin/env python3
import argparse
import gc
import json
import logging
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
import shap
import torch
import transformers
from torch.nn import Sigmoid
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from cdc_reports.utils.shap_utils import (
    accumulate_feature_stats,
    collect_unique_positions,
    compute_thresholds,
    feature_stats_to_df,
    get_top_spans,
    merge_token_sequences,
    sample_prediction_buckets,
    binarize_predictions
)

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Constants
LABELS = [
    "RandomViolence_c", "Brawl_c", "DrugInvolvement_c", "Argument_c",
    "IntimatePartnerViolence_c", "DeathAbuse_c", "SubstanceAbuseOther_c",
    "PrecipitatedbyOtherCrime_c",
]
MAX_LEN = 512

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


# --- Strict validation for non-empty text column ---
def assert_no_empty_text(df: pd.DataFrame, text_col: str, id_col: str, split_name: str) -> None:
    """Raise an error if `text_col` contains NaN/None or empty/whitespace-only strings.

    This is intentionally strict because SHAP/tokenizers require valid strings and
    empty narratives typically indicate an upstream data issue.
    """
    if text_col not in df.columns:
        raise KeyError(f"Missing required text column '{text_col}' in split '{split_name}'.")
    if id_col not in df.columns:
        raise KeyError(f"Missing required id column '{id_col}' in split '{split_name}'.")

    s = df[text_col]
    empty_mask = s.isna() | s.astype(str).str.strip().eq("")
    if empty_mask.any():
        n_bad = int(empty_mask.sum())
        examples = (
            df.loc[empty_mask, [id_col, text_col]]
              .head(20)
              .to_dict(orient="records")
        )
        raise ValueError(
            f"Found {n_bad} rows with missing/empty '{text_col}' in split '{split_name}'. "
            f"Examples (up to 20): {examples}"
        )


class ShapModelWrapper:
    def __init__(self, model, tokenizer, device, max_length, explain_logits=True, infer_batch_size: int = 8):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_length = max_length
        self.infer_batch_size = int(infer_batch_size)
        self.explain_logits = explain_logits
        self.model.to(self.device)
        self.model.eval()
        self.sigmoid = Sigmoid()

    def __call__(self, texts: Union[List[str], np.ndarray], as_logits: Optional[bool] = None) -> np.ndarray:
        # SHAP may pass numpy arrays; normalize to python list
        if isinstance(texts, np.ndarray):
            texts = texts.tolist()

        if texts is None:
            return np.zeros((0, 0), dtype=float)

        use_logits = self.explain_logits if as_logits is None else bool(as_logits)

        # Ensure list of strings
        clean_texts = [str(t) if t is not None else (self.tokenizer.pad_token or "") for t in texts]
        if len(clean_texts) == 0:
            return np.zeros((0, getattr(self.model.config, "num_labels", 0)), dtype=float)

        outputs_np: List[np.ndarray] = []

        # Batch to avoid CUDA OOM (especially for full eval/test splits)
        bs = max(1, int(self.infer_batch_size))
        with torch.inference_mode():
            for start in range(0, len(clean_texts), bs):
                batch_texts = clean_texts[start:start + bs]
                inputs = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                inputs = inputs.to(self.device)

                logits = self.model(**inputs).logits
                if use_logits:
                    batch_out = logits
                else:
                    batch_out = self.sigmoid(logits)

                outputs_np.append(batch_out.detach().cpu().numpy())

                # Proactively drop references to large tensors
                del inputs, logits, batch_out

        return np.concatenate(outputs_np, axis=0)


# Helper to robustly extract per-token SHAP values for a single example and label
def _get_token_shap_vector(expl, i: int, label_idx: int, n_labels: int) -> np.ndarray:
    """Return per-token SHAP values for a single example and a single label.

    SHAP's return shapes vary by version/model:
      - ndarray (n_examples, n_tokens, n_labels)
      - object-array (n_examples,) where each entry is (n_tokens, n_labels)
      - list of Explanation objects (one per label)

    This helper normalizes those cases into a 1D float array of length n_tokens.
    """
    # Case: SHAP returned one Explanation per output
    if isinstance(expl, (list, tuple)) and len(expl) > 0 and hasattr(expl[0], "values"):
        return _get_token_shap_vector(expl[label_idx], i, 0, 1)

    values = getattr(expl, "values", expl)

    # Case: dense numeric array
    if isinstance(values, np.ndarray) and values.dtype != object:
        if values.ndim == 3:
            return np.asarray(values[i, :, label_idx], dtype=float)
        if values.ndim == 2:
            # Common for a single example: (n_tokens, n_labels) or (n_labels, n_tokens)
            if values.shape[1] == n_labels:
                return np.asarray(values[:, label_idx], dtype=float)
            if values.shape[0] == n_labels:
                return np.asarray(values[label_idx, :], dtype=float)
            # Fallback: treat as (n_examples, n_tokens)
            if label_idx != 0:
                raise ValueError(f"SHAP values appear single-output (ndim=2, shape={values.shape}); cannot index label {label_idx}.")
            return np.asarray(values[i, :], dtype=float)
        if values.ndim == 1:
            # Single-output token vector
            if label_idx != 0 and n_labels > 1:
                raise ValueError("SHAP returned 1D values for a multi-label model; cannot select per-label values.")
            return np.asarray(values, dtype=float)

    # Case: object array/list-of-arrays per example
    try:
        vi = values[i]
    except Exception as e:
        raise ValueError(f"Unsupported SHAP values container type: {type(values)}") from e

    vi = np.asarray(vi)
    if vi.ndim == 2:
        if vi.shape[1] == n_labels:
            return np.asarray(vi[:, label_idx], dtype=float)
        if vi.shape[0] == n_labels:
            return np.asarray(vi[label_idx, :], dtype=float)

    if vi.ndim == 1:
        if label_idx != 0 and n_labels > 1:
            raise ValueError("Per-example SHAP values are 1D for a multi-label model; cannot select per-label values.")
        return np.asarray(vi, dtype=float)

    raise ValueError(f"Unsupported per-example SHAP values shape: {vi.shape}")


def _coerce_token_sequence(tokens_like) -> List[str]:
    """Normalize a SHAP token container into a list of strings."""
    tokens = tokens_like
    if isinstance(tokens, np.ndarray):
        tokens = tokens.tolist()
    if isinstance(tokens, str):
        return [tokens]
    elif hasattr(tokens, "tolist") and not isinstance(tokens, list):
        try:
            tokens = tokens.tolist()
        except Exception:
            pass
    if not isinstance(tokens, list):
        tokens = list(tokens)
    return [str(t) for t in tokens]


def _create_text_plot(tokens: Sequence[str], token_shap: Sequence[float], base_value: float,
                      label: str, explain_logits: bool):
    """Create a SHAP text visualization, falling back to force_plot on failure."""
    tokens_list = list(tokens)
    shap_vector = np.asarray(token_shap, dtype=float)
    data_arr = np.asarray(tokens_list, dtype=object)
    try:
        explanation = shap.Explanation(
            values=shap_vector,
            base_values=np.asarray([base_value], dtype=float),
            data=data_arr,
            feature_names=data_arr,
            output_names=[label],
        )
        try:
            return shap.plots.text(explanation, display=False)
        except TypeError:
            return shap.plots.text(explanation)
    except Exception as err:
        logger.warning(
            "Failed to build SHAP text plot for label %s; attempting force plot fallback: %s",
            label,
            err,
        )
    try:
        return shap.force_plot(
            base_value,
            shap_vector,
            tokens_list,
            link="logit" if explain_logits else "identity",
        )
    except Exception as fallback_err:
        logger.warning(
            "Force plot fallback failed for label %s: %s",
            label,
            fallback_err,
        )
        return None


# JSON helper for serializing non-standard objects
def _json_default(obj):
    """JSON serializer for objects not serializable by default json code."""
    # pathlib
    if isinstance(obj, Path):
        return str(obj)
    # numpy scalars/arrays
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    # torch
    if isinstance(obj, torch.device):
        return str(obj)
    if torch.is_tensor(obj):
        return obj.detach().cpu().tolist()
    # fallback
    return str(obj)

# Helper to coerce potentially ragged SHAP outputs into something np.savez can persist
def _to_np_saveable(x):
    """Convert x to a numpy array suitable for np.savez.

    SHAP may return ragged containers (e.g., list/object-array of per-example matrices).
    We store those as 1D object arrays so they can be pickled inside the NPZ.
    """
    if x is None:
        return None
    if isinstance(x, np.ndarray):
        return x
    try:
        return np.asarray(x)
    except Exception:
        return np.array(x, dtype=object)


def _get_base_value(expl, i: int, label_idx: int, n_labels: int) -> float:
    """Best-effort extraction of the base value for a sample/label from a SHAP explanation."""
    base_values = getattr(expl, "base_values", None)
    if base_values is None:
        return 0.0

    base_arr = np.asarray(base_values)
    if base_arr.ndim == 0:
        return float(base_arr)

    if base_arr.ndim == 1:
        if base_arr.shape[0] == n_labels:
            return float(base_arr[label_idx])
        if i < base_arr.shape[0]:
            return float(base_arr[i])
        return float(base_arr[0])

    if base_arr.ndim >= 2:
        sample_idx = min(i, base_arr.shape[0] - 1)
        label_index = min(label_idx, base_arr.shape[1] - 1)
        return float(base_arr[sample_idx, label_index])

    return float(base_arr.reshape(-1)[0])


def plot_shap_summaries(token_summary_df: pd.DataFrame, phrase_summary_df: pd.DataFrame,
                        out_dir: Path, tokens_top_k: int, phrases_top_k: int) -> None:
    """Generate matplotlib plots for top tokens and phrases per label."""
    import matplotlib.pyplot as plt

    plots_dir = out_dir / "plots"
    plots_dir.mkdir(exist_ok=True)

    def _plot_group(df: pd.DataFrame, value_col: str, text_col: str, top_k: int, prefix: str):
        for label in LABELS:
            label_df = df[df["label"] == label].nlargest(top_k, value_col)
            if label_df.empty:
                continue

            plot_df = label_df.iloc[::-1]  # display highest at top for horizontal bars
            y_positions = np.arange(len(plot_df))
            fig_height = max(3.8, 0.46 * len(plot_df) + 0.4)
            fig, ax = plt.subplots(figsize=(10, fig_height))
            ax.barh(y_positions, plot_df[value_col], height=0.68, color="steelblue")
            ax.set_yticks(y_positions)
            ax.set_yticklabels(plot_df[text_col])
            ax.set_xlabel(value_col.replace("_", " ").title())
            ax.set_ylabel(text_col.replace("_", " ").title())
            ax.set_title(f"{label} - Top {min(top_k, len(plot_df))} {prefix}")
            ax.tick_params(axis="y", pad=6)
            ax.margins(y=0.06)
            ax.grid(axis="x", linestyle="--", alpha=0.3)
            fig.tight_layout()
            safe_label = label.replace("/", "_")
            fig.savefig(plots_dir / f"{safe_label}_top_{prefix}.png", dpi=200)
            plt.close(fig)

    if token_summary_df is not None and not token_summary_df.empty:
        _plot_group(token_summary_df, "mean_abs_shap", "token_or_word", tokens_top_k, "tokens")
    else:
        logger.warning("No token summary data available for plotting.")

    if phrase_summary_df is not None and not phrase_summary_df.empty:
        _plot_group(phrase_summary_df, "mean_abs_shap_sum", "phrase", phrases_top_k, "phrases")
    else:
        logger.warning("No phrase summary data available for plotting.")


def save_force_plot_html(html_path: Path, force_plot, title: str, narrative: str) -> None:
    """Persist a SHAP visualization to HTML via shap.save_html (title/narrative unused)."""
    if force_plot is None:
        raise ValueError("Cannot save an empty SHAP visualization.")
    shap.save_html(str(html_path), force_plot)


def _export_single_force_plot(
    explanation,
    explanation_pos: int,
    label_idx: int,
    label: str,
    example_id: str,
    narrative: str,
    html_path: Path,
    explain_logits: bool,
    log_context: str,
) -> bool:
    """Save one HTML force/text plot for a selected example-label pair."""
    tokens = _coerce_token_sequence(explanation.data[explanation_pos])
    if not tokens:
        logger.warning("Empty token sequence for %s; skipping.", log_context)
        return False

    token_shap = _get_token_shap_vector(explanation, explanation_pos, label_idx, len(LABELS))
    if len(token_shap) != len(tokens):
        logger.warning(
            "Token / SHAP length mismatch for %s (tokens=%d, shap=%d). Skipping.",
            log_context,
            len(tokens),
            len(token_shap),
        )
        return False

    base_value = _get_base_value(explanation, explanation_pos, label_idx, len(LABELS))
    try:
        force_plot = _create_text_plot(tokens, token_shap, base_value, label, explain_logits)
        if force_plot is None:
            return False
        title = f"Example {example_id} | {label}"
        save_force_plot_html(html_path, force_plot, title=title, narrative=narrative)
        return True
    except Exception as err:
        logger.warning("Failed to save force plot for %s: %s", log_context, err)
        return False


def _explain_selected_rows(
    explainer,
    df: pd.DataFrame,
    selected_positions: Sequence[int],
    text_col: str,
    id_col: str,
    desc: str,
):
    """Run SHAP once on a deduplicated subset of dataframe rows."""
    if not selected_positions:
        return None, [], []

    subset_df = df.iloc[list(selected_positions)]
    assert_no_empty_text(subset_df, text_col, id_col, desc)
    subset_texts = subset_df[text_col].tolist()
    subset_ids = subset_df[id_col].astype(str).tolist()

    logger.info("Running SHAP on %d %s examples...", len(subset_texts), desc)
    explanation = explainer(tqdm(subset_texts, desc=f"SHAP {desc}"))
    return explanation, subset_ids, subset_texts

def generate_force_plots(
    explanation,
    explained_ids: Sequence[str],
    explained_texts: Sequence[str],
    out_dir: Path,
    explain_logits: bool,
    max_examples: int,
) -> None:
    """Create SHAP force-plot HTML files for a subset of the explained examples."""
    if max_examples is None or max_examples <= 0:
        logger.info("Skipping global force plots (force_plot_examples <= 0).")
        return

    total = min(max_examples, len(explained_ids))
    if total == 0:
        logger.info("No examples available for force plots.")
        return

    html_dir = out_dir / "force_plots"
    html_dir.mkdir(exist_ok=True)
    logger.info(f"Saving SHAP force plots for {total} examples (per label)...")
    for idx in tqdm(range(total), desc="Force plots"):
        for label_idx, label in enumerate(LABELS):
            html_path = html_dir / f"example_{explained_ids[idx]}_{label}.html"
            narrative = explained_texts[idx] if idx < len(explained_texts) else ""
            _export_single_force_plot(
                explanation,
                idx,
                label_idx,
                label,
                explained_ids[idx],
                narrative,
                html_path,
                explain_logits,
                log_context=f"example {explained_ids[idx]} label {label}",
            )


def generate_stratified_force_plots_from_selection(
    explanation,
    row_to_expl_idx: Dict[int, int],
    per_bucket_selection: Dict[str, Dict[str, List[int]]],
    test_df: pd.DataFrame,
    explained_ids: Sequence[str],
    explained_texts: Sequence[str],
    out_dir: Path,
    explain_logits: bool,
    subdir_name: str,
) -> None:
    """Export SHAP force plots using a precomputed stratified selection and explanation."""
    if explanation is None or not per_bucket_selection:
        logger.info("No stratified SHAP explanation available; skipping export.")
        return

    manifest_records: List[Dict[str, Union[str, int]]] = []
    label_to_idx = {label: idx for idx, label in enumerate(LABELS)}
    strat_dir = out_dir / subdir_name
    strat_dir.mkdir(exist_ok=True)

    for label, bucket_map in per_bucket_selection.items():
        label_idx = label_to_idx[label]
        label_dir = strat_dir / label
        for bucket, sampled_positions in bucket_map.items():
            if not sampled_positions:
                continue
            bucket_dir = label_dir / bucket
            bucket_dir.mkdir(parents=True, exist_ok=True)
            for row_pos in sampled_positions:
                strat_pos = row_to_expl_idx[row_pos]
                example_id = explained_ids[strat_pos] if strat_pos < len(explained_ids) else "unknown"
                narrative = explained_texts[strat_pos] if strat_pos < len(explained_texts) else ""
                html_path = bucket_dir / f"example_{example_id}.html"
                saved = _export_single_force_plot(
                    explanation,
                    strat_pos,
                    label_idx,
                    label,
                    example_id,
                    narrative,
                    html_path,
                    explain_logits,
                    log_context=f"stratified row_pos={row_pos} label={label} bucket={bucket}",
                )
                if saved:
                    manifest_records.append(
                        {
                            "label": label,
                            "bucket": bucket,
                            "row_pos": int(row_pos),
                            "strat_pos": int(strat_pos),
                            "df_index": test_df.index[row_pos],
                            "example_id": example_id,
                        }
                    )

    if manifest_records:
        manifest_df = pd.DataFrame(manifest_records)
        manifest_df.to_csv(strat_dir / "selection.tsv", sep="\t", index=False)
        logger.info(
            "Saved stratified force plots and manifest for %d selections under %s",
            len(manifest_records),
            strat_dir,
        )
    else:
        logger.info("No valid stratified force plots were generated after filtering; nothing saved.")


def generate_rare_label_force_plots_from_selection(
    explanation,
    row_to_expl_idx: Dict[int, int],
    per_bucket_selection: Dict[str, Dict[str, List[int]]],
    explained_ids: Sequence[str],
    explained_texts: Sequence[str],
    out_dir: Path,
    explain_logits: bool,
) -> None:
    """Export rare-label TP/FP/FN force plots from a precomputed explanation."""
    if explanation is None or not per_bucket_selection:
        logger.info("No rare-label SHAP explanation available; skipping rare-label HTML export.")
        return

    html_dir = out_dir / "rare_label_analysis" / "html"
    html_dir.mkdir(parents=True, exist_ok=True)
    label_to_idx = {label: idx for idx, label in enumerate(LABELS)}
    saved_count = 0

    for label, bucket_map in per_bucket_selection.items():
        label_idx = label_to_idx[label]
        for bucket, sampled_positions in bucket_map.items():
            for row_pos in sampled_positions:
                rare_pos = row_to_expl_idx[row_pos]
                example_id = explained_ids[rare_pos] if rare_pos < len(explained_ids) else "unknown"
                narrative = explained_texts[rare_pos] if rare_pos < len(explained_texts) else ""
                html_path = html_dir / f"example_{example_id}_{label}_{bucket}.html"
                saved = _export_single_force_plot(
                    explanation,
                    rare_pos,
                    label_idx,
                    label,
                    example_id,
                    narrative,
                    html_path,
                    explain_logits,
                    log_context=f"rare-label row_pos={row_pos} label={label} bucket={bucket}",
                )
                if saved:
                    saved_count += 1

    if saved_count:
        logger.info("Saved %d rare-label SHAP HTML files under %s", saved_count, html_dir)
    else:
        logger.info("No valid rare-label SHAP HTML files were generated after filtering.")

def main():
    parser = argparse.ArgumentParser(description="Compute SHAP explanations for a multi-label transformer model.")
    # Paths
    parser.add_argument("--model_dir", type=Path, required=True)
    parser.add_argument("--data_path", type=Path, required=True)
    parser.add_argument("--splits_path", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)

    # Data columns
    parser.add_argument("--text_col", type=str, default="NarrativeConcat")
    parser.add_argument("--id_col", type=str, default="IncidentID")

    # Sampling
    parser.add_argument("--explain_split", type=str, default="test", choices=["train", "eval", "test"])
    parser.add_argument("--background_split", type=str, default="train", choices=["train", "eval"])
    parser.add_argument("--background_size", type=int, default=200)
    parser.add_argument("--per_label_pos", type=int, default=50)
    parser.add_argument("--per_label_neg", type=int, default=0)
    parser.add_argument("--max_total_examples", type=int, default=500)
    
    # Rare labels
    parser.add_argument("--rare_prevalence", type=float, default=0.01)
    parser.add_argument("--rare_min_positives", type=int, default=50)
    parser.add_argument("--rare_k_each", type=int, default=25)

    # Thresholding
    parser.add_argument("--threshold_policy", type=str, default="eval_opt_per_label",
                        choices=["fixed_0p5", "eval_opt_per_label", "eval_opt_global"])
    parser.add_argument("--threshold_grid_step", type=float, default=0.01)

    # SHAP & Summarization
    parser.add_argument("--phrase_max_len", type=int, default=5)
    parser.add_argument("--spans_per_example", type=int, default=5)
    parser.add_argument("--top_k_tokens", type=int, default=100)
    parser.add_argument("--top_k_phrases", type=int, default=100)
    parser.add_argument("--force_plot_examples", type=int, default=25,
                        help="Number of explained examples to export as SHAP force plots per label (0 disables).")
    parser.add_argument("--explain_logits", dest="explain_logits", action="store_true", default=True,
                        help="Explain raw logits (default).")
    parser.add_argument("--explain_probs", dest="explain_logits", action="store_false",
                        help="Explain sigmoid probabilities instead of logits.")
    parser.add_argument("--stratified_force_plots", action="store_true", default=False,
                        help="Generate TP/TN/FP/FN-stratified SHAP force plots for the test split.")
    parser.add_argument("--stratified_force_k_each", type=int, default=10,
                        help="Maximum number of examples to sample per TP/TN/FP/FN bucket when stratified force plots are enabled.")
    parser.add_argument("--stratified_force_outdir", type=str, default="stratified_force_plots",
                        help="Subdirectory name (under out_dir) to store stratified force plot exports.")
    parser.add_argument("--skip_raw_shap_save", dest="save_raw_shap", action="store_false",
                        help="Skip saving the full raw SHAP arrays to reduce disk usage and serialization cost.")

    # General
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--infer_batch_size", type=int, default=8, help="Batch size for model forward passes (thresholding/rare-label analysis and SHAP calls). Reduce if you hit CUDA OOM.")
    parser.set_defaults(save_raw_shap=True)
    
    args = parser.parse_args()
    
    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device(args.device)
    import matplotlib
    matplotlib.use('Agg')
    logger.info(f"Using device: {device}")

    # --- 1. Load Data & Splits ---
    logger.info("Loading data and splits...")
    df = pd.read_csv(args.data_path)
    splits_df = pd.read_csv(args.splits_path, sep='\t', dtype={args.id_col: str})
    df[args.id_col] = df[args.id_col].astype(str)
    
    # Keep only relevant columns from splits file and merge
    splits_df = splits_df[[args.id_col, 'split']]
    merged_df = pd.merge(df, splits_df, on=args.id_col, how="inner")
    
    data = {
        "train": merged_df[merged_df["split"] == "train"],
        "eval": merged_df[merged_df["split"].isin(["eval", "val"])],
        "test": merged_df[merged_df["split"] == "test"],
    }
    logger.info(f"Data sizes: Train={len(data['train'])}, Eval={len(data['eval'])}, Test={len(data['test'])}")

    # Fail fast if narratives are missing/empty (data quality guardrail)
    for split_name, split_df in data.items():
        assert_no_empty_text(split_df, args.text_col, args.id_col, split_name)

    # --- 2. Load Model & Tokenizer ---
    logger.info(f"Loading model from {args.model_dir}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    model_wrapper = ShapModelWrapper(model, tokenizer, device, MAX_LEN, args.explain_logits, infer_batch_size=args.infer_batch_size)

    # --- 3. Sampling ---
    logger.info("Sampling background and explanation sets...")
    background_df = data[args.background_split].sample(n=min(args.background_size, len(data[args.background_split])), random_state=args.seed)
    
    explain_df_full = data[args.explain_split]
    
    # Stratified sampling for explanation set
    indices_to_explain = set()
    per_label_sampling: Dict[str, Dict[str, Union[int, List[int]]]] = {}
    for label in LABELS:
        pos_indices = explain_df_full[explain_df_full[label] == 1].index.tolist()
        neg_indices = explain_df_full[explain_df_full[label] == 0].index.tolist()
        
        sampled_pos = random.sample(pos_indices, min(len(pos_indices), args.per_label_pos)) if pos_indices else []
        sampled_neg = random.sample(neg_indices, min(len(neg_indices), args.per_label_neg)) if neg_indices else []
        
        indices_to_explain.update(sampled_pos)
        indices_to_explain.update(sampled_neg)
        per_label_sampling[label] = {
            "pos_avail": len(pos_indices),
            "neg_avail": len(neg_indices),
            "pos_selected": sampled_pos,
            "neg_selected": sampled_neg,
        }

    indices_list = list(indices_to_explain)
    pre_cap_size = len(indices_list)
    if args.max_total_examples is not None and pre_cap_size > args.max_total_examples:
        capped_indices = random.sample(indices_list, args.max_total_examples)
    else:
        capped_indices = indices_list
    post_cap_size = len(capped_indices)
    explain_df = explain_df_full.loc[capped_indices]

    final_index_set = set(explain_df.index.tolist())
    per_label_sampling_stats: Dict[str, Dict[str, int]] = {}
    logger.info(
        "Global SHAP cohort sampling: pre_cap=%d, post_cap=%d, final=%d (explain_split=%s, per_label_pos=%d, per_label_neg=%d)",
        pre_cap_size,
        post_cap_size,
        len(explain_df),
        args.explain_split,
        args.per_label_pos,
        args.per_label_neg,
    )
    for label, info in per_label_sampling.items():
        pos_selected = info["pos_selected"]
        neg_selected = info["neg_selected"]
        pos_final = sum(1 for idx in pos_selected if idx in final_index_set)
        neg_final = sum(1 for idx in neg_selected if idx in final_index_set)
        logger.info(
            "Cohort sampling [%s]: pos_avail=%d pos_samp=%d | neg_avail=%d neg_samp=%d",
            label,
            info["pos_avail"],
            pos_final,
            info["neg_avail"],
            neg_final,
        )
        per_label_sampling_stats[label] = {
            "pos_available": int(info["pos_avail"]),
            "neg_available": int(info["neg_avail"]),
            "pos_sampled": int(pos_final),
            "neg_sampled": int(neg_final),
        }

    global_sampling_details = {
        "pre_cap": int(pre_cap_size),
        "post_cap": int(post_cap_size),
        "final": int(len(explain_df)),
        "per_label": per_label_sampling_stats,
    }

    background_ids = background_df[args.id_col].astype(str).tolist()
    explained_texts = explain_df[args.text_col].tolist()
    explained_ids = explain_df[args.id_col].astype(str).tolist()
    explained_labels_true = explain_df[LABELS].values

    logger.info(f"Background set size: {len(background_ids)}")
    logger.info(f"Explanation set size: {len(explained_texts)}")

    # --- 4. SHAP Explanation ---
    logger.info("Initializing SHAP explainer...")
    masker = shap.maskers.Text(tokenizer, mask_token=tokenizer.mask_token)
    explainer = shap.Explainer(model_wrapper, masker, algorithm="partition", output_names=LABELS)
    
    logger.info(f"Running SHAP on {len(explained_texts)} examples...")
    start_time = time.time()
    # NOTE: For shap.maskers.Text, the background is handled by the masker itself (mask token).
    # Passing `background_texts` as a second positional arg causes SHAP to treat it as an extra model input.
    shap_explanation = explainer(tqdm(explained_texts, desc="SHAP Explanations"))
    logger.info(f"SHAP explanation completed in {time.time() - start_time:.2f} seconds.")

    # --- 5. Summaries (Tokens & Phrases) ---
    logger.info("Generating token and phrase summaries...")
    token_stats: Dict[tuple[str, str], Dict[str, float]] = {}
    phrase_stats: Dict[tuple[str, str], Dict[str, float]] = {}

    for i in tqdm(range(len(explained_texts)), desc="Summarizing"):
        tokens = _coerce_token_sequence(shap_explanation.data[i])
        word_map = merge_token_sequences(tokens)
        words = [word for word, _ in word_map]

        for label_idx, label in enumerate(LABELS):
            # Aggregate subword SHAP values to word-level (sum over subword indices)
            token_shap = _get_token_shap_vector(shap_explanation, i, label_idx, len(LABELS))
            word_shap_values = []
            max_idx = len(token_shap) - 1
            for _, indices in word_map:
                safe_idx = [j for j in indices if 0 <= j <= max_idx]
                word_shap_values.append(float(token_shap[safe_idx].sum()) if len(safe_idx) else 0.0)
            word_shap_values = np.asarray(word_shap_values, dtype=float)

            accumulate_feature_stats(
                token_stats,
                label,
                list(zip(words, word_shap_values.tolist())),
            )

            top_spans = get_top_spans(word_map, word_shap_values, args.phrase_max_len, args.spans_per_example)
            accumulate_feature_stats(
                phrase_stats,
                label,
                [(span["phrase"], span["shap_sum"]) for span in top_spans],
            )

    token_summary_df = feature_stats_to_df(
        token_stats,
        feature_col="token_or_word",
        mean_abs_col="mean_abs_shap",
        mean_signed_col="mean_signed_shap",
    )
    phrase_summary_df = feature_stats_to_df(
        phrase_stats,
        feature_col="phrase",
        mean_abs_col="mean_abs_shap_sum",
        mean_signed_col="mean_signed_shap_sum",
    )

    token_summary_df.to_csv(args.out_dir / "top_tokens_by_label.tsv", sep="\t", index=False)
    phrase_summary_df.to_csv(args.out_dir / "top_phrases_by_label.tsv", sep="\t", index=False)
    logger.info("Saved token and phrase summaries.")

    # Also emit bar plots for quick inspection of the most important tokens/phrases.
    plot_shap_summaries(
        token_summary_df,
        phrase_summary_df,
        args.out_dir,
        args.top_k_tokens,
        args.top_k_phrases,
    )
    generate_force_plots(
        shap_explanation,
        explained_ids,
        explained_texts,
        args.out_dir,
        args.explain_logits,
        args.force_plot_examples,
    )

    # --- 6. Rare Label Analysis & Diagnostic Force Plots ---
    # Try to release any leftover tensors from SHAP computations before running large inference
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("Preparing thresholded diagnostic SHAP analysis...")
    eval_probs = model_wrapper(data['eval'][args.text_col].tolist(), as_logits=False)
    eval_labels = data['eval'][LABELS].values

    thresholds = compute_thresholds(eval_probs, eval_labels, LABELS, args.threshold_policy, args.threshold_grid_step)
    
    test_probs = model_wrapper(data['test'][args.text_col].tolist(), as_logits=False)
    test_preds = binarize_predictions(test_probs, thresholds, LABELS)
    test_labels_true = data['test'][LABELS].values

    train_prevalence = data["train"][LABELS].mean().to_dict()
    train_positive_counts = data["train"][LABELS].sum().to_dict()
    rare_labels = [
        label
        for label in LABELS
        if train_prevalence[label] < args.rare_prevalence or train_positive_counts[label] < args.rare_min_positives
    ]

    stratified_selection: Dict[str, Dict[str, List[int]]] = {}
    if args.stratified_force_plots:
        stratified_selection = sample_prediction_buckets(
            test_preds,
            test_labels_true,
            LABELS,
            args.stratified_force_k_each,
            args.seed,
            bucket_names=("TP", "TN", "FP", "FN"),
        )
    stratified_positions, _ = collect_unique_positions(stratified_selection)

    rare_selection: Dict[str, Dict[str, List[int]]] = {}
    if rare_labels:
        rare_selection = sample_prediction_buckets(
            test_preds,
            test_labels_true,
            LABELS,
            args.rare_k_each,
            args.seed,
            bucket_names=("TP", "FP", "FN"),
            allowed_labels=rare_labels,
        )
    rare_positions, _ = collect_unique_positions(rare_selection)

    diagnostic_positions: List[int] = []
    row_to_diag_idx: Dict[int, int] = {}
    for position_group in (stratified_positions, rare_positions):
        for pos in position_group:
            if pos not in row_to_diag_idx:
                row_to_diag_idx[pos] = len(diagnostic_positions)
                diagnostic_positions.append(pos)

    diagnostic_explanation = None
    diagnostic_ids: List[str] = []
    diagnostic_texts: List[str] = []
    if diagnostic_positions:
        diagnostic_explanation, diagnostic_ids, diagnostic_texts = _explain_selected_rows(
            explainer,
            data["test"],
            diagnostic_positions,
            args.text_col,
            args.id_col,
            "diagnostic",
        )
    else:
        logger.info("No diagnostic SHAP subsets were selected from the test split.")

    if stratified_selection:
        generate_stratified_force_plots_from_selection(
            diagnostic_explanation,
            row_to_diag_idx,
            stratified_selection,
            data["test"],
            diagnostic_ids,
            diagnostic_texts,
            args.out_dir,
            args.explain_logits,
            args.stratified_force_outdir,
        )

    if rare_selection:
        generate_rare_label_force_plots_from_selection(
            diagnostic_explanation,
            row_to_diag_idx,
            rare_selection,
            diagnostic_ids,
            diagnostic_texts,
            args.out_dir,
            args.explain_logits,
        )

    rare_label_dir = args.out_dir / "rare_label_analysis"
    rare_labels_overview = []

    for label_idx, label in enumerate(LABELS):
        if label not in rare_labels:
            continue
        prevalence = float(train_prevalence[label])
        logger.info("Analyzing rare label: %s (prevalence: %.4f)", label, prevalence)
        tp = (test_preds[:, label_idx] == 1) & (test_labels_true[:, label_idx] == 1)
        fp = (test_preds[:, label_idx] == 1) & (test_labels_true[:, label_idx] == 0)
        fn = (test_preds[:, label_idx] == 0) & (test_labels_true[:, label_idx] == 1)

        rare_labels_overview.append(
            {
                "label": label,
                "prevalence": prevalence,
                "n_tp": int(tp.sum()),
                "n_fp": int(fp.sum()),
                "n_fn": int(fn.sum()),
                "threshold": thresholds[label],
            }
        )

    if rare_labels_overview:
        rare_label_dir.mkdir(exist_ok=True)
        pd.DataFrame(rare_labels_overview).to_csv(rare_label_dir / "rare_labels_overview.tsv", sep="\t", index=False)
        logger.info("Saved rare labels overview.")

    # --- 7. Save Outputs ---
    logger.info("Saving all outputs...")
    # Config
    config_data = {
        "cli_args": vars(args), "timestamp": datetime.now().isoformat(),
        "versions": {
            "transformers": transformers.__version__, "torch": torch.__version__,
            "shap": shap.__version__, "numpy": np.__version__, "pandas": pd.__version__
        },
        "device": str(device), "labels": LABELS,
        "background_size": len(background_ids), "explained_size": len(explained_texts),
        "background_ids": background_ids,
        "explained_ids": explained_ids,
        "thresholds": thresholds,
        "global_sampling": global_sampling_details,
        "diagnostic_sampling": {
            "rare_labels": rare_labels,
            "stratified_selected_examples": len(stratified_positions),
            "rare_selected_examples": len(rare_positions),
            "diagnostic_selected_examples": len(diagnostic_positions),
        },
        "raw_shap_saved": bool(args.save_raw_shap),
    }
    with open(args.out_dir / "shap_config.json", "w") as f:
        json.dump(config_data, f, indent=4, default=_json_default)

    if args.save_raw_shap:
        # SHAP can return ragged structures; coerce to object arrays for persistence.
        values_save = _to_np_saveable(shap_explanation.values)
        base_values_save = _to_np_saveable(shap_explanation.base_values)
        data_save = _to_np_saveable(shap_explanation.data)

        np.savez(
            args.out_dir / "shap_values.npz",
            values=values_save,
            base_values=base_values_save,
            data=data_save,
            ids=np.asarray(explained_ids, dtype=str),
            labels_true=np.asarray(explained_labels_true),
        )
    else:
        logger.info("Skipping raw SHAP array save (--skip_raw_shap_save).")
    
    # We already saved summaries and rare label analysis
    logger.info(f"All outputs saved to {args.out_dir}")

if __name__ == "__main__":
    main()
