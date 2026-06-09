#!/usr/bin/env python3
import logging
import random
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

logger = logging.getLogger(__name__)

def merge_token_sequences(tokens: List[str]) -> List[Tuple[str, List[int]]]:
    """
    Merge subword tokens (WordPiece, BPE, SentencePiece) into words.
    Returns a list of (word, [indices]) tuples mapping words to original token positions.
    """
    if not tokens:
        return []

    words: List[Tuple[str, List[int]]] = []
    current_word = ""
    current_indices: List[int] = []

    # Heuristics to understand tokenization style
    uses_bpe = any(isinstance(tok, str) and tok.startswith("Ġ") for tok in tokens if tok)
    uses_sentencepiece = any(isinstance(tok, str) and tok.startswith("▁") for tok in tokens if tok)
    uses_leading_whitespace = any(
        isinstance(tok, str) and tok.strip() and tok[:1].isspace()
        for tok in tokens
        if tok is not None
    )

    def flush_current():
        nonlocal current_word, current_indices
        if current_word:
            words.append((current_word, current_indices))
        current_word = ""
        current_indices = []

    for idx, token in enumerate(tokens):
        if token is None:
            continue
        tok = str(token)
        if not tok.strip():
            continue

        clean_token = tok
        start_new = False
        continuation = False

        if tok.startswith("##"):  # WordPiece continuation
            clean_token = tok[2:]
            continuation = True
        elif uses_sentencepiece:
            clean_token = tok.lstrip("▁").strip()
            start_new = tok.startswith("▁") or not current_word
            continuation = not start_new and bool(current_word)
        elif uses_bpe:
            clean_token = (tok[1:] if tok.startswith("Ġ") else tok).strip()
            start_new = tok.startswith("Ġ") or not current_word
            continuation = not start_new and bool(current_word)
        elif uses_leading_whitespace:
            clean_token = tok.strip()
            start_new = tok[:1].isspace() or not current_word
            continuation = not start_new and bool(current_word)
        else:
            clean_token = tok.strip()
            start_new = not tok.startswith("##")
            continuation = not start_new and bool(current_word)

        if continuation and not current_word:
            start_new = True
            continuation = False

        if start_new:
            flush_current()
            if clean_token:
                current_word = clean_token
                current_indices = [idx]
        elif continuation:
            current_word += clean_token
            current_indices.append(idx)
        else:
            flush_current()
            if clean_token:
                current_word = clean_token
                current_indices = [idx]

    flush_current()
    return words

def get_top_spans(words: List[Tuple[str, List[int]]], shap_values_for_word: np.ndarray, max_len: int, top_k: int):
    """
    Extracts top scoring contiguous spans of words based on SHAP values.
    `shap_values_for_word` should be 1D array of SHAP values aligned with `words`.
    """
    spans = []
    for i in range(len(words)):
        for j in range(i, min(i + max_len, len(words))):
            span_words = [word[0] for word in words[i:j+1]]
            span_text = " ".join(span_words)
            span_shap_sum = shap_values_for_word[i:j+1].sum()
            spans.append({"phrase": span_text, "shap_sum": span_shap_sum})

    if not spans:
        return []

    # Sort spans by absolute SHAP sum and take top K
    spans.sort(key=lambda x: abs(x["shap_sum"]), reverse=True)
    return spans[:top_k]


def accumulate_feature_stats(
    stats: Dict[Tuple[str, str], Dict[str, float]],
    label: str,
    features: Sequence[Tuple[str, float]],
) -> None:
    """Update running SHAP summary stats without materializing per-example rows."""
    seen_features: set[str] = set()
    for feature_name, raw_value in features:
        feature_text = str(feature_name)
        value = float(raw_value)
        key = (label, feature_text)
        if key not in stats:
            stats[key] = {
                "sum_abs": 0.0,
                "sum_signed": 0.0,
                "occurrences": 0,
                "count_examples_appeared": 0,
            }

        entry = stats[key]
        entry["sum_abs"] += abs(value)
        entry["sum_signed"] += value
        entry["occurrences"] += 1
        if feature_text not in seen_features:
            entry["count_examples_appeared"] += 1
            seen_features.add(feature_text)


def feature_stats_to_df(
    stats: Dict[Tuple[str, str], Dict[str, float]],
    feature_col: str,
    mean_abs_col: str,
    mean_signed_col: str,
) -> pd.DataFrame:
    """Convert running SHAP summary stats into the published TSV schema."""
    rows = []
    for (label, feature_text), entry in stats.items():
        occurrences = max(int(entry["occurrences"]), 1)
        rows.append(
            {
                "label": label,
                feature_col: feature_text,
                mean_abs_col: float(entry["sum_abs"]) / occurrences,
                mean_signed_col: float(entry["sum_signed"]) / occurrences,
                "count_examples_appeared": int(entry["count_examples_appeared"]),
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=["label", feature_col, mean_abs_col, mean_signed_col, "count_examples_appeared"]
        )

    return pd.DataFrame(rows).sort_values(mean_abs_col, ascending=False).reset_index(drop=True)


def sample_prediction_buckets(
    preds: np.ndarray,
    truths: np.ndarray,
    label_names: Sequence[str],
    k_each: int,
    seed: int,
    bucket_names: Sequence[str] = ("TP", "TN", "FP", "FN"),
    allowed_labels: Sequence[str] | None = None,
) -> Dict[str, Dict[str, List[int]]]:
    """Sample row positions from prediction-outcome buckets for each label."""
    if preds.shape != truths.shape:
        raise ValueError("preds and truths must have matching shape")
    if preds.shape[1] != len(label_names):
        raise ValueError("label_names length must match the second dimension of preds/truths")
    if k_each <= 0:
        return {}

    allowed = set(allowed_labels) if allowed_labels is not None else None
    rng = random.Random(seed)
    selection: Dict[str, Dict[str, List[int]]] = {}

    for label_idx, label in enumerate(label_names):
        if allowed is not None and label not in allowed:
            continue

        bucket_masks = {
            "TP": (preds[:, label_idx] == 1) & (truths[:, label_idx] == 1),
            "TN": (preds[:, label_idx] == 0) & (truths[:, label_idx] == 0),
            "FP": (preds[:, label_idx] == 1) & (truths[:, label_idx] == 0),
            "FN": (preds[:, label_idx] == 0) & (truths[:, label_idx] == 1),
        }
        selection[label] = {}

        for bucket in bucket_names:
            if bucket not in bucket_masks:
                raise ValueError(f"Unsupported bucket '{bucket}'")

            positions = np.where(bucket_masks[bucket])[0].tolist()
            if not positions:
                selection[label][bucket] = []
                continue

            sample_count = min(len(positions), k_each)
            selection[label][bucket] = (
                rng.sample(positions, sample_count) if sample_count < len(positions) else positions
            )

    return selection


def collect_unique_positions(
    selection: Dict[str, Dict[str, List[int]]],
) -> Tuple[List[int], Dict[int, int]]:
    """Return unique row positions and a lookup into the deduplicated order."""
    selected_positions: List[int] = []
    row_to_local_idx: Dict[int, int] = {}

    for bucket_map in selection.values():
        for positions in bucket_map.values():
            for pos in positions:
                if pos not in row_to_local_idx:
                    row_to_local_idx[pos] = len(selected_positions)
                    selected_positions.append(pos)

    return selected_positions, row_to_local_idx

def compute_thresholds(probs: np.ndarray, labels: np.ndarray, label_names: List[str], policy: str, step: float = 0.01) -> Dict:
    """
    Computes classification thresholds based on a given policy.
    For now, only 'eval_opt_per_label' is implemented.
    """
    if policy == "fixed_0p5":
        return {label: 0.5 for label in label_names}
    
    if policy == "eval_opt_per_label":
        thresholds = {}
        logger.info("Optimizing thresholds per label on the evaluation set...")
        for label_idx, label in enumerate(tqdm(label_names, desc="Thresholding")):
            best_f1 = -1
            best_thresh = 0.5
            for thresh in np.arange(0.0, 1.0 + step, step):
                preds = (probs[:, label_idx] >= thresh).astype(int)
                true = labels[:, label_idx]
                
                tp = np.sum((preds == 1) & (true == 1))
                fp = np.sum((preds == 1) & (true == 0))
                fn = np.sum((preds == 0) & (true == 1))
                
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                
                if f1 > best_f1:
                    best_f1 = f1
                    best_thresh = thresh
            thresholds[label] = best_thresh
        logger.info(f"Computed thresholds: {thresholds}")
        return thresholds

    elif policy == "eval_opt_global":
        # Placeholder for global F1 optimization
        logger.warning("eval_opt_global not fully implemented, returning fixed 0.5.")
        return {label: 0.5 for label in label_names}

    else:
        raise ValueError(f"Unknown threshold policy: {policy}")

def binarize_predictions(probs: np.ndarray, thresholds: Dict[str, float], label_names: List[str]) -> np.ndarray:
    """Binarizes probabilities using per-label thresholds."""
    preds = np.zeros_like(probs, dtype=int)
    for i, label in enumerate(label_names):
        preds[:, i] = (probs[:, i] >= thresholds[label]).astype(int)
    return preds
