from __future__ import annotations

import numpy as np


def augment_labels_with_pairwise(labels: np.ndarray) -> np.ndarray:
    """Append pairwise label co-occurrence indicators to a multilabel matrix."""
    labels = np.asarray(labels)
    if labels.ndim != 2:
        raise ValueError(f"Expected a 2D label matrix, got shape {labels.shape}.")

    base = (labels > 0).astype(np.int8, copy=False)
    n_labels = base.shape[1]
    if n_labels < 2:
        return base

    left_idx, right_idx = np.triu_indices(n_labels, k=1)
    pairwise = (base[:, left_idx] * base[:, right_idx]).astype(np.int8, copy=False)
    return np.concatenate([base, pairwise], axis=1)


def random_subset_indices(n_total: int, n_keep: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.choice(n_total, size=n_keep, replace=False).astype(int)


def stratified_subset_indices_from_labels(
    labels: np.ndarray,
    fraction: float,
    seed: int,
    *,
    use_pairwise: bool = True,
) -> np.ndarray:
    """Select a deterministic subset using iterative multilabel stratification.

    When use_pairwise is enabled, the stratifier sees both original label
    columns and pairwise co-occurrence indicators, matching the workflow's
    iterative-pairwise split policy.
    """
    labels = np.asarray(labels)
    if labels.ndim != 2:
        raise ValueError(f"Expected a 2D label matrix, got shape {labels.shape}.")
    if fraction >= 1.0:
        return np.arange(labels.shape[0], dtype=int)
    if fraction <= 0.0:
        raise ValueError("train_subset_frac must be > 0.")

    n_total = int(labels.shape[0])
    n_keep = max(1, int(round(n_total * fraction)))
    if n_keep >= n_total:
        return np.arange(n_total, dtype=int)

    strat_labels = augment_labels_with_pairwise(labels) if use_pairwise else (labels > 0).astype(np.int8)
    try:
        from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

        splitter = MultilabelStratifiedShuffleSplit(
            n_splits=1,
            test_size=n_total - n_keep,
            random_state=seed,
        )
        dummy_x = np.zeros((n_total, 1), dtype=np.int8)
        keep_idx, _ = next(splitter.split(dummy_x, strat_labels))
        return np.asarray(keep_idx, dtype=int)
    except Exception as exc:
        mode = "pairwise iterative stratified" if use_pairwise else "multilabel stratified"
        print(f"Warning: {mode} subset failed ({exc}); using random subset instead.")
        return random_subset_indices(n_total, n_keep, seed)
