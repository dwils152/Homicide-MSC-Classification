#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import ListedColormap

try:
    import plotly.express as px  # type: ignore
    _HAVE_PLOTLY = True
except Exception:
    px = None  # type: ignore
    _HAVE_PLOTLY = False


LABELS = [
    "RandomViolence_c",
    "Brawl_c",
    "DrugInvolvement_c",
    "Argument_c",
    "IntimatePartnerViolence_c",
    "DeathAbuse_c",
    "SubstanceAbuseOther_c",
    "PrecipitatedbyOtherCrime_c",
]

# --- Pretty label helper and display labels ---
def _pretty_label(name: str) -> str:
    base = name[:-2] if name.endswith("_c") else name
    pretty = []
    for idx, ch in enumerate(base):
        if idx > 0 and ch.isupper():
            pretty.append(" ")
        pretty.append(ch)
    return "".join(pretty)

DISPLAY_LABELS: List[str] = [_pretty_label(lab) for lab in LABELS]

# --- Color configuration (HUSL for publication-quality figures) ---
# Discrete palettes (used for bars/lines)
HUSL_SPLIT_COLORS = sns.color_palette("husl", 3)  # train, eval, test
HUSL_LABEL_COLORS = sns.color_palette("husl", len(LABELS))

# Continuous colormap for heatmaps
HUSL_CONTINUOUS_CMAP = ListedColormap(sns.color_palette("husl", 256))


# --- Census regions/divisions mapping ---
# We infer a two-letter USPS state abbreviation from SiteID, but we store/display full state names.
ABBR_TO_STATE: Dict[str, str] = {
    "CT": "Connecticut",
    "ME": "Maine",
    "MA": "Massachusetts",
    "NH": "New Hampshire",
    "RI": "Rhode Island",
    "VT": "Vermont",

    "NJ": "New Jersey",
    "NY": "New York",
    "PA": "Pennsylvania",

    "IL": "Illinois",
    "IN": "Indiana",
    "MI": "Michigan",
    "OH": "Ohio",
    "WI": "Wisconsin",

    "IA": "Iowa",
    "KS": "Kansas",
    "MN": "Minnesota",
    "MO": "Missouri",
    "NE": "Nebraska",
    "ND": "North Dakota",
    "SD": "South Dakota",

    "DE": "Delaware",
    "DC": "District of Columbia",
    "FL": "Florida",
    "GA": "Georgia",
    "MD": "Maryland",
    "NC": "North Carolina",
    "SC": "South Carolina",
    "VA": "Virginia",
    "WV": "West Virginia",

    "AL": "Alabama",
    "KY": "Kentucky",
    "MS": "Mississippi",
    "TN": "Tennessee",

    "AR": "Arkansas",
    "LA": "Louisiana",
    "OK": "Oklahoma",
    "TX": "Texas",

    "AZ": "Arizona",
    "CO": "Colorado",
    "ID": "Idaho",
    "MT": "Montana",
    "NV": "Nevada",
    "NM": "New Mexico",
    "UT": "Utah",
    "WY": "Wyoming",

    "AK": "Alaska",
    "CA": "California",
    "HI": "Hawaii",
    "OR": "Oregon",
    "WA": "Washington",

    "PR": "Puerto Rico",
}

STATE_TO_ABBR: Dict[str, str] = {v: k for k, v in ABBR_TO_STATE.items()}

DIVISION_TO_STATES: Dict[str, List[str]] = {
    # Northeast
    "New England": [
        "Connecticut", "Maine", "Massachusetts", "New Hampshire", "Rhode Island", "Vermont"
    ],
    "Middle Atlantic": ["New Jersey", "New York", "Pennsylvania"],

    # Midwest
    "East North Central": ["Illinois", "Indiana", "Michigan", "Ohio", "Wisconsin"],
    "West North Central": [
        "Iowa", "Kansas", "Minnesota", "Missouri", "Nebraska", "North Dakota", "South Dakota"
    ],

    # South
    "South Atlantic": [
        "Delaware", "District of Columbia", "Florida", "Georgia", "Maryland",
        "North Carolina", "South Carolina", "Virginia", "West Virginia"
    ],
    "East South Central": ["Alabama", "Kentucky", "Mississippi", "Tennessee"],
    "West South Central": ["Arkansas", "Louisiana", "Oklahoma", "Texas"],

    # West
    "Mountain": [
        "Arizona", "Colorado", "Idaho", "Montana", "Nevada", "New Mexico", "Utah", "Wyoming"
    ],
    "Pacific": ["Alaska", "California", "Hawaii", "Oregon", "Washington"],

    "Puerto Rico": [
        "Puerto Rico"
    ],
}

DIVISION_TO_REGION: Dict[str, str] = {
    "New England": "Northeast",
    "Middle Atlantic": "Northeast",
    "East North Central": "Midwest",
    "West North Central": "Midwest",
    "South Atlantic": "South",
    "East South Central": "South",
    "West South Central": "South",
    "Mountain": "West",
    "Pacific": "West",
    "Puerto Rico": "Puerto Rico"
}

STATE_TO_DIVISION: Dict[str, str] = {st: div for div, sts in DIVISION_TO_STATES.items() for st in sts}


def _infer_state_from_siteid(siteid: str) -> Optional[str]:
    """Best-effort inference of a US state from SiteID.

    Returns the full state name (e.g., "North Carolina") when possible.
    """
    if siteid is None:
        return None

    raw = str(siteid).strip()
    if not raw:
        return None

    # 1) Try two-letter USPS abbreviations directly (e.g., "DC", "NC", "PR").
    abbr = raw.upper()
    if abbr in ABBR_TO_STATE:
        return ABBR_TO_STATE[abbr]

    # 2) Try exact title-cased state name (e.g., "North Carolina", "District Of Columbia").
    raw_title = raw.title()
    if raw_title in STATE_TO_DIVISION:
        return raw_title

    # 3) Case-insensitive fallback for odd capitalization (e.g., "district of columbia").
    lower_raw = raw.lower()
    for state_name in STATE_TO_DIVISION.keys():
        if state_name.lower() == lower_raw:
            return state_name

    # If nothing matched, give up.
    return None


def add_region_division(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["State"] = out["SiteID"].apply(_infer_state_from_siteid).fillna("Unknown")
    out["Division"] = out["State"].map(STATE_TO_DIVISION).fillna("Unknown")
    out["Region"] = out["Division"].map(DIVISION_TO_REGION).fillna("Unknown")
    return out


@dataclass
class Splits:
    train_ids: List[str]
    eval_ids: List[str]
    test_ids: List[str]


SPLIT_METHOD_CHOICES: List[str] = [
    "random",
    "iterative",
    "multilabel_greedy",
    "iterative_pairwise",
    "group_site_iterative",
    "iterative_swap_refine",
    "iterative_seed_search",
    "auto_best",
]

BENCHMARK_DEFAULT_METHODS: List[str] = [
    "random",
    "iterative",
    "multilabel_greedy",
    "iterative_pairwise",
    "group_site_iterative",
    "iterative_swap_refine",
    "iterative_seed_search",
]


def _validate_split_fractions(test_frac: float, eval_frac: float) -> None:
    if not 0.0 <= test_frac < 1.0:
        raise ValueError(f"test_frac must be in [0, 1), got {test_frac}")
    if not 0.0 <= eval_frac < 1.0:
        raise ValueError(f"eval_frac must be in [0, 1), got {eval_frac}")
    if test_frac + eval_frac >= 1.0:
        raise ValueError(
            f"test_frac + eval_frac must be < 1.0, got {test_frac + eval_frac}"
        )


def _incident_level_table(df: pd.DataFrame, group_col: Optional[str] = None) -> pd.DataFrame:
    cols = ["IncidentID"] + LABELS
    agg: Dict[str, str] = {lab: "max" for lab in LABELS}
    if group_col is not None and group_col in df.columns:
        cols.append(group_col)
        agg[group_col] = "first"
    out = (
        df[cols]
        .copy()
        .assign(IncidentID=lambda x: x["IncidentID"].astype(str))
        .groupby("IncidentID", as_index=False)
        .agg(agg)
    )
    if out.empty:
        raise ValueError("No incidents found in dataframe (IncidentID column is empty)")
    return out


def _iterative_indices(
    y: np.ndarray, train_seed: int, test_frac: float, eval_frac: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

    n = len(y)
    all_idx = np.arange(n)
    if test_frac > 0.0:
        split_test = MultilabelStratifiedShuffleSplit(
            n_splits=1,
            test_size=test_frac,
            random_state=train_seed,
        )
        train_eval_idx, test_idx = next(split_test.split(np.zeros((n, 1)), y))
    else:
        train_eval_idx = all_idx
        test_idx = np.array([], dtype=int)

    remaining_frac = 1.0 - test_frac
    eval_rel = (eval_frac / remaining_frac) if remaining_frac > 0 else 0.0
    y_train_eval = y[train_eval_idx]
    if eval_rel > 0.0 and len(train_eval_idx) > 1:
        split_eval = MultilabelStratifiedShuffleSplit(
            n_splits=1,
            test_size=eval_rel,
            random_state=train_seed + 1,
        )
        train_pos, eval_pos = next(
            split_eval.split(np.zeros((len(train_eval_idx), 1)), y_train_eval)
        )
        train_idx = train_eval_idx[train_pos]
        eval_idx = train_eval_idx[eval_pos]
    else:
        train_idx = train_eval_idx
        eval_idx = np.array([], dtype=int)
    return train_idx, eval_idx, test_idx


def _splits_from_indices(
    incident_ids: np.ndarray, train_idx: np.ndarray, eval_idx: np.ndarray, test_idx: np.ndarray
) -> Splits:
    return Splits(
        train_ids=incident_ids[train_idx].tolist(),
        eval_ids=incident_ids[eval_idx].tolist(),
        test_ids=incident_ids[test_idx].tolist(),
    )


def _parse_method_list(raw: str) -> List[str]:
    methods = [x.strip().lower() for x in str(raw).split(",") if x.strip()]
    if not methods:
        raise ValueError("No split methods were provided.")
    for method in methods:
        if method not in BENCHMARK_DEFAULT_METHODS:
            raise ValueError(
                f"Unsupported benchmark method '{method}'. "
                f"Supported: {BENCHMARK_DEFAULT_METHODS}"
            )
    return methods


def split_random(df: pd.DataFrame, train_seed: int, test_frac: float, eval_frac: float) -> Splits:
    """Split dataset into train/eval/test at the *incident* level.

    The split is performed on unique IncidentID values so that all rows for a
    given incident are assigned to the same split. Fractions are interpreted as
    proportions of the total number of unique incidents. Any leftover
    incidents due to rounding are allocated to the training set.
    """
    _validate_split_fractions(test_frac=test_frac, eval_frac=eval_frac)

    # Work with string IncidentID to avoid issues with mixed dtypes
    incident_ids = df["IncidentID"].astype(str).unique()
    n_incidents = len(incident_ids)
    if n_incidents == 0:
        raise ValueError("No incidents found in dataframe (IncidentID column is empty)")

    rng = np.random.RandomState(train_seed)
    rng.shuffle(incident_ids)

    # Compute counts via floor; leftover incidents go to train
    n_test = int(np.floor(n_incidents * test_frac))
    n_eval = int(np.floor(n_incidents * eval_frac))
    n_test = max(0, min(n_test, n_incidents))
    n_eval = max(0, min(n_eval, n_incidents - n_test))

    test_ids = incident_ids[:n_test]
    eval_ids = incident_ids[n_test : n_test + n_eval]
    train_ids = incident_ids[n_test + n_eval :]

    return Splits(
        train_ids=train_ids.tolist(),
        eval_ids=eval_ids.tolist(),
        test_ids=test_ids.tolist(),
    )


def split_iterative(df: pd.DataFrame, train_seed: int, test_frac: float, eval_frac: float) -> Splits:
    """Iterative multilabel split at incident level (with fallback to random split).

    We aggregate labels to one row per IncidentID, then perform iterative
    stratified splits so train/eval/test preserve multilabel prevalence and
    co-occurrence structure better than naive shuffling.
    """
    _validate_split_fractions(test_frac=test_frac, eval_frac=eval_frac)

    try:
        incident_df = _incident_level_table(df)
        incident_ids = incident_df["IncidentID"].values
        y = incident_df[LABELS].astype(int).values
        train_idx, eval_idx, test_idx = _iterative_indices(
            y=y,
            train_seed=train_seed,
            test_frac=test_frac,
            eval_frac=eval_frac,
        )
        return _splits_from_indices(
            incident_ids=incident_ids,
            train_idx=train_idx,
            eval_idx=eval_idx,
            test_idx=test_idx,
        )
    except Exception as exc:
        print(
            "Warning: iterative split backend unavailable "
            f"({exc}); using deterministic greedy multilabel split."
        )
        return split_multilabel_greedy(
            df,
            train_seed=train_seed,
            test_frac=test_frac,
            eval_frac=eval_frac,
        )

    # Unreachable, but kept for readability if control flow changes above.
    return split_multilabel_greedy(
        df,
        train_seed=train_seed,
        test_frac=test_frac,
        eval_frac=eval_frac,
    )


def split_multilabel_greedy(df: pd.DataFrame, train_seed: int, test_frac: float, eval_frac: float) -> Splits:
    """Dependency-free multilabel split that approximately preserves prevalence.

    The assignment is incident-level and deterministic given ``train_seed``.
    Incidents with rarer/more labels are placed first, then greedily assigned
    to train/eval/test to minimize per-label target deviation under size caps.
    """
    if not 0.0 <= test_frac < 1.0:
        raise ValueError(f"test_frac must be in [0, 1), got {test_frac}")
    if not 0.0 <= eval_frac < 1.0:
        raise ValueError(f"eval_frac must be in [0, 1), got {eval_frac}")
    if test_frac + eval_frac >= 1.0:
        raise ValueError(
            f"test_frac + eval_frac must be < 1.0, got {test_frac + eval_frac}"
        )

    incident_df = (
        df[["IncidentID"] + LABELS]
        .copy()
        .assign(IncidentID=lambda x: x["IncidentID"].astype(str))
        .groupby("IncidentID", as_index=False)[LABELS]
        .max()
    )
    incident_ids = incident_df["IncidentID"].values
    y = incident_df[LABELS].astype(int).values
    n_incidents, n_labels = y.shape
    if n_incidents == 0:
        raise ValueError("No incidents found in dataframe (IncidentID column is empty)")

    n_test = int(np.floor(n_incidents * test_frac))
    n_eval = int(np.floor(n_incidents * eval_frac))
    n_test = max(0, min(n_test, n_incidents))
    n_eval = max(0, min(n_eval, n_incidents - n_test))
    n_train = n_incidents - n_eval - n_test

    split_names = ["train", "eval", "test"]
    target_sizes = {"train": n_train, "eval": n_eval, "test": n_test}
    total_pos = y.sum(axis=0).astype(float)
    target_pos = {
        "train": total_pos * (n_train / n_incidents if n_incidents else 0.0),
        "eval": total_pos * (n_eval / n_incidents if n_incidents else 0.0),
        "test": total_pos * (n_test / n_incidents if n_incidents else 0.0),
    }

    rng = np.random.RandomState(train_seed)
    label_freq = np.maximum(total_pos, 1.0)
    rarity_weight = (y / label_freq).sum(axis=1)
    cardinality = y.sum(axis=1)
    noise = rng.uniform(0.0, 1e-6, size=n_incidents)
    order = np.argsort(-(10.0 * cardinality + rarity_weight + noise))

    assigned = {k: [] for k in split_names}
    counts = {k: np.zeros(n_labels, dtype=float) for k in split_names}
    size_count = {k: 0 for k in split_names}
    size_penalty = 0.25

    for idx in order:
        yi = y[idx].astype(float)
        best_split = None
        best_obj = None
        for sp in split_names:
            if size_count[sp] >= target_sizes[sp]:
                continue

            new_counts = counts[sp] + yi
            target = target_pos[sp]
            denom = np.maximum(target, 1.0)
            label_obj = float(np.mean(((new_counts - target) / denom) ** 2))

            new_size = size_count[sp] + 1
            size_target = max(target_sizes[sp], 1)
            size_obj = ((new_size - target_sizes[sp]) / size_target) ** 2
            obj = label_obj + size_penalty * float(size_obj)

            if best_obj is None or obj < best_obj:
                best_obj = obj
                best_split = sp

        if best_split is None:
            # Should only happen due to rounding edge-cases; assign to train.
            best_split = "train"

        assigned[best_split].append(idx)
        counts[best_split] += yi
        size_count[best_split] += 1

    return Splits(
        train_ids=incident_ids[np.array(assigned["train"], dtype=int)].tolist(),
        eval_ids=incident_ids[np.array(assigned["eval"], dtype=int)].tolist(),
        test_ids=incident_ids[np.array(assigned["test"], dtype=int)].tolist(),
    )


def split_iterative_pairwise(
    df: pd.DataFrame, train_seed: int, test_frac: float, eval_frac: float
) -> Splits:
    """Iterative split on augmented labels (base labels + pairwise conjunctions)."""
    _validate_split_fractions(test_frac=test_frac, eval_frac=eval_frac)
    incident_df = _incident_level_table(df)
    incident_ids = incident_df["IncidentID"].values
    y = incident_df[LABELS].astype(int).values

    triu_i, triu_j = np.triu_indices(len(LABELS), k=1)
    pairwise = (y[:, triu_i] * y[:, triu_j]).astype(int)
    y_aug = np.concatenate([y, pairwise], axis=1)

    try:
        train_idx, eval_idx, test_idx = _iterative_indices(
            y=y_aug,
            train_seed=train_seed,
            test_frac=test_frac,
            eval_frac=eval_frac,
        )
        return _splits_from_indices(
            incident_ids=incident_ids,
            train_idx=train_idx,
            eval_idx=eval_idx,
            test_idx=test_idx,
        )
    except Exception as exc:
        print(
            "Warning: pairwise iterative split backend unavailable "
            f"({exc}); falling back to deterministic greedy multilabel split."
        )
        return split_multilabel_greedy(
            df,
            train_seed=train_seed,
            test_frac=test_frac,
            eval_frac=eval_frac,
        )


def split_group_site_iterative(
    df: pd.DataFrame,
    train_seed: int,
    test_frac: float,
    eval_frac: float,
    group_col: str = "SiteID",
) -> Splits:
    """Group-aware iterative split (group-level stratification, then expand to incidents)."""
    _validate_split_fractions(test_frac=test_frac, eval_frac=eval_frac)
    if group_col not in df.columns:
        print(
            f"Warning: group column '{group_col}' not found; "
            "falling back to incident-level iterative split."
        )
        return split_iterative(df, train_seed=train_seed, test_frac=test_frac, eval_frac=eval_frac)

    incident_df = _incident_level_table(df, group_col=group_col)
    incident_df[group_col] = incident_df[group_col].astype(str).fillna("UNKNOWN_GROUP")
    group_df = incident_df.groupby(group_col, as_index=False)[LABELS].max()
    group_names = group_df[group_col].values
    y_group = group_df[LABELS].astype(int).values

    try:
        train_g, eval_g, test_g = _iterative_indices(
            y=y_group,
            train_seed=train_seed,
            test_frac=test_frac,
            eval_frac=eval_frac,
        )
    except Exception as exc:
        print(
            "Warning: group iterative split backend unavailable "
            f"({exc}); falling back to incident-level deterministic greedy split."
        )
        return split_multilabel_greedy(
            df,
            train_seed=train_seed,
            test_frac=test_frac,
            eval_frac=eval_frac,
        )

    group_to_split = {}
    for idx in train_g:
        group_to_split[group_names[idx]] = "train"
    for idx in eval_g:
        group_to_split[group_names[idx]] = "eval"
    for idx in test_g:
        group_to_split[group_names[idx]] = "test"

    train_ids: List[str] = []
    eval_ids: List[str] = []
    test_ids: List[str] = []
    for _, row in incident_df.iterrows():
        incident_id = str(row["IncidentID"])
        group_name = str(row[group_col])
        split_name = group_to_split.get(group_name, "train")
        if split_name == "eval":
            eval_ids.append(incident_id)
        elif split_name == "test":
            test_ids.append(incident_id)
        else:
            train_ids.append(incident_id)
    return Splits(train_ids=train_ids, eval_ids=eval_ids, test_ids=test_ids)


def _split_objective_from_counts(
    label_counts: np.ndarray,
    pair_counts: np.ndarray,
    split_sizes: np.ndarray,
    global_label_prev: np.ndarray,
    global_pair_prev: np.ndarray,
    pair_weight: float,
) -> Tuple[float, float, float]:
    non_empty = split_sizes > 0
    if not np.any(non_empty):
        return (np.inf, np.inf, np.inf)
    offdiag_mask = ~np.eye(len(LABELS), dtype=bool)
    label_drifts = []
    pair_drifts = []
    for split_idx in range(3):
        n = split_sizes[split_idx]
        if n <= 0:
            continue
        split_label_prev = label_counts[split_idx] / float(n)
        split_pair_prev = pair_counts[split_idx] / float(n)
        label_drifts.append(np.mean(np.abs(split_label_prev - global_label_prev)))
        pair_drifts.append(np.mean(np.abs(split_pair_prev[offdiag_mask] - global_pair_prev[offdiag_mask])))
    mean_label_drift = float(np.mean(label_drifts)) if label_drifts else np.inf
    mean_pair_drift = float(np.mean(pair_drifts)) if pair_drifts else np.inf
    objective = mean_label_drift + float(pair_weight) * mean_pair_drift
    return (objective, mean_label_drift, mean_pair_drift)


def _score_splits_incident_level(
    incident_df: pd.DataFrame, splits: Splits, pair_weight: float
) -> Dict[str, float]:
    incident_ids = incident_df["IncidentID"].astype(str).values
    y = incident_df[LABELS].astype(int).values
    id_to_idx = {iid: i for i, iid in enumerate(incident_ids)}

    split_idx = {
        "train": np.array([id_to_idx[x] for x in splits.train_ids if x in id_to_idx], dtype=int),
        "eval": np.array([id_to_idx[x] for x in splits.eval_ids if x in id_to_idx], dtype=int),
        "test": np.array([id_to_idx[x] for x in splits.test_ids if x in id_to_idx], dtype=int),
    }
    label_counts = np.zeros((3, len(LABELS)), dtype=float)
    pair_counts = np.zeros((3, len(LABELS), len(LABELS)), dtype=float)
    split_sizes = np.zeros(3, dtype=int)
    order = ["train", "eval", "test"]
    for split_i, split_name in enumerate(order):
        idx = split_idx[split_name]
        if len(idx) == 0:
            continue
        ys = y[idx]
        split_sizes[split_i] = len(idx)
        label_counts[split_i] = ys.sum(axis=0).astype(float)
        pair_counts[split_i] = (ys.T @ ys).astype(float)

    n_total = float(len(y))
    global_label_prev = y.sum(axis=0).astype(float) / n_total
    global_pair_prev = (y.T @ y).astype(float) / n_total
    objective, mean_label_drift, mean_pair_drift = _split_objective_from_counts(
        label_counts=label_counts,
        pair_counts=pair_counts,
        split_sizes=split_sizes,
        global_label_prev=global_label_prev,
        global_pair_prev=global_pair_prev,
        pair_weight=pair_weight,
    )
    return {
        "objective_total": float(objective),
        "mean_abs_label_prevalence_drift": float(mean_label_drift),
        "mean_abs_pair_prevalence_drift": float(mean_pair_drift),
        "n_train": int(split_sizes[0]),
        "n_eval": int(split_sizes[1]),
        "n_test": int(split_sizes[2]),
    }


def split_iterative_swap_refine(
    df: pd.DataFrame,
    train_seed: int,
    test_frac: float,
    eval_frac: float,
    swap_iters: int = 4000,
    pair_weight: float = 0.25,
) -> Splits:
    """Start from iterative split, then reduce drift with stochastic pairwise swaps."""
    _validate_split_fractions(test_frac=test_frac, eval_frac=eval_frac)
    incident_df = _incident_level_table(df)
    incident_ids = incident_df["IncidentID"].astype(str).values
    y = incident_df[LABELS].astype(int).values
    id_to_idx = {iid: i for i, iid in enumerate(incident_ids)}

    base = split_iterative(df, train_seed=train_seed, test_frac=test_frac, eval_frac=eval_frac)
    assignment = np.zeros(len(incident_ids), dtype=int)
    assignment[:] = 0
    assignment[[id_to_idx[x] for x in base.eval_ids if x in id_to_idx]] = 1
    assignment[[id_to_idx[x] for x in base.test_ids if x in id_to_idx]] = 2

    members = {
        0: list(np.where(assignment == 0)[0]),
        1: list(np.where(assignment == 1)[0]),
        2: list(np.where(assignment == 2)[0]),
    }
    positions = {
        split_idx: {idx: pos for pos, idx in enumerate(indices)}
        for split_idx, indices in members.items()
    }

    split_sizes = np.array([len(members[0]), len(members[1]), len(members[2])], dtype=int)
    label_counts = np.zeros((3, len(LABELS)), dtype=float)
    pair_counts = np.zeros((3, len(LABELS), len(LABELS)), dtype=float)
    for split_idx in [0, 1, 2]:
        idx = np.array(members[split_idx], dtype=int)
        ys = y[idx]
        label_counts[split_idx] = ys.sum(axis=0).astype(float)
        pair_counts[split_idx] = (ys.T @ ys).astype(float)

    n_total = float(len(y))
    global_label_prev = y.sum(axis=0).astype(float) / n_total
    global_pair_prev = (y.T @ y).astype(float) / n_total
    best_obj, _, _ = _split_objective_from_counts(
        label_counts=label_counts,
        pair_counts=pair_counts,
        split_sizes=split_sizes,
        global_label_prev=global_label_prev,
        global_pair_prev=global_pair_prev,
        pair_weight=pair_weight,
    )

    rng = np.random.RandomState(train_seed + 222)
    for _ in range(max(0, int(swap_iters))):
        a, b = rng.choice([0, 1, 2], size=2, replace=False)
        if len(members[a]) == 0 or len(members[b]) == 0:
            continue

        ia_pos = rng.randint(0, len(members[a]))
        ib_pos = rng.randint(0, len(members[b]))
        ia = members[a][ia_pos]
        ib = members[b][ib_pos]
        ya = y[ia].astype(float)
        yb = y[ib].astype(float)
        oa = np.outer(ya, ya)
        ob = np.outer(yb, yb)

        label_cand = label_counts.copy()
        pair_cand = pair_counts.copy()
        label_cand[a] = label_cand[a] - ya + yb
        label_cand[b] = label_cand[b] - yb + ya
        pair_cand[a] = pair_cand[a] - oa + ob
        pair_cand[b] = pair_cand[b] - ob + oa
        cand_obj, _, _ = _split_objective_from_counts(
            label_counts=label_cand,
            pair_counts=pair_cand,
            split_sizes=split_sizes,
            global_label_prev=global_label_prev,
            global_pair_prev=global_pair_prev,
            pair_weight=pair_weight,
        )
        if cand_obj + 1e-12 < best_obj:
            best_obj = cand_obj
            label_counts = label_cand
            pair_counts = pair_cand

            # swap membership bookkeeping
            pa = positions[a][ia]
            pb = positions[b][ib]
            members[a][pa] = ib
            members[b][pb] = ia
            del positions[a][ia]
            del positions[b][ib]
            positions[a][ib] = pa
            positions[b][ia] = pb
            assignment[ia] = b
            assignment[ib] = a

    train_ids = incident_ids[np.array(members[0], dtype=int)].tolist()
    eval_ids = incident_ids[np.array(members[1], dtype=int)].tolist()
    test_ids = incident_ids[np.array(members[2], dtype=int)].tolist()
    return Splits(train_ids=train_ids, eval_ids=eval_ids, test_ids=test_ids)


def split_iterative_seed_search(
    df: pd.DataFrame,
    train_seed: int,
    test_frac: float,
    eval_frac: float,
    n_trials: int = 25,
    pair_weight: float = 0.25,
) -> Splits:
    """Run iterative split over many seeds and keep the lowest-drift candidate."""
    _validate_split_fractions(test_frac=test_frac, eval_frac=eval_frac)
    incident_df = _incident_level_table(df)
    best_splits: Optional[Splits] = None
    best_score: Optional[float] = None
    for trial in range(max(1, int(n_trials))):
        seed = int(train_seed) + trial
        candidate = split_iterative(
            df,
            train_seed=seed,
            test_frac=test_frac,
            eval_frac=eval_frac,
        )
        score = _score_splits_incident_level(
            incident_df=incident_df, splits=candidate, pair_weight=pair_weight
        )["objective_total"]
        if best_score is None or score < best_score:
            best_score = score
            best_splits = candidate
    if best_splits is None:
        raise RuntimeError("Seed search failed to produce a split candidate.")
    return best_splits


def benchmark_split_methods(
    df: pd.DataFrame,
    methods: Sequence[str],
    train_seed: int,
    test_frac: float,
    eval_frac: float,
    group_col: str,
    swap_iters: int,
    pair_weight: float,
    seed_search_trials: int,
) -> Tuple[pd.DataFrame, str]:
    incident_df = _incident_level_table(df, group_col=group_col if group_col in df.columns else None)
    rows = []
    for method in methods:
        splits = split(
            df=df,
            train_seed=train_seed,
            test_frac=test_frac,
            eval_frac=eval_frac,
            method=method,
            group_col=group_col,
            swap_iters=swap_iters,
            swap_pair_weight=pair_weight,
            seed_search_trials=seed_search_trials,
        )
        metrics = _score_splits_incident_level(
            incident_df=incident_df, splits=splits, pair_weight=pair_weight
        )
        rows.append({"method": method, **metrics})
    bench = pd.DataFrame(rows).sort_values("objective_total", ascending=True).reset_index(drop=True)
    if bench.empty:
        raise RuntimeError("Benchmark table is empty; no split methods were evaluated.")
    best_method = str(bench.iloc[0]["method"])
    return bench, best_method


def plot_split_method_benchmark(tab: pd.DataFrame, out_png: Path) -> None:
    """Plot benchmarked split-method objective and drift components."""
    if tab.empty:
        return

    metrics = [
        ("objective_total", "Objective (label drift + w * pair drift)"),
        ("mean_abs_label_prevalence_drift", "Mean absolute label prevalence drift"),
        ("mean_abs_pair_prevalence_drift", "Mean absolute pair prevalence drift"),
    ]

    plot_tab = tab.copy().sort_values("objective_total", ascending=True).reset_index(drop=True)
    best_method = str(plot_tab.iloc[0]["method"])
    colors = [
        "#2ca02c" if str(m) == best_method else "#4C72B0"
        for m in plot_tab["method"].tolist()
    ]

    fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(16, 5.8))
    y = np.arange(len(plot_tab))
    for ax, (col, title) in zip(axes, metrics):
        vals = plot_tab[col].astype(float).values
        ax.barh(y, vals, color=colors, edgecolor="black", linewidth=0.6)
        ax.set_yticks(y)
        ax.set_yticklabels(plot_tab["method"].tolist(), fontsize=9)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Lower is better", fontsize=10)
        ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.45)
        for yi, v in enumerate(vals):
            ax.text(v, yi, f" {v:.4g}", va="center", ha="left", fontsize=8)

    fig.suptitle(
        f"Split method benchmark (best: {best_method})",
        fontsize=13,
    )
    fig.subplots_adjust(left=0.30, right=0.98, top=0.88, bottom=0.11, wspace=0.34)
    fig.savefig(out_png, dpi=450, bbox_inches="tight")
    plt.close(fig)


def split(
    df: pd.DataFrame,
    train_seed: int,
    test_frac: float,
    eval_frac: float,
    method: str = "random",
    group_col: str = "SiteID",
    swap_iters: int = 4000,
    swap_pair_weight: float = 0.25,
    seed_search_trials: int = 25,
) -> Splits:
    method_norm = method.strip().lower()
    if method_norm == "random":
        return split_random(df, train_seed=train_seed, test_frac=test_frac, eval_frac=eval_frac)
    if method_norm == "iterative":
        return split_iterative(df, train_seed=train_seed, test_frac=test_frac, eval_frac=eval_frac)
    if method_norm == "multilabel_greedy":
        return split_multilabel_greedy(df, train_seed=train_seed, test_frac=test_frac, eval_frac=eval_frac)
    if method_norm == "iterative_pairwise":
        return split_iterative_pairwise(df, train_seed=train_seed, test_frac=test_frac, eval_frac=eval_frac)
    if method_norm == "group_site_iterative":
        return split_group_site_iterative(
            df,
            train_seed=train_seed,
            test_frac=test_frac,
            eval_frac=eval_frac,
            group_col=group_col,
        )
    if method_norm == "iterative_swap_refine":
        return split_iterative_swap_refine(
            df,
            train_seed=train_seed,
            test_frac=test_frac,
            eval_frac=eval_frac,
            swap_iters=swap_iters,
            pair_weight=swap_pair_weight,
        )
    if method_norm == "iterative_seed_search":
        return split_iterative_seed_search(
            df,
            train_seed=train_seed,
            test_frac=test_frac,
            eval_frac=eval_frac,
            n_trials=seed_search_trials,
            pair_weight=swap_pair_weight,
        )
    if method_norm == "auto_best":
        raise ValueError(
            "split(method='auto_best') is not supported directly. "
            "Use benchmark_split_methods(...) and select the best method first."
        )
    raise ValueError(f"Unsupported split method: {method}")


def assign_splits(df: pd.DataFrame, splits: Splits) -> pd.DataFrame:
    out = df.copy()
    out["split"] = "train"
    out.loc[out["IncidentID"].astype(str).isin(splits.eval_ids), "split"] = "eval"
    out.loc[out["IncidentID"].astype(str).isin(splits.test_ids), "split"] = "test"
    return out


def cooccurrence_by_split(df: pd.DataFrame, method: str) -> pd.DataFrame:
    rows = []
    for split_name in ["train", "eval", "test"]:
        sub = df[df["split"] == split_name]
        n = len(sub)
        y = sub[LABELS].astype(int).values
        co_count = (y.T @ y).astype(float) if n > 0 else np.zeros((len(LABELS), len(LABELS)), dtype=float)
        co_prev = (co_count / n) if n > 0 else np.full((len(LABELS), len(LABELS)), np.nan, dtype=float)
        for i, lab_i in enumerate(LABELS):
            for j, lab_j in enumerate(LABELS):
                rows.append(
                    {
                        "method": method,
                        "split": split_name,
                        "label_i": lab_i,
                        "label_j": lab_j,
                        "n_rows": int(n),
                        "pair_count": float(co_count[i, j]),
                        "pair_prevalence": float(co_prev[i, j]) if n > 0 else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def _cooccurrence_matrix(
    tab: pd.DataFrame,
    method: str,
    split_name: str,
    value_col: str,
) -> np.ndarray:
    sub = tab[(tab["method"] == method) & (tab["split"] == split_name)]
    mat = np.full((len(LABELS), len(LABELS)), np.nan, dtype=float)
    if sub.empty:
        return mat
    pivot = sub.pivot(index="label_i", columns="label_j", values=value_col).reindex(index=LABELS, columns=LABELS)
    return pivot.values.astype(float)


def plot_cooccurrence_comparison(tab: pd.DataFrame, value_col: str, out_png: Path) -> None:
    fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(17, 14))
    split_order = ["train", "eval", "test"]
    methods = ["random", "iterative"]
    display = DISPLAY_LABELS
    main_cmap = "YlGnBu"

    vals = tab[tab["method"].isin(methods)][value_col].replace([np.inf, -np.inf], np.nan).dropna()
    vmin = float(vals.min()) if not vals.empty else 0.0
    vmax = float(vals.max()) if not vals.empty else 1.0

    deltas = []
    for sp in split_order:
        mat_r = _cooccurrence_matrix(tab, "random", sp, value_col)
        mat_i = _cooccurrence_matrix(tab, "iterative", sp, value_col)
        deltas.append(mat_i - mat_r)
    max_abs_delta = float(np.nanmax(np.abs(np.stack(deltas)))) if deltas else 0.0
    if not np.isfinite(max_abs_delta):
        max_abs_delta = 0.0

    for r, sp in enumerate(split_order):
        mat_random = _cooccurrence_matrix(tab, "random", sp, value_col)
        mat_iter = _cooccurrence_matrix(tab, "iterative", sp, value_col)
        mat_delta = mat_iter - mat_random

        ax0 = axes[r, 0]
        im0 = ax0.imshow(mat_random, cmap=main_cmap, vmin=vmin, vmax=vmax)
        ax0.set_title(f"{sp.capitalize()} random", fontsize=12)

        ax1 = axes[r, 1]
        im1 = ax1.imshow(mat_iter, cmap=main_cmap, vmin=vmin, vmax=vmax)
        ax1.set_title(f"{sp.capitalize()} iterative", fontsize=12)

        ax2 = axes[r, 2]
        im2 = ax2.imshow(
            mat_delta,
            cmap="RdBu_r",
            vmin=-max_abs_delta if max_abs_delta > 0 else -1e-9,
            vmax=max_abs_delta if max_abs_delta > 0 else 1e-9,
        )
        ax2.set_title(f"{sp.capitalize()} iterative - random", fontsize=12)

        for ax in [ax0, ax1, ax2]:
            ax.set_xticks(np.arange(len(display)))
            ax.set_yticks(np.arange(len(display)))
            ax.set_xticklabels(display, rotation=30, ha="right", fontsize=8)
            ax.set_yticklabels(display, fontsize=8)

    cbar0 = fig.colorbar(im1, ax=axes[:, :2].ravel().tolist(), shrink=0.8)
    cbar0.set_label("Pair co-occurrence value", fontsize=10)
    cbar1 = fig.colorbar(im2, ax=axes[:, 2].ravel().tolist(), shrink=0.8)
    cbar1.set_label("Iterative - random delta", fontsize=10)

    fig.suptitle(
        "Label co-occurrence comparison by split (random vs iterative)",
        fontsize=14,
    )
    fig.subplots_adjust(left=0.08, right=0.92, top=0.93, bottom=0.10, wspace=0.35, hspace=0.35)
    fig.savefig(out_png, dpi=600)
    plt.close(fig)

def prevalence_by_group(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    rows = []
    for g, sub in df.groupby(group_col):
        n = len(sub)
        for lab in LABELS:
            pos = int(sub[lab].sum())
            rows.append(
                {
                    group_col: g,
                    "label": lab,
                    "n": n,
                    "positives": pos,
                    "prevalence": (pos / n) if n else np.nan,
                }
            )
    return pd.DataFrame(rows)


def prevalence_by_state(df: pd.DataFrame) -> pd.DataFrame:
    """State-level prevalence for each label plus an additional AnyLabel flag."""
    out = df.copy()
    out["AnyLabel"] = (out[LABELS].sum(axis=1) > 0).astype(int)

    rows = []
    for st, sub in out.groupby("State"):
        n = len(sub)
        for lab in LABELS + ["AnyLabel"]:
            pos = int(sub[lab].sum())
            rows.append(
                {
                    "State": st,
                    "StateAbbr": STATE_TO_ABBR.get(st, ""),
                    "label": lab,
                    "n": n,
                    "positives": pos,
                    "prevalence": (pos / n) if n else np.nan,
                }
            )
    return pd.DataFrame(rows)


def write_plotly_state_choropleths(state_tab: pd.DataFrame, out_dir: Path) -> None:
    """Write Plotly choropleths (HTML) for each label using USA state abbreviations.

    Produces one HTML per label. If Kaleido is available, also writes PNG.
    """
    if not _HAVE_PLOTLY:
        (out_dir / "map_NOTE_plotly_not_installed.txt").write_text(
            "Plotly is not installed; skipping choropleth map outputs. Install plotly (and kaleido for PNG export) to enable maps.\n"
        )
        return

    mappable = state_tab[state_tab["StateAbbr"].astype(str).str.len() == 2].copy()

    for lab in (LABELS + ["AnyLabel"]):
        sub = mappable[mappable["label"] == lab].copy()
        if sub.empty:
            continue

        pretty_lab = _pretty_label(lab) if lab in LABELS else lab

        fig = px.choropleth(
            sub,
            locations="StateAbbr",
            locationmode="USA-states",
            color="prevalence",
            scope="usa",
            hover_name="State",
            hover_data={
                "StateAbbr": True,
                "n": True,
                "positives": True,
                "prevalence": ":.4f",
            },
            title=f"Prevalence by state (choropleth): {pretty_lab}",
        )
        fig.update_layout(margin={"r": 0, "t": 40, "l": 0, "b": 0})

        html_path = out_dir / f"map_prevalence_state_{lab}.html"
        fig.write_html(str(html_path), include_plotlyjs="cdn")

        # Optional static export
        try:
            png_path = out_dir / f"map_prevalence_state_{lab}.png"
            fig.write_image(str(png_path), scale=2)
        except Exception:
            pass


def plot_prevalence_by_split(tab: pd.DataFrame, out_png: Path) -> None:
    labels = LABELS
    display_labels = DISPLAY_LABELS
    splits = ["train", "eval", "test"]
    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 4))
    for i, sp in enumerate(splits):
        sub = tab[tab["split"] == sp].set_index("label").reindex(labels)
        ax.bar(
            x + (i - 1) * width,
            sub["prevalence"].values,
            width,
            label=sp.capitalize(),
            color=HUSL_SPLIT_COLORS[i],
            edgecolor="black",
            linewidth=1.0,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(display_labels, rotation=30, ha="right", fontsize=10)
    ax.set_ylabel("Prevalence (fraction positive)", fontsize=12)
    ax.set_title("Label prevalence by split", fontsize=13)
    ax.legend(frameon=False, fontsize=10)
    ax.tick_params(axis="y", labelsize=10)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_png, dpi=600)
    plt.close(fig)


def plot_prevalence_by_year(tab: pd.DataFrame, out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))

    for i, lab in enumerate(LABELS):
        sub = tab[tab["label"] == lab].sort_values("IncidentYear")
        if sub.empty:
            continue
        ax.plot(
            sub["IncidentYear"].values,
            sub["prevalence"].values,
            marker="o",
            linewidth=2.0,
            markersize=5.0,
            label=_pretty_label(lab),
            color=HUSL_LABEL_COLORS[i],
        )

    ax.set_xlabel("Incident year", fontsize=12)
    ax.set_ylabel("Prevalence (fraction positive)", fontsize=12)
    ax.set_title("Label prevalence by year", fontsize=13)
    ax.legend(ncol=2, fontsize=9, frameon=False)
    ax.tick_params(axis="both", labelsize=10)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_png, dpi=600)
    plt.close(fig)


def plot_prevalence_by_division(tab: pd.DataFrame, out_png: Path) -> None:
    divisions = tab["Division"].unique().tolist()
    ordered = [d for d in DIVISION_TO_REGION.keys() if d in divisions] + [
        d for d in divisions if d not in DIVISION_TO_REGION
    ]
    divisions = ordered

    mat = np.full((len(divisions), len(LABELS)), np.nan, dtype=float)
    for i, div in enumerate(divisions):
        sub = tab[tab["Division"] == div].set_index("label")
        for j, lab in enumerate(LABELS):
            if lab in sub.index:
                mat[i, j] = float(sub.loc[lab, "prevalence"])

    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(mat, aspect="auto")

    ax.set_xticks(np.arange(len(DISPLAY_LABELS)))
    ax.set_xticklabels(DISPLAY_LABELS, rotation=30, ha="right", fontsize=10)
    ax.set_yticks(np.arange(len(divisions)))
    ax.set_yticklabels(divisions, fontsize=10)
    ax.set_title("Label prevalence by Census division", fontsize=13)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Prevalence", fontsize=11)
    cbar.ax.tick_params(labelsize=9)

    fig.tight_layout()
    fig.savefig(out_png, dpi=600)
    plt.close(fig)


def plot_prevalence_by_region(tab: pd.DataFrame, out_png: Path) -> None:
    regions = tab["Region"].unique().tolist()
    preferred = ["Northeast", "Midwest", "South", "West", "Puerto Rico"]
    ordered = [r for r in preferred if r in regions] + [r for r in regions if r not in preferred]
    regions = ordered

    mat = np.full((len(regions), len(LABELS)), np.nan, dtype=float)
    for i, reg in enumerate(regions):
        sub = tab[tab["Region"] == reg].set_index("label")
        for j, lab in enumerate(LABELS):
            if lab in sub.index:
                mat[i, j] = float(sub.loc[lab, "prevalence"])

    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(mat, aspect="auto")

    ax.set_xticks(np.arange(len(DISPLAY_LABELS)))
    ax.set_xticklabels(DISPLAY_LABELS, rotation=30, ha="right", fontsize=10)
    ax.set_yticks(np.arange(len(regions)))
    ax.set_yticklabels(regions, fontsize=10)
    ax.set_title("Label prevalence by Census region", fontsize=13)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Prevalence", fontsize=11)
    cbar.ax.tick_params(labelsize=9)

    fig.tight_layout()
    fig.savefig(out_png, dpi=600)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, default=Path("."))
    ap.add_argument("--train_seed", type=int, default=12345)
    ap.add_argument("--test_frac", type=float, default=0.10)
    ap.add_argument("--eval_frac", type=float, default=0.10)
    ap.add_argument(
        "--split_method",
        type=str,
        choices=SPLIT_METHOD_CHOICES,
        default="iterative",
        help="Method used to write splits.tsv for downstream training.",
    )
    ap.add_argument(
        "--benchmark_split_methods",
        action="store_true",
        help=(
            "If set, evaluate multiple split methods and write "
            "split_method_benchmark.tsv/json."
        ),
    )
    ap.add_argument(
        "--benchmark_methods",
        type=str,
        default=",".join(BENCHMARK_DEFAULT_METHODS),
        help=(
            "Comma-separated method list for benchmarking; supported values: "
            f"{BENCHMARK_DEFAULT_METHODS}"
        ),
    )
    ap.add_argument(
        "--split_group_col",
        type=str,
        default="SiteID",
        help="Group column for group-aware split methods.",
    )
    ap.add_argument(
        "--split_swap_iters",
        type=int,
        default=4000,
        help="Number of swap attempts for iterative_swap_refine.",
    )
    ap.add_argument(
        "--split_objective_pair_weight",
        type=float,
        default=0.25,
        help="Weight on pairwise co-occurrence drift in split-objective scoring.",
    )
    ap.add_argument(
        "--split_seed_search_trials",
        type=int,
        default=25,
        help="Number of seeds tested by iterative_seed_search.",
    )
    ap.add_argument(
        "--compare_split_methods",
        action="store_true",
        help="If set, compute and plot label co-occurrence for random and iterative splits.",
    )
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data_path)

    req = ["IncidentID", "IncidentYear", "SiteID"] + LABELS
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    for lab in LABELS:
        df[lab] = pd.to_numeric(df[lab], errors="coerce").fillna(0).astype(int)

    df = add_region_division(df)

    # --- Diagnostics: where do Unknown state/division/region values come from? ---
    unknown_mask = (df["State"] == "Unknown") | (df["Division"] == "Unknown") | (df["Region"] == "Unknown")
    if unknown_mask.any():
        unknown_df = df.loc[unknown_mask, ["IncidentID", "IncidentYear", "SiteID", "State", "Division", "Region"]].copy()
        # Aggregate by SiteID to see which sites fail mapping most often
        unknown_by_site = (
            unknown_df.groupby("SiteID")
            .size()
            .reset_index(name="n_rows")
            .sort_values("n_rows", ascending=False)
        )
        unknown_df.to_csv(args.out_dir / "unknown_rows.tsv", sep="\t", index=False)
        unknown_by_site.to_csv(args.out_dir / "unknown_by_siteid.tsv", sep="\t", index=False)

    benchmark_methods = _parse_method_list(args.benchmark_methods)
    benchmark_enabled = bool(args.benchmark_split_methods or args.split_method == "auto_best")
    benchmark_tab: Optional[pd.DataFrame] = None
    best_method_from_benchmark: Optional[str] = None
    selected_split_method = args.split_method
    if benchmark_enabled:
        benchmark_tab, best_method_from_benchmark = benchmark_split_methods(
            df=df,
            methods=benchmark_methods,
            train_seed=args.train_seed,
            test_frac=args.test_frac,
            eval_frac=args.eval_frac,
            group_col=args.split_group_col,
            swap_iters=args.split_swap_iters,
            pair_weight=args.split_objective_pair_weight,
            seed_search_trials=args.split_seed_search_trials,
        )
        benchmark_tab.to_csv(args.out_dir / "split_method_benchmark.tsv", sep="\t", index=False)
        (args.out_dir / "split_method_benchmark.json").write_text(
            benchmark_tab.to_json(orient="records", indent=2)
        )
        plot_split_method_benchmark(
            benchmark_tab,
            args.out_dir / "figure_split_method_benchmark.png",
        )
        if selected_split_method == "auto_best":
            selected_split_method = str(best_method_from_benchmark)

    splits = split(
        df,
        train_seed=args.train_seed,
        test_frac=args.test_frac,
        eval_frac=args.eval_frac,
        method=selected_split_method,
        group_col=args.split_group_col,
        swap_iters=args.split_swap_iters,
        swap_pair_weight=args.split_objective_pair_weight,
        seed_search_trials=args.split_seed_search_trials,
    )
    df = assign_splits(df, splits)

    # Save split membership (incident-level unique rows)
    df[["IncidentID", "IncidentYear", "SiteID", "State", "Region", "Division", "split"]].drop_duplicates().to_csv(
        args.out_dir / "splits.tsv", sep="\t", index=False
    )

    # Prevalence by split
    split_tab = prevalence_by_group(df, "split")
    split_tab.to_csv(args.out_dir / "label_prevalence_by_split.tsv", sep="\t", index=False)
    plot_prevalence_by_split(split_tab, args.out_dir / "figure_label_prevalence_by_split.png")

    if args.compare_split_methods:
        compare_methods = benchmark_methods if benchmark_enabled else ["random", "iterative"]
        co_parts: List[pd.DataFrame] = []
        for method_name in compare_methods:
            method_splits = split(
                df,
                train_seed=args.train_seed,
                test_frac=args.test_frac,
                eval_frac=args.eval_frac,
                method=method_name,
                group_col=args.split_group_col,
                swap_iters=args.split_swap_iters,
                swap_pair_weight=args.split_objective_pair_weight,
                seed_search_trials=args.split_seed_search_trials,
            )
            co_parts.append(
                cooccurrence_by_split(assign_splits(df, method_splits), method=method_name)
            )
        co_tab = pd.concat(co_parts, ignore_index=True)
        co_tab.to_csv(args.out_dir / "label_cooccurrence_by_method_split.tsv", sep="\t", index=False)
        if {"random", "iterative"}.issubset(set(compare_methods)):
            plot_cooccurrence_comparison(
                co_tab,
                value_col="pair_prevalence",
                out_png=args.out_dir / "figure_label_cooccurrence_by_split_method.png",
            )

    # Prevalence by year
    year_tab = prevalence_by_group(df, "IncidentYear")
    year_tab.to_csv(args.out_dir / "label_prevalence_by_year.tsv", sep="\t", index=False)
    plot_prevalence_by_year(year_tab, args.out_dir / "figure_label_prevalence_by_year.png")

    # Prevalence by division
    div_rows = []
    for (region, division), sub in df.groupby(["Region", "Division"]):
        n = len(sub)
        for lab in LABELS:
            pos = int(sub[lab].sum())
            div_rows.append(
                {
                    "Region": region,
                    "Division": division,
                    "label": lab,
                    "n": n,
                    "positives": pos,
                    "prevalence": (pos / n) if n else np.nan,
                }
            )
    div_tab = pd.DataFrame(div_rows)
    div_tab.to_csv(args.out_dir / "label_prevalence_by_division.tsv", sep="\t", index=False)
    plot_prevalence_by_division(div_tab, args.out_dir / "figure_label_prevalence_by_division.png")

    # Prevalence by broader Census region
    reg_rows = []
    for region, sub in df.groupby(["Region"]):
        n = len(sub)
        for lab in LABELS:
            pos = int(sub[lab].sum())
            reg_rows.append({"Region": region, "label": lab, "n": n, "positives": pos, "prevalence": (pos / n) if n else np.nan})
    reg_tab = pd.DataFrame(reg_rows)
    reg_tab.to_csv(args.out_dir / "label_prevalence_by_region.tsv", sep="\t", index=False)
    plot_prevalence_by_region(reg_tab, args.out_dir / "figure_label_prevalence_by_region.png")

    # State-level prevalence + choropleth maps
    state_tab = prevalence_by_state(df)
    state_tab.to_csv(args.out_dir / "label_prevalence_by_state.tsv", sep="\t", index=False)
    write_plotly_state_choropleths(state_tab, args.out_dir)

    summary = {
        "n_rows": int(len(df)),
        "n_unique_incidents": int(df["IncidentID"].astype(str).nunique()),
        "split_counts": df[["IncidentID", "split"]].drop_duplicates()["split"].value_counts().to_dict(),
        "split_seed": int(args.train_seed),
        "split_seed_eval_offset": 1,
        "split_method_requested": args.split_method,
        "split_method_selected": selected_split_method,
        "split_method": selected_split_method,
        "benchmark_split_methods": benchmark_enabled,
        "benchmark_methods": benchmark_methods if benchmark_enabled else [],
        "split_seed_search_trials": int(args.split_seed_search_trials),
        "best_method_from_benchmark": best_method_from_benchmark,
        "compare_split_methods": bool(args.compare_split_methods),
        "unknown_state_rows": int((df["State"] == "Unknown").sum()),
        "unknown_region_rows": int((df["Region"] == "Unknown").sum()),
        "unknown_division_rows": int((df["Division"] == "Unknown").sum()),
        "plotly_available": bool(_HAVE_PLOTLY),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print("Wrote analysis outputs to:", args.out_dir.resolve())


if __name__ == "__main__":
    main()
