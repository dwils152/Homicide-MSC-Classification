import pandas as pd
import numpy as np
from pathlib import Path
import argparse
import matplotlib.pyplot as plt
import seaborn as sns

def split_temporal(splits_path: Path) -> pd.DataFrame:
    df = pd.read_csv(splits_path, sep='\t', header=0)
    df.loc[df["IncidentYear"] <= 2019, "split"] = "train"
    df.loc[df["IncidentYear"] == 2020, "split"] = "eval"
    df.loc[df["IncidentYear"] == 2021, "split"] = "test"
    return df

def plot_temporal(splits_path: Path, out_dir: Path) -> None:
    df = pd.read_csv(splits_path, sep="\t", header=0)

    counts = df.groupby("IncidentYear").size().sort_index()

    total = counts.sum()
    cum_prop = (counts.cumsum() / total) if total else counts * 0.0
    colors = sns.color_palette("husl", 2)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax_freq = plt.subplots(figsize=(9, 4.5))
    ax_cum = ax_freq.twinx()

    l1 = ax_freq.plot(
        counts.index, counts.values,
        marker="s",
        label="Count (per year)",
        color=colors[0],
    )

    l2 = ax_cum.plot(
        cum_prop.index, cum_prop.values,
        marker="s",
        linestyle="--",
        label="Cumulative proportion",
        color=colors[1],
    )

    ax_freq.set_xlabel("IncidentYear")
    ax_freq.set_ylabel("Count (per year)")
    ax_cum.set_ylabel("Cumulative proportion")
    ax_cum.set_ylim(0.0, 1.0)

    ax_freq.set_title("Temporal frequency and cumulative proportion")
    ax_freq.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax_freq.legend(lines, labels, frameon=False, loc="best")

    fig.tight_layout()
    fig.savefig(out_dir / "temporal.png", dpi=600)
    plt.close(fig)

def run_temporal(args):
    df = split_temporal(args.splits_path)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "splits_temporal.tsv"
    df.to_csv(out_path, sep="\t", header=True, index=False)
    plot_temporal(out_path, args.out_dir)

def split_jurisdictional(
    splits_path: Path,
    train_seed: int = 12345,
    test_states=("New Jersey", "South Carolina"),
    train_frac: float = 0.80,
) -> pd.DataFrame:
    """Jurisdictional split.

    Strategy:
      - Put ALL incidents from the specified `test_states` into the `test` split.
      - For the remaining incidents (all other states), split deterministically by IncidentID into:
          * `train` = `train_frac` (default 0.80)
          * `eval`  = 1 - `train_frac` (default 0.20)

    Notes:
      - Uses IncidentID-level assignment to prevent leakage.
      - `train_seed` controls the shuffle of remaining IncidentIDs.
    """
    df = pd.read_csv(splits_path, sep="\t", header=0)

    required = {"IncidentID", "State"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"split_jurisdictional requires columns {sorted(required)}; missing: {sorted(missing)}")

    # Normalize for robust matching
    df = df.copy()
    df["IncidentID"] = df["IncidentID"].astype(str)
    df["State"] = df["State"].astype(str)

    # Default everything to train (we'll overwrite for eval/test below)
    df["split"] = "train"

    # 1) All incidents in test_states -> test
    test_mask = df["State"].isin(list(test_states))
    test_ids = set(df.loc[test_mask, "IncidentID"].unique().tolist())
    if len(test_ids) == 0:
        raise ValueError(f"No incidents found for test_states: {test_states}")
    df.loc[df["IncidentID"].isin(test_ids), "split"] = "test"

    # 2) Remaining incidents -> split into train/eval by IncidentID
    remaining_ids = df.loc[~df["IncidentID"].isin(test_ids), "IncidentID"].unique()
    n_remaining = len(remaining_ids)
    if n_remaining == 0:
        raise ValueError("No remaining incidents outside test_states to split into train/eval.")

    rng = np.random.RandomState(int(train_seed) if train_seed is not None else 12345)
    rng.shuffle(remaining_ids)

    # Compute train size; ensure both splits non-empty when possible
    train_frac_f = float(train_frac)
    if not (0.0 < train_frac_f < 1.0):
        raise ValueError(f"train_frac must be between 0 and 1 (exclusive); got {train_frac}")

    n_train = int(np.floor(train_frac_f * n_remaining))
    if n_remaining >= 2:
        n_train = max(1, min(n_train, n_remaining - 1))
    else:
        n_train = 1

    train_ids = set(remaining_ids[:n_train].tolist())
    eval_ids = set(remaining_ids[n_train:].tolist())

    # Assign eval; train is already default for remaining
    if len(eval_ids) > 0:
        df.loc[df["IncidentID"].isin(eval_ids), "split"] = "eval"

    return df


def plot_jurisdictional(splits_path: Path, out_dir: Path) -> None:
    """Plot frequency of incidents per state (or SiteID if State is unavailable)."""
    df = pd.read_csv(splits_path, sep="\t", header=0)

    # Prefer State if present; otherwise fall back to SiteID.
    group_col = "State" if "State" in df.columns else "SiteID"

    # Count incidents (IncidentID) if available; otherwise count rows.
    if "IncidentID" in df.columns:
        counts = df.groupby(group_col)["IncidentID"].nunique()
    else:
        counts = df.groupby(group_col).size()

    counts = counts.sort_values(ascending=False)

    out_dir.mkdir(parents=True, exist_ok=True)

    # Persist counts for downstream analysis
    counts.rename("count").to_frame().to_csv(out_dir / "incident_counts_by_state.tsv", sep="\t")

    # Dynamic figure height for readability
    n = int(len(counts))
    fig_h = max(6.0, min(18.0, 0.28 * n))

    # HUSL colors (one per bar)
    colors = sns.color_palette("husl", n) if n > 0 else []

    fig, ax = plt.subplots(figsize=(10, fig_h))
    ax.barh(counts.index.astype(str).values, counts.values, color=colors)
    ax.invert_yaxis()

    ax.set_xlabel("Incident count")
    ax.set_ylabel(group_col)
    ax.set_title("Incident frequency by state")
    ax.grid(True, axis="x", linestyle="--", linewidth=0.5, alpha=0.5)

    fig.tight_layout()
    fig.savefig(out_dir / "jurisdictional.png", dpi=600)
    plt.close(fig)


def run_jurisdictional(args):
    seed = args.train_seed if args.train_seed is not None else 12345
    df = split_jurisdictional(args.splits_path, train_seed=seed, train_frac=0.80)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "splits_jurisdictional.tsv"
    df.to_csv(out_path, sep="\t", header=True, index=False)
    plot_jurisdictional(out_path, args.out_dir)

def main(args) -> None:
    DISPATCH = {"temporal": run_temporal, "jurisdictional": run_jurisdictional}
    fn = DISPATCH.get(args.validation_method)
    if fn is None:
        raise ValueError(f"Unknown validation_method: {args.validation_method}")
    fn(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits_path", required=True, type=Path)
    parser.add_argument(
        "--validation_method",
        choices=["temporal", "jurisdictional"],
        required=True
    )
    parser.add_argument("--out_dir", required=False, type=Path, default=Path("."))
    parser.add_argument("--train_seed", required=False, type=int)
    args = parser.parse_args()
    main(args)