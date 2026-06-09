#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform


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

DISPLAY_LABELS = {
    "RandomViolence_c": "Random violence",
    "Brawl_c": "Brawl",
    "DrugInvolvement_c": "Drug involvement",
    "Argument_c": "Argument",
    "IntimatePartnerViolence_c": "Intimate partner violence",
    "DeathAbuse_c": "Death or abuse",
    "SubstanceAbuseOther_c": "Substance abuse",
    "PrecipitatedbyOtherCrime_c": "Precipitated by other crime",
}


def _read_labels(csv_path: Path) -> pd.DataFrame:
    missing = [col for col in LABELS if col not in pd.read_csv(csv_path, nrows=0).columns]
    if missing:
        raise ValueError(f"Missing expected label columns: {', '.join(missing)}")
    labels = pd.read_csv(csv_path, usecols=LABELS)
    return labels.fillna(0).astype(int).clip(lower=0, upper=1)


def _cosine_cooccurrence(labels: pd.DataFrame) -> np.ndarray:
    y = labels.to_numpy(dtype=float)
    counts = y.T @ y
    positives = np.diag(counts)
    denom = np.sqrt(np.outer(positives, positives))
    with np.errstate(divide="ignore", invalid="ignore"):
        norm = counts / denom
    norm[~np.isfinite(norm)] = 0.0
    np.fill_diagonal(norm, 1.0)
    return norm


def _cluster_order(norm: np.ndarray) -> np.ndarray:
    distance = 1.0 - np.clip(norm, 0.0, 1.0)
    np.fill_diagonal(distance, 0.0)
    condensed = squareform(distance, checks=False)
    tree = linkage(condensed, method="average")
    return leaves_list(tree)


def make_figure(csv_path: Path, diagram_path: Path, out_prefix: Path) -> None:
    labels = _read_labels(csv_path)
    n_incidents = len(labels)
    label_counts = labels.sum(axis=0).sort_values(ascending=True)
    norm = _cosine_cooccurrence(labels)
    order = _cluster_order(norm)
    ordered_norm = norm[np.ix_(order, order)]
    ordered_labels = [DISPLAY_LABELS[LABELS[idx]] for idx in order]

    diagram = Image.open(diagram_path).convert("RGB")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(13.5, 11.0), constrained_layout=False)
    gs = GridSpec(
        nrows=2,
        ncols=2,
        figure=fig,
        height_ratios=[1.18, 1.0],
        width_ratios=[1.0, 1.05],
        hspace=0.28,
        wspace=0.28,
    )

    ax_a = fig.add_subplot(gs[0, :])
    ax_a.imshow(diagram)
    ax_a.axis("off")

    ax_b = fig.add_subplot(gs[1, 0])
    y_pos = np.arange(len(label_counts))
    colors = plt.cm.Set2(np.linspace(0.05, 0.95, len(label_counts)))
    ax_b.barh(y_pos, label_counts.values, color=colors, edgecolor="#333333", linewidth=0.6)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([DISPLAY_LABELS[label] for label in label_counts.index])
    ax_b.set_xlabel("Incidents")
    ax_b.set_xlim(0, max(label_counts.values) * 1.15)
    ax_b.grid(axis="x", color="#d9d9d9", linewidth=0.7)
    ax_b.set_axisbelow(True)
    for y, value in zip(y_pos, label_counts.values):
        pct = 100.0 * value / n_incidents
        ax_b.text(value + max(label_counts.values) * 0.015, y, f"{int(value):,} ({pct:.1f}%)", va="center", fontsize=9)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    ax_c = fig.add_subplot(gs[1, 1])
    im = ax_c.imshow(ordered_norm, cmap="YlGnBu", vmin=0.0, vmax=1.0)
    ax_c.set_xticks(np.arange(len(ordered_labels)))
    ax_c.set_yticks(np.arange(len(ordered_labels)))
    ax_c.set_xticklabels(ordered_labels, rotation=45, ha="right", rotation_mode="anchor")
    ax_c.set_yticklabels(ordered_labels)
    ax_c.set_aspect("equal")
    for spine in ax_c.spines.values():
        spine.set_visible(False)
    ax_c.set_xticks(np.arange(-0.5, len(ordered_labels), 1), minor=True)
    ax_c.set_yticks(np.arange(-0.5, len(ordered_labels), 1), minor=True)
    ax_c.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    ax_c.tick_params(which="minor", bottom=False, left=False)
    cbar = fig.colorbar(im, ax=ax_c, fraction=0.046, pad=0.04)
    cbar.set_label("Cosine-normalized co-occurrence")

    for ax, label in [(ax_a, "A)"), (ax_b, "B)"), (ax_c, "C)")]:
        ax.text(
            -0.035,
            1.03,
            label,
            transform=ax.transAxes,
            fontsize=15,
            fontweight="bold",
            va="bottom",
            ha="left",
        )

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_prefix.with_suffix(".png"), dpi=400, bbox_inches="tight")
    fig.savefig(out_prefix.with_suffix(".tiff"), dpi=400, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the manuscript dataset overview figure.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("../CDC-Reports/data/processed_new/multilabel_8_concat_incident.csv"),
        help="Incident-level modeling CSV.",
    )
    parser.add_argument(
        "--diagram",
        type=Path,
        default=Path("all_results/diagram/data_processing_pipeline_flowchart_16x9.tiff"),
        help="Rendered workflow diagram image.",
    )
    parser.add_argument(
        "--out-prefix",
        type=Path,
        default=Path("all_results/diagram/nvdrs_dataset_overview_panel"),
        help="Output prefix without extension.",
    )
    args = parser.parse_args()
    make_figure(args.data, args.diagram, args.out_prefix)


if __name__ == "__main__":
    main()
