"""Plotting helper for Precision-Recall curves with iso-F metrics."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import hsv_to_rgb  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    fbeta_score,
    precision_recall_curve,
)

try:  # noqa: E402
    import seaborn as sns  # type: ignore
except ImportError:  # noqa: E402
    sns = None


_PLOT_STYLE = {
    "axes.titlesize": 18,
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 12,
}


def _husl_palette(n_colors: int) -> list[tuple[float, float, float]]:
    """Return an HUSL palette even if seaborn is unavailable."""
    if n_colors <= 0:
        return [(0.2, 0.2, 0.2)]
    if sns is not None:
        return sns.color_palette("husl", n_colors)
    hues = np.linspace(0, 1, n_colors, endpoint=False)
    return [tuple(hsv_to_rgb((h, 0.75, 0.85))) for h in hues]


def get_label_colors(label_names: Iterable[str]) -> dict[str, tuple[float, float, float]]:
    """Return a label -> RGB mapping using the Husl palette."""
    names = list(label_names)
    palette = _husl_palette(max(len(names), 1))
    return {name: palette[idx % len(palette)] for idx, name in enumerate(names)}


def _publication_rc():
    """Context manager for consistent publication-style plots."""
    return plt.rc_context(_PLOT_STYLE)


def _iso_f_curve(f_score: float, beta: float, num_points: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Return recall/precision pairs for a constant F-beta score curve."""
    if f_score <= 0 or f_score >= 1:
        return np.array([]), np.array([])
    beta_sq = beta ** 2
    min_recall = (f_score * beta_sq) / (1 + beta_sq) + 1e-6
    recall = np.linspace(min_recall, 1.0, num_points)
    denom = (1 + beta_sq) * recall - f_score * beta_sq
    precision = (f_score * recall) / np.clip(denom, 1e-12, None)
    mask = (precision > 0) & np.isfinite(precision)
    return recall[mask], precision[mask]


def plot_pr_with_iso_f1(
    label_name: str,
    labels: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    out_path: Path,
    beta: float = 1.0,
    iso_levels: Iterable[float] | None = None,
    operating_point: Mapping[str, float] | None = None,
    curve_color: tuple[float, float, float] | None = None,
    iso_color: tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> float:
    """Plot precision-recall curve with iso-F overlays and save to disk."""
    if iso_levels is None:
        iso_levels = [0.1 * i for i in range(1, 10)]

    precision, recall, _ = precision_recall_curve(labels, probs)
    auprc = average_precision_score(labels, probs)
    iso_levels = list(iso_levels)

    with _publication_rc():
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.step(
            recall,
            precision,
            where="post",
            color=curve_color if curve_color is not None else _husl_palette(1)[0],
            linewidth=2,
            label=f"PR (AUPRC={auprc:.3f})",
        )

        for idx, level in enumerate(iso_levels):
            r, p = _iso_f_curve(level, beta)
            if len(r) == 0:
                continue
            ax.plot(r, p, color=iso_color, alpha=0.4, linestyle="--", linewidth=1.3)
            ax.text(
                r[-1],
                p[-1],
                f"F{beta:.1f}={level:.1f}",
                fontsize=11,
                color=iso_color,
                ha="right",
                va="bottom",
            )

        if operating_point is not None:
            ax.scatter(
                operating_point.get("recall", 0.0),
                operating_point.get("precision", 0.0),
                color="black",
                s=60,
                linewidths=0.5,
                edgecolors="white",
                label=f"Threshold={threshold:.2f}",
            )

        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(label_name)
        ax.legend(loc="lower left", frameon=False)
        ax.grid(True, linestyle=":", alpha=0.4)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out_path, dpi=400)
        plt.close(fig)
    return float(auprc)


def plot_calibration_curves(
    labels: np.ndarray,
    probs: np.ndarray,
    label_names: Iterable[str],
    out_path: Path,
    n_bins: int = 10,
    label_colors: Mapping[str, tuple[float, float, float]] | None = None,
    legend_fontsize: int = 10,
    binning: str = "quantile",
    min_bin_size: int = 50,
    annotate_counts: bool = False,
) -> dict[str, tuple[float, float, float]]:
    """Plot per-label calibration curves with robust binning and return the mapping."""
    labels = np.asarray(labels)
    probs = np.asarray(probs)
    if labels.ndim != 2 or probs.ndim != 2:
        raise ValueError("Expected labels/probs to be 2D arrays for calibration plotting.")
    if labels.shape != probs.shape:
        raise ValueError(f"Labels/probs shape mismatch: {labels.shape} vs {probs.shape}")
    label_names = list(label_names)
    if len(label_names) != labels.shape[1]:
        raise ValueError("label_names length must match labels/probs second dimension.")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1.")
    if min_bin_size < 1:
        raise ValueError("min_bin_size must be >= 1.")
    binning = binning.lower()
    if binning not in {"quantile", "uniform"}:
        raise ValueError(f"Unsupported binning strategy: {binning}")
    colors = label_colors or get_label_colors(label_names)
    out_path = Path(out_path)

    with _publication_rc():
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.plot([0, 1], [0, 1], linestyle=":", color="black", linewidth=1.5, label="Perfect calibration")

        for idx, label in enumerate(label_names):
            label_probs = probs[:, idx]
            label_labels = labels[:, idx]
            finite_mask = np.isfinite(label_probs) & np.isfinite(label_labels)
            if not np.any(finite_mask):
                continue
            label_probs = label_probs[finite_mask]
            label_labels = label_labels[finite_mask]
            n_valid = label_probs.shape[0]

            effective_bins = min(n_bins, n_valid // min_bin_size)
            effective_bins = max(effective_bins, 1)

            if binning == "quantile":
                quantiles = np.linspace(0.0, 1.0, effective_bins + 1)
                edges = np.quantile(label_probs, quantiles)
                edges = np.unique(edges)
            else:
                edges = np.linspace(0.0, 1.0, effective_bins + 1)

            if edges.size < 3:
                continue

            bin_ids = np.digitize(label_probs, edges[1:-1])
            mean_pred: list[float] = []
            frac_pos: list[float] = []
            counts: list[int] = []
            for bin_idx in range(len(edges) - 1):
                bin_mask = bin_ids == bin_idx
                if not np.any(bin_mask):
                    continue
                bin_probs = label_probs[bin_mask]
                bin_labels = label_labels[bin_mask]
                mean_pred.append(float(np.mean(bin_probs)))
                frac_pos.append(float(np.mean(bin_labels)))
                counts.append(int(bin_mask.sum()))

            if not mean_pred:
                continue

            brier = float(np.mean((label_probs - label_labels) ** 2))
            ax.plot(
                mean_pred,
                frac_pos,
                marker="o",
                linewidth=2,
                markersize=5,
                color=colors[label],
                label=f"{label} (BS={brier:.2f})",
            )
            if annotate_counts:
                for x_val, y_val, count in zip(mean_pred, frac_pos, counts):
                    ax.annotate(
                        f"{count}",
                        (x_val, y_val),
                        textcoords="offset points",
                        xytext=(4, 4),
                        fontsize=8,
                        color=colors[label],
                    )

        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Fraction of positives")
        ax.set_title("Calibration Curves")
        ax.legend(loc="lower right", frameon=False, fontsize=legend_fontsize)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, linestyle=":", alpha=0.4)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out_path, dpi=400)
        plt.close(fig)
    return dict(colors)


def plot_threshold_curves(
    labels: np.ndarray,
    probs: np.ndarray,
    label_names: Iterable[str],
    thresholds: np.ndarray,
    out_path: Path,
    beta: float = 1.0,
    threshold_min: float = 0.0,
    threshold_max: float = 1.0,
    threshold_step: float = 0.01,
    label_colors: Mapping[str, tuple[float, float, float]] | None = None,
    max_cols: int = 4,
) -> dict[str, tuple[float, float, float]]:
    """Plot per-label F-beta curves over thresholds with selected markers."""
    labels = np.asarray(labels)
    probs = np.asarray(probs)
    thresholds = np.asarray(thresholds)
    if labels.ndim != 2 or probs.ndim != 2:
        raise ValueError("Expected labels/probs to be 2D arrays for threshold plotting.")
    if labels.shape != probs.shape:
        raise ValueError(f"Labels/probs shape mismatch: {labels.shape} vs {probs.shape}")
    label_names = list(label_names)
    if len(label_names) != labels.shape[1]:
        raise ValueError("label_names length must match labels/probs second dimension.")
    if thresholds.shape[0] != labels.shape[1]:
        raise ValueError("thresholds length must match labels/probs second dimension.")
    if threshold_step <= 0:
        raise ValueError("threshold_step must be > 0.")
    if max_cols < 1:
        raise ValueError("max_cols must be >= 1.")

    colors = label_colors or get_label_colors(label_names)
    out_path = Path(out_path)

    grid_end = threshold_max + 1e-9
    threshold_grid = np.arange(threshold_min, grid_end, threshold_step)
    n_labels = len(label_names)
    ncols = min(max_cols, n_labels)
    nrows = int(np.ceil(n_labels / ncols))

    with _publication_rc():
        fig, axes = plt.subplots(
            nrows=nrows,
            ncols=ncols,
            figsize=(4.0 * ncols, 3.0 * nrows),
            sharex=True,
            sharey=True,
        )
        axes_list = np.atleast_1d(axes).ravel()

        for idx, label in enumerate(label_names):
            ax = axes_list[idx]
            label_probs = probs[:, idx]
            label_targets = labels[:, idx]
            f_beta_vals: list[float] = []
            for thr in threshold_grid:
                preds = (label_probs >= thr).astype(int)
                f_beta_vals.append(float(fbeta_score(label_targets, preds, beta=beta, zero_division=0)))

            color = colors[label]
            ax.plot(threshold_grid, f_beta_vals, color=color, linewidth=2)

            selected_thr = float(thresholds[idx])
            selected_preds = (label_probs >= selected_thr).astype(int)
            selected_f = float(fbeta_score(label_targets, selected_preds, beta=beta, zero_division=0))
            ax.axvline(selected_thr, color=color, linestyle="--", linewidth=1)
            ax.scatter([selected_thr], [selected_f], color=color, s=30, zorder=3)

            ax.set_title(label)
            ax.grid(True, linestyle=":", alpha=0.4)

        for j in range(n_labels, len(axes_list)):
            fig.delaxes(axes_list[j])

        fig.suptitle(f"Threshold selection curves (F{beta:.1f})", y=1.02)
        fig.supxlabel("Threshold")
        fig.supylabel(f"F{beta:.1f}")
        for ax in axes_list[:n_labels]:
            ax.set_xlim(threshold_min, threshold_max)
            ax.set_ylim(0.0, 1.0)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out_path, dpi=400, bbox_inches="tight")
        plt.close(fig)

    return dict(colors)
