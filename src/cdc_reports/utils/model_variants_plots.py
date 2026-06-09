#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
from itertools import combinations
from typing import Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt

# Slightly larger default fonts for publication
plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "figure.titlesize": 16,
})

# Optional: husl palette via seaborn if available
try:
    import seaborn as sns  # type: ignore
    _HAS_SEABORN = True
except Exception:
    sns = None
    _HAS_SEABORN = False

from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

METRIC_TITLES = {
    "test_auprc_micro": "Micro AUPRC",
    "test_auprc_macro": "Macro AUPRC",
    "test_f1_micro": "Micro F1",
    "test_f1_macro": "Macro F1",
}
PANEL_LETTERS = tuple("abcdefghijklmnopqrstuvwxyz")
HEATMAP_DELTA_LABEL = "Median paired Δ (row - column)"
HEATMAP_SIG_NOTE = r"* denotes BH-adjusted $p \leq 0.05$"
HEATMAP_CBAR_LABEL_FONTSIZE = 15
HEATMAP_CBAR_TICK_FONTSIZE = 13
HEATMAP_CBAR_LABEL_PAD = 10
HEATMAP_STAR_FONTSIZE = 12


def _format_heatmap_colorbar(cbar: plt.colorbar.Colorbar) -> None:
    cbar.set_label(
        f"{HEATMAP_DELTA_LABEL}\n{HEATMAP_SIG_NOTE}",
        fontsize=HEATMAP_CBAR_LABEL_FONTSIZE,
        labelpad=HEATMAP_CBAR_LABEL_PAD,
    )
    cbar.ax.xaxis.label.set_linespacing(1.25)
    cbar.ax.tick_params(labelsize=HEATMAP_CBAR_TICK_FONTSIZE)


def save_figure_variants(
    fig: plt.Figure,
    out_prefix: str,
    formats: List[str] | None = None,
    dpi: int = 300,
) -> List[str]:
    """Save a figure to all requested publication formats and return written paths."""
    requested_formats = formats or ["pdf", "tiff", "eps"]
    written: List[str] = []
    for fmt in requested_formats:
        out_path = f"{out_prefix}.{fmt}"
        fig.savefig(out_path, dpi=dpi, format=fmt)
        written.append(out_path)
    return written


def parse_label_path(s: str) -> Tuple[str, str]:
    if "=" in s:
        label, path = s.split("=", 1)
        return label.strip(), path.strip()
    # If no explicit label, use the filename as the raw label.
    # The canonical_model_name() function will later map this to a pretty name.
    path = s.strip()
    label = os.path.basename(path)
    return label, path


def canonical_model_name(raw_label: str) -> str:
    """Map raw labels to manuscript-friendly canonical names."""
    s = raw_label.lower()

    loss_display = None
    if "weighted_bce_pairwise" in s:
        loss_display = "Weighted BCE + Pairwise"
    elif "focal_pairwise" in s:
        loss_display = "Focal + Pairwise"
    elif "crf_style" in s:
        loss_display = "CRF-Style Loss"
    elif "conditional_bce" in s:
        loss_display = "Conditional BCE"
    elif re.search(r"(^|[^a-z])asymmetric([^a-z]|$)", s):
        loss_display = "Asymmetric Loss"
    elif re.search(r"(^|[^a-z])focal([^a-z]|$)", s):
        loss_display = "Focal Loss"
    elif "baseline_bce" in s:
        loss_display = "Binary Cross-Entropy"

    architecture_display = None
    if "classifier_chains" in s:
        architecture_display = "Classifier Chains"
    elif "classifier_chain" in s:
        architecture_display = "Classifier Chain"
    elif "label_graph" in s:
        architecture_display = "Label Graph"

    # Order matters: check specific families before the generic 'bert' catch-all.
    if "distilbert" in s:
        model_display = "DistilBERT"
    elif "deberta" in s:
        model_display = "DeBERTa"
    elif "roberta" in s:
        model_display = "RoBERTa"
    elif "clinicalbert" in s or "clinical-bert" in s:
        model_display = "ClinicalBERT"
    elif "legal-bert" in s or "legalbert" in s:
        model_display = "LegalBERT"
    elif "flan-t5" in s or "flant5" in s:
        model_display = "Flan-T5"
    elif "colbert" in s:
        model_display = "ColBERT"
    elif "xlnet" in s:
        model_display = "XLNet"
    elif "bert" in s:
        model_display = "BERT"
    else:
        model_display = raw_label

    if loss_display is not None and architecture_display is not None:
        return f"{model_display}: {loss_display} + {architecture_display}"
    if loss_display is not None:
        return f"{model_display}: {loss_display}"
    return model_display


def make_unique_names(names: List[str]) -> List[str]:
    """If canonicalization produces duplicates, append '#2', '#3', ... to keep keys unique."""
    counts: Dict[str, int] = {}
    out: List[str] = []
    for n in names:
        counts[n] = counts.get(n, 0) + 1
        out.append(n if counts[n] == 1 else f"{n}#{counts[n]}")
    return out


def _canonicalize_inputs(inputs: List[str]) -> Dict[str, str]:
    """Parse label=path inputs and return a display_label->path mapping using canonical names."""
    raw_labels: List[str] = []
    paths: List[str] = []
    EXCLUDE_BASENAMES = {
        "dmis-lab-biobert-base-cased-v1.1_lr_1e-05_wd_0.0_aggregated_metrics.json",
    }

    for s in inputs:
        raw_label, path = parse_label_path(s)

        base = os.path.basename(path)
        if base in EXCLUDE_BASENAMES or "biobert" in raw_label.lower() or "biobert" in base.lower():
            continue

        raw_labels.append(raw_label)
        paths.append(path)

    if len(raw_labels) < 2:
        raise ValueError(
            "After excluding BioBERT, fewer than 2 models remain for plotting. "
            "Check your inputs."
        )

    canonical = [canonical_model_name(r) for r in raw_labels]
    display_labels = make_unique_names(canonical)

    return {disp: p for disp, p in zip(display_labels, paths)}


def load_json(path: str) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def align_models(metric_files: Dict[str, str], metric: str) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Align all models on the intersection of seed_order.
    Returns:
      common_seeds, {label: values_aligned}
    """
    seeds_by_model = {}
    vals_by_model = {}

    for label, path in metric_files.items():
        data = load_json(path)
        if "seed_order" not in data:
            raise KeyError(f"{path}: missing 'seed_order'")
        if metric not in data:
            raise KeyError(f"{path}: missing metric '{metric}'")

        seeds = np.asarray(data["seed_order"], dtype=int)
        vals = np.asarray(data[metric]["values"], dtype=float)
        if len(seeds) != len(vals):
            raise ValueError(f"{path}: '{metric}' values length != seed_order length")

        seeds_by_model[label] = seeds
        vals_by_model[label] = vals

    common = set(seeds_by_model[next(iter(seeds_by_model))].tolist())
    for s in seeds_by_model.values():
        common &= set(s.tolist())
    common = sorted(common)
    if len(common) < 2:
        raise ValueError(f"Not enough overlapping seeds across models for metric '{metric}' (common={len(common)})")

    common_seeds = np.asarray(common, dtype=int)

    aligned = {}
    for label in seeds_by_model:
        idx = {int(seed): i for i, seed in enumerate(seeds_by_model[label].tolist())}
        aligned[label] = np.asarray([vals_by_model[label][idx[int(s)]] for s in common_seeds], dtype=float)

    return common_seeds, aligned


def husl_palette(n: int) -> List:
    if _HAS_SEABORN:
        return sns.color_palette("husl", n)
    # fallback: matplotlib cycle
    cmap = plt.get_cmap("tab10")
    return [cmap(i % 10) for i in range(n)]


def order_models(aligned: Dict[str, np.ndarray], higher_is_better: bool = True) -> List[str]:
    items = [(k, float(np.mean(v))) for k, v in aligned.items()]
    items.sort(key=lambda x: x[1], reverse=higher_is_better)
    return [k for k, _ in items]


def write_summary_tsv(out_path: str, metric_to_aligned: Dict[str, Dict[str, np.ndarray]], order: List[str]) -> None:
    lines = ["metric\tmodel\tn_seeds\tmean\tstd\n"]
    for metric, aligned in metric_to_aligned.items():
        for model in order:
            v = aligned[model]
            lines.append(
                f"{metric}\t{model}\t{len(v)}\t{np.mean(v):.6g}\t{np.std(v, ddof=1) if len(v)>1 else float('nan'):.6g}\n"
            )
    with open(out_path, "w") as f:
        f.writelines(lines)


def _set_square_axes(ax: plt.Axes, square_axes: bool) -> None:
    if square_axes and hasattr(ax, "set_box_aspect"):
        ax.set_box_aspect(1)


def _plot_box_scatter(
    ax: plt.Axes,
    data: List[np.ndarray],
    labels: List[str],
    colors: List,
    *,
    point_alpha: float,
    point_size: float,
    show_violin: bool,
    square_axes: bool,
    jitter_seed: int,
) -> None:
    x = np.arange(len(labels))

    if show_violin:
        parts = ax.violinplot(data, positions=x, showmeans=False, showextrema=False, widths=0.85)
        for i, pc in enumerate(parts["bodies"]):
            pc.set_facecolor(colors[i])
            pc.set_edgecolor("black")
            pc.set_alpha(0.22)

    bp = ax.boxplot(
        data,
        positions=x,
        widths=0.42,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="black", linewidth=1.5),
        whiskerprops=dict(color="black", linewidth=1.1),
        capprops=dict(color="black", linewidth=1.1),
    )
    for i, box in enumerate(bp["boxes"]):
        box.set_facecolor(colors[i])
        box.set_alpha(0.72)
        box.set_edgecolor("black")
        box.set_linewidth(1.1)

    rng = np.random.default_rng(jitter_seed)
    for i, vals in enumerate(data):
        jitter = (rng.random(len(vals)) - 0.5) * 0.16
        ax.scatter(
            np.full_like(vals, x[i], dtype=float) + jitter,
            vals,
            s=point_size,
            alpha=point_alpha,
            linewidths=1.15,
            edgecolors=colors[i],
            color=colors[i],
            zorder=3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_axisbelow(True)
    ax.grid(True, axis="both", alpha=0.25)
    _set_square_axes(ax, square_axes)


def _common_ylim_from_nested(nested_arrays: List[List[np.ndarray]], pad_frac: float = 0.06) -> Tuple[float, float]:
    vals = np.concatenate([np.concatenate(group) for group in nested_arrays if group], axis=0)
    vmin = float(np.min(vals))
    vmax = float(np.max(vals))
    if np.isclose(vmin, vmax):
        pad = 0.05 if np.isclose(vmax, 0.0) else abs(vmax) * pad_frac
        return vmin - pad, vmax + pad
    span = vmax - vmin
    pad = span * pad_frac
    lower = max(0.0, vmin - pad)
    upper = min(1.0, vmax + pad)
    return lower, upper


def _panel_title(panel_idx: int, metric: str) -> str:
    metric_title = METRIC_TITLES.get(metric, metric)
    if panel_idx < len(PANEL_LETTERS):
        return f"({PANEL_LETTERS[panel_idx]}) {metric_title}"
    return metric_title


def _panel_letter(panel_idx: int) -> str:
    if panel_idx < len(PANEL_LETTERS):
        return PANEL_LETTERS[panel_idx].upper()
    return ""


def _add_panel_annotation(ax: plt.Axes, panel_idx: int) -> None:
    label = _panel_letter(panel_idx)
    if not label:
        return
    y_pos = 1.015 if panel_idx < 4 else 1.01
    ax.text(
        -0.07,
        y_pos,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=19,
        fontweight="bold",
    )


def _plot_pairwise_heatmap(
    ax: plt.Axes,
    metric: str,
    aligned: Dict[str, np.ndarray],
    order: List[str],
    *,
    square_axes: bool,
    title_style: str = "full",
    med: np.ndarray | None = None,
    sig: np.ndarray | None = None,
    vlim: float | None = None,
    cmap: str = "RdBu_r",
):
    if med is None or sig is None:
        med, sig = wilcoxon_pairwise_matrix(aligned, order, alpha=0.05)
    im_kwargs = {"aspect": "equal", "cmap": cmap}
    if vlim is not None and np.isfinite(vlim) and vlim > 0:
        im_kwargs.update({"vmin": -vlim, "vmax": vlim})
    im = ax.imshow(med, **im_kwargs)
    if title_style == "metric_only":
        ax.set_title(METRIC_TITLES.get(metric, metric))
    else:
        ax.set_title(f"Pairwise median Δ (row - column): {METRIC_TITLES.get(metric, metric)}")
    ax.set_xticks(np.arange(len(order)))
    ax.set_yticks(np.arange(len(order)))
    ax.set_xticklabels(order, rotation=45, ha="right")
    ax.set_yticklabels(order)

    for i in range(len(order)):
        for j in range(len(order)):
            if i == j:
                continue
            if sig[i, j]:
                ax.text(j, i, "*", ha="center", va="center", fontsize=HEATMAP_STAR_FONTSIZE, fontweight="bold")

    _set_square_axes(ax, square_axes)
    return im


def plot_performance_panel(
    metric_to_aligned: Dict[str, Dict[str, np.ndarray]],
    order: List[str],
    out_prefix: str,
    *,
    point_alpha: float,
    point_size: float,
    show_violin: bool,
    square_axes: bool,
) -> None:
    metrics = list(metric_to_aligned.keys())
    row_height = 5.4 if square_axes else 4.8
    fig_width = max(4.6 * len(metrics), 12.0)
    fig, axes = plt.subplots(
        1,
        len(metrics),
        figsize=(fig_width, row_height),
        constrained_layout=True,
        sharey=True,
    )
    axes = np.atleast_1d(axes)

    colors = husl_palette(len(order))
    panel_data = [[metric_to_aligned[metric][m] for m in order] for metric in metrics]
    common_ylim = _common_ylim_from_nested(panel_data)

    for metric_idx, (ax, metric) in enumerate(zip(axes, metrics)):
        aligned = metric_to_aligned[metric]
        data = [aligned[m] for m in order]
        _plot_box_scatter(
            ax,
            data,
            order,
            colors,
            point_alpha=point_alpha,
            point_size=point_size,
            show_violin=show_violin,
            square_axes=square_axes,
            jitter_seed=1000 + metric_idx,
        )
        ax.set_title(METRIC_TITLES.get(metric, metric))
        ax.set_ylim(*common_ylim)
        if metric_idx > 0:
            ax.tick_params(labelleft=False)

    axes[0].set_ylabel("Performance")

    fig.suptitle("Model performance across seeds (paired by seed_order)", fontsize=14)
    save_figure_variants(fig, out_prefix, dpi=300)
    plt.close(fig)


def wilcoxon_pairwise_matrix(
    aligned: Dict[str, np.ndarray],
    order: List[str],
    alpha: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      med_diff[i,j] = median(A_i - A_j)
      sig[i,j] = True if BH-FDR significant for pair (i,j), computed over all pairs.
    """
    n = len(order)
    med = np.full((n, n), np.nan, dtype=float)

    pvals = []
    pairs = []
    for i, j in combinations(range(n), 2):
        a = aligned[order[i]]
        b = aligned[order[j]]
        med[i, j] = float(np.median(a - b))
        med[j, i] = -med[i, j]

        # Wilcoxon
        d = a - b
        if np.all(d == 0):
            p = 1.0
        else:
            p = float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)
        pvals.append(p)
        pairs.append((i, j))

    if len(pvals) > 0:
        _, qvals, _, _ = multipletests(pvals, alpha=alpha, method="fdr_bh")
    else:
        qvals = []

    sig = np.zeros((n, n), dtype=bool)
    for (i, j), q in zip(pairs, qvals):
        if float(q) <= alpha:
            sig[i, j] = True
            sig[j, i] = True

    return med, sig


def plot_pairwise_heatmaps(
    metric_to_aligned: Dict[str, Dict[str, np.ndarray]],
    order: List[str],
    out_prefix: str,
    *,
    square_axes: bool,
) -> None:
    metrics = list(metric_to_aligned.keys())
    row_height = 6.0 if square_axes else 5.0
    fig_width = max(4.9 * len(metrics), 12.0)
    fig, axes = plt.subplots(1, len(metrics), figsize=(fig_width, row_height), constrained_layout=True)
    axes = np.atleast_1d(axes)
    heatmap_results = {
        metric: wilcoxon_pairwise_matrix(metric_to_aligned[metric], order, alpha=0.05)
        for metric in metrics
    }
    med_mats = [med for med, _ in heatmap_results.values()]
    finite_vals = np.concatenate([np.abs(m[np.isfinite(m)]) for m in med_mats if np.isfinite(m).any()])
    shared_vlim = float(np.max(finite_vals)) if finite_vals.size else 1.0

    for ax, metric in zip(axes, metrics):
        aligned = metric_to_aligned[metric]
        med, sig = heatmap_results[metric]
        _plot_pairwise_heatmap(
            ax,
            metric,
            aligned,
            order,
            square_axes=square_axes,
            med=med,
            sig=sig,
            vlim=shared_vlim,
        )

    sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=plt.Normalize(vmin=-shared_vlim, vmax=shared_vlim))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, orientation="horizontal", fraction=0.05, pad=0.12, shrink=0.6)
    _format_heatmap_colorbar(cbar)

    save_figure_variants(fig, out_prefix, dpi=1200)
    plt.close(fig)


def plot_rank_stability(metric: str, aligned: Dict[str, np.ndarray], order: List[str], out_prefix: str) -> None:
    """
    Two-panel: rank distribution + P(best).
    """
    # ranks per seed
    models = order
    mat = np.vstack([aligned[m] for m in models])  # shape: (k, n)
    k, n = mat.shape

    # rank within each seed (higher is better)
    ranks = np.zeros((k, n), dtype=int)
    for s in range(n):
        vals = mat[:, s]
        # argsort descending -> rank 1 best
        idx = np.argsort(-vals)
        for r, mi in enumerate(idx, start=1):
            ranks[mi, s] = r

    colors = husl_palette(k)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)

    # rank distribution (white boxplots for publication)
    bp = axes[0].boxplot(
        [ranks[i, :] for i in range(k)],
        showfliers=False,
        patch_artist=True,
        medianprops=dict(color="black", linewidth=1.4),
        boxprops=dict(edgecolor="black", linewidth=1.2),
        whiskerprops=dict(color="black", linewidth=1.2),
        capprops=dict(color="black", linewidth=1.2),
    )
    for box in bp["boxes"]:
        box.set_facecolor("white")
        box.set_alpha(1.0)

    axes[0].set_xticks(np.arange(1, k + 1))
    axes[0].set_xticklabels(models, rotation=45, ha="right")
    axes[0].set_ylabel("Rank (1 = best)")
    axes[0].set_title("Rank distribution across seeds")

    # P(best)
    p_best = np.mean(ranks == 1, axis=1)
    axes[1].bar(np.arange(k), p_best, color=colors, alpha=0.8)
    axes[1].set_xticks(np.arange(k))
    axes[1].set_xticklabels(models, rotation=45, ha="right")
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("Fraction of seeds ranked #1")
    axes[1].set_title("Stability: probability of being best")

    fig.suptitle(f"Rank stability for {metric} (paired by seed)", fontsize=14)
    save_figure_variants(fig, out_prefix, dpi=300)
    plt.close(fig)


def plot_baseline_deltas(
    metric_to_aligned: Dict[str, Dict[str, np.ndarray]],
    order: List[str],
    baseline_label: str,
    out_prefix: str,
    *,
    point_alpha: float,
    point_size: float,
    show_violin: bool,
    square_axes: bool,
) -> None:
    metrics = list(metric_to_aligned.keys())

    if baseline_label not in order:
        raise ValueError(f"Baseline label '{baseline_label}' not found among models: {order}")

    models = [m for m in order if m != baseline_label]
    colors = husl_palette(len(models))

    row_height = 5.4 if square_axes else 4.8
    fig_width = max(4.6 * len(metrics), 12.0)
    fig, axes = plt.subplots(1, len(metrics), figsize=(fig_width, row_height), constrained_layout=True)
    axes = np.atleast_1d(axes)

    for metric_idx, (ax, metric) in enumerate(zip(axes, metrics)):
        aligned = metric_to_aligned[metric]
        base = aligned[baseline_label]

        deltas = [aligned[m] - base for m in models]
        _plot_box_scatter(
            ax,
            deltas,
            models,
            colors,
            point_alpha=point_alpha,
            point_size=point_size,
            show_violin=show_violin,
            square_axes=square_axes,
            jitter_seed=2000 + metric_idx,
        )
        ax.axhline(0.0, linestyle="--", linewidth=1.2, color="black", alpha=0.6)
        ax.set_title(f"Δ vs baseline ({baseline_label}): {METRIC_TITLES.get(metric, metric)}")

    fig.suptitle("Paired deltas versus baseline model (per seed)", fontsize=14)
    save_figure_variants(fig, out_prefix, dpi=300)
    plt.close(fig)


def plot_performance_heatmap_panel(
    metric_to_aligned: Dict[str, Dict[str, np.ndarray]],
    order: List[str],
    out_prefix: str,
    *,
    point_alpha: float,
    point_size: float,
    show_violin: bool,
    square_axes: bool,
) -> None:
    metrics = list(metric_to_aligned.keys())
    n_cols = len(metrics)
    col_width = 4.2 if square_axes else 4.1
    row_height = 5.1 if square_axes else 4.7
    fig = plt.figure(figsize=(max(col_width * n_cols, 16.0), row_height * 2 + 1.6))
    gs = fig.add_gridspec(
        5,
        n_cols,
        height_ratios=[0.12, 1.0, 0.01, 1.0, 0.10],
        left=0.075,
        right=0.99,
        top=0.97,
        bottom=0.15,
        wspace=0.02 if square_axes else 0.04,
        hspace=0.12,
    )
    title_ax_top = fig.add_subplot(gs[0, :])
    title_ax_top.axis("off")
    title_ax_bottom = fig.add_subplot(gs[2, :])
    title_ax_bottom.axis("off")
    axes = np.empty((2, n_cols), dtype=object)
    for metric_idx in range(n_cols):
        axes[0, metric_idx] = fig.add_subplot(gs[1, metric_idx])
        axes[1, metric_idx] = fig.add_subplot(gs[3, metric_idx])
    cbar_ax = fig.add_subplot(gs[4, 1:-1] if n_cols > 2 else gs[4, :])
    heatmap_row_shift = 0.014
    for heat_ax in axes[1, :]:
        pos = heat_ax.get_position()
        heat_ax.set_position([pos.x0, pos.y0 + heatmap_row_shift, pos.width, pos.height])
    cbar_pos = cbar_ax.get_position()
    colorbar_shift = 0.055
    cbar_ax.set_position([cbar_pos.x0, cbar_pos.y0 - colorbar_shift, cbar_pos.width, cbar_pos.height])
    colors = husl_palette(len(order))
    panel_data = [[metric_to_aligned[metric][m] for m in order] for metric in metrics]
    common_ylim = _common_ylim_from_nested(panel_data)
    heatmap_results = {
        metric: wilcoxon_pairwise_matrix(metric_to_aligned[metric], order, alpha=0.05)
        for metric in metrics
    }
    med_mats = [med for med, _ in heatmap_results.values()]
    finite_vals = np.concatenate([np.abs(m[np.isfinite(m)]) for m in med_mats if np.isfinite(m).any()])
    shared_vlim = float(np.max(finite_vals)) if finite_vals.size else 1.0

    for metric_idx, metric in enumerate(metrics):
        aligned = metric_to_aligned[metric]
        data = [aligned[m] for m in order]

        perf_ax = axes[0, metric_idx]
        _plot_box_scatter(
            perf_ax,
            data,
            order,
            colors,
            point_alpha=point_alpha,
            point_size=point_size,
            show_violin=show_violin,
            square_axes=square_axes,
            jitter_seed=3000 + metric_idx,
        )
        if hasattr(perf_ax, "set_box_aspect"):
            perf_ax.set_box_aspect(1)
        perf_ax.set_title(METRIC_TITLES.get(metric, metric), pad=12, fontsize=20)
        _add_panel_annotation(perf_ax, metric_idx)
        perf_ax.set_ylim(*common_ylim)
        perf_ax.tick_params(axis="x", which="both", labelbottom=False, bottom=False)
        perf_ax.tick_params(axis="y", labelsize=16)
        if metric_idx > 0:
            perf_ax.tick_params(labelleft=False)

        heat_ax = axes[1, metric_idx]
        med, sig = heatmap_results[metric]
        _plot_pairwise_heatmap(
            heat_ax,
            metric,
            aligned,
            order,
            square_axes=square_axes,
            title_style="metric_only",
            med=med,
            sig=sig,
            vlim=shared_vlim,
        )
        heat_ax.set_title("")
        _add_panel_annotation(heat_ax, n_cols + metric_idx)
        if metric_idx == 0:
            heat_ax.tick_params(axis="y", which="both", labelleft=True, left=True, labelsize=12)
        else:
            heat_ax.tick_params(axis="y", which="both", labelleft=False, left=False)
        heat_ax.tick_params(axis="x", labelsize=12)

    axes[0, 0].set_ylabel("Performance", fontsize=18)
    sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=plt.Normalize(vmin=-shared_vlim, vmax=shared_vlim))
    sm.set_array([])
    cbar = fig.colorbar(
        sm,
        cax=cbar_ax,
        orientation="horizontal",
    )
    _format_heatmap_colorbar(cbar)
    save_figure_variants(fig, out_prefix, dpi=600)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="Paths to aggregated_metrics.json (optionally label=path)")
    ap.add_argument("--metrics", nargs="+", required=True)
    ap.add_argument("--out_dir", default=".")
    ap.add_argument("--baseline_label", default=None, help="Label to use as baseline for delta plots")
    ap.add_argument(
        "--performance_style",
        choices=["violin_box", "box_only"],
        default="violin_box",
        help="Use box-only plots or layered violin+box plots for seed distributions.",
    )
    ap.add_argument("--point_alpha", type=float, default=0.55, help="Alpha for seed-level points.")
    ap.add_argument("--point_size", type=float, default=12.0, help="Marker size for seed-level points.")
    ap.add_argument("--square_axes", action="store_true", help="Render square subplot panels when supported.")
    ap.add_argument(
        "--write_combined_panel",
        action="store_true",
        help="Also write a 2x4 panel with performance plots above their corresponding heatmaps.",
    )
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    metric_files = _canonicalize_inputs(args.inputs)

    # Align once per metric
    metric_to_aligned: Dict[str, Dict[str, np.ndarray]] = {}
    common_seeds_ref = None
    for metric in args.metrics:
        seeds, aligned = align_models(metric_files, metric)
        metric_to_aligned[metric] = aligned
        if common_seeds_ref is None:
            common_seeds_ref = seeds
        else:
            # not strictly required, but helpful sanity check
            if len(seeds) != len(common_seeds_ref) or np.any(seeds != common_seeds_ref):
                # allow (intersection could differ across metrics), but warn by not failing
                pass

    # Choose a stable ordering based on micro-AUPRC if present; else first metric
    metric_for_order = "test_auprc_micro" if "test_auprc_micro" in metric_to_aligned else args.metrics[0]
    order = order_models(metric_to_aligned[metric_for_order], higher_is_better=True)

    # Baseline label selection
    baseline = args.baseline_label
    if baseline is None:
        baseline = next((label for label in order if "Binary Cross-Entropy" in label), None)
        if baseline is None:
            baseline = "BERT" if "BERT" in order else order[0]

    show_violin = args.performance_style == "violin_box"

    # Outputs
    write_summary_tsv(os.path.join(args.out_dir, "model_summary_for_plots.tsv"), metric_to_aligned, order)

    plot_performance_panel(
        metric_to_aligned,
        order,
        os.path.join(args.out_dir, "performance_panel"),
        point_alpha=args.point_alpha,
        point_size=args.point_size,
        show_violin=show_violin,
        square_axes=args.square_axes,
    )
    plot_pairwise_heatmaps(
        metric_to_aligned,
        order,
        os.path.join(args.out_dir, "pairwise_heatmaps"),
        square_axes=args.square_axes,
    )
    plot_rank_stability(metric_for_order, metric_to_aligned[metric_for_order], order, os.path.join(args.out_dir, "rank_stability"))
    plot_baseline_deltas(
        metric_to_aligned,
        order,
        baseline,
        os.path.join(args.out_dir, "baseline_deltas"),
        point_alpha=args.point_alpha,
        point_size=args.point_size,
        show_violin=show_violin,
        square_axes=args.square_axes,
    )
    if args.write_combined_panel:
        plot_performance_heatmap_panel(
            metric_to_aligned,
            order,
            os.path.join(args.out_dir, "performance_heatmap_panel"),
            point_alpha=args.point_alpha,
            point_size=args.point_size,
            show_violin=show_violin,
            square_axes=args.square_axes,
        )

    extra_output = "performance_heatmap_panel.(pdf|tiff|eps), " if args.write_combined_panel else ""
    print(
        "Wrote: performance_panel.(pdf|tiff|eps), "
        "pairwise_heatmaps.(pdf|tiff|eps), "
        "rank_stability.(pdf|tiff|eps), "
        "baseline_deltas.(pdf|tiff|eps), "
        f"{extra_output}"
        "model_summary_for_plots.tsv"
    )


if __name__ == "__main__":
    main()
