#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import re
import textwrap
from pathlib import Path
from string import ascii_uppercase
from typing import Sequence

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from cdc_reports.utils.plot_pr_iso_f1 import get_label_colors
from cdc_reports.utils.shap_utils import (
    accumulate_feature_stats,
    feature_stats_to_df,
    get_top_spans,
    merge_token_sequences,
)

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

STOPWORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "by",
    "for",
    "from",
    "in",
    "into",
    "of",
    "on",
    "or",
    "the",
    "to",
    "unknown",
    "was",
    "were",
    "with",
    "her",
    "his",
    "their",
}

RC_PARAMS = {
    "axes.titlesize": 21,
    "axes.labelsize": 20,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "font.size": 17,
    "legend.fontsize": 15,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}

PANEL_FIGSIZE = (19.2, 8.5)
PANEL_GRID_KWARGS = {
    "left": 0.075,
    "right": 0.985,
    "top": 0.948,
    "bottom": 0.105,
    "wspace": 0.90,
    "hspace": 0.40,
}
PANEL_LETTER_FONTSIZE = 24
PANEL_SPINE_LINEWIDTH = 2.3
PANEL_TICK_LINEWIDTH = 1.8


def _coerce_token_sequence(tokens_like) -> list[str]:
    tokens = tokens_like.tolist() if isinstance(tokens_like, np.ndarray) else tokens_like
    if isinstance(tokens, str):
        return [tokens]
    return [str(tok) for tok in tokens]


def _get_token_shap_vector(values_like, label_idx: int, n_labels: int) -> np.ndarray:
    values = np.asarray(values_like)
    if values.ndim != 2:
        raise ValueError(f"Expected per-example SHAP values with ndim=2, got shape={values.shape}")
    if values.shape[1] == n_labels:
        return np.asarray(values[:, label_idx], dtype=float)
    if values.shape[0] == n_labels:
        return np.asarray(values[label_idx, :], dtype=float)
    raise ValueError(f"Unsupported per-example SHAP values shape: {values.shape}")


def _normalize_feature_text(text: str) -> str:
    normalized = str(text).replace("\u00a0", " ")
    normalized = re.sub(r"\s+", " ", normalized).strip()
    normalized = re.sub(r"\s+([,.;:!?])", r"\1", normalized)
    normalized = re.sub(r"([(\[])\s+", r"\1", normalized)
    normalized = re.sub(r"\s+([)\]])", r"\1", normalized)
    normalized = normalized.strip(" ,.;:!?()[]{}\"'")
    return normalized.lower()


def humanize_label_name(name: str) -> str:
    label = name[:-2] if name.endswith("_c") else name
    label = label.replace("_", " ")
    label = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", label)
    label = re.sub(r"\bprecipitatedby\b", "precipitated by", label, flags=re.IGNORECASE)
    label = re.sub(r"\s+", " ", label)
    return label.strip().title() if label.strip() else name


def format_panel_title(name: str) -> str:
    return name


def format_feature_label(text: str, width: int = 18) -> str:
    text = str(text)
    text = text.replace("/", "/\u200b")
    return "\n".join(textwrap.wrap(text, width=width, break_long_words=False, break_on_hyphens=False))


def add_panel_letter(ax, letter: str) -> None:
    ax.text(
        -0.36,
        1.13,
        letter,
        transform=ax.transAxes,
        fontsize=PANEL_LETTER_FONTSIZE,
        fontweight="bold",
        va="top",
        ha="left",
    )


def style_publication_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color("black")
        ax.spines[side].set_linewidth(PANEL_SPINE_LINEWIDTH)
    ax.tick_params(width=PANEL_TICK_LINEWIDTH)


def _keep_token(token: str) -> bool:
    token = _normalize_feature_text(token)
    if not token:
        return False
    if len(token) < 2:
        return False
    return any(ch.isalpha() for ch in token)


REFINED_TOKEN_EXCLUDE = {
    "age",
    "arrests",
    "available",
    "b/m",
    "cme",
    "does",
    "gender",
    "mg/dl",
    "media",
    "native",
    "provide",
    "race",
    "reports",
    "shr",
    "specified",
    "suspect(s",
    "tox",
    "unknown",
    "w/m",
    "y/o",
}


def _keep_refined_panel_token(token: str) -> bool:
    token = _normalize_feature_text(token)
    if not _keep_token(token):
        return False
    if token in REFINED_TOKEN_EXCLUDE:
        return False
    if re.fullmatch(r"\d{1,3}-year-old", token):
        return False
    if "(" in token or ")" in token:
        return False
    return True


def _keep_phrase(phrase: str) -> bool:
    phrase = _normalize_feature_text(phrase)
    if not phrase:
        return False
    words = phrase.split()
    if len(words) < 2:
        return False
    if words[-1] in STOPWORDS:
        return False
    content_words = [word for word in words if word not in STOPWORDS]
    return len(content_words) >= 1 and any(ch.isalpha() for ch in phrase)


def _prune_redundant_phrases(df: pd.DataFrame, top_k: int) -> pd.DataFrame:
    kept_rows = []
    kept_norms: list[str] = []
    for row in df.itertuples(index=False):
        phrase = str(row.phrase)
        phrase_norm = f" {phrase} "
        if any(phrase_norm in kept or kept in phrase_norm for kept in kept_norms):
            continue
        kept_rows.append(row._asdict())
        kept_norms.append(phrase_norm)
        if len(kept_rows) >= top_k:
            break
    return pd.DataFrame(kept_rows)


def build_publication_summaries(
    shap_npz: Path,
    labels: Sequence[str],
    phrase_max_len: int,
    spans_per_example: int,
    restrict_to_true_positives: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, int, dict[str, int]]:
    npz = np.load(shap_npz, allow_pickle=True)
    values = npz["values"]
    data = npz["data"]
    labels_true = npz["labels_true"] if "labels_true" in npz.files else None
    n_examples = int(len(data))
    if labels_true is not None:
        label_counts = {
            label: int(np.asarray(labels_true)[:, label_idx].sum())
            for label_idx, label in enumerate(labels)
        }
    else:
        label_counts = {label: n_examples for label in labels}

    token_stats: dict[tuple[str, str], dict[str, float]] = {}
    phrase_stats: dict[tuple[str, str], dict[str, float]] = {}

    for i in range(n_examples):
        tokens = _coerce_token_sequence(data[i])
        word_map = merge_token_sequences(tokens)
        words = [word for word, _ in word_map]
        if not words:
            continue

        for label_idx, label in enumerate(labels):
            if restrict_to_true_positives and labels_true is not None and int(labels_true[i, label_idx]) != 1:
                continue

            token_shap = _get_token_shap_vector(values[i], label_idx, len(labels))
            max_idx = len(token_shap) - 1
            word_shap_values = []
            for _, indices in word_map:
                safe_idx = [j for j in indices if 0 <= j <= max_idx]
                word_shap_values.append(float(token_shap[safe_idx].sum()) if safe_idx else 0.0)
            word_shap_values = np.asarray(word_shap_values, dtype=float)

            token_features = [
                (_normalize_feature_text(word), value)
                for word, value in zip(words, word_shap_values.tolist())
                if _keep_token(word)
            ]
            if token_features:
                accumulate_feature_stats(token_stats, label, token_features)

            top_spans = get_top_spans(word_map, word_shap_values, phrase_max_len, spans_per_example)
            phrase_features = [
                (_normalize_feature_text(span["phrase"]), span["shap_sum"])
                for span in top_spans
                if _keep_phrase(span["phrase"])
            ]
            if phrase_features:
                accumulate_feature_stats(phrase_stats, label, phrase_features)

    token_df = feature_stats_to_df(
        token_stats,
        feature_col="token_or_word",
        mean_abs_col="mean_abs_shap",
        mean_signed_col="mean_signed_shap",
    )
    phrase_df = feature_stats_to_df(
        phrase_stats,
        feature_col="phrase",
        mean_abs_col="mean_abs_shap_sum",
        mean_signed_col="mean_signed_shap_sum",
    )

    token_df["coverage"] = token_df["count_examples_appeared"] / max(n_examples, 1)
    phrase_df["coverage"] = phrase_df["count_examples_appeared"] / max(n_examples, 1)
    return token_df, phrase_df, n_examples, label_counts


def filter_publication_summaries(
    token_df: pd.DataFrame,
    phrase_df: pd.DataFrame,
    labels: Sequence[str],
    min_token_support: int,
    min_phrase_support: int,
    positive_only: bool,
    top_k_per_label: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    token_out = token_df.copy()
    phrase_out = phrase_df.copy()

    if positive_only:
        token_out = token_out[token_out["mean_signed_shap"] > 0]
        phrase_out = phrase_out[phrase_out["mean_signed_shap_sum"] > 0]

    token_out = token_out[token_out["count_examples_appeared"] >= min_token_support]
    phrase_out = phrase_out[phrase_out["count_examples_appeared"] >= min_phrase_support]

    token_parts = []
    phrase_parts = []
    for label in labels:
        label_tokens = token_out[token_out["label"] == label].sort_values(
            ["mean_abs_shap", "count_examples_appeared"], ascending=[False, False]
        )
        token_parts.append(label_tokens.head(top_k_per_label))

        label_phrases = phrase_out[phrase_out["label"] == label].sort_values(
            ["mean_abs_shap_sum", "count_examples_appeared"], ascending=[False, False]
        )
        phrase_parts.append(_prune_redundant_phrases(label_phrases, top_k_per_label))

    token_pub = pd.concat(token_parts, ignore_index=True) if token_parts else token_out.iloc[0:0].copy()
    phrase_pub = pd.concat(phrase_parts, ignore_index=True) if phrase_parts else phrase_out.iloc[0:0].copy()
    return token_pub, phrase_pub


def build_signed_token_contribution_table(
    token_df: pd.DataFrame,
    labels: Sequence[str],
    min_token_support: int,
    top_k_per_label: int,
    refined_tokens_only: bool = False,
) -> pd.DataFrame:
    rows = []
    supported = token_df[token_df["count_examples_appeared"] >= min_token_support].copy()
    if refined_tokens_only:
        supported = supported[supported["token_or_word"].map(_keep_refined_panel_token)].copy()

    for label in labels:
        label_df = supported[supported["label"] == label].copy()
        positive_df = label_df[label_df["mean_signed_shap"] > 0].sort_values(
            ["mean_signed_shap", "count_examples_appeared"],
            ascending=[False, False],
        )
        negative_df = label_df[label_df["mean_signed_shap"] < 0].copy()
        negative_df["abs_signed_shap"] = negative_df["mean_signed_shap"].abs()
        negative_df = negative_df.sort_values(
            ["abs_signed_shap", "count_examples_appeared"],
            ascending=[False, False],
        )

        for direction, direction_df in (("positive", positive_df), ("negative", negative_df)):
            for rank, row in enumerate(direction_df.head(top_k_per_label).itertuples(index=False), start=1):
                rows.append(
                    {
                        "label": label,
                        "direction": direction,
                        "rank": rank,
                        "token_or_word": row.token_or_word,
                        "mean_signed_shap": row.mean_signed_shap,
                        "mean_abs_shap": row.mean_abs_shap,
                        "count_examples_appeared": row.count_examples_appeared,
                        "coverage": row.coverage,
                    }
                )

    return pd.DataFrame(
        rows,
        columns=[
            "label",
            "direction",
            "rank",
            "token_or_word",
            "mean_signed_shap",
            "mean_abs_shap",
            "count_examples_appeared",
            "coverage",
        ],
    )


def plot_publication_panel(
    df: pd.DataFrame,
    labels: Sequence[str],
    text_col: str,
    value_col: str,
    support_col: str,
    out_path_base: Path,
    panel_title: str,
) -> None:
    import matplotlib.pyplot as plt

    if df.empty:
        return

    label_colors = get_label_colors(labels)
    with plt.rc_context(RC_PARAMS):
        fig = plt.figure(figsize=PANEL_FIGSIZE)
        gs = fig.add_gridspec(2, 4, **PANEL_GRID_KWARGS)
        axes = []

        for idx, label in enumerate(labels):
            ax = fig.add_subplot(gs[idx // 4, idx % 4])
            axes.append(ax)
            add_panel_letter(ax, ascii_uppercase[idx])
            ax.set_box_aspect(1)
            ax.set_title(format_panel_title(humanize_label_name(label)))

            label_df = df[df["label"] == label].copy()
            if label_df.empty:
                ax.text(
                    0.5,
                    0.5,
                    "No recurring cues\nmet support threshold",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=14,
                )
                ax.set_xticks([])
                ax.set_yticks([])
                continue

            color = label_colors[label]
            plot_df = label_df.iloc[::-1]
            y_positions = np.arange(len(plot_df))
            ax.barh(
                y_positions,
                plot_df[value_col],
                height=0.62,
                color=color,
                edgecolor="black",
                linewidth=0.9,
            )
            ax.set_yticks(y_positions)
            ax.set_yticklabels([format_feature_label(value) for value in plot_df[text_col]])
            ax.grid(axis="x", linestyle=":", alpha=0.35, linewidth=0.9)
            ax.tick_params(axis="y", labelsize=17.0, pad=8)
            ax.tick_params(axis="x", labelsize=16.0)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines["left"].set_color("0.75")
            ax.spines["bottom"].set_color("0.75")
            ax.margins(y=0.08)

            max_value = float(plot_df[value_col].max()) if len(plot_df) else 0.0
            offset = max(max_value * 0.025, 0.02)
            ax.set_xlim(0.0, max_value + (offset * 8.0))
            for y_pos, value, support in zip(y_positions, plot_df[value_col], plot_df[support_col]):
                ax.text(
                    float(value) + offset,
                    y_pos,
                    f"n={int(support)}",
                    va="center",
                    ha="left",
                    fontsize=16.0,
                )
            if idx // 4 == 1:
                ax.set_xlabel("Mean |SHAP|", fontsize=20)

        fig.savefig(out_path_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
        fig.savefig(out_path_base.with_suffix(".pdf"), bbox_inches="tight")
        fig.savefig(out_path_base.with_suffix(".eps"), bbox_inches="tight")
        plt.close(fig)


def plot_signed_token_panel(
    signed_token_df: pd.DataFrame,
    labels: Sequence[str],
    label_counts: dict[str, int],
    out_path_base: Path,
    figsize: tuple[float, float] = (20.5, 12.2),
    hspace: float = 0.36,
    y_label_fontsize: float = 15.5,
    support_fontsize: float = 13.5,
    x_tick_fontsize: float = 13.5,
    x_label_fontsize: float = 19.0,
    title_fontsize: float = 20.0,
    center_line_width: float = 2.0,
    bar_height: float = 0.72,
    y_margin: float = 0.04,
    row_spacing: float = 1.0,
    sort_by_signed_value: bool = False,
) -> None:
    import matplotlib.pyplot as plt

    if signed_token_df.empty:
        return

    label_colors = get_label_colors(labels)
    max_abs = float(signed_token_df["mean_signed_shap"].abs().max())
    x_limit = max(max_abs * 1.18, 0.5)

    with plt.rc_context(RC_PARAMS):
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(
            2,
            4,
            left=0.070,
            right=0.985,
            top=0.930,
            bottom=0.085,
            wspace=0.82,
            hspace=hspace,
        )

        for idx, label in enumerate(labels):
            ax = fig.add_subplot(gs[idx // 4, idx % 4])
            add_panel_letter(ax, ascii_uppercase[idx])
            ax.set_title(
                f"{format_panel_title(humanize_label_name(label))}\nN={label_counts.get(label, 0)}",
                fontsize=title_fontsize,
                pad=8,
            )

            label_df = signed_token_df[signed_token_df["label"] == label].copy()
            if label_df.empty:
                ax.text(
                    0.5,
                    0.5,
                    "No recurring cues\nmet support threshold",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=13,
                )
                ax.set_xlim(-x_limit, x_limit)
                ax.set_xticks([])
                ax.set_yticks([])
                continue

            if sort_by_signed_value:
                plot_df = label_df.sort_values("mean_signed_shap", ascending=True).reset_index(drop=True)
            else:
                negative_df = label_df[label_df["direction"] == "negative"].sort_values("rank", ascending=False)
                positive_df = label_df[label_df["direction"] == "positive"].sort_values("rank", ascending=True)
                plot_df = pd.concat([negative_df, positive_df], ignore_index=True)
            full_span = max(len(plot_df) - 1, 1)
            compressed_span = full_span * row_spacing
            y_start = (full_span - compressed_span) / 2
            y_positions = y_start + np.arange(len(plot_df)) * row_spacing
            values = plot_df["mean_signed_shap"].astype(float).to_numpy()
            colors = [
                "#8a8f98" if direction == "negative" else label_colors[label]
                for direction in plot_df["direction"]
            ]

            ax.barh(
                y_positions,
                values,
                height=bar_height,
                color=colors,
                edgecolor="black",
                linewidth=1.6,
                alpha=0.92,
            )
            ax.axvline(0.0, color="0.25", linewidth=center_line_width)
            ax.set_yticks(y_positions)
            ax.set_yticklabels(
                [format_feature_label(value, width=16) for value in plot_df["token_or_word"]],
                fontsize=y_label_fontsize,
            )
            ax.set_xlim(-x_limit, x_limit)
            ax.grid(axis="x", linestyle=":", alpha=0.30, linewidth=0.8)
            ax.tick_params(axis="x", labelsize=x_tick_fontsize)
            ax.tick_params(axis="y", pad=6)
            if idx // 4 == 0:
                ax.tick_params(axis="x", labelbottom=False)
            style_publication_axes(ax)
            ax.set_ylim(-0.50 - y_margin, full_span + 0.50 + y_margin)

            offset = x_limit * 0.025
            for y_pos, value, support in zip(y_positions, values, plot_df["count_examples_appeared"]):
                if value >= 0:
                    x_pos = value + offset
                    ha = "left"
                else:
                    x_pos = value - offset
                    ha = "right"
                ax.text(
                    x_pos,
                    y_pos,
                    f"n={int(support)}",
                    va="center",
                    ha=ha,
                    fontsize=support_fontsize,
                    color="#263238",
                )
            if idx // 4 == 1:
                ax.set_xlabel("Mean signed SHAP value", fontsize=x_label_fontsize)

        fig.savefig(out_path_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
        fig.savefig(out_path_base.with_suffix(".pdf"), bbox_inches="tight")
        fig.savefig(out_path_base.with_suffix(".eps"), bbox_inches="tight")
        plt.close(fig)


def plot_redacted_force_summary(
    token_df: pd.DataFrame,
    labels: Sequence[str],
    out_path_base: Path,
    negative_token_df: pd.DataFrame | None = None,
    target_labels: Sequence[str] = ("RandomViolence_c", "Brawl_c"),
    top_k: int = 5,
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch

    if token_df.empty:
        return

    label_colors = get_label_colors(labels)
    panel_specs: list[tuple[str, str, pd.DataFrame]] = [
        ("positive", label, token_df) for label in target_labels
    ]
    if negative_token_df is not None and not negative_token_df.empty:
        panel_specs.extend(("negative", label, negative_token_df) for label in target_labels)

    with plt.rc_context(RC_PARAMS):
        fig, axes = plt.subplots(
            nrows=len(panel_specs),
            ncols=1,
            figsize=(16.4, 3.35 * len(panel_specs)),
            sharex=False,
        )
        axes = np.atleast_1d(axes)

        for idx, (ax, (direction, label, source_df)) in enumerate(zip(axes, panel_specs)):
            label_df = source_df[source_df["label"] == label].copy()
            if label_df.empty:
                ax.axis("off")
                continue

            if direction == "negative":
                label_df = label_df[label_df["mean_signed_shap"] < 0].copy()
                label_df["plot_strength"] = label_df["mean_signed_shap"].abs()
                label_df = label_df.sort_values(
                    ["plot_strength", "count_examples_appeared"],
                    ascending=[False, False],
                ).head(top_k)
                sign = -1.0
                evidence_label = "aggregate negative evidence"
            else:
                label_df = label_df[label_df["mean_signed_shap"] > 0].copy()
                label_df["plot_strength"] = label_df["mean_signed_shap"]
                label_df = label_df.sort_values(
                    ["plot_strength", "count_examples_appeared"],
                    ascending=[False, False],
                ).head(top_k)
                sign = 1.0
                evidence_label = "aggregate positive evidence"
            if label_df.empty:
                ax.axis("off")
                continue

            color = label_colors.get(label, (0.3, 0.3, 0.3))
            strengths = label_df["plot_strength"].astype(float).to_numpy()
            total_strength = float(strengths.sum())
            signed_total = sign * total_strength
            xmax = max(total_strength * 1.08, 1.0)

            ax.axhline(0.0, color=color, linewidth=12, alpha=0.22, solid_capstyle="round")
            ax.axvline(0.0, color="0.25", linewidth=1.7)
            ax.scatter([0.0], [0.0], s=80, color="0.25", zorder=5)

            cursor = 0.0
            for token_idx, row in enumerate(label_df.itertuples(index=False)):
                strength = max(float(row.plot_strength), 0.0)
                start = cursor
                end = cursor + (sign * strength)
                cursor = end
                if strength <= 0:
                    continue
                arrow = FancyArrowPatch(
                    (start, 0.0),
                    (end, 0.0),
                    arrowstyle="-|>",
                    mutation_scale=28,
                    linewidth=9,
                    color=color,
                    alpha=0.78,
                    shrinkA=0,
                    shrinkB=0,
                    zorder=4,
                )
                ax.add_patch(arrow)
                y_text = 0.32 if token_idx % 2 == 0 else -0.32
                if token_idx == len(label_df) - 1:
                    y_text = -0.32
                ax.text(
                    (start + end) / 2.0,
                    y_text,
                    f"{format_feature_label(getattr(row, 'token_or_word'), width=14)}\n{sign * strength:.2f}",
                    ha="center",
                    va="center",
                    fontsize=15,
                    bbox={
                        "boxstyle": "round,pad=0.22",
                        "facecolor": "white",
                        "edgecolor": color,
                        "linewidth": 1.5,
                        "alpha": 0.95,
                    },
                )

            add_panel_letter(ax, ascii_uppercase[idx])
            ax.set_title(
                f"{format_panel_title(humanize_label_name(label))} - {direction} evidence",
                loc="left",
                pad=10,
            )
            reference_x = 0.01 if direction == "positive" else 0.985
            reference_ha = "left" if direction == "positive" else "right"
            reference_y = 0.74 if direction == "positive" else 0.18
            ax.text(
                reference_x,
                reference_y,
                "reference",
                transform=ax.transAxes,
                ha=reference_ha,
                va="center",
                color="0.35",
                fontsize=15,
            )
            summary_x = 0.985 if direction == "positive" else 0.015
            summary_ha = "right" if direction == "positive" else "left"
            summary_y = 0.78 if direction == "positive" else 0.88
            ax.text(
                summary_x,
                summary_y,
                f"{evidence_label}\n{signed_total:.2f}",
                transform=ax.transAxes,
                ha=summary_ha,
                va="center",
                color="0.25",
                fontsize=15,
            )
            if direction == "negative":
                ax.set_xlim(-xmax, 0.03 * xmax)
            else:
                ax.set_xlim(-0.03 * xmax, xmax)
            ax.set_ylim(-0.72, 0.72)
            ax.set_yticks([])
            ax.spines[["top", "left", "right"]].set_visible(False)
            ax.spines["bottom"].set_color("0.75")
            ax.grid(axis="x", linestyle=":", alpha=0.25, linewidth=0.9)
            ax.set_xlabel("Mean signed SHAP contribution, support-filtered true-positive examples")

        fig.tight_layout(h_pad=2.0)
        fig.savefig(out_path_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
        fig.savefig(out_path_base.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(fig)


def write_summary_markdown(
    out_path: Path,
    phrase_df: pd.DataFrame,
    token_df: pd.DataFrame,
    signed_token_df: pd.DataFrame,
    labels: Sequence[str],
    n_examples: int,
    min_phrase_support: int,
    min_token_support: int,
    restrict_to_true_positives: bool,
) -> None:
    lines = [
        "# Publication SHAP Summary",
        "",
        f"Explained examples: {n_examples}",
        f"Phrase minimum support: {min_phrase_support}",
        f"Token minimum support: {min_token_support}",
        f"Restricted to true-positive cases per label: {restrict_to_true_positives}",
        "",
    ]

    for label in labels:
        lines.append(f"## {label}")
        label_phrases = phrase_df[phrase_df["label"] == label]
        label_tokens = token_df[token_df["label"] == label]

        if label_phrases.empty:
            lines.append("- No recurring phrase cues met the publication support threshold.")
        else:
            top_phrases = [
                f"{row.phrase} (mean_abs={row.mean_abs_shap_sum:.2f}, n={int(row.count_examples_appeared)})"
                for row in label_phrases.itertuples(index=False)
            ]
            lines.append("- Top recurring phrases: " + "; ".join(top_phrases))

        if label_tokens.empty:
            lines.append("- No recurring token cues met the publication support threshold.")
        else:
            top_tokens = [
                f"{row.token_or_word} (mean_abs={row.mean_abs_shap:.2f}, n={int(row.count_examples_appeared)})"
                for row in label_tokens.head(5).itertuples(index=False)
            ]
            lines.append("- Top recurring tokens: " + "; ".join(top_tokens))

        label_signed = signed_token_df[signed_token_df["label"] == label]
        for direction in ("positive", "negative"):
            direction_df = label_signed[label_signed["direction"] == direction]
            if direction_df.empty:
                continue
            signed_tokens = [
                f"{row.token_or_word} (mean_signed={row.mean_signed_shap:.2f}, n={int(row.count_examples_appeared)})"
                for row in direction_df.itertuples(index=False)
            ]
            lines.append(f"- Top {direction} signed token contributions: " + "; ".join(signed_tokens))
        lines.append("")

    out_path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Create publication-ready SHAP summaries from saved shap_values.npz.")
    parser.add_argument("--shap_npz", type=Path, required=True)
    parser.add_argument("--config_json", type=Path, default=None)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--phrase_max_len", type=int, default=3)
    parser.add_argument("--spans_per_example", type=int, default=5)
    parser.add_argument("--min_token_support", type=int, default=5)
    parser.add_argument("--min_phrase_support", type=int, default=3)
    parser.add_argument("--top_k_per_label", type=int, default=5)
    parser.add_argument("--include_negative", action="store_true", default=False)
    parser.add_argument("--use_all_explained_cases", dest="restrict_to_true_positives", action="store_false")
    parser.set_defaults(restrict_to_true_positives=True)
    args = parser.parse_args()

    labels = LABELS
    if args.config_json is not None and args.config_json.exists():
        config = json.loads(args.config_json.read_text())
        labels = config.get("labels", LABELS)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    token_df, phrase_df, n_examples, label_counts = build_publication_summaries(
        args.shap_npz,
        labels,
        phrase_max_len=args.phrase_max_len,
        spans_per_example=args.spans_per_example,
        restrict_to_true_positives=args.restrict_to_true_positives,
    )
    token_pub, phrase_pub = filter_publication_summaries(
        token_df,
        phrase_df,
        labels,
        min_token_support=args.min_token_support,
        min_phrase_support=args.min_phrase_support,
        positive_only=not args.include_negative,
        top_k_per_label=args.top_k_per_label,
    )
    negative_token_pub = token_df[
        (token_df["mean_signed_shap"] < 0)
        & (token_df["count_examples_appeared"] >= args.min_token_support)
    ].copy()
    negative_token_pub["abs_signed_shap"] = negative_token_pub["mean_signed_shap"].abs()
    negative_token_parts = []
    for label in labels:
        label_negative = negative_token_pub[negative_token_pub["label"] == label].sort_values(
            ["abs_signed_shap", "count_examples_appeared"],
            ascending=[False, False],
        )
        negative_token_parts.append(label_negative.head(args.top_k_per_label))
    negative_token_pub = (
        pd.concat(negative_token_parts, ignore_index=True)
        if negative_token_parts
        else negative_token_pub.iloc[0:0].copy()
    )
    signed_token_pub = build_signed_token_contribution_table(
        token_df,
        labels,
        min_token_support=args.min_token_support,
        top_k_per_label=args.top_k_per_label,
    )
    refined_signed_token_pub = build_signed_token_contribution_table(
        token_df,
        labels,
        min_token_support=args.min_token_support,
        top_k_per_label=args.top_k_per_label,
        refined_tokens_only=True,
    )

    token_pub.to_csv(args.out_dir / "publication_top_tokens_by_label.tsv", sep="\t", index=False)
    phrase_pub.to_csv(args.out_dir / "publication_top_phrases_by_label.tsv", sep="\t", index=False)
    negative_token_pub.to_csv(args.out_dir / "publication_negative_tokens_by_label.tsv", sep="\t", index=False)
    signed_token_pub.to_csv(
        args.out_dir / "publication_signed_token_contributions_by_label.tsv",
        sep="\t",
        index=False,
    )
    refined_signed_token_pub.to_csv(
        args.out_dir / "publication_refined_signed_token_contributions_by_label.tsv",
        sep="\t",
        index=False,
    )

    if not phrase_pub.empty:
        plot_publication_panel(
            phrase_pub,
            labels,
            text_col="phrase",
            value_col="mean_abs_shap_sum",
            support_col="count_examples_appeared",
            out_path_base=args.out_dir / "publication_phrase_panel",
            panel_title="Recurring Positive SHAP Phrase Cues by Label",
        )
    if not token_pub.empty:
        plot_signed_token_panel(
            signed_token_pub,
            labels,
            label_counts,
            out_path_base=args.out_dir / "publication_token_panel",
        )
        plot_signed_token_panel(
            refined_signed_token_pub,
            labels,
            label_counts,
            out_path_base=args.out_dir / "publication_token_panel_refined",
            figsize=(20.5, 10.2),
            hspace=0.30,
            y_label_fontsize=19.0,
            support_fontsize=17.0,
            x_tick_fontsize=14.5,
            x_label_fontsize=21.0,
            title_fontsize=21.0,
            center_line_width=2.2,
            bar_height=0.66,
            y_margin=0.02,
            row_spacing=0.88,
            sort_by_signed_value=True,
        )
        plot_redacted_force_summary(
            token_pub,
            labels,
            out_path_base=args.out_dir / "publication_redacted_force_plot",
            negative_token_df=negative_token_pub,
        )

    write_summary_markdown(
        args.out_dir / "publication_shap_summary.md",
        phrase_pub,
        token_pub,
        signed_token_pub,
        labels,
        n_examples=n_examples,
        min_phrase_support=args.min_phrase_support,
        min_token_support=args.min_token_support,
        restrict_to_true_positives=args.restrict_to_true_positives,
    )


if __name__ == "__main__":
    main()
