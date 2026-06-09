#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from scipy.stats import friedmanchisquare, wilcoxon
from statsmodels.stats.multitest import multipletests


def parse_label_path(arg: str) -> Tuple[str, str]:
    if "=" not in arg:
        raise ValueError(f"Bad input '{arg}'. Expected label=/path/to/json.")
    label, path = arg.split("=", 1)
    label = label.strip()
    path = path.strip()
    if not label:
        raise ValueError(f"Empty label in '{arg}'.")
    if not path:
        raise ValueError(f"Empty path in '{arg}'.")
    return label, path


def canonical_model_name(raw_label: str) -> str:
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

    if "biobert" in s:
        model_display = "BioBERT"
    elif "distilbert" in s:
        model_display = "DistilBERT"
    elif "deberta" in s:
        model_display = "DeBERTa"
    elif "roberta" in s:
        model_display = "RoBERTa"
    elif "clinicalbert" in s or "clinical-bert" in s:
        model_display = "ClinicalBERT"
    elif "legal-bert" in s or "legalbert" in s:
        model_display = "LegalBERT"
    elif "colbert" in s:
        model_display = "ColBERT"
    elif "xlnet" in s:
        model_display = "XLNet"
    elif "flan" in s:
        model_display = "FLAN-T5"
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
    counts: Dict[str, int] = {}
    out: List[str] = []
    for name in names:
        counts[name] = counts.get(name, 0) + 1
        out.append(name if counts[name] == 1 else f"{name}#{counts[name]}")
    return out


def _canonicalize_inputs(inputs: List[str]) -> Dict[str, str]:
    raw_labels: List[str] = []
    paths: List[str] = []

    for s in inputs:
        raw_label, path = parse_label_path(s)
        raw_labels.append(raw_label)
        paths.append(path)

    if len(raw_labels) < 2:
        raise ValueError("Fewer than 2 models remain for statistical testing. Check inputs.")
    display_labels = make_unique_names([canonical_model_name(label) for label in raw_labels])
    return {label: path for label, path in zip(display_labels, paths)}


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def align_models(metric_files: Dict[str, str], metric: str) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    seeds_by_model: Dict[str, np.ndarray] = {}
    vals_by_model: Dict[str, np.ndarray] = {}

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
    aligned: Dict[str, np.ndarray] = {}
    for label in seeds_by_model:
        idx = {int(seed): i for i, seed in enumerate(seeds_by_model[label].tolist())}
        aligned[label] = np.asarray([vals_by_model[label][idx[int(s)]] for s in common_seeds], dtype=float)
    return common_seeds, aligned


def _is_higher_better(metric: str) -> bool:
    metric_l = metric.lower()
    if "loss" in metric_l or "hamming" in metric_l:
        return False
    return True


def _resolve_out_paths(out_prefix: str) -> Tuple[Path, str]:
    """
    Interpret --out_prefix as either a directory ('.', existing dir, or endswith '/')
    or a filename prefix (e.g., 'results/stats_').
    """
    p = Path(out_prefix)
    if out_prefix in {".", ".."} or out_prefix.endswith(os.sep) or p.is_dir() or p.suffix == "":
        return p, ""
    return p.parent, p.name


def _write_tsv(path: Path, header: List[str], rows: List[List[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["\t".join(header) + "\n"]
    for row in rows:
        lines.append("\t".join(str(x) for x in row) + "\n")
    path.write_text("".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired statistical tests for model variant comparisons.")
    ap.add_argument("inputs", nargs="+", help="label=/path/to/aggregated_metrics.json")
    ap.add_argument("--metrics", nargs="+", required=True, help="Metric keys to compare (must exist in aggregated JSON).")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--n_boot", type=int, default=5000)
    ap.add_argument("--out_prefix", type=str, default=".")
    args = ap.parse_args()

    metric_files = _canonicalize_inputs(args.inputs)
    out_dir, prefix = _resolve_out_paths(args.out_prefix)

    model_summary_rows: List[List[object]] = []
    friedman_rows: List[List[object]] = []
    wilcoxon_rows: List[List[object]] = []

    report_lines: List[str] = []
    report_lines.append(f"Models: {', '.join(metric_files.keys())}\n")
    report_lines.append(f"alpha={args.alpha} n_boot={args.n_boot}\n")

    rng = np.random.default_rng(0)
    labels = list(metric_files.keys())

    for metric in args.metrics:
        higher_is_better = _is_higher_better(metric)
        common_seeds, aligned = align_models(metric_files, metric)

        report_lines.append(f"\n== {metric} ==\n")
        report_lines.append(f"Common seeds: {common_seeds.tolist()}\n")

        means = {lab: float(np.mean(aligned[lab])) for lab in labels}
        order = sorted(labels, key=lambda l: means[l], reverse=higher_is_better)
        report_lines.append("Mean (better->worse): " + ", ".join(f"{l}={means[l]:.6g}" for l in order) + "\n")

        for lab in labels:
            v = aligned[lab]
            model_summary_rows.append(
                [metric, lab, len(v), float(np.mean(v)), float(np.std(v, ddof=1)), float(np.median(v))]
            )

        # Friedman omnibus (paired across seeds)
        if len(labels) >= 3:
            arrays = [aligned[lab] for lab in labels]
            stat, pval = friedmanchisquare(*arrays)
            friedman_rows.append([metric, len(labels), len(common_seeds), float(stat), float(pval)])
        else:
            friedman_rows.append([metric, len(labels), len(common_seeds), float("nan"), float("nan")])
            report_lines.append("Friedman omnibus skipped (requires >= 3 models).\n")

        # Pairwise Wilcoxon (paired across seeds), BH-FDR within metric
        per_metric_pairs: List[Tuple[str, str]] = []
        per_metric_pvals: List[float] = []
        per_metric_diffs: List[np.ndarray] = []
        for a, b in combinations(labels, 2):
            raw_diff = aligned[a] - aligned[b]
            # Convert so "positive => A better than B" regardless of direction
            diff = raw_diff if higher_is_better else -raw_diff
            if np.all(diff == 0):
                p = 1.0
            else:
                p = float(wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)

            per_metric_pairs.append((a, b))
            per_metric_pvals.append(p)
            per_metric_diffs.append(diff)

        reject, p_adj, _, _ = multipletests(per_metric_pvals, alpha=float(args.alpha), method="fdr_bh")

        for (a, b), p, padj, is_sig, diff in zip(per_metric_pairs, per_metric_pvals, p_adj, reject, per_metric_diffs):
            ci_low = float("nan")
            ci_high = float("nan")
            if int(args.n_boot) and int(args.n_boot) > 0:
                boot = rng.choice(diff, size=(int(args.n_boot), len(diff)), replace=True).mean(axis=1)
                ci_low = float(np.quantile(boot, 0.025))
                ci_high = float(np.quantile(boot, 0.975))

            wilcoxon_rows.append(
                [
                    metric,
                    a,
                    b,
                    len(diff),
                    float(np.mean(diff)),
                    float(np.median(diff)),
                    float(p),
                    float(padj),
                    bool(is_sig),
                    ci_low,
                    ci_high,
                ]
            )

        sig_pairs = [(a, b, float(padj), float(np.mean(d))) for (a, b), padj, d, ok in zip(per_metric_pairs, p_adj, per_metric_diffs, reject) if ok]
        if sig_pairs:
            report_lines.append("Significant (BH-FDR):\n")
            for a, b, padj, mean_diff in sorted(sig_pairs, key=lambda x: x[2]):
                report_lines.append(f"  - {a} vs {b}: p_adj={padj:.6g} mean_diff={mean_diff:.6g}\n")
        else:
            report_lines.append("No significant pairwise differences (BH-FDR).\n")

    _write_tsv(
        out_dir / f"{prefix}model_summary.tsv",
        ["metric", "model", "n_seeds", "mean", "std", "median"],
        model_summary_rows,
    )
    _write_tsv(
        out_dir / f"{prefix}friedman_omnibus.tsv",
        ["metric", "n_models", "n_seeds", "friedman_stat", "p_value"],
        friedman_rows,
    )
    _write_tsv(
        out_dir / f"{prefix}pairwise_wilcoxon.tsv",
        [
            "metric",
            "model_a",
            "model_b",
            "n_seeds",
            "mean_diff_a_minus_b_better_is_positive",
            "median_diff_a_minus_b_better_is_positive",
            "p_value",
            "p_adj_bh",
            "significant",
            "boot_ci95_low",
            "boot_ci95_high",
        ],
        wilcoxon_rows,
    )
    (out_dir / f"{prefix}model_comparison_report.txt").write_text("".join(report_lines), encoding="utf-8")


if __name__ == "__main__":
    main()
