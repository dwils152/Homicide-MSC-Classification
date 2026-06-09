import argparse
import json
import re
from pathlib import Path

from typing import Dict, Any, Optional

import pandas as pd


def _flatten_structured_metrics(structured: dict, split_prefix: str) -> dict:
    """Flatten metrics_{split}.json into a flat dict with split-prefixed keys.

    Expected shape:
      {"threshold_free": {...}, "thresholded": {...}}
    We prefix keys as e.g. test_auprc_micro, test_f1_micro, etc.

    Non-numeric values (including nested dicts like per_label) are skipped.
    """
    flat: dict = {}

    tf = structured.get("threshold_free", {}) or {}
    th = structured.get("thresholded", {}) or {}

    # Threshold-free metrics
    for k, v in tf.items():
        if isinstance(v, (int, float)):
            flat[f"{split_prefix}_{k}"] = float(v)

    # Thresholded summary metrics (skip nested per_label)
    for k, v in th.items():
        if k == "per_label":
            continue
        if isinstance(v, (int, float)):
            flat[f"{split_prefix}_{k}"] = float(v)

    return flat


def _load_metrics_from_dir(result_dir: Path):
    """Return metrics dictionary from a result directory or None if not found."""
    candidates = [
        result_dir / "test_results.json",
        result_dir / "final_model" / "test_results.json",
    ]
    txt_candidates = [
        result_dir / "metrics.txt",
        result_dir / "final_model" / "metrics.txt",
    ]
    structured_candidates = [
        result_dir / "metrics_test.json",
        result_dir / "final_model" / "metrics_test.json",
        result_dir / "metrics_eval.json",
        result_dir / "final_model" / "metrics_eval.json",
    ]

    # Prefer structured artifacts when present (they contain thresholded F1 metrics).
    # We may return a merged dict containing both eval_* and test_* keys if available.
    structured_merged = {}
    for structured_path in structured_candidates:
        if not structured_path.exists():
            continue
        try:
            with open(structured_path) as fh:
                structured = json.load(fh)
            if structured_path.name.endswith("metrics_test.json"):
                structured_merged.update(_flatten_structured_metrics(structured, "test"))
            elif structured_path.name.endswith("metrics_eval.json"):
                structured_merged.update(_flatten_structured_metrics(structured, "eval"))
        except Exception:
            continue

    if structured_merged:
        return structured_merged

    for candidate in candidates:
        if candidate.exists():
            with open(candidate) as fh:
                return json.load(fh)

    for candidate in txt_candidates:
        if candidate.exists():
            metrics = {}
            with open(candidate) as fh:
                for line in fh:
                    if ":" not in line:
                        continue
                    key, value = line.split(":", 1)
                    try:
                        metrics[key.strip()] = float(value.strip())
                    except ValueError:
                        continue
            # Backfill thresholded F1 metrics from structured artifacts when available.
            # This keeps legacy runs (where metrics.txt lacks test_f1_*) compatible with
            # downstream plotting/stats utilities that consume aggregated_metrics.json.
            for structured_path in structured_candidates:
                if not structured_path.exists():
                    continue
                try:
                    with open(structured_path) as fh:
                        structured = json.load(fh)
                    thresholded = structured.get("thresholded", {})
                    if structured_path.name.endswith("metrics_test.json"):
                        v1 = thresholded.get("f1_micro")
                        v2 = thresholded.get("f1_macro")
                        if v1 is not None:
                            metrics.setdefault("test_f1_micro", v1)
                        if v2 is not None:
                            metrics.setdefault("test_f1_macro", v2)
                    if structured_path.name.endswith("metrics_eval.json"):
                        v1 = thresholded.get("f1_micro")
                        v2 = thresholded.get("f1_macro")
                        if v1 is not None:
                            metrics.setdefault("eval_f1_micro", v1)
                        if v2 is not None:
                            metrics.setdefault("eval_f1_macro", v2)
                except Exception:
                    continue

            # Ensure we only return numeric metrics
            filtered = {}
            for k, v in metrics.items():
                try:
                    filtered[k] = float(v)
                except (TypeError, ValueError):
                    continue
            if filtered:
                return filtered
    return None


def _extract_seed_from_dirname(dirname: str):
    """Extract seed index from directory name using pattern like varseed_<number>."""
    match = re.search(r"varseed_(\d+)", dirname)
    if match:
        return int(match.group(1))
    # fallback: try to find any number in the directory name
    match = re.search(r"(\d+)", dirname)
    if match:
        return int(match.group(1))
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dirs", nargs="+")
    parser.add_argument("--output_file", default="aggregated_metrics.json")
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        help="List of seed integers to associate with result directories",
    )
    args = parser.parse_args()

    all_metrics = []
    if args.seeds is not None:
        if len(args.seeds) != len(args.result_dirs):
            raise ValueError(
                "Number of seeds must match number of result directories"
            )
        for directory, seed in zip(args.result_dirs, args.seeds):
            metrics = _load_metrics_from_dir(Path(directory))
            if metrics is not None and seed is not None:
                metrics["seed"] = seed
                all_metrics.append(metrics)
    else:
        for directory in args.result_dirs:
            seed = _extract_seed_from_dirname(Path(directory).name)
            metrics = _load_metrics_from_dir(Path(directory))
            if metrics is not None and seed is not None:
                metrics["seed"] = seed
                all_metrics.append(metrics)

    if not all_metrics:
        print("No metrics found.")
        Path(args.output_file).write_text("{}\n")
        return

    # Sort metrics by seed to ensure deterministic aligned ordering
    all_metrics.sort(key=lambda x: x["seed"])

    df = pd.DataFrame(all_metrics)

    summary = {}
    for col in df.columns:
        if col == "seed":
            continue
        summary[col] = {
            "mean": df[col].mean(),
            "std": df[col].std(),
            "values": df[col].tolist(),
        }

    summary["seed_order"] = df["seed"].tolist()

    with open(args.output_file, "w") as fh:
        json.dump(summary, fh, indent=4)

    print(f"Aggregated metrics saved to {args.output_file}")


if __name__ == "__main__":
    main()
