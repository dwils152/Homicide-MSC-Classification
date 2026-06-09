from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

DEFAULT_LABEL_COLUMNS = [
    "RandomViolence_c",
    "Brawl_c",
    "DrugInvolvement_c",
    "Argument_c",
    "IntimatePartnerViolence_c",
    "DeathAbuse_c",
    "SubstanceAbuseOther_c",
    "PrecipitatedbyOtherCrime_c",
]


def load_labels(dataset_path: Path, label_columns: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
    df = pd.read_csv(dataset_path)
    columns = list(label_columns or DEFAULT_LABEL_COLUMNS)
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing label columns in {dataset_path}: {missing}")
    labels = df.loc[:, columns].astype(int).to_numpy()
    return labels, columns


def compute_label_frequencies(labels: np.ndarray, label_names: list[str]) -> dict[str, float]:
    prevalences = labels.mean(axis=0)
    return {label: float(prevalence) for label, prevalence in zip(label_names, prevalences)}


def simulate_random_predictions(
    n_samples: int,
    prevalences: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    probs = np.broadcast_to(prevalences.reshape(1, -1), (n_samples, prevalences.shape[0])).astype(float, copy=True)
    preds = rng.binomial(1, probs).astype(int)
    return preds, probs


def compute_simulation_metrics(labels: np.ndarray, preds: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    return {
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(labels, preds, average="micro", zero_division=0)),
        "macro_auprc": float(average_precision_score(labels, probs, average="macro")),
        "micro_auprc": float(average_precision_score(labels, probs, average="micro")),
    }


def run_frequency_baseline(
    labels: np.ndarray,
    label_names: list[str],
    n_sims: int = 72,
    seed: int = 20260329,
) -> tuple[pd.DataFrame, dict[str, object]]:
    rng = np.random.default_rng(seed)
    prevalences = np.array([labels[:, idx].mean() for idx in range(len(label_names))], dtype=float)
    rows: list[dict[str, float | int]] = []
    for simulation_idx in range(n_sims):
        preds, probs = simulate_random_predictions(labels.shape[0], prevalences, rng)
        metrics = compute_simulation_metrics(labels, preds, probs)
        rows.append({"simulation": simulation_idx, **metrics})

    simulations = pd.DataFrame(rows)
    summary: dict[str, object] = {
        "dataset_n": int(labels.shape[0]),
        "label_names": label_names,
        "label_frequencies": compute_label_frequencies(labels, label_names),
        "n_simulations": int(n_sims),
        "seed": int(seed),
        "metrics": {},
    }
    for metric in ["macro_f1", "micro_f1", "macro_auprc", "micro_auprc"]:
        metric_values = simulations[metric]
        summary["metrics"][metric] = {
            "mean": float(metric_values.mean()),
            "max": float(metric_values.max()),
            "std": float(metric_values.std(ddof=0)),
        }
    return simulations, summary


def write_outputs(outdir: Path, simulations: pd.DataFrame, summary: dict[str, object]) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    simulations.to_csv(outdir / "random_baseline_simulations.csv", index=False)
    (outdir / "random_baseline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    metrics = summary["metrics"]
    lines = [
        "Frequency-based random multilabel baseline",
        f"Dataset size: {summary['dataset_n']}",
        f"Simulations: {summary['n_simulations']}",
        f"Seed: {summary['seed']}",
        "",
        "Empirical label frequencies:",
    ]
    for label, prevalence in summary["label_frequencies"].items():
        lines.append(f"- {label}: {prevalence:.6f}")
    lines.extend(
        [
            "",
            "Simulation summary:",
            f"- Macro F1: mean={metrics['macro_f1']['mean']:.6f}, max={metrics['macro_f1']['max']:.6f}, std={metrics['macro_f1']['std']:.6f}",
            f"- Micro F1: mean={metrics['micro_f1']['mean']:.6f}, max={metrics['micro_f1']['max']:.6f}, std={metrics['micro_f1']['std']:.6f}",
            f"- Macro AUPRC: mean={metrics['macro_auprc']['mean']:.6f}, max={metrics['macro_auprc']['max']:.6f}, std={metrics['macro_auprc']['std']:.6f}",
            f"- Micro AUPRC: mean={metrics['micro_auprc']['mean']:.6f}, max={metrics['micro_auprc']['max']:.6f}, std={metrics['micro_auprc']['std']:.6f}",
            "",
            "Methods wording:",
            "We constructed a random classifier that predicts each MSC label independently according to its empirical frequency in the full dataset.",
            f"We ran {summary['n_simulations']} simulations and summarized macro F1, micro F1, macro AUPRC, and micro AUPRC using the mean and maximum values across simulations.",
        ]
    )
    (outdir / "random_baseline_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a frequency-based random multilabel baseline.")
    parser.add_argument("--data", type=Path, required=True, help="CSV containing multilabel targets.")
    parser.add_argument("--outdir", type=Path, default=Path("random_baseline_results"))
    parser.add_argument("--n-sims", type=int, default=72)
    parser.add_argument("--seed", type=int, default=20260329)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.n_sims <= 0:
        raise ValueError("--n-sims must be > 0")
    labels, label_names = load_labels(args.data)
    simulations, summary = run_frequency_baseline(
        labels=labels,
        label_names=label_names,
        n_sims=args.n_sims,
        seed=args.seed,
    )
    write_outputs(args.outdir, simulations, summary)


if __name__ == "__main__":
    main()
