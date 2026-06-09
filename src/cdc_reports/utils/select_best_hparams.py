import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

MISSING_CLASSIFIER_TYPE = ""


def _clean_token(tok: str) -> str:
    """Normalize tokens coming from bracketed list / space-split argv."""
    if tok is None:
        return ""
    t = tok.strip()
    if t.startswith("["):
        t = t[1:].strip()
    if t.endswith("]"):
        t = t[:-1].strip()
    if t.endswith(","):
        t = t[:-1].strip()
    return t


def _looks_like_path(tok: str) -> bool:
    return "/" in tok or tok.endswith(".txt") or tok.endswith(".json")


def _looks_like_float(tok: str) -> bool:
    try:
        float(tok)
        return True
    except (TypeError, ValueError):
        return False


def _expand_metric_infos(raw_args: list[str]) -> list[str]:
    """Return a list of metric_info records in a canonical form.

    Supports:
      - 4 fields: 'model,learning_rate,weight_decay,/path/to/metrics.txt'
      - 5 fields: 'model,config_key,learning_rate,weight_decay,/path/to/metrics.txt'
      - 6 fields: 'model,k,p,learning_rate,weight_decay,/path/to/metrics.txt'
      - 7 fields: 'model,k,p,classifier_type,learning_rate,weight_decay,/path/to/metrics.txt'
    """
    if not raw_args:
        return []

    if all("," in arg for arg in raw_args):
        return raw_args

    joined = " ".join(raw_args).strip()
    if joined.startswith("[") and joined.endswith("]"):
        joined = joined[1:-1]

    flat = [_clean_token(token) for token in joined.split(",")]
    flat = [token for token in flat if token != ""]

    candidate_specs = [
        (7, lambda toks: len(toks) >= 7 and _looks_like_path(toks[6]) and _looks_like_float(toks[4]) and _looks_like_float(toks[5])),
        (6, lambda toks: len(toks) >= 6 and _looks_like_path(toks[5]) and _looks_like_float(toks[3]) and _looks_like_float(toks[4])),
        (5, lambda toks: len(toks) >= 5 and _looks_like_path(toks[4]) and _looks_like_float(toks[2]) and _looks_like_float(toks[3])),
        (4, lambda toks: len(toks) >= 4 and _looks_like_path(toks[3]) and _looks_like_float(toks[1]) and _looks_like_float(toks[2])),
    ]
    matches = [num_fields for num_fields, predicate in candidate_specs if len(flat) % num_fields == 0 and predicate(flat)]

    if len(matches) != 1:
        raise ValueError(
            "Could not disambiguate metric_files format from flat token list. "
            f"Leading tokens were: {flat[:7]}"
        )
    num_fields = matches[0]
    return [",".join(flat[idx : idx + num_fields]) for idx in range(0, len(flat), num_fields)]


def parse_metrics_file(metric_file: Path, metric_for_hp: str) -> dict | None:
    """Extract the selection metric from eval_results.json or metrics.txt."""
    if not metric_file.exists():
        return None

    json_file = metric_file.parent / "eval_results.json"
    if json_file.exists():
        with open(json_file, "r", encoding="utf-8") as handle:
            results = json.load(handle)
        if metric_for_hp in results:
            return {"value": results[metric_for_hp]}

    with open(metric_file, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith(metric_for_hp):
                try:
                    value = float(line.split(":", 1)[1].strip())
                except (ValueError, IndexError):
                    continue
                return {"value": value}
    return None


def main(args) -> None:
    """Select the best hyperparameters from a sweep result set."""
    metric_infos = _expand_metric_infos(args.metric_files)
    results = defaultdict(list)

    for metric_info in metric_infos:
        parts = [part.strip() for part in metric_info.split(",")]
        k = 0
        p = 0.0
        classifier_type = MISSING_CLASSIFIER_TYPE
        config_key = ""

        if len(parts) == 4:
            model_name, lr_str, wd_str, metric_file = parts
        elif len(parts) == 5:
            model_name, config_key, lr_str, wd_str, metric_file = parts
        elif len(parts) == 6:
            model_name, k_str, p_str, lr_str, wd_str, metric_file = parts
            k = int(k_str)
            p = float(p_str)
        elif len(parts) == 7:
            model_name, k_str, p_str, classifier_type, lr_str, wd_str, metric_file = parts
            k = int(k_str)
            p = float(p_str)
        else:
            raise ValueError(
                f"Malformed metric record (expected 4, 5, 6, or 7 comma-separated fields): {metric_info}"
            )

        metric = parse_metrics_file(Path(metric_file), args.metric_for_hp)
        if metric is None:
            continue

        results[model_name].append(
            {
                "learning_rate": float(lr_str),
                "weight_decay": float(wd_str),
                "k": k,
                "p": p,
                "classifier_type": classifier_type,
                "config_key": config_key,
                "metric": metric["value"],
            }
        )

    best_hparams = []
    for model_name, model_results in results.items():
        if not model_results:
            continue
        if args.greater_is_better:
            best_run = max(model_results, key=lambda item: item["metric"])
        else:
            best_run = min(model_results, key=lambda item: item["metric"])

        best_hparams.append(
            {
                "model_name": model_name,
                "learning_rate": best_run["learning_rate"],
                "weight_decay": best_run["weight_decay"],
                "k": best_run.get("k", 0),
                "p": best_run.get("p", 0.0),
                "classifier_type": best_run.get("classifier_type", MISSING_CLASSIFIER_TYPE),
                "config_key": best_run.get("config_key", ""),
                "best_metric": best_run["metric"],
            }
        )

    df = pd.DataFrame(best_hparams)
    df.to_csv("best_hparams.tsv", sep="	", index=False)

    if df.empty:
        print("No best hyperparameters found; produced empty best_hparams.tsv")
        return

    unique_models = df["model_name"].unique()
    if len(unique_models) == 1:
        safe_model = unique_models[0].replace("/", "-")
        out_name = f"best_hparams_{safe_model}.tsv"
        df.to_csv(out_name, sep="	", index=False)
        print(f"Saved best hyperparameters to best_hparams.tsv and {out_name}")
    else:
        print("Saved best hyperparameters to best_hparams.tsv for multiple models")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Select best hyperparameters from a sweep.")
    parser.add_argument(
        "metric_files",
        nargs="+",
        help=(
            "Sweep results. Provide either: (a) one quoted record per run: "
            '"model,lr,wd,/path/to/metrics.txt" or '
            '"model,config_key,lr,wd,/path/to/metrics.txt" (recommended), or '
            "(b) a flat/bracketed list form like: [model, lr, wd, /path/metrics.txt, ...]."
        ),
    )
    parser.add_argument(
        "--metric_for_hp",
        type=str,
        default="eval_auprc_micro",
        help="Metric to use for hyperparameter selection.",
    )
    parser.add_argument(
        "--greater_is_better",
        action="store_true",
        help="Is a greater metric value better?",
    )
    main(parser.parse_args())
