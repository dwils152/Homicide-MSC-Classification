import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge the full dataset with split assignments.")
    parser.add_argument("--data", required=True, help="Path to the full dataset CSV")
    parser.add_argument("--splits", required=True, help="Path to the splits TSV/CSV")
    parser.add_argument("--id_col", required=True, help="Unique identifier column name")
    parser.add_argument("--split_col", default="split", help="Split column name in the splits file")
    parser.add_argument("--splits_sep", default="\t", help="Separator for the splits file")
    parser.add_argument("--output_csv", required=True, help="Output CSV with split column attached")
    parser.add_argument("--manifest", required=True, help="Output JSON manifest path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    splits_path = Path(args.splits)

    df = pd.read_csv(data_path)
    split_df = pd.read_csv(splits_path, sep=args.splits_sep)

    if args.id_col not in df.columns:
        raise ValueError(f"{args.id_col} not found in data columns")
    if args.id_col not in split_df.columns:
        raise ValueError(f"{args.id_col} not found in splits columns")
    if args.split_col not in split_df.columns:
        raise ValueError(f"{args.split_col} not found in splits columns")

    merged = df.merge(split_df[[args.id_col, args.split_col]], on=args.id_col, how="inner", validate="one_to_one")
    if merged.empty:
        raise ValueError("Merged dataset is empty after joining data and splits.")

    if args.split_col != "split":
        merged = merged.rename(columns={args.split_col: "split"})

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_path, index=False)

    manifest = {
        "data_path": str(data_path.resolve()),
        "splits_path": str(splits_path.resolve()),
        "id_column": args.id_col,
        "split_column": "split",
        "num_rows": int(len(merged)),
        "split_counts": {str(k): int(v) for k, v in merged["split"].value_counts().to_dict().items()},
    }
    Path(args.manifest).write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
