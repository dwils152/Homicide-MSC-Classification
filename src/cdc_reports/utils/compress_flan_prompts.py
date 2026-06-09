#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import List, Optional, Sequence

import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from cdc_reports.models.datasets import (
    DEFAULT_LABEL_COLUMNS,
    PREFERRED_TEXT_COLUMNS,
    humanize_label_name,
    render_flan_narrative_vector_prompt,
)


def resolve_text_column(df: pd.DataFrame, requested: Optional[str]) -> str:
    if requested and requested in df.columns:
        return requested
    for column in PREFERRED_TEXT_COLUMNS:
        if column in df.columns:
            return column
    raise ValueError("Could not resolve narrative text column.")


def resolve_label_columns(df: pd.DataFrame, requested: Optional[Sequence[str]]) -> List[str]:
    if requested:
        missing = [column for column in requested if column not in df.columns]
        if missing:
            raise ValueError(f"Label columns not found in input data: {missing}")
        return list(requested)
    present = [column for column in DEFAULT_LABEL_COLUMNS if column in df.columns]
    if present:
        return present
    raise ValueError("Could not resolve label columns from input data.")


def load_label_descriptions(label_names: Sequence[str], path: Optional[str]) -> dict:
    if path:
        with open(path, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
        return {label: raw.get(label, humanize_label_name(label)) for label in label_names}
    return {label: humanize_label_name(label) for label in label_names}


def token_length(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=True, truncation=False))


def enforce_token_budget(tokenizer, text: str, max_tokens: int) -> tuple[str, bool]:
    token_ids = tokenizer.encode(text, add_special_tokens=False, truncation=False)
    if len(token_ids) + 1 <= int(max_tokens):
        return text, False
    kept = token_ids[: max(1, int(max_tokens) - 1)]
    return tokenizer.decode(
        kept,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip(), True


def split_token_windows(tokenizer, text: str, max_tokens: int, max_chunks: int) -> tuple[List[str], bool]:
    token_ids = tokenizer.encode(text, add_special_tokens=False, truncation=False)
    budget = max(1, int(max_tokens))
    chunks = [
        token_ids[start : start + budget]
        for start in range(0, len(token_ids), budget)
    ]
    truncated = len(chunks) > int(max_chunks)
    chunks = chunks[: int(max_chunks)]
    texts = [
        tokenizer.decode(
            chunk,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()
        for chunk in chunks
    ]
    return texts, truncated


def compression_instruction(text: str, target_tokens: int) -> str:
    return (
        "Rewrite the following violent-death circumstance classification prompt "
        f"so it fits within {int(target_tokens)} tokens. Preserve the label order, "
        "label meanings, narrative facts, and final answer instruction. Do not add facts.\n\n"
        f"{text}\n\nRewritten prompt:"
    )


def generate_batch(
    *,
    model,
    tokenizer,
    texts: Sequence[str],
    target_tokens: int,
    source_max_length: int,
    batch_size: int,
    num_beams: int,
    device: torch.device,
) -> List[str]:
    outputs: List[str] = []
    model.eval()
    for start in range(0, len(texts), int(batch_size)):
        batch_texts = [
            compression_instruction(text, target_tokens)
            for text in texts[start : start + int(batch_size)]
        ]
        encoded = tokenizer(
            batch_texts,
            max_length=int(source_max_length),
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            generated = model.generate(
                **encoded,
                max_new_tokens=int(target_tokens),
                num_beams=int(num_beams),
                do_sample=False,
            )
        outputs.extend(
            tokenizer.batch_decode(
                generated,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
        )
    return [text.strip() for text in outputs]


def compress_long_prompt(
    *,
    rendered_prompt: str,
    compressor_model,
    compressor_tokenizer,
    target_tokenizer,
    target_tokens: int,
    source_max_length: int,
    max_source_chunks: int,
    num_beams: int,
    device: torch.device,
) -> tuple[str, dict]:
    chunk_budget = max(64, int(source_max_length) - 128)
    chunks, truncated_by_chunk_cap = split_token_windows(
        compressor_tokenizer,
        rendered_prompt,
        max_tokens=chunk_budget,
        max_chunks=max_source_chunks,
    )
    per_chunk_target = max(32, math.ceil(int(target_tokens) / max(1, len(chunks))) + 16)
    chunk_summaries = generate_batch(
        model=compressor_model,
        tokenizer=compressor_tokenizer,
        texts=chunks,
        target_tokens=per_chunk_target,
        source_max_length=source_max_length,
        batch_size=1,
        num_beams=num_beams,
        device=device,
    )
    joined = "\n".join(chunk_summaries)
    final_text = generate_batch(
        model=compressor_model,
        tokenizer=compressor_tokenizer,
        texts=[joined],
        target_tokens=target_tokens,
        source_max_length=source_max_length,
        batch_size=1,
        num_beams=num_beams,
        device=device,
    )[0]
    final_text, truncated_after_generation = enforce_token_budget(
        target_tokenizer,
        final_text,
        target_tokens,
    )
    return final_text, {
        "source_chunks": len(chunks),
        "source_truncated_by_chunk_cap": bool(truncated_by_chunk_cap),
        "truncated_after_generation": bool(truncated_after_generation),
    }


def render_prompt(row: pd.Series, text_col: str, label_names: Sequence[str], label_descriptions: dict) -> str:
    narrative = str(row.get(text_col, ""))
    if not narrative or narrative == "nan":
        narrative = ""
    label_texts = {label: humanize_label_name(label) for label in label_names}
    return render_flan_narrative_vector_prompt(
        label_names=label_names,
        label_descriptions=label_descriptions,
        label_texts=label_texts,
        narrative=narrative,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Render and locally compress Flan-T5 narrative-vector prompts.")
    parser.add_argument("--input_csv", required=True, type=Path)
    parser.add_argument("--output_csv", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--text_col", default=None)
    parser.add_argument("--label_columns", nargs="*", default=None)
    parser.add_argument("--label_description_path", default=None)
    parser.add_argument("--target_tokenizer_name", required=True)
    parser.add_argument("--compressor_model_name", default="google/flan-t5-small")
    parser.add_argument("--target_tokens", type=int, required=True)
    parser.add_argument("--output_column", default="FlanPromptCompressed")
    parser.add_argument("--compressor_max_input_length", type=int, default=1024)
    parser.add_argument("--max_source_chunks", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--copy_within_budget", action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    text_col = resolve_text_column(df, args.text_col)
    label_names = resolve_label_columns(df, args.label_columns)
    label_descriptions = load_label_descriptions(label_names, args.label_description_path)

    target_tokenizer = AutoTokenizer.from_pretrained(args.target_tokenizer_name)
    compressor_tokenizer = AutoTokenizer.from_pretrained(args.compressor_model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    compressor_model = AutoModelForSeq2SeqLM.from_pretrained(args.compressor_model_name).to(device)

    rendered_prompts = [
        render_prompt(row, text_col, label_names, label_descriptions)
        for _, row in df.iterrows()
    ]
    compressed: List[Optional[str]] = [None] * len(rendered_prompts)
    source_lengths = [token_length(target_tokenizer, prompt) for prompt in rendered_prompts]
    simple_items: List[tuple[int, str]] = []
    diagnostics = []

    for idx, prompt in enumerate(rendered_prompts):
        source_len = source_lengths[idx]
        if args.copy_within_budget and source_len <= args.target_tokens:
            text, truncated = enforce_token_budget(target_tokenizer, prompt, args.target_tokens)
            compressed[idx] = text
            diagnostics.append({
                "source_tokens": int(source_len),
                "compressed_tokens": int(token_length(target_tokenizer, text)),
                "source_chunks": 1,
                "source_truncated_by_chunk_cap": False,
                "truncated_after_generation": bool(truncated),
                "copied_within_budget": True,
            })
        elif token_length(compressor_tokenizer, compression_instruction(prompt, args.target_tokens)) <= args.compressor_max_input_length:
            simple_items.append((idx, prompt))
        else:
            text, info = compress_long_prompt(
                rendered_prompt=prompt,
                compressor_model=compressor_model,
                compressor_tokenizer=compressor_tokenizer,
                target_tokenizer=target_tokenizer,
                target_tokens=args.target_tokens,
                source_max_length=args.compressor_max_input_length,
                max_source_chunks=args.max_source_chunks,
                num_beams=args.num_beams,
                device=device,
            )
            compressed[idx] = text
            diagnostics.append({
                "source_tokens": int(source_len),
                "compressed_tokens": int(token_length(target_tokenizer, text)),
                "copied_within_budget": False,
                **info,
            })

    for start in range(0, len(simple_items), int(args.batch_size)):
        batch = simple_items[start : start + int(args.batch_size)]
        batch_outputs = generate_batch(
            model=compressor_model,
            tokenizer=compressor_tokenizer,
            texts=[prompt for _, prompt in batch],
            target_tokens=args.target_tokens,
            source_max_length=args.compressor_max_input_length,
            batch_size=args.batch_size,
            num_beams=args.num_beams,
            device=device,
        )
        for (idx, _), generated_text in zip(batch, batch_outputs):
            text, truncated = enforce_token_budget(target_tokenizer, generated_text, args.target_tokens)
            compressed[idx] = text
            diagnostics.append({
                "source_tokens": int(source_lengths[idx]),
                "compressed_tokens": int(token_length(target_tokenizer, text)),
                "source_chunks": 1,
                "source_truncated_by_chunk_cap": False,
                "truncated_after_generation": bool(truncated),
                "copied_within_budget": False,
            })

    if any(text is None for text in compressed):
        raise RuntimeError("Internal error: not all prompts were compressed.")

    df[args.output_column] = compressed
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_csv, index=False)

    manifest = {
        "input_csv": str(args.input_csv),
        "output_csv": str(args.output_csv),
        "output_column": args.output_column,
        "text_column": text_col,
        "label_names": label_names,
        "prompt_mode": "narrative_vector",
        "target_tokenizer_name": args.target_tokenizer_name,
        "compressor_model_name": args.compressor_model_name,
        "target_tokens": int(args.target_tokens),
        "compressor_max_input_length": int(args.compressor_max_input_length),
        "max_source_chunks": int(args.max_source_chunks),
        "num_rows": int(len(df)),
        "copied_within_budget": int(sum(row["copied_within_budget"] for row in diagnostics)),
        "truncated_after_generation": int(sum(row["truncated_after_generation"] for row in diagnostics)),
        "source_truncated_by_chunk_cap": int(sum(row["source_truncated_by_chunk_cap"] for row in diagnostics)),
        "max_source_tokens": int(max(source_lengths) if source_lengths else 0),
        "max_compressed_tokens": int(max(row["compressed_tokens"] for row in diagnostics) if diagnostics else 0),
    }
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
