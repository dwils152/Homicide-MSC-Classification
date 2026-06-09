import json
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

# Standard multilabel columns used throughout the project.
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
# Order we try text fields if the user does not explicitly choose one.
PREFERRED_TEXT_COLUMNS = ("NarrativeConcat", "NarrativeCME", "NarrativeLE")

DEFAULT_FLAN_PROMPT_VARIANT = "compact_label_definition"
FLAN_PROMPT_VARIANTS = (
    "legacy",
    "compact_definition",
    "compact_label_definition",
    "narrative_vector",
    "narrative_vector_yes_no",
)

FLAN_LEGACY_PROMPT_TEMPLATE = (
    "You are assigning violent-death circumstance codes from a surveillance narrative.\n"
    "Decide whether the incident narrative supports the circumstance defined below.\n"
    "Use only information stated in the narrative. If the narrative does not support the "
    "circumstance, answer no.\n\n"
    "Circumstance definition: {description}\n\n"
    "Incident narrative: {narrative}\n\n"
    "Answer with only one word: yes or no.\n"
    "Answer:"
)

FLAN_COMPACT_DEFINITION_PROMPT_TEMPLATE = (
    "Decide if the narrative supports this circumstance.\n"
    "Definition: {description}\n"
    "Narrative: {narrative}\n"
    "Answer yes or no.\n"
    "Answer:"
)

FLAN_COMPACT_LABEL_DEFINITION_PROMPT_TEMPLATE = (
    "Decide if the narrative supports this circumstance.\n"
    "Label: {label_text}\n"
    "Definition: {description}\n"
    "Narrative: {narrative}\n"
    "Answer yes or no.\n"
    "Answer:"
)

FLAN_NARRATIVE_VECTOR_PROMPT_TEMPLATE = (
    "Assign violent-death circumstance codes for this narrative.\n"
    "Use only information stated in the narrative.\n"
    "Return one binary digit for each label in this exact order, where 1 means "
    "the label is supported and 0 means it is not supported.\n"
    "Labels:\n{label_block}\n"
    "Narrative: {narrative}\n"
    "Answer with exactly {num_labels} digits separated by spaces.\n"
    "Answer:"
)

FLAN_NARRATIVE_VECTOR_YES_NO_PROMPT_TEMPLATE = (
    "Assign violent-death circumstance codes for this narrative.\n"
    "Use only information stated in the narrative.\n"
    "Return one yes/no answer for each label in this exact order, where yes means "
    "the label is supported and no means it is not supported.\n"
    "Labels:\n{label_block}\n"
    "Narrative: {narrative}\n"
    "Answer with exactly {num_labels} yes/no answers separated by spaces.\n"
    "Answer:"
)

DEFAULT_FLAN_HARD_LABELS = [
    "PrecipitatedbyOtherCrime_c",
    "SubstanceAbuseOther_c",
    "RandomViolence_c",
    "DrugInvolvement_c",
]


def humanize_label_name(label_name: str) -> str:
    base = re.sub(r"_c$", "", label_name).replace("_", " ")
    base = re.sub(r"([A-Za-z])by([A-Z])", r"\1 by \2", base)
    base = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", base)
    base = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", base)
    words = [word.lower() for word in base.split() if word]
    if not words:
        return label_name
    words[0] = words[0].capitalize()
    return " ".join(words)


def get_flan_prompt_template(
    prompt_variant: str,
    include_label_name: bool = True,
) -> str:
    variant = str(prompt_variant).lower()
    if variant in {"narrative_vector", "narrative_vector_yes_no"}:
        raise ValueError(
            f"Prompt variant {prompt_variant!r} is only supported with "
            "prompt_mode='narrative_vector'."
        )
    if variant == "legacy":
        return FLAN_LEGACY_PROMPT_TEMPLATE
    if variant == "compact_definition":
        return FLAN_COMPACT_DEFINITION_PROMPT_TEMPLATE
    if variant == "compact_label_definition":
        if include_label_name:
            return FLAN_COMPACT_LABEL_DEFINITION_PROMPT_TEMPLATE
        return FLAN_COMPACT_DEFINITION_PROMPT_TEMPLATE
    raise ValueError(
        f"Unsupported Flan prompt variant {prompt_variant!r}. "
        f"Expected one of {FLAN_PROMPT_VARIANTS}."
    )


def render_flan_prompt(
    description: str,
    narrative: str,
    *,
    prompt_variant: str = DEFAULT_FLAN_PROMPT_VARIANT,
    label_text: Optional[str] = None,
    include_label_name: bool = True,
) -> str:
    template = get_flan_prompt_template(
        prompt_variant=prompt_variant,
        include_label_name=include_label_name,
    )
    return template.format(
        label_text=label_text or "",
        description=description,
        narrative=narrative,
    )


def render_flan_prompt_template(
    prompt_variant: str = DEFAULT_FLAN_PROMPT_VARIANT,
    include_label_name: bool = True,
) -> str:
    return render_flan_prompt(
        description="{description}",
        narrative="{narrative}",
        prompt_variant=prompt_variant,
        label_text="{label_text}",
        include_label_name=include_label_name,
    )


def render_flan_label_block(
    label_names: Sequence[str],
    label_descriptions: dict,
    label_texts: dict,
) -> str:
    rows = []
    for idx, label_name in enumerate(label_names, start=1):
        rows.append(
            f"{idx}. {label_texts[label_name]}: {label_descriptions[label_name]}"
        )
    return "\n".join(rows)


def render_flan_narrative_vector_prompt(
    label_names: Sequence[str],
    label_descriptions: dict,
    label_texts: dict,
    narrative: str,
    *,
    prompt_variant: str = "narrative_vector",
) -> str:
    variant = str(prompt_variant).lower()
    if variant == "narrative_vector":
        template = FLAN_NARRATIVE_VECTOR_PROMPT_TEMPLATE
    elif variant == "narrative_vector_yes_no":
        template = FLAN_NARRATIVE_VECTOR_YES_NO_PROMPT_TEMPLATE
    else:
        raise ValueError(
            f"Unsupported narrative-vector prompt variant {prompt_variant!r}. "
            "Expected 'narrative_vector' or 'narrative_vector_yes_no'."
        )
    return template.format(
        label_block=render_flan_label_block(
            label_names=label_names,
            label_descriptions=label_descriptions,
            label_texts=label_texts,
        ),
        narrative=narrative,
        num_labels=len(label_names),
    )


def _tokenizer_encode(tokenizer, text: str, add_special_tokens: bool) -> List[int]:
    try:
        return tokenizer.encode(
            text,
            add_special_tokens=add_special_tokens,
            truncation=False,
        )
    except TypeError:
        return tokenizer.encode(text, add_special_tokens=add_special_tokens)


def _require_single_token_choice(tokenizer, text: str, *, role: str) -> int:
    token_ids = _tokenizer_encode(tokenizer, text, add_special_tokens=False)
    if len(token_ids) == 1:
        return int(token_ids[0])

    try:
        tokens = tokenizer.convert_ids_to_tokens(token_ids)
    except Exception:
        tokens = token_ids
    raise ValueError(
        "FLAN constrained scoring requires each response choice to tokenize to "
        f"exactly one decoder token; {role} response {text!r} produced "
        f"ids={token_ids} tokens={tokens}. Use a single-token response choice "
        "before mapping decoder logits to labels."
    )


def compute_flan_narrative_token_budget(
    tokenizer,
    *,
    description: str,
    label_text: str,
    prompt_variant: str,
    max_input_length: int,
    include_label_name: bool = True,
    narrative_max_length: Optional[int] = None,
) -> int:
    if narrative_max_length is not None:
        return max(1, int(narrative_max_length))
    prompt = render_flan_prompt(
        description=description,
        narrative="",
        prompt_variant=prompt_variant,
        label_text=label_text,
        include_label_name=include_label_name,
    )
    empty_prompt_len = len(_tokenizer_encode(tokenizer, prompt, add_special_tokens=True))
    return max(1, int(max_input_length) - int(empty_prompt_len))


def build_overlapping_token_windows(
    num_tokens: int,
    chunk_budget: int,
    stride_tokens: Optional[int] = None,
    max_chunks: int = 8,
) -> List[Tuple[int, int]]:
    budget = max(1, int(chunk_budget))
    if num_tokens <= budget:
        return [(0, num_tokens)]

    if max_chunks <= 0:
        raise ValueError("max_chunks must be positive.")

    stride = (
        int(stride_tokens)
        if stride_tokens is not None and int(stride_tokens) > 0
        else max(1, budget // 2)
    )
    max_start = max(0, num_tokens - budget)
    starts = list(range(0, max_start + 1, stride))
    if not starts or starts[-1] != max_start:
        starts.append(max_start)
    starts = sorted(dict.fromkeys(starts))
    if len(starts) > max_chunks:
        starts = starts[: max_chunks - 1] + [max_start] if max_chunks > 1 else [max_start]
        starts = sorted(dict.fromkeys(starts))
    return [(start, min(num_tokens, start + budget)) for start in starts]


def _decode_token_ids(tokenizer, token_ids: Sequence[int]) -> str:
    if hasattr(tokenizer, "decode"):
        try:
            return tokenizer.decode(
                token_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
        except TypeError:
            try:
                return tokenizer.decode(token_ids, skip_special_tokens=True)
            except TypeError:
                return tokenizer.decode(token_ids)
    raise ValueError("Tokenizer must provide decode() when chunking is enabled.")


def _cache_flan_prompt_texts(tokenizer, prompt_texts: Sequence[str], max_input_length: int) -> dict:
    if not prompt_texts:
        return {
            "input_ids": torch.empty((0, int(max_input_length)), dtype=torch.long),
            "attention_mask": torch.empty((0, int(max_input_length)), dtype=torch.long),
        }
    encoded_batches = []
    batch_size = 1024
    for start in range(0, len(prompt_texts), batch_size):
        encoded_batches.append(
            tokenizer(
                list(prompt_texts[start : start + batch_size]),
                max_length=int(max_input_length),
                truncation=True,
                padding="max_length",
                return_tensors="pt",
            )
        )
    return {
        "input_ids": torch.cat([batch["input_ids"] for batch in encoded_batches], dim=0),
        "attention_mask": torch.cat([batch["attention_mask"] for batch in encoded_batches], dim=0),
    }


class BaseNarrativeDataset(Dataset, ABC):
    """
    Base class for narrative datasets.

    Parameters:
    - datapath (Path): Path to the dataset file.
    - tokenizer (AutoTokenizer): Tokenizer for encoding text data.
    - max_length (int): Maximum length of token sequences.

    Attributes:
    - datapath (Path): Path to the dataset file.
    - tokenizer (AutoTokenizer): Tokenizer for encoding text data.
    - max_length (int): Maximum length of token sequences.
    - label_to_text_dict (Dict): Dictionary mapping labels to text descriptions.

    Methods:
    - __len__(): Returns the length of the dataset.
    - __getitem__(index): Abstract method to retrieve an item from the dataset.
    """

    def __init__(
        self, datapath: Path, tokenizer: AutoTokenizer, max_length: int
    ) -> None:
        self.datapath = datapath
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.df)

    @abstractmethod
    def __getitem__(self, index):
        pass


class NarrativeMulticlassDataset(BaseNarrativeDataset):
    def __init__(
        self, datapath: Path, tokenizer: AutoTokenizer, max_length: int
    ) -> None:

        super().__init__(datapath, tokenizer, max_length)
        self.df = pd.read_csv(self.datapath, header=0)
        self.text_column = (
            "NarrativeConcat"
            if "NarrativeConcat" in self.df.columns
            else self.df.columns[0]
        )
        self.label_column = "Labels" if "Labels" in self.df.columns else self.df.columns[-1]

    def __getitem__(self, index) -> Tuple[Tensor, Tensor, int]:
        row = self.df.iloc[index]
        narrative, label = row[self.text_column], row[self.label_column]
        inputs = self.tokenizer(
            narrative,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids = inputs["input_ids"][0]
        attention_mask = inputs["attention_mask"][0]
        return input_ids, attention_mask, label


class NarrativeMultilabelDataset(BaseNarrativeDataset):

    def __init__(
        self,
        datapath: Path,
        tokenizer: AutoTokenizer,
        max_length: int,
        text_column: Optional[str] = None,
        label_columns: Optional[List[str]] = None,
        return_dict: bool = True,
        pad_to_max_length: bool = True,
        cache_tokenization: bool = False,
    ) -> None:

        super().__init__(datapath, tokenizer, max_length)
        self.df = pd.read_csv(self.datapath, header=0, sep=",")
        self.text_column = self._resolve_text_column(text_column)
        self.label_columns = self._resolve_label_columns(label_columns)
        self.return_dict = return_dict
        self.pad_to_max_length = bool(pad_to_max_length)
        self.cache_tokenization = bool(cache_tokenization)
        self._token_cache = None
        if self.cache_tokenization:
            self._token_cache = [self._encode_index(index) for index in range(len(self.df))]

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_text_column(self, requested: Optional[str]) -> str:
        """Pick the text column to use for tokenization."""
        if requested and requested in self.df.columns:
            return requested
        for col in PREFERRED_TEXT_COLUMNS:
            if col in self.df.columns:
                return col
        raise ValueError(
            f"Could not find a narrative text column in {self.datapath}. "
            "Pass --text_column explicitly."
        )

    def _resolve_label_columns(self, provided: Optional[List[str]]) -> List[str]:
        """Pick label columns in a stable, predictable order."""
        if provided:
            missing = [c for c in provided if c not in self.df.columns]
            if missing:
                raise ValueError(f"Label columns not found in data: {missing}")
            return provided

        defaults_present = [c for c in DEFAULT_LABEL_COLUMNS if c in self.df.columns]
        if defaults_present:
            return defaults_present

        ignore = {
            self.text_column,
            "NarrativeConcat",
            "NarrativeCME",
            "NarrativeLE",
            "IncidentID",
            "IncidentYear",
            "SiteID",
        }
        # Fallback: any numeric columns not explicitly ignored.
        inferred = [
            col for col in self.df.columns
            if col not in ignore and pd.api.types.is_numeric_dtype(self.df[col])
        ]
        if not inferred:
            raise ValueError(
                "Could not infer label columns; supply them explicitly via label_columns."
            )
        return inferred

    def _encode_index(self, index) -> Tuple[Tensor, Tensor, Tensor]:
        row = self.df.iloc[index]
        narrative = row.get(self.text_column, "")
        narrative = "" if pd.isna(narrative) else str(narrative)
        labels = row[self.label_columns].astype(float).values
        inputs = self.tokenizer(
            narrative,
            max_length=self.max_length,
            truncation=True,
            padding="max_length" if self.pad_to_max_length else False,
            return_tensors="pt",
        )

        input_ids = inputs["input_ids"].squeeze(0)
        attention_mask = inputs["attention_mask"].squeeze(0)
        label_tensor = torch.tensor(labels, dtype=torch.float)

        item = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": label_tensor,
        }
        if "token_type_ids" in inputs:
            item["token_type_ids"] = inputs["token_type_ids"].squeeze(0)
        return item

    def __getitem__(self, index) -> Tuple[Tensor, Tensor, Tensor]:
        item = self._token_cache[index] if self._token_cache is not None else self._encode_index(index)
        if self.return_dict:
            return item
        return item["input_ids"], item["attention_mask"], item["labels"]


class LENarrativeMultilabelDataset(NarrativeMultilabelDataset):

    def __init__(
        self,
        datapath: Path,
        tokenizer: AutoTokenizer,
        max_length: int,
        label_columns: Optional[List[str]] = None,
        return_dict: bool = True,
    ) -> None:

        super().__init__(
            datapath=datapath,
            tokenizer=tokenizer,
            max_length=max_length,
            text_column="NarrativeLE",
            label_columns=label_columns,
            return_dict=return_dict,
        )


class CMENarrativeMultilabelDataset(NarrativeMultilabelDataset):

    def __init__(
        self,
        datapath: Path,
        tokenizer: AutoTokenizer,
        max_length: int,
        label_columns: Optional[List[str]] = None,
        return_dict: bool = True,
    ) -> None:

        super().__init__(
            datapath=datapath,
            tokenizer=tokenizer,
            max_length=max_length,
            text_column="NarrativeCME",
            label_columns=label_columns,
            return_dict=return_dict,
        )


class FlanT5PerLabelDataset(Dataset):
    """
    Per-label binary (yes/no) prompting dataset for Flan-T5.

    Each narrative is expanded into num_labels (prompt, yes/no) examples:
      Input:  task-specific violent-death circumstance coding instruction
              conditioned on one label description and one narrative
      Target: "yes" or "no"

    Item index i maps to narrative i // num_labels, label i % num_labels.
    Items are ordered (narrative-major, label-minor) so the flat probability
    vector can be reshaped to (N_narratives, N_labels) without sorting.
    """

    PROMPT_TEMPLATE = FLAN_LEGACY_PROMPT_TEMPLATE

    def __init__(
        self,
        df: "pd.DataFrame",
        tokenizer,
        label_names: List[str],
        label_descriptions: dict,
        text_column: str,
        max_input_length: int = 512,
        prompt_variant: str = DEFAULT_FLAN_PROMPT_VARIANT,
        include_label_name: bool = True,
        chunk_long_narratives: bool = False,
        chunk_stride_tokens: Optional[int] = None,
        max_chunks_per_pair: int = 8,
        narrative_max_length: Optional[int] = None,
        split_name: str = "unspecified",
        progress_interval_narratives: int = 0,
        cache_tokenization: bool = False,
    ):
        self.tokenizer = tokenizer
        self.requested_max_input_length = int(max_input_length)
        self.cache_tokenization = bool(cache_tokenization)
        self._token_cache = None
        self.narrative_max_length = (
            int(narrative_max_length) if narrative_max_length is not None else None
        )
        self.prompt_mode = "per_label"
        self.prompt_variant = str(prompt_variant).lower()
        self.include_label_name = bool(include_label_name)
        self.chunk_long_narratives = bool(chunk_long_narratives)
        self.chunk_stride_tokens = (
            int(chunk_stride_tokens) if chunk_stride_tokens is not None else None
        )
        self.max_chunks_per_pair = int(max_chunks_per_pair)
        self.split_name = split_name
        self.label_names = list(label_names)
        self.label_descriptions = dict(label_descriptions)
        self.label_texts = {
            label_name: humanize_label_name(label_name) for label_name in self.label_names
        }
        self.prompt_overhead_tokens_by_label = {
            label_name: len(
                _tokenizer_encode(
                    tokenizer,
                    render_flan_prompt(
                        description=self.label_descriptions[label_name],
                        narrative="",
                        prompt_variant=self.prompt_variant,
                        label_text=self.label_texts[label_name],
                        include_label_name=self.include_label_name,
                    ),
                    add_special_tokens=True,
                )
            )
            for label_name in self.label_names
        }
        if self.narrative_max_length is None:
            self.max_input_length = self.requested_max_input_length
        else:
            self.max_input_length = max(
                self.prompt_overhead_tokens_by_label.values()
            ) + self.narrative_max_length
        self.prompt_template = get_flan_prompt_template(
            prompt_variant=self.prompt_variant,
            include_label_name=self.include_label_name,
        )
        self.prompt_template_rendered = render_flan_prompt_template(
            prompt_variant=self.prompt_variant,
            include_label_name=self.include_label_name,
        )
        self.num_labels = len(label_names)
        self.num_narratives = len(df)
        self.num_pairs = self.num_narratives * self.num_labels

        self.yes_token_id = _require_single_token_choice(
            tokenizer,
            "yes",
            role="positive yes/no",
        )
        self.no_token_id = _require_single_token_choice(
            tokenizer,
            "no",
            role="negative yes/no",
        )

        self.ground_truth = np.zeros((self.num_narratives, self.num_labels), dtype=np.float32)
        self.examples: List[dict] = []
        self.prompt_texts: List[str] = []
        targets: List[str] = []
        pair_chunk_counts = np.ones(self.num_pairs, dtype=np.int32)
        pair_over_budget = np.zeros(self.num_pairs, dtype=bool)
        pair_chunked = np.zeros(self.num_pairs, dtype=bool)
        narrative_budget_by_label = {}
        pair_indices: List[int] = []
        progress_interval = max(0, int(progress_interval_narratives))

        for narr_idx, (_, row) in enumerate(df.iterrows()):
            narrative = str(row.get(text_column, ""))
            if not narrative or narrative == "nan":
                narrative = ""
            for label_idx, label_name in enumerate(label_names):
                desc = label_descriptions[label_name]
                label_text = self.label_texts[label_name]
                pair_idx = narr_idx * self.num_labels + label_idx
                budget = compute_flan_narrative_token_budget(
                    tokenizer=tokenizer,
                    description=desc,
                    label_text=label_text,
                    prompt_variant=self.prompt_variant,
                    max_input_length=self.max_input_length,
                    include_label_name=self.include_label_name,
                    narrative_max_length=self.narrative_max_length,
                )
                narrative_budget_by_label[label_name] = int(budget)
                narrative_token_ids = _tokenizer_encode(
                    tokenizer,
                    narrative,
                    add_special_tokens=False,
                )
                over_budget = len(narrative_token_ids) > budget
                pair_over_budget[pair_idx] = over_budget

                if self.chunk_long_narratives and over_budget:
                    windows = build_overlapping_token_windows(
                        num_tokens=len(narrative_token_ids),
                        chunk_budget=budget,
                        stride_tokens=self.chunk_stride_tokens,
                        max_chunks=self.max_chunks_per_pair,
                    )
                    pair_chunk_counts[pair_idx] = len(windows)
                    pair_chunked[pair_idx] = len(windows) > 1
                    for chunk_idx, (start, end) in enumerate(windows):
                        prompt_text = render_flan_prompt(
                            description=desc,
                            narrative=_decode_token_ids(
                                tokenizer, narrative_token_ids[start:end]
                            ).strip(),
                            prompt_variant=self.prompt_variant,
                            label_text=label_text,
                            include_label_name=self.include_label_name,
                        )
                        self.examples.append(
                            {
                                "prompt_text": prompt_text,
                                "pair_index": pair_idx,
                                "chunk_index": chunk_idx,
                                "label_index": label_idx,
                                "narrative_index": narr_idx,
                            }
                        )
                        self.prompt_texts.append(prompt_text)
                        pair_indices.append(pair_idx)
                else:
                    prompt_narrative = narrative
                    if self.narrative_max_length is not None and over_budget:
                        prompt_narrative = _decode_token_ids(
                            tokenizer, narrative_token_ids[:budget]
                        ).strip()
                    prompt_text = render_flan_prompt(
                        description=desc,
                        narrative=prompt_narrative,
                        prompt_variant=self.prompt_variant,
                        label_text=label_text,
                        include_label_name=self.include_label_name,
                    )
                    self.examples.append(
                        {
                            "prompt_text": prompt_text,
                            "pair_index": pair_idx,
                            "chunk_index": 0,
                            "label_index": label_idx,
                            "narrative_index": narr_idx,
                        }
                    )
                    self.prompt_texts.append(prompt_text)
                    pair_indices.append(pair_idx)

                label_val = int(row[label_name])
                self.ground_truth[narr_idx, label_idx] = label_val
                targets.append("yes" if label_val == 1 else "no")
            if (
                progress_interval
                and (
                    (narr_idx + 1) % progress_interval == 0
                    or narr_idx + 1 == self.num_narratives
                )
            ):
                print(
                    f"[dataset] split={self.split_name} mode={self.prompt_mode} "
                    f"narratives={narr_idx + 1}/{self.num_narratives} "
                    f"examples={len(self.examples)}",
                    flush=True,
                )

        tgt_enc = tokenizer(
            targets,
            max_length=4,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        pair_label_ids = tgt_enc["input_ids"].clone()
        pair_label_ids[pair_label_ids == tokenizer.pad_token_id] = -100

        self.pair_chunk_counts = pair_chunk_counts
        self.pair_over_budget = pair_over_budget
        self.pair_chunked = pair_chunked
        self.item_to_pair_index = np.asarray(pair_indices, dtype=np.int64)
        self.narrative_token_budget_by_label = {
            label_name: int(narrative_budget_by_label[label_name])
            for label_name in self.label_names
        }
        self.label_ids = pair_label_ids[self.item_to_pair_index]
        if self.cache_tokenization:
            self._token_cache = _cache_flan_prompt_texts(
                tokenizer=self.tokenizer,
                prompt_texts=self.prompt_texts,
                max_input_length=self.max_input_length,
            )

        chunk_counts = self.pair_chunk_counts.astype(np.float32)
        self.chunking_summary = {
            "split_name": self.split_name,
            "num_narratives": int(self.num_narratives),
            "num_labels": int(self.num_labels),
            "num_pairs": int(self.num_pairs),
            "num_examples": int(len(self.examples)),
            "requested_max_input_length": int(self.requested_max_input_length),
            "effective_max_input_length": int(self.max_input_length),
            "narrative_max_length": (
                int(self.narrative_max_length)
                if self.narrative_max_length is not None
                else None
            ),
            "prompt_overhead_tokens_by_label": self.prompt_overhead_tokens_by_label,
            "chunk_long_narratives": bool(self.chunk_long_narratives),
            "chunked_pairs": int(self.pair_chunked.sum()),
            "chunk_usage_rate": float(self.pair_chunked.mean()) if self.num_pairs else 0.0,
            "over_budget_pairs": int(self.pair_over_budget.sum()),
            "truncation_rate_before_chunking": (
                float(self.pair_over_budget.mean()) if self.num_pairs else 0.0
            ),
            "mean_chunks_per_pair": float(chunk_counts.mean()) if self.num_pairs else 0.0,
            "max_chunks_for_pair": int(chunk_counts.max()) if self.num_pairs else 0,
            "narrative_token_budget_by_label": self.narrative_token_budget_by_label,
            "cache_tokenization": bool(self.cache_tokenization),
        }

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        item = {
            "labels": self.label_ids[idx],
            "pair_index": int(self.item_to_pair_index[idx]),
        }
        if self._token_cache is None:
            item["prompt_text"] = self.examples[idx]["prompt_text"]
        else:
            item["input_ids"] = self._token_cache["input_ids"][idx]
            item["attention_mask"] = self._token_cache["attention_mask"][idx]
        return item

    def collate_fn(self, batch: Sequence[dict]) -> dict:
        if "input_ids" in batch[0]:
            input_ids = torch.stack([item["input_ids"] for item in batch])
            attention_mask = torch.stack([item["attention_mask"] for item in batch])
        else:
            prompts = [item["prompt_text"] for item in batch]
            enc = self.tokenizer(
                prompts,
                max_length=self.max_input_length,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
            )
            input_ids = enc["input_ids"]
            attention_mask = enc["attention_mask"]
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": torch.stack([item["labels"] for item in batch]),
            "pair_index": torch.tensor(
                [item["pair_index"] for item in batch],
                dtype=torch.long,
            ),
        }


class FlanT5NarrativeVectorDataset(Dataset):
    """
    One-prompt-per-narrative Flan-T5 dataset.

    The decoder target is a fixed-order binary vector such as ``1 0 0 1``.
    Inference can therefore recover one log-odds score per label while avoiding
    eight separate encoder prompts for every narrative.
    """

    def __init__(
        self,
        df: "pd.DataFrame",
        tokenizer,
        label_names: List[str],
        label_descriptions: dict,
        text_column: str,
        max_input_length: int = 512,
        narrative_max_length: Optional[int] = None,
        chunk_long_narratives: bool = False,
        chunk_stride_tokens: Optional[int] = None,
        max_chunks_per_pair: int = 8,
        split_name: str = "unspecified",
        progress_interval_narratives: int = 0,
        cache_tokenization: bool = False,
        prompt_text_column: Optional[str] = None,
        prompt_text_max_length: Optional[int] = None,
        prompt_variant: str = "narrative_vector",
    ):
        self.tokenizer = tokenizer
        self.requested_max_input_length = int(max_input_length)
        self.cache_tokenization = bool(cache_tokenization)
        self._token_cache = None
        self.narrative_max_length = (
            int(narrative_max_length) if narrative_max_length is not None else None
        )
        self.prompt_mode = "narrative_vector"
        self.prompt_variant = str(prompt_variant)
        self.include_label_name = True
        if self.prompt_variant not in {"narrative_vector", "narrative_vector_yes_no"}:
            raise ValueError(
                f"Unsupported narrative-vector prompt variant {self.prompt_variant!r}. "
                "Expected 'narrative_vector' or 'narrative_vector_yes_no'."
            )
        self.chunk_long_narratives = bool(chunk_long_narratives)
        self.chunk_stride_tokens = (
            int(chunk_stride_tokens) if chunk_stride_tokens is not None else None
        )
        self.max_chunks_per_pair = int(max_chunks_per_pair)
        self.prompt_text_column = str(prompt_text_column) if prompt_text_column else None
        if self.prompt_text_column and self.chunk_long_narratives:
            raise ValueError(
                "prompt_text_column cannot be combined with chunk_long_narratives; "
                "cached prompts must already contain the intended compressed context."
            )
        if self.prompt_text_column and self.prompt_text_column not in df.columns:
            raise ValueError(
                f"Prompt text column {self.prompt_text_column!r} not found in input data."
            )
        self.split_name = split_name
        self.label_names = list(label_names)
        self.label_descriptions = dict(label_descriptions)
        self.label_texts = {
            label_name: humanize_label_name(label_name) for label_name in self.label_names
        }
        self.num_labels = len(label_names)
        self.num_narratives = len(df)
        self.num_pairs = self.num_narratives * self.num_labels
        self.prompt_template_rendered = render_flan_narrative_vector_prompt(
            label_names=self.label_names,
            label_descriptions=self.label_descriptions,
            label_texts=self.label_texts,
            narrative="{narrative}",
            prompt_variant=self.prompt_variant,
        )
        if self.prompt_text_column:
            self.prompt_template_rendered = f"cached_prompt_column:{self.prompt_text_column}"
        prompt_overhead = len(
            _tokenizer_encode(
                tokenizer,
                render_flan_narrative_vector_prompt(
                    label_names=self.label_names,
                    label_descriptions=self.label_descriptions,
                    label_texts=self.label_texts,
                    narrative="",
                    prompt_variant=self.prompt_variant,
                ),
                add_special_tokens=True,
            )
        )
        self.prompt_overhead_tokens_by_label = {
            label_name: int(prompt_overhead) for label_name in self.label_names
        }
        if self.prompt_text_column:
            self.max_input_length = int(prompt_text_max_length or max_input_length)
            narrative_budget = self.max_input_length
        elif self.narrative_max_length is None:
            self.max_input_length = self.requested_max_input_length
            narrative_budget = max(1, self.max_input_length - prompt_overhead)
        else:
            narrative_budget = max(1, int(self.narrative_max_length))
            self.max_input_length = prompt_overhead + narrative_budget
        self.narrative_token_budget_by_label = {
            label_name: int(narrative_budget) for label_name in self.label_names
        }

        self.positive_response = "yes" if self.prompt_variant == "narrative_vector_yes_no" else "1"
        self.negative_response = "no" if self.prompt_variant == "narrative_vector_yes_no" else "0"
        self.positive_token_id = _require_single_token_choice(
            tokenizer,
            self.positive_response,
            role="positive narrative-vector",
        )
        self.negative_token_id = _require_single_token_choice(
            tokenizer,
            self.negative_response,
            role="negative narrative-vector",
        )
        self.yes_token_id = self.positive_token_id
        self.no_token_id = self.negative_token_id

        self.ground_truth = np.zeros((self.num_narratives, self.num_labels), dtype=np.float32)
        self.examples: List[dict] = []
        self.prompt_texts: List[str] = []
        self.item_to_narrative_index: List[int] = []
        target_texts: List[str] = []
        pair_chunk_counts = np.ones(self.num_pairs, dtype=np.int32)
        pair_over_budget = np.zeros(self.num_pairs, dtype=bool)
        pair_chunked = np.zeros(self.num_pairs, dtype=bool)
        progress_interval = max(0, int(progress_interval_narratives))

        for narr_idx, (_, row) in enumerate(df.iterrows()):
            narrative = str(row.get(text_column, ""))
            if not narrative or narrative == "nan":
                narrative = ""
            label_values = [int(row[label_name]) for label_name in label_names]
            self.ground_truth[narr_idx, :] = np.asarray(label_values, dtype=np.float32)
            target_text = " ".join(
                self.positive_response if value == 1 else self.negative_response
                for value in label_values
            )
            narrative_token_ids = _tokenizer_encode(
                tokenizer,
                narrative,
                add_special_tokens=False,
            )
            over_budget = len(narrative_token_ids) > narrative_budget
            start_pair = narr_idx * self.num_labels
            end_pair = start_pair + self.num_labels
            pair_over_budget[start_pair:end_pair] = over_budget

            if self.prompt_text_column:
                prompt_text = str(row.get(self.prompt_text_column, ""))
                if not prompt_text or prompt_text == "nan":
                    prompt_text = ""
                windows = [(0, 0)]
                over_budget = (
                    len(_tokenizer_encode(tokenizer, prompt_text, add_special_tokens=True))
                    > self.max_input_length
                )
                pair_over_budget[start_pair:end_pair] = over_budget
            elif self.chunk_long_narratives and over_budget:
                windows = build_overlapping_token_windows(
                    num_tokens=len(narrative_token_ids),
                    chunk_budget=narrative_budget,
                    stride_tokens=self.chunk_stride_tokens,
                    max_chunks=self.max_chunks_per_pair,
                )
                pair_chunk_counts[start_pair:end_pair] = len(windows)
                pair_chunked[start_pair:end_pair] = len(windows) > 1
            else:
                windows = [(0, min(len(narrative_token_ids), narrative_budget))]

            for chunk_idx, (start, end) in enumerate(windows):
                if not self.prompt_text_column:
                    prompt_narrative = narrative
                    if over_budget or self.narrative_max_length is not None:
                        prompt_narrative = _decode_token_ids(
                            tokenizer, narrative_token_ids[start:end]
                        ).strip()
                    prompt_text = render_flan_narrative_vector_prompt(
                        label_names=self.label_names,
                        label_descriptions=self.label_descriptions,
                        label_texts=self.label_texts,
                        narrative=prompt_narrative,
                        prompt_variant=self.prompt_variant,
                    )
                self.examples.append(
                    {
                        "prompt_text": prompt_text,
                        "chunk_index": chunk_idx,
                        "narrative_index": narr_idx,
                    }
                )
                self.prompt_texts.append(prompt_text)
                self.item_to_narrative_index.append(narr_idx)
                target_texts.append(target_text)
            if (
                progress_interval
                and (
                    (narr_idx + 1) % progress_interval == 0
                    or narr_idx + 1 == self.num_narratives
                )
            ):
                print(
                    f"[dataset] split={self.split_name} mode={self.prompt_mode} "
                    f"narratives={narr_idx + 1}/{self.num_narratives} "
                    f"examples={len(self.examples)}",
                    flush=True,
                )

        tgt_enc = tokenizer(
            target_texts,
            max_length=max(4, self.num_labels + 2),
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        self.label_ids = tgt_enc["input_ids"].clone()
        self.label_ids[self.label_ids == tokenizer.pad_token_id] = -100
        self.item_to_narrative_index = np.asarray(self.item_to_narrative_index, dtype=np.int64)
        self.pair_chunk_counts = pair_chunk_counts
        self.pair_over_budget = pair_over_budget
        self.pair_chunked = pair_chunked
        if self.cache_tokenization:
            self._token_cache = _cache_flan_prompt_texts(
                tokenizer=self.tokenizer,
                prompt_texts=self.prompt_texts,
                max_input_length=self.max_input_length,
            )

        chunk_counts = self.pair_chunk_counts.astype(np.float32)
        self.chunking_summary = {
            "split_name": self.split_name,
            "num_narratives": int(self.num_narratives),
            "num_labels": int(self.num_labels),
            "num_pairs": int(self.num_pairs),
            "num_examples": int(len(self.examples)),
            "requested_max_input_length": int(self.requested_max_input_length),
            "effective_max_input_length": int(self.max_input_length),
            "narrative_max_length": (
                int(self.narrative_max_length)
                if self.narrative_max_length is not None
                else None
            ),
            "prompt_overhead_tokens_by_label": self.prompt_overhead_tokens_by_label,
            "chunk_long_narratives": bool(self.chunk_long_narratives),
            "chunked_pairs": int(self.pair_chunked.sum()),
            "chunk_usage_rate": float(self.pair_chunked.mean()) if self.num_pairs else 0.0,
            "over_budget_pairs": int(self.pair_over_budget.sum()),
            "truncation_rate_before_chunking": (
                float(self.pair_over_budget.mean()) if self.num_pairs else 0.0
            ),
            "mean_chunks_per_pair": float(chunk_counts.mean()) if self.num_pairs else 0.0,
            "max_chunks_for_pair": int(chunk_counts.max()) if self.num_pairs else 0,
            "narrative_token_budget_by_label": self.narrative_token_budget_by_label,
            "cache_tokenization": bool(self.cache_tokenization),
            "prompt_text_column": self.prompt_text_column,
        }

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        item = {
            "labels": self.label_ids[idx],
            "narrative_index": int(self.item_to_narrative_index[idx]),
        }
        if self._token_cache is None:
            item["prompt_text"] = self.examples[idx]["prompt_text"]
        else:
            item["input_ids"] = self._token_cache["input_ids"][idx]
            item["attention_mask"] = self._token_cache["attention_mask"][idx]
        return item

    def collate_fn(self, batch: Sequence[dict]) -> dict:
        if "input_ids" in batch[0]:
            input_ids = torch.stack([item["input_ids"] for item in batch])
            attention_mask = torch.stack([item["attention_mask"] for item in batch])
        else:
            prompts = [item["prompt_text"] for item in batch]
            enc = self.tokenizer(
                prompts,
                max_length=self.max_input_length,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
            )
            input_ids = enc["input_ids"]
            attention_mask = enc["attention_mask"]
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": torch.stack([item["labels"] for item in batch]),
            "narrative_index": torch.tensor(
                [item["narrative_index"] for item in batch],
                dtype=torch.long,
            ),
        }


class NarrativeTextLabels(BaseNarrativeDataset):

    def __init__(
        self,
        datapath: Path,
        tokenizer: AutoTokenizer,
        max_length: int,
    ) -> None:

        super().__init__(datapath, tokenizer, max_length)
        self.df = pd.read_csv(self.datapath, header=None, sep=",")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index) -> Tuple[Tensor, Tensor, Tensor]:
        # Still need to implement this
        row = self.df.at[index, 1]

        inputs = self.tokenizer(
            row,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        input_ids = inputs["input_ids"][0]
        attention_mask = inputs["attention_mask"][0]
        return input_ids, attention_mask


class NumpyDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        self.X = np.load(X)
        self.y = np.load(y)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, index) -> Tuple[Tensor, Tensor]:
        return torch.tensor(self.X[index], dtype=torch.float32), torch.tensor(self.y[index], dtype=torch.float32)


def plot_narrative_len(datapath, narrative_type="CME") -> None:
    dataset = NarrativeMultilabelDataset(
        datapath=datapath,
        tokenizer=AutoTokenizer.from_pretrained("distilbert-base-uncased"),
        max_length=512,
    )

    narrative_lens = []
    for sample in dataset:
        attn_mask = sample["attention_mask"]
        narrative_lens.append(torch.sum(attn_mask).item())
    plt.figure(figsize=(5, 5))
    plt.hist(narrative_lens, bins=100, edgecolor="black")
    plt.axvline(x=512, color="red", linestyle="dotted", label="Max Token Length")
    plt.title(f"{narrative_type} Narrative Length Distribution")
    plt.xlabel("Narrative Length (Tokens)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(f"token_dist_{narrative_type}.png", dpi=300)


def remove_mislabled(datapath) -> None:
    """If any of the narratives are not a str, remove them and write a new csv"""

    df = pd.read_csv(
        datapath,
        sep=",",
        names=["narrative", "label"],
        header=0,
        dtype={"narrative": str, "label": int},
    )

    df = df[df["narrative"].apply(lambda x: isinstance(x, str))]
    df.to_csv(f"{datapath}.cleaned", index=False)


if __name__ == "__main__":
    dataset = LENarrativeMultilabelDataset(
        Path('/projects/zcsu_research1/dwils152/CDC-Reports/data/processed/multilabel_8_cme_le.csv'),
        AutoTokenizer.from_pretrained("distilbert-base-uncased"),
        64,
    )

    # for i, d in enumerate(dataset):
    #     d.__getitem__(i)

    dataloader = DataLoader(dataset, batch_size=16)
    print(next(iter(dataloader)))

    # pd.read_csv('../../../data/processed/high_priority_multilabel.tsv', sep='\t', header=0, index_col=0)
