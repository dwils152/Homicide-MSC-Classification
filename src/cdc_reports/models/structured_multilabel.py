from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoModel
from transformers.modeling_outputs import SequenceClassifierOutput

from cdc_reports.models.datasets import humanize_label_name

try:
    from peft import LoraConfig, TaskType, get_peft_model
except Exception:  # pragma: no cover - exercised indirectly when PEFT is absent
    LoraConfig = None
    TaskType = None
    get_peft_model = None


def masked_mean_pool(
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    if attention_mask is None:
        return hidden_states.mean(dim=1)
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    denom = torch.clamp(mask.sum(dim=1), min=1.0)
    return (hidden_states * mask).sum(dim=1) / denom


def load_label_texts(
    label_names: Sequence[str],
    label_description_path: Optional[str] = None,
) -> list[str]:
    texts = {label_name: humanize_label_name(label_name) for label_name in label_names}
    if label_description_path:
        path = Path(label_description_path)
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("Label description file must be a JSON object keyed by label name.")
            for label_name in label_names:
                texts[label_name] = str(raw.get(label_name, texts[label_name]))
        else:
            raise ValueError(f"Label description file not found: {path}")
    return [texts[label_name] for label_name in label_names]


def normalize_adjacency(adjacency: torch.Tensor) -> torch.Tensor:
    adjacency = adjacency.clone().float()
    adjacency.fill_diagonal_(0.0)
    row_sum = adjacency.sum(dim=1, keepdim=True)
    return adjacency / torch.clamp(row_sum, min=1e-8)


def build_semantic_similarity_matrix(
    label_texts: Sequence[str],
    tokenizer,
    embedding_layer: nn.Module,
    device: torch.device,
) -> torch.Tensor:
    vectors = []
    with torch.no_grad():
        for label_text in label_texts:
            encoded = tokenizer(
                label_text,
                add_special_tokens=False,
                truncation=True,
                padding=False,
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"].to(device)
            if input_ids.numel() == 0:
                vectors.append(torch.zeros(embedding_layer.embedding_dim, device=device))
                continue
            token_embeds = embedding_layer(input_ids).squeeze(0)
            vectors.append(token_embeds.mean(dim=0))
        stacked = torch.stack(vectors, dim=0)
        normalized = F.normalize(stacked, p=2, dim=1, eps=1e-8)
        similarity = normalized @ normalized.transpose(0, 1)
        similarity = torch.clamp((similarity + 1.0) * 0.5, min=0.0, max=1.0)
        similarity.fill_diagonal_(0.0)
    return similarity.detach()


def combine_label_graph_sources(
    *,
    mode: str,
    cooccurrence: Optional[torch.Tensor] = None,
    conditional: Optional[torch.Tensor] = None,
    correlation: Optional[torch.Tensor] = None,
    semantic_similarity: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    mode_lc = str(mode).lower()
    components: list[torch.Tensor] = []
    if mode_lc == "cooccurrence":
        if cooccurrence is None:
            raise ValueError("cooccurrence matrix is required for edge mode 'cooccurrence'.")
        components = [cooccurrence]
    elif mode_lc == "conditional":
        if conditional is None:
            raise ValueError("conditional matrix is required for edge mode 'conditional'.")
        components = [conditional]
    elif mode_lc == "correlation":
        if correlation is None:
            raise ValueError("correlation matrix is required for edge mode 'correlation'.")
        components = [torch.abs(correlation)]
    elif mode_lc == "semantic_similarity":
        if semantic_similarity is None:
            raise ValueError("semantic_similarity matrix is required for edge mode 'semantic_similarity'.")
        components = [semantic_similarity]
    elif mode_lc == "cooccurrence_plus_semantic":
        if cooccurrence is None or semantic_similarity is None:
            raise ValueError("cooccurrence and semantic_similarity are required for edge mode 'cooccurrence_plus_semantic'.")
        components = [cooccurrence, semantic_similarity]
    elif mode_lc == "conditional_plus_semantic":
        if conditional is None or semantic_similarity is None:
            raise ValueError("conditional and semantic_similarity are required for edge mode 'conditional_plus_semantic'.")
        components = [conditional, semantic_similarity]
    elif mode_lc == "all":
        for matrix in (cooccurrence, conditional, correlation, semantic_similarity):
            if matrix is not None:
                components.append(torch.abs(matrix) if matrix is correlation else matrix)
        if not components:
            raise ValueError("At least one edge matrix is required for edge mode 'all'.")
    else:
        raise ValueError(
            f"Unsupported label graph edge mode '{mode}'. "
            "Expected cooccurrence, conditional, correlation, semantic_similarity, "
            "cooccurrence_plus_semantic, conditional_plus_semantic, or all."
        )
    combined = torch.stack([comp.float() for comp in components], dim=0).mean(dim=0)
    combined.fill_diagonal_(0.0)
    return normalize_adjacency(torch.clamp(combined, min=0.0))


def infer_lora_target_modules(model: nn.Module, model_type: str) -> list[str]:
    leaf_names = {name.split(".")[-1] for name, module in model.named_modules() if isinstance(module, nn.Linear)}
    candidates_by_model = {
        "distilbert": ["q_lin", "v_lin"],
        "bert": ["query", "value"],
        "roberta": ["query", "value"],
        "deberta": ["query_proj", "value_proj", "in_proj"],
        "xlnet": ["layer_1", "layer_2"],
        "longformer": ["query", "value"],
        "t5": ["q", "v"],
    }
    candidates = candidates_by_model.get(str(model_type).lower(), [])
    hits = [candidate for candidate in candidates if candidate in leaf_names]
    if hits:
        return sorted(set(hits))
    fallback = [
        name
        for name in [
            "query",
            "value",
            "q_lin",
            "v_lin",
            "query_proj",
            "value_proj",
            "in_proj",
            "q",
            "v",
        ]
        if name in leaf_names
    ]
    if fallback:
        return sorted(set(fallback))
    raise ValueError(f"Unable to infer LoRA target modules for model_type='{model_type}'.")


def apply_lora(
    encoder: nn.Module,
    *,
    model_type: str,
    rank: int,
    alpha: int,
    dropout: float,
    target_modules: Optional[Sequence[str]] = None,
    task_type_name: str = "FEATURE_EXTRACTION",
) -> nn.Module:
    if get_peft_model is None or LoraConfig is None or TaskType is None:
        raise ImportError(
            "PEFT is not available. Install it or ensure CDC-Reports/vendor_peft is on PYTHONPATH."
        )
    modules = list(target_modules) if target_modules else infer_lora_target_modules(encoder, model_type)
    task_type = getattr(TaskType, task_type_name)
    peft_config = LoraConfig(
        task_type=task_type,
        inference_mode=False,
        r=int(rank),
        lora_alpha=int(alpha),
        lora_dropout=float(dropout),
        target_modules=modules,
    )
    peft_model = get_peft_model(encoder, peft_config)
    if hasattr(peft_model, "enable_input_require_grads"):
        peft_model.enable_input_require_grads()
    return peft_model


def build_label_orders(
    *,
    label_names: Sequence[str],
    prevalence: Optional[Sequence[float]] = None,
    mode: str = "dataset",
    ensemble_size: int = 3,
    seed: int = 12345,
) -> list[list[int]]:
    label_indices = list(range(len(label_names)))
    prevalence_values = list(prevalence) if prevalence is not None else [0.0] * len(label_names)
    mode_lc = str(mode).lower()

    def _dataset_order() -> list[int]:
        return list(label_indices)

    def _prevalence_desc() -> list[int]:
        return sorted(label_indices, key=lambda idx: (-prevalence_values[idx], label_names[idx]))

    def _prevalence_asc() -> list[int]:
        return sorted(label_indices, key=lambda idx: (prevalence_values[idx], label_names[idx]))

    def _alphabetical() -> list[int]:
        return sorted(label_indices, key=lambda idx: label_names[idx])

    if mode_lc == "dataset":
        return [_dataset_order()]
    if mode_lc == "prevalence_desc":
        return [_prevalence_desc()]
    if mode_lc == "prevalence_asc":
        return [_prevalence_asc()]
    if mode_lc == "alphabetical":
        return [_alphabetical()]
    if mode_lc == "ensemble":
        generator = torch.Generator().manual_seed(int(seed))
        orders = [_dataset_order(), _prevalence_desc(), _prevalence_asc()]
        seen = {tuple(order) for order in orders}
        max_unique_orders = 1
        for factor in range(2, len(label_indices) + 1):
            max_unique_orders *= factor
        target = min(max(int(ensemble_size), 1), max_unique_orders)
        while len(seen) < target:
            perm = torch.randperm(len(label_indices), generator=generator).tolist()
            key = tuple(perm)
            if key not in seen:
                orders.append(perm)
                seen.add(key)
        deduped = []
        seen = set()
        for order in orders:
            key = tuple(order)
            if key not in seen:
                deduped.append(order)
                seen.add(key)
        return deduped[:target]
    raise ValueError(
        f"Unsupported chain order mode '{mode}'. "
        "Expected dataset, prevalence_desc, prevalence_asc, alphabetical, or ensemble."
    )


@dataclass(frozen=True)
class StructuredModelArtifacts:
    edge_matrix: Optional[torch.Tensor]
    semantic_similarity: Optional[torch.Tensor]
    chain_orders: list[list[int]]
    label_texts: list[str]


class GraphMessagePassingLayer(nn.Module):
    def __init__(self, hidden_size: int, dropout: float) -> None:
        super().__init__()
        self.self_proj = nn.Linear(hidden_size, hidden_size)
        self.message_proj = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, node_states: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        messages = torch.einsum("ij,bjh->bih", adjacency, node_states)
        updated = self.self_proj(node_states) + self.message_proj(messages)
        updated = F.gelu(updated)
        updated = self.dropout(updated)
        return self.norm(node_states + updated)


class StructuredMultilabelModel(nn.Module):
    def __init__(
        self,
        *,
        encoder: nn.Module,
        num_labels: int,
        architecture: str = "linear",
        classifier_dropout: float = 0.1,
        chain_orders: Optional[Sequence[Sequence[int]]] = None,
        edge_matrix: Optional[torch.Tensor] = None,
        graph_num_layers: int = 2,
        graph_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.num_labels = int(num_labels)
        self.architecture = str(architecture).lower()
        hidden_size = int(getattr(encoder.config, "hidden_size", 768))
        self.dropout = nn.Dropout(classifier_dropout)
        self.linear_head = nn.Linear(hidden_size, self.num_labels)

        if chain_orders is None:
            chain_orders = [list(range(self.num_labels))]
        chain_orders_tensor = torch.as_tensor(chain_orders, dtype=torch.long)
        self.register_buffer("chain_orders", chain_orders_tensor, persistent=False)
        self.chain_label_embeddings = nn.Parameter(torch.randn(self.num_labels, hidden_size) * 0.02)
        self.chain_state_proj = nn.Linear(hidden_size, hidden_size)
        self.chain_output = nn.Linear(hidden_size, 1)

        self.graph_label_embeddings = nn.Parameter(torch.randn(self.num_labels, hidden_size) * 0.02)
        self.graph_context_proj = nn.Linear(hidden_size, hidden_size)
        self.graph_classifier = nn.Linear(hidden_size * 2, 1)
        self.graph_layers = nn.ModuleList(
            GraphMessagePassingLayer(hidden_size=hidden_size, dropout=graph_dropout)
            for _ in range(max(int(graph_num_layers), 1))
        )
        if edge_matrix is None:
            edge_matrix = torch.zeros((self.num_labels, self.num_labels), dtype=torch.float32)
        self.register_buffer("edge_matrix", normalize_adjacency(edge_matrix.detach().float()), persistent=False)

    @property
    def config(self):
        return self.encoder.config

    def gradient_checkpointing_enable(self) -> None:
        if hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable()

    def print_trainable_parameters(self) -> None:
        if hasattr(self.encoder, "print_trainable_parameters"):
            self.encoder.print_trainable_parameters()

    def get_input_embeddings(self):
        return self.encoder.get_input_embeddings()

    def _encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, object]:
        encoder_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "return_dict": True,
        }
        if token_type_ids is not None:
            encoder_kwargs["token_type_ids"] = token_type_ids
        encoder_outputs = self.encoder(**encoder_kwargs)
        hidden_states = encoder_outputs.last_hidden_state
        pooled = masked_mean_pool(hidden_states, attention_mask)
        return pooled, encoder_outputs

    def _forward_classifier_chain(
        self,
        pooled: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        orders: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if orders is None:
            orders = self.chain_orders[:1]
        batch_size = pooled.size(0)
        all_logits = []
        for order in orders:
            state = pooled
            logits = pooled.new_zeros((batch_size, self.num_labels))
            for label_idx_tensor in order:
                label_idx = int(label_idx_tensor.item())
                state = self.chain_state_proj(state)
                logit = self.chain_output(self.dropout(F.gelu(state))).squeeze(-1)
                logits[:, label_idx] = logit
                if labels is not None:
                    label_signal = labels[:, label_idx]
                else:
                    label_signal = torch.sigmoid(logit)
                state = state + label_signal.unsqueeze(-1) * self.chain_label_embeddings[label_idx].unsqueeze(0)
            all_logits.append(logits)
        return torch.stack(all_logits, dim=0).mean(dim=0)

    def _forward_label_graph(self, pooled: torch.Tensor) -> torch.Tensor:
        batch_size = pooled.size(0)
        context = self.graph_context_proj(pooled).unsqueeze(1)
        node_states = self.graph_label_embeddings.unsqueeze(0).expand(batch_size, -1, -1) + context
        for layer in self.graph_layers:
            node_states = layer(node_states, self.edge_matrix)
        pooled_expanded = pooled.unsqueeze(1).expand(-1, self.num_labels, -1)
        logits = self.graph_classifier(torch.cat([node_states, pooled_expanded], dim=-1)).squeeze(-1)
        return logits

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        **_: dict,
    ) -> SequenceClassifierOutput:
        pooled, encoder_outputs = self._encode(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        pooled = self.dropout(pooled)
        if self.architecture == "linear":
            logits = self.linear_head(pooled)
        elif self.architecture == "classifier_chain":
            logits = self._forward_classifier_chain(pooled, labels=labels, orders=self.chain_orders[:1])
        elif self.architecture == "classifier_chains":
            logits = self._forward_classifier_chain(pooled, labels=labels, orders=self.chain_orders)
        elif self.architecture == "label_graph":
            logits = self._forward_label_graph(pooled)
        else:
            raise ValueError(
                f"Unsupported model architecture '{self.architecture}'. "
                "Expected linear, classifier_chain, classifier_chains, or label_graph."
            )

        loss = None
        if labels is not None:
            loss = F.binary_cross_entropy_with_logits(logits, labels.float(), reduction="mean")
        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )


def build_structured_model(
    *,
    model_name: str,
    num_labels: int,
    architecture: str,
    label_names: Sequence[str],
    tokenizer,
    label_prevalence: Optional[Sequence[float]] = None,
    label_description_path: Optional[str] = None,
    chain_order_mode: str = "dataset",
    chain_ensemble_size: int = 3,
    chain_seed: int = 12345,
    graph_edge_mode: str = "cooccurrence",
    cooccurrence: Optional[torch.Tensor] = None,
    conditional: Optional[torch.Tensor] = None,
    correlation: Optional[torch.Tensor] = None,
    classifier_dropout: float = 0.1,
    graph_num_layers: int = 2,
    graph_dropout: float = 0.1,
    use_peft: bool = False,
    peft_rank: int = 8,
    peft_alpha: int = 16,
    peft_dropout: float = 0.05,
    peft_target_modules: Optional[Sequence[str]] = None,
    attn_implementation: Optional[str] = None,
) -> tuple[StructuredMultilabelModel, StructuredModelArtifacts]:
    config_kwargs = {
        "num_labels": int(num_labels),
        "problem_type": "multi_label_classification",
    }
    model_kwargs = {"ignore_mismatched_sizes": True}
    if attn_implementation:
        config_kwargs["attn_implementation"] = attn_implementation
        model_kwargs["attn_implementation"] = attn_implementation
    config = AutoConfig.from_pretrained(model_name, **config_kwargs)
    try:
        encoder = AutoModel.from_pretrained(model_name, config=config, **model_kwargs)
    except Exception as exc:
        if not attn_implementation:
            raise
        print(
            f"[speed] Attention implementation '{attn_implementation}' was not usable "
            f"for {model_name} ({exc}); falling back to the model default."
        )
        config_kwargs.pop("attn_implementation", None)
        model_kwargs.pop("attn_implementation", None)
        config = AutoConfig.from_pretrained(model_name, **config_kwargs)
        encoder = AutoModel.from_pretrained(model_name, config=config, **model_kwargs)
    label_texts = load_label_texts(label_names, label_description_path=label_description_path)
    semantic_similarity = build_semantic_similarity_matrix(
        label_texts=label_texts,
        tokenizer=tokenizer,
        embedding_layer=encoder.get_input_embeddings(),
        device=encoder.get_input_embeddings().weight.device,
    )
    chain_orders = build_label_orders(
        label_names=label_names,
        prevalence=label_prevalence,
        mode=chain_order_mode,
        ensemble_size=chain_ensemble_size,
        seed=chain_seed,
    )
    edge_matrix = None
    if architecture == "label_graph":
        edge_matrix = combine_label_graph_sources(
            mode=graph_edge_mode,
            cooccurrence=cooccurrence,
            conditional=conditional,
            correlation=correlation,
            semantic_similarity=semantic_similarity,
        )
    if use_peft:
        encoder = apply_lora(
            encoder,
            model_type=getattr(config, "model_type", ""),
            rank=peft_rank,
            alpha=peft_alpha,
            dropout=peft_dropout,
            target_modules=peft_target_modules,
        )
    model = StructuredMultilabelModel(
        encoder=encoder,
        num_labels=num_labels,
        architecture=architecture,
        classifier_dropout=classifier_dropout,
        chain_orders=chain_orders,
        edge_matrix=edge_matrix,
        graph_num_layers=graph_num_layers,
        graph_dropout=graph_dropout,
    )
    artifacts = StructuredModelArtifacts(
        edge_matrix=edge_matrix,
        semantic_similarity=semantic_similarity,
        chain_orders=chain_orders,
        label_texts=label_texts,
    )
    return model, artifacts
