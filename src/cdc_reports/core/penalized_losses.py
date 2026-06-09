from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class TrainLabelStatistics:
    label_names: list[str]
    positive_counts: np.ndarray
    negative_counts: np.ndarray
    prevalence: np.ndarray
    pos_weight: Optional[np.ndarray]
    focal_alpha: np.ndarray
    cooccurrence: np.ndarray
    conditional: np.ndarray
    label_correlation: np.ndarray


def compute_inverse_prevalence_focal_alpha(
    prevalence: np.ndarray,
    clip_min: float = 0.05,
    clip_max: float = 0.95,
) -> np.ndarray:
    prevalence = np.asarray(prevalence, dtype=np.float64)
    if prevalence.ndim != 1:
        raise ValueError("prevalence must be a 1D array")
    if not (0.0 <= float(clip_min) <= float(clip_max) <= 1.0):
        raise ValueError(
            f"Expected 0 <= clip_min <= clip_max <= 1, got clip_min={clip_min}, clip_max={clip_max}."
        )
    alpha = 1.0 - prevalence
    return np.clip(alpha, float(clip_min), float(clip_max)).astype(np.float64)


def compute_train_label_statistics(
    labels: np.ndarray,
    label_names: list[str],
    class_weight_mode: str = "inverse_prevalence",
    focal_alpha_mode: str = "inverse_prevalence",
    focal_alpha_scalar: float = 0.25,
    focal_alpha_clip_min: float = 0.05,
    focal_alpha_clip_max: float = 0.95,
    pairwise_norm: str = "cosine",
) -> TrainLabelStatistics:
    labels = np.asarray(labels, dtype=np.float32)
    if labels.ndim != 2:
        raise ValueError("labels must be a 2D array")
    n_samples, n_labels = labels.shape
    if n_samples <= 0:
        raise ValueError("labels must contain at least one sample")
    if len(label_names) != n_labels:
        raise ValueError("label_names length must match labels.shape[1]")

    positive_counts = labels.sum(axis=0, dtype=np.float64)
    negative_counts = float(n_samples) - positive_counts
    prevalence = positive_counts / float(n_samples)

    mode = str(class_weight_mode).lower()
    if mode in {"none", "off"}:
        pos_weight = None
    elif mode == "inverse_prevalence":
        pos_weight = negative_counts / np.clip(positive_counts, 1.0, None)
    else:
        raise ValueError(f"Unsupported class_weight_mode '{class_weight_mode}'.")

    focal_mode = str(focal_alpha_mode).lower()
    if focal_mode == "scalar":
        if not 0.0 <= float(focal_alpha_scalar) <= 1.0:
            raise ValueError(
                f"focal_alpha_scalar must be in [0, 1], got {focal_alpha_scalar}."
            )
        focal_alpha = np.full(n_labels, float(focal_alpha_scalar), dtype=np.float64)
    elif focal_mode in {"inverse_prevalence", "one_minus_prevalence"}:
        focal_alpha = compute_inverse_prevalence_focal_alpha(
            prevalence=prevalence,
            clip_min=focal_alpha_clip_min,
            clip_max=focal_alpha_clip_max,
        )
    else:
        raise ValueError(f"Unsupported focal_alpha_mode '{focal_alpha_mode}'.")

    co_counts = labels.T @ labels
    norm = str(pairwise_norm).lower()
    if norm == "count":
        cooccurrence = co_counts / float(n_samples)
    elif norm == "cosine":
        diag = np.sqrt(np.clip(np.diag(co_counts), 1e-12, None))
        denom = np.outer(diag, diag)
        cooccurrence = np.divide(
            co_counts,
            denom,
            out=np.zeros_like(co_counts, dtype=np.float64),
            where=denom > 0,
        )
    else:
        raise ValueError(f"Unsupported pairwise_norm '{pairwise_norm}'.")

    np.fill_diagonal(cooccurrence, 0.0)
    cooccurrence = np.clip(cooccurrence, 0.0, 1.0)

    conditional = np.divide(
        co_counts,
        np.clip(positive_counts, 1.0, None).reshape(1, -1),
        out=np.zeros_like(co_counts, dtype=np.float64),
        where=np.clip(positive_counts, 1.0, None).reshape(1, -1) > 0,
    )
    np.fill_diagonal(conditional, 0.0)
    conditional = np.clip(conditional, 0.0, 1.0)

    centered_labels = labels.astype(np.float64) - prevalence.reshape(1, -1)
    covariance = centered_labels.T @ centered_labels / float(n_samples)
    std = np.sqrt(np.clip(np.diag(covariance), 1e-12, None))
    corr_denom = np.outer(std, std)
    label_correlation = np.divide(
        covariance,
        corr_denom,
        out=np.zeros_like(covariance, dtype=np.float64),
        where=corr_denom > 0,
    )
    np.fill_diagonal(label_correlation, 0.0)
    label_correlation = np.clip(label_correlation, -1.0, 1.0)

    return TrainLabelStatistics(
        label_names=list(label_names),
        positive_counts=positive_counts.astype(np.float64),
        negative_counts=negative_counts.astype(np.float64),
        prevalence=prevalence.astype(np.float64),
        pos_weight=None if pos_weight is None else pos_weight.astype(np.float64),
        focal_alpha=focal_alpha.astype(np.float64),
        cooccurrence=cooccurrence.astype(np.float64),
        conditional=conditional.astype(np.float64),
        label_correlation=label_correlation.astype(np.float64),
    )


def multilabel_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 2.0,
    alpha: float | np.ndarray | torch.Tensor = 0.25,
    pos_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        reduction="none",
        pos_weight=pos_weight,
    )
    probs = torch.sigmoid(logits)
    pt = probs * targets + (1.0 - probs) * (1.0 - targets)
    focal_factor = torch.pow(1.0 - pt, gamma)
    alpha_tensor = torch.as_tensor(alpha, dtype=logits.dtype, device=logits.device)
    if alpha_tensor.ndim == 0:
        alpha_tensor = alpha_tensor.reshape(1, 1)
    elif alpha_tensor.ndim == 1:
        if alpha_tensor.numel() != logits.size(1):
            raise ValueError(
                f"Per-label focal alpha length must match logits.shape[1]={logits.size(1)}, "
                f"got {alpha_tensor.numel()}."
            )
        alpha_tensor = alpha_tensor.reshape(1, -1)
    elif alpha_tensor.ndim == 2:
        if alpha_tensor.shape not in {(1, logits.size(1)), logits.shape}:
            raise ValueError(
                f"2D focal alpha must have shape (1, {logits.size(1)}) or {tuple(logits.shape)}, "
                f"got {tuple(alpha_tensor.shape)}."
            )
    else:
        raise ValueError(f"Unsupported focal alpha rank {alpha_tensor.ndim}; expected scalar, 1D, or 2D.")
    if torch.any((alpha_tensor < 0.0) | (alpha_tensor > 1.0)):
        raise ValueError("focal alpha values must all lie in [0, 1].")
    alpha_factor = (alpha_tensor * targets) + ((1.0 - alpha_tensor) * (1.0 - targets))
    return (alpha_factor * focal_factor * bce).mean()


def multilabel_asymmetric_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma_neg: float = 4.0,
    gamma_pos: float = 1.0,
    clip: float = 0.05,
    eps: float = 1e-8,
) -> torch.Tensor:
    if float(gamma_neg) < 0.0 or float(gamma_pos) < 0.0:
        raise ValueError(
            f"Expected asymmetric gamma values >= 0, got gamma_neg={gamma_neg}, gamma_pos={gamma_pos}."
        )
    if float(clip) < 0.0:
        raise ValueError(f"Expected asymmetric clip >= 0, got clip={clip}.")

    probs = torch.sigmoid(logits)
    pos_prob = torch.clamp(probs, min=eps, max=1.0)
    neg_prob = torch.clamp(1.0 - probs, min=0.0, max=1.0)
    if clip > 0.0:
        neg_prob = torch.clamp(neg_prob + float(clip), max=1.0)
    neg_prob = torch.clamp(neg_prob, min=eps, max=1.0)

    log_pos = torch.log(pos_prob)
    log_neg = torch.log(neg_prob)
    one_sided_gamma = (targets * float(gamma_pos)) + ((1.0 - targets) * float(gamma_neg))
    pt = (targets * pos_prob) + ((1.0 - targets) * neg_prob)
    asymmetric_weight = torch.pow(torch.clamp(1.0 - pt, min=0.0), one_sided_gamma)
    loss = -((targets * log_pos) + ((1.0 - targets) * log_neg))
    return (loss * asymmetric_weight).mean()


def pairwise_dependency_term(
    probs: torch.Tensor,
    cooccurrence: torch.Tensor,
) -> torch.Tensor:
    if cooccurrence.numel() == 0:
        return probs.new_tensor(0.0)
    pair_probs = probs.unsqueeze(2) * probs.unsqueeze(1)
    weighted_missing_mass = cooccurrence.unsqueeze(0) * (1.0 - pair_probs)
    denom = torch.clamp(cooccurrence.sum(), min=1e-12)
    return weighted_missing_mass.sum(dim=(1, 2)).mean() / denom


def conditional_dependency_term(
    probs: torch.Tensor,
    conditional: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    if conditional.numel() == 0:
        return probs.new_tensor(0.0)
    batch_size = max(int(probs.size(0)), 1)
    joint = (probs.transpose(0, 1) @ probs) / float(batch_size)
    anchor_mass = torch.clamp(probs.mean(dim=0, keepdim=True), min=float(eps))
    predicted_conditional = torch.clamp(joint / anchor_mass, min=0.0, max=1.0)
    offdiag_mask = 1.0 - torch.eye(
        conditional.size(0),
        dtype=probs.dtype,
        device=probs.device,
    )
    diff = (predicted_conditional - conditional) * offdiag_mask
    denom = torch.clamp(offdiag_mask.sum(), min=1.0)
    return diff.pow(2).sum() / denom


def label_correlation_regularizer(
    probs: torch.Tensor,
    label_correlation: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    if label_correlation.numel() == 0 or probs.size(0) < 2:
        return probs.new_tensor(0.0)
    centered = probs - probs.mean(dim=0, keepdim=True)
    covariance = centered.transpose(0, 1) @ centered / float(probs.size(0))
    std = torch.sqrt(torch.clamp(torch.diag(covariance), min=float(eps)))
    corr_denom = std.unsqueeze(1) * std.unsqueeze(0)
    predicted_correlation = torch.divide(
        covariance,
        corr_denom,
    )
    predicted_correlation = torch.clamp(predicted_correlation, min=-1.0, max=1.0)
    offdiag_mask = 1.0 - torch.eye(
        label_correlation.size(0),
        dtype=probs.dtype,
        device=probs.device,
    )
    diff = (predicted_correlation - label_correlation) * offdiag_mask
    denom = torch.clamp(offdiag_mask.sum(), min=1.0)
    return diff.pow(2).sum() / denom


def crf_style_interaction_term(
    probs: torch.Tensor,
    targets: torch.Tensor,
    interaction_matrix: torch.Tensor,
) -> torch.Tensor:
    if interaction_matrix.numel() == 0:
        return probs.new_tensor(0.0)
    predicted_pairs = probs.unsqueeze(2) * probs.unsqueeze(1)
    observed_pairs = targets.unsqueeze(2) * targets.unsqueeze(1)
    offdiag_mask = 1.0 - torch.eye(
        interaction_matrix.size(0),
        dtype=probs.dtype,
        device=probs.device,
    )
    weighted_diff = interaction_matrix.unsqueeze(0) * offdiag_mask.unsqueeze(0) * (predicted_pairs - observed_pairs)
    denom = torch.clamp((interaction_matrix * offdiag_mask).sum(), min=1e-8)
    return weighted_diff.pow(2).sum() / (denom * float(max(probs.size(0), 1)))


def compute_penalized_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_type: str,
    pos_weight: Optional[torch.Tensor] = None,
    focal_gamma: float = 2.0,
    focal_alpha: float = 0.25,
    apply_pos_weight_to_focal: bool = False,
    asymmetric_gamma_neg: float = 4.0,
    asymmetric_gamma_pos: float = 1.0,
    asymmetric_clip: float = 0.05,
    crf_lambda: float = 0.0,
    crf_interaction_matrix: Optional[torch.Tensor] = None,
    conditional_lambda: float = 0.0,
    conditional_matrix: Optional[torch.Tensor] = None,
    correlation_lambda: float = 0.0,
    label_correlation: Optional[torch.Tensor] = None,
    pairwise_lambda: float = 0.0,
    pairwise_cooccurrence: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    loss_name = str(loss_type).lower()
    targets = targets.float()
    if float(conditional_lambda) < 0.0:
        raise ValueError(f"Expected conditional_lambda >= 0, got {conditional_lambda}.")
    if float(correlation_lambda) < 0.0:
        raise ValueError(f"Expected correlation_lambda >= 0, got {correlation_lambda}.")
    if float(crf_lambda) < 0.0:
        raise ValueError(f"Expected crf_lambda >= 0, got {crf_lambda}.")

    if loss_name in {"baseline_bce", "bce"}:
        base_loss = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=None,
            reduction="mean",
        )
        pairwise_term = logits.new_tensor(0.0)
    elif loss_name == "weighted_bce_pairwise":
        base_loss = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=pos_weight,
            reduction="mean",
        )
        probs = torch.sigmoid(logits)
        pairwise_term = pairwise_dependency_term(
            probs,
            pairwise_cooccurrence if pairwise_cooccurrence is not None else probs.new_zeros((logits.size(1), logits.size(1))),
        )
    elif loss_name == "focal":
        base_loss = multilabel_focal_loss(
            logits,
            targets,
            gamma=focal_gamma,
            alpha=focal_alpha,
            pos_weight=pos_weight if apply_pos_weight_to_focal else None,
        )
        pairwise_term = logits.new_tensor(0.0)
    elif loss_name == "focal_pairwise":
        base_loss = multilabel_focal_loss(
            logits,
            targets,
            gamma=focal_gamma,
            alpha=focal_alpha,
            pos_weight=pos_weight if apply_pos_weight_to_focal else None,
        )
        probs = torch.sigmoid(logits)
        pairwise_term = pairwise_dependency_term(
            probs,
            pairwise_cooccurrence if pairwise_cooccurrence is not None else probs.new_zeros((logits.size(1), logits.size(1))),
        )
    elif loss_name == "asymmetric":
        base_loss = multilabel_asymmetric_loss(
            logits,
            targets,
            gamma_neg=asymmetric_gamma_neg,
            gamma_pos=asymmetric_gamma_pos,
            clip=asymmetric_clip,
        )
        pairwise_term = logits.new_tensor(0.0)
    elif loss_name == "conditional_bce":
        base_loss = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=None,
            reduction="mean",
        )
        pairwise_term = logits.new_tensor(0.0)
    elif loss_name == "crf_style":
        base_loss = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=None,
            reduction="mean",
        )
        pairwise_term = logits.new_tensor(0.0)
    else:
        raise ValueError(f"Unsupported loss_type '{loss_type}'.")

    if float(conditional_lambda) > 0.0 or float(correlation_lambda) > 0.0 or float(crf_lambda) > 0.0:
        probs = torch.sigmoid(logits)
    else:
        probs = None

    crf_term = logits.new_tensor(0.0)
    if float(crf_lambda) > 0.0:
        crf_term = crf_style_interaction_term(
            probs if probs is not None else torch.sigmoid(logits),
            targets,
            crf_interaction_matrix
            if crf_interaction_matrix is not None
            else logits.new_zeros((logits.size(1), logits.size(1))),
        )

    conditional_term = logits.new_tensor(0.0)
    if float(conditional_lambda) > 0.0:
        conditional_term = conditional_dependency_term(
            probs if probs is not None else torch.sigmoid(logits),
            conditional_matrix
            if conditional_matrix is not None
            else logits.new_zeros((logits.size(1), logits.size(1))),
        )

    correlation_term = logits.new_tensor(0.0)
    if float(correlation_lambda) > 0.0:
        correlation_term = label_correlation_regularizer(
            probs if probs is not None else torch.sigmoid(logits),
            label_correlation
            if label_correlation is not None
            else logits.new_zeros((logits.size(1), logits.size(1))),
        )

    total_loss = (
        base_loss
        + (pairwise_lambda * pairwise_term)
        + (float(crf_lambda) * crf_term)
        + (float(conditional_lambda) * conditional_term)
        + (float(correlation_lambda) * correlation_term)
    )
    components = {
        "base_loss": float(base_loss.detach().cpu().item()),
        "pairwise_term": float(pairwise_term.detach().cpu().item()),
        "pairwise_lambda": float(pairwise_lambda),
        "crf_term": float(crf_term.detach().cpu().item()),
        "crf_lambda": float(crf_lambda),
        "conditional_term": float(conditional_term.detach().cpu().item()),
        "conditional_lambda": float(conditional_lambda),
        "correlation_term": float(correlation_term.detach().cpu().item()),
        "correlation_lambda": float(correlation_lambda),
        "total_loss": float(total_loss.detach().cpu().item()),
    }
    return total_loss, components
