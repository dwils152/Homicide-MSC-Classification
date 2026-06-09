"""Threshold selection utilities for multilabel classification."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.metrics import fbeta_score, precision_score, recall_score


@dataclass
class ThresholdSelectionConfig:
    objective: str = "f_beta"
    beta: float = 1.0
    threshold_min: float = 0.0
    threshold_max: float = 1.0
    threshold_step: float = 0.01


def build_threshold_grid(config: ThresholdSelectionConfig) -> np.ndarray:
    """Return an inclusive threshold grid given the config."""
    if config.threshold_step <= 0:
        raise ValueError("threshold_step must be > 0")
    end = config.threshold_max + 1e-9
    return np.arange(config.threshold_min, end, config.threshold_step)


def select_per_label_thresholds(
    probs: np.ndarray,
    labels: np.ndarray,
    config: ThresholdSelectionConfig,
    label_names: Sequence[str] | None = None,
) -> tuple[np.ndarray, dict]:
    """Select per-label thresholds that maximize the per-label F-beta score."""
    if probs.shape != labels.shape:
        raise ValueError("probs and labels must have matching shape")
    if label_names is None:
        label_names = [str(idx) for idx in range(probs.shape[1])]

    thresholds = build_threshold_grid(config)
    selected = np.zeros(probs.shape[1], dtype=np.float32)
    per_label_details: dict[str, dict] = {}

    for label_idx, label_name in enumerate(label_names):
        label_probs = probs[:, label_idx]
        label_targets = labels[:, label_idx]
        best_threshold = config.threshold_min
        best_score = -1.0
        best_metrics = {"precision": 0.0, "recall": 0.0, "f_beta": 0.0}

        for threshold in thresholds:
            preds = (label_probs >= threshold).astype(int)
            precision = precision_score(label_targets, preds, zero_division=0)
            recall = recall_score(label_targets, preds, zero_division=0)
            f_beta = fbeta_score(label_targets, preds, beta=config.beta, zero_division=0)
            if f_beta > best_score or (np.isclose(f_beta, best_score) and threshold < best_threshold):
                best_threshold = float(threshold)
                best_score = f_beta
                best_metrics = {
                    "precision": float(precision),
                    "recall": float(recall),
                    "f_beta": float(f_beta),
                }

        selected[label_idx] = best_threshold
        per_label_details[label_name] = {
            "threshold": best_threshold,
            "objective": config.objective,
            "beta": config.beta,
            "metrics": best_metrics,
            "prevalence": float(np.mean(label_targets)),
        }

    metadata = {
        "objective": config.objective,
        "beta": config.beta,
        "threshold_min": config.threshold_min,
        "threshold_max": config.threshold_max,
        "threshold_step": config.threshold_step,
        "label_count": probs.shape[1],
        "per_label": per_label_details,
    }
    return selected, metadata


def select_global_threshold(
    probs: np.ndarray,
    labels: np.ndarray,
    config: ThresholdSelectionConfig,
    label_names: Sequence[str] | None = None,
) -> tuple[np.ndarray, dict]:
    """Select one threshold shared across labels by maximizing micro F-beta."""
    if probs.shape != labels.shape:
        raise ValueError("probs and labels must have matching shape")
    if label_names is None:
        label_names = [str(idx) for idx in range(probs.shape[1])]

    thresholds = build_threshold_grid(config)
    best_threshold = float(config.threshold_min)
    best_score = -1.0
    best_metrics = {"precision_micro": 0.0, "recall_micro": 0.0, "f_beta_micro": 0.0}

    for threshold in thresholds:
        preds = (probs >= threshold).astype(int)
        precision = precision_score(labels, preds, average="micro", zero_division=0)
        recall = recall_score(labels, preds, average="micro", zero_division=0)
        f_beta = fbeta_score(labels, preds, beta=config.beta, average="micro", zero_division=0)
        if f_beta > best_score or (np.isclose(f_beta, best_score) and threshold < best_threshold):
            best_threshold = float(threshold)
            best_score = float(f_beta)
            best_metrics = {
                "precision_micro": float(precision),
                "recall_micro": float(recall),
                "f_beta_micro": float(f_beta),
            }

    selected = np.full(probs.shape[1], best_threshold, dtype=np.float32)
    metadata = {
        "objective": config.objective,
        "beta": config.beta,
        "threshold_min": config.threshold_min,
        "threshold_max": config.threshold_max,
        "threshold_step": config.threshold_step,
        "label_count": probs.shape[1],
        "global_threshold": float(best_threshold),
        "global_metrics": best_metrics,
        "thresholds": {label_name: float(best_threshold) for label_name in label_names},
    }
    return selected, metadata
