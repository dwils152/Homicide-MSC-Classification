"""Calibration utilities for CDC Reports models."""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch


def _to_tensor(array: np.ndarray, device: Optional[torch.device] = None) -> torch.Tensor:
    tensor = torch.as_tensor(array, dtype=torch.float32)
    if device is not None:
        tensor = tensor.to(device)
    return tensor


def fit_temperature_scaling(
    logits: np.ndarray,
    labels: np.ndarray,
    max_iter: int = 500,
    lr: float = 0.01,
    eps: float = 1e-6,
    device: Optional[str] = None,
) -> tuple[float, float]:
    """Fit a scalar temperature using BCE loss on logits.

    Returns the learned temperature (>0) and the final calibration loss.
    """
    if logits.size == 0:
        return 1.0, float("nan")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logits_t = _to_tensor(logits, torch.device(device))
    labels_t = _to_tensor(labels, torch.device(device))

    t_raw = torch.zeros(1, requires_grad=True, device=logits_t.device)
    optimizer = torch.optim.Adam([t_raw], lr=lr)

    best_loss = float("inf")
    best_temp = 1.0

    for _ in range(max_iter):
        optimizer.zero_grad()
        temperature = torch.nn.functional.softplus(t_raw) + eps
        scaled_logits = logits_t / temperature
        loss = torch.nn.functional.binary_cross_entropy_with_logits(scaled_logits, labels_t)
        loss.backward()
        optimizer.step()

        current_loss = loss.item()
        if current_loss < best_loss:
            best_loss = current_loss
            best_temp = temperature.item()

    return max(best_temp, eps), best_loss


def apply_temperature_scaling(logits: np.ndarray, temperature: float) -> np.ndarray:
    if temperature <= 0:
        raise ValueError("Temperature must be > 0.")
    return logits / temperature


def apply_temperature_scaling_per_label(logits: np.ndarray, temperatures: np.ndarray) -> np.ndarray:
    """Apply per-label temperature scaling: logits[:, j] / T[j]."""
    temps = np.asarray(temperatures, dtype=np.float32).reshape(1, -1)
    temps = np.clip(temps, 1e-3, 1e3)
    return logits / temps


def fit_temperature_scaling_per_label(
    logits: np.ndarray,
    labels: np.ndarray,
    max_iter: int = 500,
    lr: float = 0.01,
) -> tuple[np.ndarray, float, list[float]]:
    """Fit one temperature per label by minimizing BCEWithLogitsLoss on eval logits."""
    logits_t = torch.as_tensor(logits, dtype=torch.float32)
    labels_t = torch.as_tensor(labels, dtype=torch.float32)

    if logits_t.ndim != 2 or labels_t.ndim != 2:
        raise ValueError("Expected 2D logits and labels for multilabel calibration.")
    if logits_t.shape != labels_t.shape:
        raise ValueError(f"Logits/labels shape mismatch: {logits_t.shape} vs {labels_t.shape}")

    n_labels = logits_t.shape[1]
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction="mean")

    temperatures = np.ones(n_labels, dtype=np.float32)
    per_label_losses: list[float] = []

    for j in range(n_labels):
        log_T = torch.zeros(1, dtype=torch.float32, requires_grad=True)
        optimizer = torch.optim.LBFGS([log_T], max_iter=max_iter, lr=lr, line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad()
            T = torch.exp(log_T).clamp(1e-3, 1e3)
            loss = loss_fn(logits_t[:, j] / T, labels_t[:, j])
            loss.backward()
            return loss

        loss = optimizer.step(closure)
        with torch.no_grad():
            T_opt = torch.exp(log_T).clamp(1e-3, 1e3).item()
        temperatures[j] = float(T_opt)

        with torch.no_grad():
            final_loss = loss_fn(logits_t[:, j] / torch.tensor(T_opt), labels_t[:, j]).item()
        per_label_losses.append(float(final_loss))

    avg_loss = float(np.mean(per_label_losses)) if per_label_losses else float("nan")
    return temperatures, avg_loss, per_label_losses


def apply_platt_scaling_per_label(
    logits: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray,
) -> np.ndarray:
    """Apply per-label Platt scaling: logits[:, j] * A[j] + B[j]."""
    a = np.asarray(scales, dtype=np.float32).reshape(1, -1)
    b = np.asarray(biases, dtype=np.float32).reshape(1, -1)
    return logits * a + b


def fit_platt_scaling_per_label(
    logits: np.ndarray,
    labels: np.ndarray,
    max_iter: int = 500,
    lr: float = 0.01,
) -> tuple[np.ndarray, np.ndarray, float, list[float]]:
    """Fit per-label Platt scaling parameters by minimizing BCEWithLogitsLoss."""
    logits_t = torch.as_tensor(logits, dtype=torch.float32)
    labels_t = torch.as_tensor(labels, dtype=torch.float32)

    if logits_t.ndim != 2 or labels_t.ndim != 2:
        raise ValueError("Expected 2D logits and labels for multilabel calibration.")
    if logits_t.shape != labels_t.shape:
        raise ValueError(f"Logits/labels shape mismatch: {logits_t.shape} vs {labels_t.shape}")

    n_labels = logits_t.shape[1]
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction="mean")

    scales = np.ones(n_labels, dtype=np.float32)
    biases = np.zeros(n_labels, dtype=np.float32)
    per_label_losses: list[float] = []

    for j in range(n_labels):
        scale = torch.tensor(1.0, dtype=torch.float32, requires_grad=True)
        bias = torch.tensor(0.0, dtype=torch.float32, requires_grad=True)
        optimizer = torch.optim.LBFGS([scale, bias], max_iter=max_iter, lr=lr, line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad()
            logits_scaled = logits_t[:, j] * scale + bias
            loss = loss_fn(logits_scaled, labels_t[:, j])
            loss.backward()
            return loss

        loss = optimizer.step(closure)
        with torch.no_grad():
            scales[j] = float(scale.item())
            biases[j] = float(bias.item())
            final_loss = loss_fn(logits_t[:, j] * scale + bias, labels_t[:, j]).item()
        per_label_losses.append(float(final_loss))

    avg_loss = float(np.mean(per_label_losses)) if per_label_losses else float("nan")
    return scales, biases, avg_loss, per_label_losses
