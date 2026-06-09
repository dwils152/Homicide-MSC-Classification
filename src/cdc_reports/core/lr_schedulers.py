"""Learning-rate scheduler helpers shared by custom PyTorch trainers."""

from __future__ import annotations

import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


SUPPORTED_LR_SCHEDULERS = ("linear", "constant", "constant_with_warmup", "cosine")


def optimizer_steps_per_epoch(num_micro_batches: int, grad_accum_steps: int) -> int:
    """Return optimizer updates per epoch for a possibly accumulated loop."""
    if num_micro_batches <= 0:
        return 0
    return int(math.ceil(num_micro_batches / max(1, int(grad_accum_steps))))


def build_lr_scheduler(
    optimizer: Optimizer,
    scheduler_type: str,
    warmup_steps: int,
    total_training_steps: int,
) -> LambdaLR:
    """Build a Hugging-Face-style LambdaLR scheduler for custom loops."""
    scheduler_type = str(scheduler_type).lower()
    if scheduler_type not in SUPPORTED_LR_SCHEDULERS:
        raise ValueError(
            f"Unsupported lr_scheduler_type '{scheduler_type}'. "
            f"Expected one of: {', '.join(SUPPORTED_LR_SCHEDULERS)}."
        )

    warmup_steps = max(0, int(warmup_steps))
    total_training_steps = max(1, int(total_training_steps))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))

        if scheduler_type in {"constant", "constant_with_warmup"}:
            return 1.0

        progress = float(step - warmup_steps) / float(
            max(1, total_training_steps - warmup_steps)
        )
        progress = min(max(progress, 0.0), 1.0)

        if scheduler_type == "linear":
            return max(0.0, 1.0 - progress)
        if scheduler_type == "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        return 1.0

    return LambdaLR(optimizer, lr_lambda)
