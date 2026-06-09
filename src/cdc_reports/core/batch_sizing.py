"""Helpers for selecting the largest feasible in-memory batch size."""

from __future__ import annotations

from collections.abc import Callable


def find_largest_fitting_batch(max_batch: int, can_fit: Callable[[int], bool]) -> int:
    """Return the largest batch size <= max_batch for which can_fit succeeds."""
    max_batch = int(max_batch)
    if max_batch <= 0:
        return 0

    low = 1
    high = max_batch
    best = 0
    while low <= high:
        mid = (low + high) // 2
        if can_fit(mid):
            best = mid
            low = mid + 1
        else:
            high = mid - 1
    return best
