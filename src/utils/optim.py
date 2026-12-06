"""Optimization utilities."""

import numpy as np


def cosine_decay_linear_warmup(
    current_step: int,
    max_step: int,
    warmup_step: int,
    min_factor: float = 0.01,
) -> float:
    """Compute learning rate multiplier with linear warmup and cosine decay.

    Adapted from: https://github.com/mbanani/probe3d/blob/main/evals/utils/optim.py

    Args:
        current_step: Current training step.
        max_step: Total number of training steps.
        warmup_step: Number of warmup steps with linear increase.
        min_factor: Minimum learning rate factor at the end of training.

    Returns:
        Learning rate multiplier in range [min_factor, 1.0].
    """
    if max_step <= 0:
        raise ValueError(f"Expected max_step > 0, got {max_step}")

    warmup_step = min(max(int(warmup_step), 0), max_step - 1)

    range_factor = 1 - min_factor

    if warmup_step > 0 and current_step <= warmup_step:
        return range_factor * (current_step / warmup_step) + min_factor
    else:
        rel_step = (current_step - warmup_step) / (max_step - warmup_step)
        return range_factor * np.cos(0.5 * rel_step * np.pi) + min_factor
