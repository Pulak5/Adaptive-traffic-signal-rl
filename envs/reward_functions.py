"""Modular reward functions for single-intersection RL traffic signal control."""

from __future__ import annotations


def diff_waiting_time_reward(
    prev_wait: float,
    curr_wait: float,
    total_queue: int,
    queue_weight: float = 0.01,
) -> float:
    """Compute differential waiting-time reward with a small queue penalty.

    Args:
        prev_wait: Total accumulated waiting time (s) before the action step.
        curr_wait: Total accumulated waiting time (s) after the action step.
        total_queue: Total halted vehicles across incoming controlled lanes.
        queue_weight: Linear penalty weight applied to ``total_queue``.

    Returns:
        Scalar reward value.
    """
    return float((prev_wait - curr_wait) / 100.0 - queue_weight * total_queue)


def negative_queue_reward(total_queue: int) -> float:
    """Compute normalized negative queue-length reward.

    Args:
        total_queue: Total halted vehicles across incoming controlled lanes.

    Returns:
        Scalar reward value.
    """
    return float(-float(total_queue) / 50.0)
