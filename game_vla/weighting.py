"""Weights for contiguous runs, calculated before training shuffles samples."""
import math


def consecutive(previous, current):
    return (
        current['seed'] == previous['seed']
        and current['step'] == previous['step'] + 1
        and current['mission'] == previous['mission']
    )


def action_switch_weights(rows, factor):
    """Weight the first frame of a different action in a continuous episode."""
    if not math.isfinite(factor) or factor < 1:
        raise ValueError("action switch weight must be finite and at least 1")
    weights = []
    previous = None
    for row in rows:
        switched = previous is not None and consecutive(previous, row) and row['action'] != previous['action']
        weights.append(factor if switched else 1.0)
        previous = row
    return weights


def repetition_weights(rows, gamma=0.9):
    """Decaying Continual Loss: omega_t = gamma ** (k_t - 1).

    The first action in each contiguous run has weight 1. Episode boundaries,
    missing steps and mission changes reset the run. gamma=1 disables decay.
    """
    if not math.isfinite(gamma) or not 0 < gamma <= 1:
        raise ValueError("repeat gamma must be finite and in (0, 1]")
    weights = []
    start = 0
    while start < len(rows):
        end = start + 1
        while end < len(rows):
            prev, row = rows[end - 1], rows[end]
            if not consecutive(prev, row) or row['action'] != prev['action']:
                break
            end += 1
        weights.extend([gamma ** k for k in range(end - start)])
        start = end
    return weights
