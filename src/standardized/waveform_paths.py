"""Causal historical-trajectory templates for power forecasts."""
from __future__ import annotations

import numpy as np


def matched_trajectories(history, horizon):
    """Match recent load state against fully observed historical continuations."""
    history = np.asarray(history, dtype=float)[-672:]
    n = len(history)
    if horizon < 4 or n < horizon + 48:
        return None
    observed = np.flatnonzero(np.isfinite(history))
    if not len(observed) or n - observed[-1] > 8:
        return None
    anchor_end = observed[-1] + 1
    anchor_start = anchor_end - 16
    if anchor_start < 0:
        return None
    anchor = history[anchor_start:anchor_end]
    if not np.isfinite(anchor).all():
        return None
    positions = np.arange(16 + n - anchor_end, n - horizon + 1, 4)
    if not len(positions):
        return None
    ending = positions - (n - anchor_end)
    states = history[ending[:, None] - np.arange(16, 0, -1)]
    trajectories = history[positions[:, None] + np.arange(horizon)]
    valid = np.isfinite(states).all(1) & np.isfinite(trajectories).all(1)
    if valid.sum() < 6:
        return None
    positions, states, trajectories = positions[valid], states[valid], trajectories[valid]
    level = anchor.mean()
    levels = states.mean(1)
    denom = max(abs(level), float(np.mean(np.abs(history[observed]))) * .25, 1e-8)
    shape = np.abs((states - levels[:, None]) - (anchor - level)).mean(1) / denom
    recent = np.abs(states[:, -4:].mean(1) - anchor[-4:].mean()) / denom
    older = np.abs(levels - level) / denom
    clock = .018 * (1 - np.cos(2 * np.pi * (positions - n) / 96))
    cost = .7 * shape + recent + .3 * older + clock + .015 * (n - positions) / n
    chosen = []
    for j in np.argsort(cost, kind='stable'):
        if all(abs(positions[j] - positions[k]) >= 12 for k in chosen):
            chosen.append(j)
        if len(chosen) == 15:
            break
    if len(chosen) < 6:
        return None
    # Rebase the histories to current power; taper the correction at longer leads.
    delta = anchor[-4:].mean() - states[chosen, -4:].mean(1)
    damping = .55 + .45 * np.exp(-np.arange(horizon) / 80.)
    return np.maximum(0, trajectories[chosen] + delta[:, None] * damping), n - positions[chosen]


def path_ensemble(history, point):
    """Center intact scenario deviations on the central forecast without adding noise."""
    result = matched_trajectories(history, len(point))
    if result is None:
        return None
    templates, ages = result
    offsets = templates - np.median(templates, axis=0)
    samples = np.maximum(0, np.asarray(point) + offsets)
    return samples, templates, ages


def representative_scenarios(samples, ages):
    """Choose full paths by average level; individual curves retain their peak timing."""
    order = np.argsort(samples.mean(1), kind='stable')
    indices = order[np.rint(np.array([.2, .5, .8]) * (len(order) - 1)).astype(int)]
    return [{'id': label, 'source_lag_steps': int(ages[index]), 'values': samples[index].tolist()}
            for label, index in zip(('low', 'middle', 'high'), indices)]
