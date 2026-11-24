"""Fusion-lab reimplementation of the production HDSF fitters (src/prediction/hdsf.py).

Purpose: reproduce the production protocol offline on panel/fit batches, then
expose parameterised variants (segment length, shrinkage, multi-window fit,
CV protocol) for the robustness study.

All functions here are pure numpy and independent of src/ (reproduction
validated against the frozen run 669de9 weights; see repro.py).
"""
from __future__ import annotations

import numpy as np

STEP_NS = 900_000_000_000  # 15 minutes
SEGMENT_POINTS = 48        # half-day at 15-min grid


def fit_simplex(members, truth, valid):
    """Pooled L1 coordinate solver: exact copy of src/prediction/hdsf.py._fit_simplex."""
    indices = np.flatnonzero(valid)
    if not len(indices):
        raise ValueError('empty validation labels')
    if len(indices) > 20000:
        indices = np.random.default_rng(0).choice(indices, size=20000, replace=False)
    predictions, actual = members[indices], truth[indices]
    count = predictions.shape[1]
    weights = np.full(count, 1 / count)
    current = predictions @ weights
    for _ in range(25):
        movement = 0.
        for i in range(count):
            for j in range(count):
                if i == j or weights[j] <= 1e-12:
                    continue
                direction = predictions[:, i] - predictions[:, j]
                active = direction != 0
                if not active.any():
                    continue
                points = (current[active] - actual[active]) / direction[active]
                mass = np.abs(direction[active])
                finite = np.isfinite(points)
                if not finite.any():
                    continue
                points, mass = points[finite], mass[finite]
                order = np.argsort(points)
                cumulative = np.cumsum(mass[order])
                midpoint = np.searchsorted(cumulative, cumulative[-1] / 2)
                step = float(np.clip(points[order[midpoint]], -weights[j], weights[i]))
                if abs(step) <= 1e-12:
                    continue
                weights[i] = max(weights[i] - step, 0.)
                weights[j] = max(weights[j] + step, 0.)
                current = predictions @ weights
                movement += abs(step)
        if movement < 1e-10:
            break
    return weights / weights.sum()


def fit_segments(members, actual, valid, segment_points=SEGMENT_POINTS):
    """Per-segment simplex fit; last segment may be shorter (tail included)."""
    return np.stack([
        fit_simplex(
            members[:, start:start + segment_points].reshape(-1, members.shape[-1]),
            actual[:, start:start + segment_points].ravel(),
            valid[:, start:start + segment_points].ravel(),
        )
        for start in range(0, actual.shape[1], segment_points)
    ])


def apply_segments(members, weights, segment_points=SEGMENT_POINTS):
    leads = np.arange(members.shape[1])
    segments = leads // segment_points if len(weights) > 1 else np.zeros_like(leads)
    return np.einsum('olm,lm->ol', members, weights[segments])


def purged_folds(origins_ns, horizon, n_folds=5):
    """Exact copy of src/prediction/hdsf.py._purged_folds (n_folds configurable)."""
    times = np.asarray(origins_ns).astype('datetime64[ns]').astype(np.int64)
    order = np.argsort(times, kind='stable')
    if len(order) < 2 or np.any(np.diff(times[order]) == 0):
        raise ValueError('need >=2 distinct origins')
    duration = horizon * STEP_NS
    for held in np.array_split(order, min(n_folds, len(order))):
        held_times = times[held]
        right = np.searchsorted(held_times, times[order] + duration, side='left') - 1
        keep = (right < 0) | (times[order] >= held_times[right] + duration)
        yield order[keep], held


def origin_macro_mape(actual, prediction, scored, origins_ns):
    """Production fit-selection MAPE: per-origin mean over eligible leads, macro over origins.

    Mirrors fit_hdsf: errors are accumulated per origin and divided by the count of
    eligible leads in that origin, then averaged over origins.  Equal to pooled MAPE
    when every origin has the same number of eligible leads.
    """
    row, col = np.nonzero(scored)
    y = actual[row, col]
    err = np.abs(y - prediction[row, col]) / np.abs(y)
    counts = np.bincount(row, minlength=len(actual))
    if not len(row):
        return float('nan')
    origin_error = np.bincount(row, weights=err, minlength=len(actual))
    covered = counts > 0
    return float(100. * np.mean(origin_error[covered] / counts[covered]))


def select_mix(cv_candidates, full_candidates, tolerance=.005):
    """Production rule: among mixes within tolerance of best CV MAPE, take lowest fit MAPE."""
    best = min(row[1] for row in cv_candidates)
    mix, cv_mape, fit_mape = min(
        (row for row in cv_candidates if row[1] <= best + tolerance), key=lambda row: row[2])
    return mix, cv_mape, fit_mape


def fit_hdsf(components, local, origins_ns, actual, valid, *, threshold=1.0,
             segment_points=SEGMENT_POINTS, n_folds=5, mix_grid=41,
             return_diagnostics=False):
    """Offline equivalent of src/prediction/hdsf.py.fit_hdsf.

    components: dict[str, (O,H) ndarray]; local: (O,H).
    """
    horizon = actual.shape[1]
    members = tuple(components)
    base = np.stack([components[name][:, :horizon] for name in members], axis=-1)
    combined = np.concatenate((base, local[..., None]), axis=-1)
    weights_a = fit_segments(base, actual, valid, segment_points)
    weights_b = fit_segments(combined, actual, valid, segment_points)
    global_weights = fit_segments(combined, actual, valid, segment_points=horizon)
    full_a = apply_segments(base, weights_a, segment_points)
    full_b = apply_segments(combined, weights_b, segment_points)
    scored = valid & (np.abs(actual) > threshold)

    cv_a, cv_b = np.zeros_like(actual), np.zeros_like(actual)
    covered = np.zeros(len(actual), dtype=bool)
    for training, held in purged_folds(origins_ns, horizon, n_folds):
        train_mask = valid[training]
        if not all(train_mask[:, start:start + segment_points].any()
                   for start in range(0, horizon, segment_points)):
            continue
        fold_a = fit_segments(base[training], actual[training], train_mask, segment_points)
        fold_b = fit_segments(combined[training], actual[training], train_mask, segment_points)
        cv_a[held] = apply_segments(base[held], fold_a, segment_points)
        cv_b[held] = apply_segments(combined[held], fold_b, segment_points)
        covered[held] = scored[held].any(axis=1)
    if not covered.any():
        raise ValueError('no covered origins')
    row, col = np.nonzero(scored & covered[:, None])
    y = actual[row, col]
    counts = np.bincount(row, minlength=len(actual))
    covered_idx = covered
    cv_base, cv_local = cv_a[row, col], cv_b[row, col]

    candidates, cv_candidates = [], []
    for mix in np.linspace(0., 1., mix_grid):
        cv_error = np.abs(y - ((1 - mix) * cv_base + mix * cv_local)) / np.abs(y)
        origin_error = np.bincount(row, weights=cv_error, minlength=len(actual))
        cv_mape = 100 * np.mean(origin_error[covered_idx] / counts[covered_idx])
        fit_mape = origin_macro_mape(
            actual, (1 - mix) * full_a + mix * full_b, scored, origins_ns)
        candidates.append((float(mix), float(cv_mape), float(fit_mape)))
        cv_candidates.append((float(mix), float(cv_mape), float(fit_mape)))
    mix, cv_mape, fit_mape = select_mix(cv_candidates, candidates)
    result = {
        'members': members, 'horizon': horizon,
        'foundation': weights_a, 'with_local': weights_b,
        'global_weights': global_weights, 'mix': float(mix),
        'cv_mape': float(cv_mape), 'cv_fit_mape': float(fit_mape),
        'cv_covered_origins': int(covered.sum()),
        'cv_curve': cv_candidates,
    }
    if return_diagnostics:
        result['foundation_only_cv'] = cv_a
        result['with_local_cv'] = cv_b
        result['covered'] = covered
        result['scored'] = scored
    return result


def predict_hdsf(components, local, state, *, segment_points=SEGMENT_POINTS):
    """Apply fitted HDSF state; returns production prediction and ablations."""
    horizon = local.shape[1]
    base = np.stack([components[name][:, :horizon] for name in state['members']], axis=-1)
    combined = np.concatenate((base, local[..., None]), axis=-1)
    a = apply_segments(base, np.asarray(state['foundation']), segment_points)
    b = apply_segments(combined, np.asarray(state['with_local']), segment_points)
    g = apply_segments(combined, np.asarray(state['global_weights']), segment_points)
    mix = state['mix']
    return {
        'hdsf': (1 - mix) * a + mix * b,
        'hdsf_foundation_only': a,
        'hdsf_with_local': b,
        'hdsf_global_weights': g,
        'main_equal_weights': base.mean(axis=-1),
        'hdsf_equal_weights': combined.mean(axis=-1),
        'hdsf_local': local,
    }
