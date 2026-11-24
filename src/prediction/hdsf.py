"""HDSF half-day simplex fusion adapted to the fixed power model contract."""
from dataclasses import dataclass

import numpy as np

from src.data.contracts import ContractError
from src.prediction.contracts import STEP_NS, readonly


SEGMENT_POINTS = 48


def _fit_simplex(members, truth, valid):
    """Original HDSF pooled L1 coordinate solver from commit 262c6ce."""
    indices = np.flatnonzero(valid)
    if not len(indices):
        raise ContractError('HDSF的融合分段缺少有效验证标签。')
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


def _fit_segments(members, actual, valid, segment_points=SEGMENT_POINTS):
    return np.stack([
        _fit_simplex(members[:, start:start + segment_points].reshape(-1, members.shape[-1]),
                     actual[:, start:start + segment_points].ravel(), valid[:, start:start + segment_points].ravel())
        for start in range(0, actual.shape[1], segment_points)
    ])


def _apply_segments(members, weights):
    leads = np.arange(members.shape[1])
    segments = leads // SEGMENT_POINTS if len(weights) > 1 else np.zeros_like(leads)
    return np.einsum('olm,lm->ol', members, weights[segments])


def _purged_folds(origins, horizon):
    times = origins.astype('datetime64[ns]').astype(np.int64)
    order = np.argsort(times, kind='stable')
    if len(order) < 2 or np.any(np.diff(times[order]) == 0):
        raise ContractError('HDSF要求至少两个不同的验证起报时间。')
    duration = horizon * STEP_NS
    for held in np.array_split(order, min(5, len(order))):
        held_times = times[held]
        # The latest held start before each candidate end is the only interval to check.
        right = np.searchsorted(held_times, times[order] + duration, side='left') - 1
        keep = (right < 0) | (times[order] >= held_times[right] + duration)
        yield order[keep], held


@dataclass(frozen=True)
class HDSFWeights:
    members: tuple[str, ...]
    horizon: int
    foundation: np.ndarray
    with_local: np.ndarray
    global_weights: np.ndarray
    mix: float
    cv_covered_origins: int
    cv_mape: float

    def __post_init__(self):
        object.__setattr__(self, 'members', tuple(self.members))
        count = len(self.members)
        segments = (self.horizon + SEGMENT_POINTS - 1) // SEGMENT_POINTS
        for name, expected in (('foundation', (segments, count)), ('with_local', (segments, count + 1)),
                               ('global_weights', (1, count + 1))):
            weights = readonly(getattr(self, name), float, 2, name)
            if (weights.shape != expected or not np.isfinite(weights).all() or (weights < 0).any()
                    or not np.allclose(weights.sum(axis=1), 1)):
                raise ContractError('冻结的HDSF权重必须与跨度和成员匹配、非负且归一。')
            object.__setattr__(self, name, weights)
        if not 0 <= self.mix <= 1 or self.cv_covered_origins < 1 or not np.isfinite(self.cv_mape):
            raise ContractError('冻结的HDSF混合系数或验证记录无效。')

    def as_dict(self):
        return {**vars(self), 'members': list(self.members), 'foundation': self.foundation.tolist(),
                'with_local': self.with_local.tolist(), 'global_weights': self.global_weights.tolist()}

    def predict(self, components, local, *, diagnostics=False):
        base = np.stack([components[name][:, :self.horizon] for name in self.members], axis=-1)
        combined = np.concatenate((base, local[..., None]), axis=-1)
        a = _apply_segments(base, self.foundation)
        b = _apply_segments(combined, self.with_local)
        prediction = (1 - self.mix) * a + self.mix * b
        details = {'hdsf': prediction, 'hdsf_foundation_only': a, 'hdsf_with_local': b,
                   'main_equal_weights': base.mean(axis=-1),
                   'hdsf_equal_weights': combined.mean(axis=-1), 'hdsf_local': local,
                   'hdsf_global_weights': _apply_segments(combined, self.global_weights)} if diagnostics else {}
        return prediction, details


def fit_hdsf(components, local, batch, threshold):
    actual, valid = batch.targets_kw, batch.valid_mask
    horizon = actual.shape[1]
    members = tuple(components)
    base = np.stack([components[name][:, :horizon] for name in members], axis=-1)
    combined = np.concatenate((base, local[..., None]), axis=-1)
    weights_a = _fit_segments(base, actual, valid)
    weights_b = _fit_segments(combined, actual, valid)
    global_weights = _fit_segments(combined, actual, valid, horizon)
    full_a, full_b = _apply_segments(base, weights_a), _apply_segments(combined, weights_b)
    scored = valid & (np.abs(actual) > threshold)
    cv_a, cv_b = np.zeros_like(actual), np.zeros_like(actual)
    covered = np.zeros(len(actual), dtype=bool)
    for training, held in _purged_folds(batch.inputs.origin_timestamps, horizon):
        train_mask = valid[training]
        if not all(train_mask[:, start:start + SEGMENT_POINTS].any() for start in range(0, horizon, SEGMENT_POINTS)):
            continue
        fold_a = _fit_segments(base[training], actual[training], train_mask)
        fold_b = _fit_segments(combined[training], actual[training], train_mask)
        cv_a[held], cv_b[held] = _apply_segments(base[held], fold_a), _apply_segments(combined[held], fold_b)
        covered[held] = scored[held].any(axis=1)
    if not covered.any():
        raise ContractError('HDSF隔离重叠目标后缺少可评分的独立验证折；请扩大验证期。')
    row, col = np.nonzero(scored & covered[:, None])
    y = actual[row, col]
    origin_counts = np.bincount(row, minlength=len(actual))
    cv_base, cv_local = cv_a[row, col], cv_b[row, col]
    fitted_base, fitted_local, fitted_actual = full_a[scored], full_b[scored], actual[scored]
    candidates = []
    for mix in np.linspace(0., 1., 41):
        cv_error = np.abs(y - ((1 - mix) * cv_base + mix * cv_local)) / np.abs(y)
        origin_error = np.bincount(row, weights=cv_error, minlength=len(actual))
        cv_mape = 100 * np.mean(origin_error[covered] / origin_counts[covered])
        fit_mape = 100 * np.mean(np.abs(fitted_actual - ((1 - mix) * fitted_base + mix * fitted_local)) / np.abs(fitted_actual))
        candidates.append((float(mix), float(cv_mape), float(fit_mape)))
    best = min(cv_mape for _, cv_mape, _ in candidates)
    mix, cv_mape, _ = min((row for row in candidates if row[1] <= best + .005), key=lambda row: row[2])
    return HDSFWeights(members, horizon, weights_a, weights_b, global_weights, mix, int(covered.sum()), cv_mape)


def fit_equal_weights(components, local, batch, threshold):
    """Degenerate HDSF: skip the fitted segments and average the members.

    The segment/mix fit selects weights on a single validation week.  On the
    five rolling development windows it is not better than plain averaging
    (``results/research/fusion_lab``), so the production fusion keeps the same
    frozen ``HDSFWeights`` container but with uniform weights and ``mix=1``.
    The local model still contributes one equally weighted vote, which is the
    ``equal3`` component the rolling windows support.
    """
    actual, valid = batch.targets_kw, batch.valid_mask
    horizon = actual.shape[1]
    members = tuple(components)
    if not members:
        raise ContractError('HDSF等权融合至少需要一个主模型成员。')
    base = np.stack([components[name][:, :horizon] for name in members], axis=-1)
    combined = np.concatenate((base, local[..., None]), axis=-1)
    segments = (horizon + SEGMENT_POINTS - 1) // SEGMENT_POINTS
    count = len(members) + 1
    foundation = np.full((segments, len(members)), 1. / len(members))
    with_local = np.full((segments, count), 1. / count)
    scored = valid & (np.abs(actual) > threshold)
    if not scored.any():
        scored = valid & np.isfinite(actual)
    if not scored.any():
        raise ContractError('HDSF等权融合缺少可评分的验证标签。')
    prediction = combined.mean(axis=-1)
    mape = float(100 * np.mean(np.abs(actual[scored] - prediction[scored]) / np.abs(actual[scored])))
    return HDSFWeights(members, horizon, foundation, with_local, with_local[:1].copy(), 1.,
                       max(int(valid.any(axis=1).sum()), 1), mape)
