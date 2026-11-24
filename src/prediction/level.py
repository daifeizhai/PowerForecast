"""Causal level correction for 24h/3d windows (frozen offline rule).

The model layer receives the past total power window (``context_points`` slots
ending one step before the origin) and the target timestamps.  ``672`` points is
exactly seven days, so for target lead ``i`` (0-based) the same clock time one
week earlier is ``history[context_points - 672 + i]`` -- a causal lookup with no
calendar table, future covariates or regime classifier.

Two frozen kinds are supported (selected on dev_w1..w5 only, then confirmed once
on the August holdout; see ``results/research/level_lab/REPORT.md``):

``window``
    A scalar estimate of the forecast-window mean power, blended from the last
    day and the last week mean, then used to rescale the whole window:

        level = w * mean(last 96) + (1 - w) * mean(last 672)
        out   = prediction * (1 + gamma * (level / mean(prediction) - 1))

``day``
    One level per UTC calendar day in the forecast window.  The piece level is
    the mean of the matching history slots (the same weekday, same clock time
    one week earlier).  A ``regime`` gate applies the clipped recent-24h/week
    ratio only when the two deviate enough, which adapts to load steps while
    keeping calm periods anchored to the weekly level.  Each piece is rescaled
    around its own prediction mean.

``gamma = 0`` returns the input unchanged; unavailable levels leave the piece
untouched; output is non-negative and NaN-free by construction.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from src.data.contracts import ContractError

WEEK_POINTS = 7 * 96
DAY_POINTS = 96
KINDS = ("window", "day")
WINDOW_ESTIMATORS = ("last", "blend", "median", "ewma")
DAY_METHODS = ("day_lw", "day_lw_mul", "day_lw_add", "day_lw_regime", "day_lw_gate")
DEFAULT_PARAMS = {"kind": "day", "method": "day_lw_regime", "est": "blend", "w": 0.5,
                  "days": 7.0, "halflife_days": 5.0, "damp": 1.0, "gate": 0.10,
                  "clip": (0.82, 1.22), "min_valid_fraction": 0.6}


def _number(params, key):
    try:
        value = float(params[key])
    except (TypeError, ValueError):
        raise ContractError(f"level_correction.{key} 必须是有限数值。")
    if not np.isfinite(value):
        raise ContractError(f"level_correction.{key} 必须是有限数值。")
    return value


def resolve_params(value):
    """Validate one horizon's level-correction parameters and apply defaults."""
    if not isinstance(value, Mapping):
        raise ContractError("level_correction 每个跨度必须是映射参数。")
    params = {**DEFAULT_PARAMS, **value}
    params["kind"] = str(params["kind"])
    if params["kind"] not in KINDS:
        raise ContractError("level_correction.kind 必须为window或day。")
    for key in ("w", "days", "halflife_days", "damp", "gate", "gamma", "min_valid_fraction"):
        if key in params:
            params[key] = _number(params, key)
    params["gamma"] = float(params.get("gamma", 0.))
    if params["gamma"] < 0 or params["gamma"] > 1:
        raise ContractError("level_correction.gamma 必须在[0,1]内。")
    if not 0 <= params["w"] <= 1:
        raise ContractError("level_correction.w 必须在[0,1]内。")
    if params["days"] <= 0 or params["halflife_days"] <= 0 or params["damp"] < 0:
        raise ContractError("level_correction的days/halflife_days必须为正、damp必须非负。")
    if not 0 <= params["gate"] <= 1:
        raise ContractError("level_correction.gate 必须在[0,1]内。")
    clip = params.get("clip")
    try:
        lo, hi = (float(clip[0]), float(clip[1]))
    except (TypeError, ValueError, IndexError):
        raise ContractError("level_correction.clip 必须是(lo, hi)二元组。")
    if not (0 < lo <= 1 <= hi):
        raise ContractError("level_correction 的比率截断必须满足0<lo<=1<=hi。")
    params["clip"] = (lo, hi)
    params["min_valid_fraction"] = _number(params, "min_valid_fraction")
    if not 0 < params["min_valid_fraction"] <= 1:
        raise ContractError("level_correction.min_valid_fraction 必须在(0,1]内。")
    if params["kind"] == "window" and str(params["est"]) not in WINDOW_ESTIMATORS:
        raise ContractError("level_correction.est 必须为" + "/".join(WINDOW_ESTIMATORS) + "。")
    if params["kind"] == "day" and str(params["method"]) not in DAY_METHODS:
        raise ContractError("level_correction.method 必须为" + "/".join(DAY_METHODS) + "。")
    return params


def resolve_config(config, horizons, context_points=WEEK_POINTS):
    """Return ``{horizon: params_with_gamma}`` for enabled horizons."""
    if not config or not config.get("enabled"):
        return {}
    if int(context_points) < WEEK_POINTS:
        raise ContractError("level_correction 需要至少672点历史窗口。")
    configured = config.get("horizons") or {}
    if isinstance(configured, (list, tuple)):
        configured = {name: {} for name in configured}
    if not isinstance(configured, Mapping) or not configured:
        raise ContractError("level_correction.enabled 时必须给出 horizons 映射。")
    unknown = set(configured) - set(horizons)
    if unknown:
        raise ContractError("level_correction 含未定义跨度：" + ",".join(sorted(unknown)))
    resolved = {}
    for name, value in configured.items():
        params = resolve_params(value)
        if "gamma" not in value:
            raise ContractError("level_correction 每个启用跨度必须显式给出 gamma。")
        resolved[name] = params
    return resolved


def _nanmean(values, axis=None):
    array = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(array)
    total = np.where(finite, array, 0.).sum(axis=axis)
    count = finite.sum(axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _row_mean(x, n):
    n = int(max(1, min(n, x.size)))
    return float(np.mean(x[-n:]))


def _daily_means(x):
    k = x.size // DAY_POINTS
    if k <= 0:
        return np.empty(0)
    return x[x.size - k * DAY_POINTS:].reshape(k, DAY_POINTS).mean(axis=1)


def estimate_window_level(history, params):
    """Causal per-row estimate ``[B]`` of the forecast-window mean power."""
    history = np.asarray(history, dtype=np.float64)
    if history.ndim != 2:
        raise ContractError("历史功率必须是二维数组。")
    out = np.full(history.shape[0], np.nan)
    est = str(params["est"])
    for row in range(history.shape[0]):
        x = history[row]
        x = x[np.isfinite(x)]
        if x.size == 0:
            continue
        if est == "last":
            value = _row_mean(x, int(round(params["days"] * DAY_POINTS)))
        elif est == "blend":
            last1 = _row_mean(x, DAY_POINTS)
            last7 = _row_mean(x, WEEK_POINTS)
            value = params["w"] * last1 + (1. - params["w"]) * last7
        elif est == "median":
            daily = _daily_means(x)
            days = int(round(params["days"]))
            value = float(np.median(daily[-max(1, min(days, daily.size)):])) if daily.size else float(np.median(x))
        else:  # ewma over trailing daily means
            daily = _daily_means(x)
            if daily.size < 2:
                value = float(np.mean(x))
            else:
                half_life = max(params["halflife_days"], 1e-3)
                weights = 0.5 ** (np.arange(daily.size)[::-1] / half_life)
                value = float(np.sum(daily * weights) / np.sum(weights))
        out[row] = value
    return out


def apply_window_levels(prediction, levels, gamma):
    """Rescale each row's shape toward its estimated window level."""
    prediction = np.asarray(prediction, dtype=np.float64)
    levels = np.asarray(levels, dtype=np.float64).reshape(-1)
    if prediction.ndim != 2 or prediction.shape[0] != levels.size:
        raise ContractError("window level 校正的预测与档位形状不一致。")
    gamma = float(gamma)
    if gamma == 0.:
        return np.maximum(prediction, 0.)
    mean = _nanmean(prediction, axis=1)
    ok = np.isfinite(mean) & (mean > 1e-6) & np.isfinite(levels)
    scale = np.ones(prediction.shape[0])
    scale[ok] = 1. + gamma * (levels[ok] / mean[ok] - 1.)
    return np.maximum(prediction * scale[:, None], 0.)


def piece_layout(target_timestamps):
    """(piece id per lead, list of lead-index arrays) by UTC calendar date."""
    days = np.asarray(target_timestamps).astype("datetime64[D]")
    unique, inverse = np.unique(days, return_inverse=True)
    return inverse, [np.where(inverse == p)[0] for p in range(len(unique))]


def day_piece_levels(history, context_points, target_timestamps, params):
    """Per-lead estimated day level ``[B, H]``; NaN where not estimable."""
    history = np.asarray(history, dtype=np.float64)
    if history.ndim != 2:
        raise ContractError("历史功率必须是二维数组。")
    targets = np.asarray(target_timestamps).astype("datetime64[ns]")
    context = int(context_points)
    if context < WEEK_POINTS:
        raise ContractError("level_correction 需要至少672点历史窗口。")
    if targets.ndim != 2 or targets.shape[0] != history.shape[0]:
        raise ContractError("目标时间戳必须与历史功率同批。")
    batch, steps = targets.shape
    levels = np.full((batch, steps), np.nan)
    window = history[:, -WEEK_POINTS:]
    hmeans = _nanmean(window, axis=1)
    recent = _nanmean(history[:, -DAY_POINTS:], axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        raw_ratio = np.where(hmeans > 1e-6, recent / hmeans, np.nan)
    lo, hi = params["clip"]
    ratio = np.clip(raw_ratio, lo, hi)
    method = str(params["method"])
    for row in range(batch):
        _, pieces = piece_layout(targets[row])
        for piece in pieces:
            seg = window[row, piece]
            finite = np.isfinite(seg)
            if int(finite.sum()) < max(1, int(np.ceil(params["min_valid_fraction"] * piece.size))):
                continue
            level = float(np.mean(seg[finite]))
            if method == "day_lw_mul" and np.isfinite(ratio[row]):
                level *= float(ratio[row] ** params["damp"])
            elif method == "day_lw_add" and np.isfinite(ratio[row]):
                level += params["damp"] * (recent[row] - hmeans[row])
            elif method == "day_lw_regime" and np.isfinite(raw_ratio[row]) \
                    and abs(raw_ratio[row] - 1.) > params["gate"]:
                level *= float(ratio[row] ** params["damp"])
            elif method == "day_lw_gate" and np.isfinite(raw_ratio[row]) \
                    and abs(raw_ratio[row] - 1.) <= params["gate"]:
                level *= float(ratio[row] ** params["damp"])
            levels[row, piece] = level
    return levels


def apply_levels(prediction, levels, gamma, target_timestamps):
    """Rescale each UTC day piece toward its estimated level."""
    prediction = np.asarray(prediction, dtype=np.float64)
    levels = np.asarray(levels, dtype=np.float64)
    targets = np.asarray(target_timestamps).astype("datetime64[ns]")
    if prediction.shape != levels.shape or prediction.shape != targets.shape:
        raise ContractError("level 校正的预测、日档位与目标时间戳形状不一致。")
    gamma = float(gamma)
    if gamma == 0.:
        return np.maximum(prediction, 0.)
    out = prediction.copy()
    for row in range(out.shape[0]):
        _, pieces = piece_layout(targets[row])
        for piece in pieces:
            level = levels[row, piece[0]]
            if not np.isfinite(level):
                continue
            seg = out[row, piece]
            mean = _nanmean(seg)
            if not np.isfinite(mean) or mean <= 1e-6:
                continue
            out[row, piece] = seg * (1. + gamma * (level / mean - 1.))
    return np.maximum(out, 0.)


def correct(history, context_points, target_timestamps, prediction, params):
    """Apply the configured frozen rule to one horizon's prediction."""
    params = params if isinstance(params, Mapping) else resolve_params(params)
    if float(params.get("gamma", 0.)) == 0.:
        return np.asarray(prediction, dtype=np.float64)
    if params["kind"] == "window":
        levels = estimate_window_level(history, params)
        return apply_window_levels(prediction, levels, params["gamma"])
    levels = day_piece_levels(history, context_points, target_timestamps, params)
    return apply_levels(prediction, levels, params["gamma"], target_timestamps)
