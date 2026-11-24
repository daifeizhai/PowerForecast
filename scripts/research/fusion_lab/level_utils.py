# Level-estimator helpers for the fusion-lab stack study.
# Frozen copy of scripts/research/level_lab/levelcorr.py (level-lab teammate,
# read-only reference, copied 2026-11-24 for reproducible stack composition.
# Causality unchanged: at origin t the newest usable power observation is
# t-15min; history window <=672 points.
"""Causal window-level correction: production-candidate pure-numpy module.

Contract
--------
At origin ``t`` the newest available power observation is ``t - 15min``.  Only
observations in ``[t - 672*15min, t - 15min]`` may be used (672 points = 7 days),
which is exactly what ``panel_tools.history_window`` hands the method layer.
No future labels, no test-set information, no pandas dependency below.

Two pure functions:

    estimate_level(hist, steps, params, future_dow=None) -> float
        Robust causal estimate of the **mean power over the forecast window**
        ``[t, t+steps*15min)``.

    apply_level(prediction, level, gamma) -> np.ndarray
        Multiplicative shrinkage correction (``gamma`` in ``[0, 1]``):

            shape   = prediction / mean(prediction)        # per row
            rescaled = shape * level
            out      = (1 - gamma) * prediction + gamma * rescaled
                     = prediction * (1 + gamma * (level / pred_mean - 1))

        The output stays non-negative, keeps NaNs, and for ``gamma = 0`` is the
        unchanged prediction (so 15min/4h callers simply pass gamma=0).

Estimator families (``params["est"]``)
--------------------------------------
``last``        mean of the last ``days`` days (days may be fractional).
``blend``       ``w`` * last1 + (1-w) * last7  (w in [0,1]); robust compromise.
``ewma``        exponentially weighted mean of the last daily means.
``trend``       last7 damped toward last1: ``last7 * (last1/last7) ** damp``.
``regime``      jump-aware: last7 scaled by damped recent-vs-week ratio, with a
                dead-band ``gamma_regime`` so calm periods stay at last7.
``median``      median of the last ``days`` daily means (Huber-style robust).
``weekday``     last7 * mean(exp(frozen weekday factors over the future window)).
``blend_weekday``  blend estimator, then weekday composition adjustment.

All estimators degrade gracefully: too little finite history -> nearest shorter
window; no finite history -> NaN (caller then leaves the prediction unchanged).
"""
from __future__ import annotations

import numpy as np

DAY_SLOTS = 96
CONTEXT_POINTS = 672

DEFAULT_PARAMS: dict = {
    "est": "blend",
    "w": 0.5,
    "days": 7.0,
    "halflife_days": 5.0,
    "damp": 0.5,
    "jump_gamma": 0.02,
    "weekday_factors": None,       # np.ndarray (7,), log space, mean ~ 0
    "weekday_mix": True,
}


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _finite(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).ravel()
    return x[np.isfinite(x)]


def _mean_tail(x: np.ndarray, n: int) -> float:
    if n <= 0 or x.size == 0:
        return float("nan")
    seg = x[-n:]
    return float(np.mean(seg)) if seg.size else float("nan")


def _last_days(x: np.ndarray, days: float) -> float:
    n = int(round(float(days) * DAY_SLOTS))
    n = max(1, min(n, x.size))
    return _mean_tail(x, n)


def _daily_means(x: np.ndarray) -> np.ndarray:
    """Daily means of the *trailing* complete 96-point days (oldest first)."""
    k = x.size // DAY_SLOTS
    if k <= 0:
        return np.empty(0)
    blocks = x[x.size - k * DAY_SLOTS:].reshape(k, DAY_SLOTS)
    return blocks.mean(axis=1)


# --------------------------------------------------------------------------- #
# estimators
# --------------------------------------------------------------------------- #
def estimate_level(hist: np.ndarray, steps: int, params: dict | None = None,
                   future_dow: np.ndarray | None = None) -> float:
    """Causal estimate of the mean power over the next ``steps`` 15-min slots.

    Parameters
    ----------
    hist
        History array, newest last, at most 672 points, ending at ``t-15min``.
        May contain NaNs (handled by finite filtering).
    steps
        Forecast window length in 15-min slots (96 for 24h, 288 for 3d).
    params
        Estimator configuration; see module docstring. Missing keys fall back to
        ``DEFAULT_PARAMS``.
    future_dow
        Weekday (0=Mon..6=Sun) of every future slot, length ``steps``.  Required
        by the weekday estimators, ignored otherwise.
    """
    p = dict(DEFAULT_PARAMS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None or k == "weekday_factors"})
    x = _finite(hist)
    if x.size == 0:
        return float("nan")

    est = str(p["est"]).lower()
    if est == "last":
        val = _last_days(x, p["days"])
    elif est == "blend":
        l1 = _last_days(x, 1.0)
        l7 = _last_days(x, 7.0)
        if not (np.isfinite(l1) and np.isfinite(l7)):
            val = l1 if np.isfinite(l1) else l7
        else:
            w = float(np.clip(p["w"], 0.0, 1.0))
            val = w * l1 + (1.0 - w) * l7
    elif est == "ewma":
        d = _daily_means(x)
        k = d.size
        if k < 2:
            val = float(np.mean(x))
        else:
            hl = max(float(p["halflife_days"]), 1e-3)
            wts = 0.5 ** (np.arange(k)[::-1] / hl)
            val = float(np.sum(d * wts) / np.sum(wts))
    elif est == "trend":
        l1 = _last_days(x, 1.0)
        base = _last_days(x, 7.0 if x.size > 3 * DAY_SLOTS else 3.0)
        if not np.isfinite(base) or base <= 1e-6:
            val = l1
        else:
            val = float(base * (l1 / base) ** float(p["damp"]))
    elif est == "regime":
        l1 = _last_days(x, 1.0)
        l7 = _last_days(x, 7.0)
        if x.size < 2 * DAY_SLOTS or not np.isfinite(l1) or not np.isfinite(l7) or l7 <= 1e-6:
            val = l1
        else:
            r = l1 / l7
            dead = max(float(p["jump_gamma"]), 0.0)
            excess = np.sign(r - 1.0) * max(abs(r - 1.0) - dead, 0.0)
            val = float(l7 * (1.0 + float(p["damp"]) * excess))
    elif est == "median":
        d = _daily_means(x)
        days = int(round(float(p["days"])))
        if d.size == 0:
            val = float(np.median(x))
        else:
            seg = d[-max(1, min(days, d.size)):]
            val = float(np.median(seg))
    else:
        raise ValueError(f"unknown level estimator {est!r}")

    # weekday composition adjustment on top of the level
    if bool(p.get("weekday_mix", True)) and p.get("weekday_factors") is not None:
        factors = np.asarray(p["weekday_factors"], dtype=np.float64)
        if factors.shape == (7,) and future_dow is not None:
            dow = np.asarray(future_dow, dtype=np.int64).ravel()
            if dow.size == steps and dow.size > 0 and np.isfinite(val):
                val = float(val * np.mean(np.exp(factors[dow])))
    return float(val)


# --------------------------------------------------------------------------- #
# correction
# --------------------------------------------------------------------------- #
def apply_level(prediction: np.ndarray, level: np.ndarray | float,
                gamma: float) -> np.ndarray:
    """Shrinkage rescaler: ``out = (1-g)*pred + g*pred*level/mean(pred)``.

    Parameters
    ----------
    prediction
        ``(O, H)`` array (or 1-D row); NaN-safe.
    level
        ``(O,)`` level estimates (or scalar); NaN -> row left unchanged.
    gamma
        Shrinkage in ``[0, 1]``; ``0`` returns a copy of ``prediction``.

    The row mean uses all finite entries.  Rows with non-finite / non-positive
    mean are returned unchanged (safe fallback).  Output is clipped at 0.
    """
    pred = np.array(prediction, dtype=np.float64, copy=True)
    single = pred.ndim == 1
    if single:
        pred = pred[None, :]
    O = pred.shape[0]
    lv = np.full(O, np.nan) if np.isscalar(level) else np.asarray(level, np.float64).reshape(-1)
    if np.isscalar(level):
        lv[:] = float(level)
    g = float(gamma)
    if not (g > 0.0):
        return pred[0] if single else pred
    # row mean over finite entries (np.nanmean semantics)
    with np.errstate(invalid="ignore"):
        finite = np.isfinite(pred)
        cnt = finite.sum(axis=1)
        tot = np.where(finite, pred, 0.0).sum(axis=1)
        mean = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    ok = np.isfinite(mean) & (mean > 1e-6) & np.isfinite(lv)
    scale = np.ones(O, dtype=np.float64)
    scale[ok] = 1.0 + g * (lv[ok] / mean[ok] - 1.0)
    out = pred * scale[:, None]
    out = np.maximum(out, 0.0)
    return out[0] if single else out


def horizon_dow(origin: np.datetime64, steps: int) -> np.ndarray:
    """Weekday index of each future slot, for use as ``future_dow``."""
    start = np.datetime64(origin, "m")
    minutes = np.arange(steps, dtype=np.int64) * 15
    days = (start.astype("datetime64[D]") + (start.astype("datetime64[m]") - start.astype("datetime64[D]"))
            + minutes.astype("timedelta64[m]")).astype("datetime64[D]")
    return (days.astype(np.int64) + 3) % 7  # 1970-01-01 is a Thursday
