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


# --------------------------------------------------------------------------- #
# Day-piece level correction (3d).  Uses ONLY the 672-point history window:
# the slot at the same clock time one week earlier is hist[lead] exactly, because
# hist covers [t-7d, t-15min] and lead l maps to t + l*15min - 7d = start + l*15min.
# --------------------------------------------------------------------------- #
DAY_DEFAULT_PARAMS: dict = {
    "method": "day_lw_regime",   # "day_lw" | "day_lw_mul" | "day_lw_add" | "day_lw_regime"
    "gate": 0.10,                # regime gate on |recent24 / week_mean - 1|
    "clip": (0.82, 1.22),        # clip of the week-over-week ratio
    "damp": 1.0,                 # exponent on the ratio for day_lw_mul / day_lw_regime
}

# frozen production rules selected on dev_w1..dev_w5 only (2026-11-24)
FROZEN_PRODUCTION_RULES: dict = {
    "24h": {"kind": "window", "gamma": 0.10, "params": {"est": "blend", "w": 0.5}},
    "3d": {"kind": "day", "gamma": 0.15,
           "params": {"method": "day_lw_regime", "gate": 0.10}},
}


def _day_ids(origin: np.datetime64, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """(piece_id per lead, unique day ids) for the UTC days covered by the window."""
    t0 = np.datetime64(origin, "m")
    ts = t0 + np.arange(int(steps), dtype=np.int64) * np.timedelta64(15, "m")
    days = ts.astype("datetime64[D]").astype(np.int64)
    uniq, inv = np.unique(days, return_inverse=True)
    return inv.astype(np.int64), uniq


def estimate_day_levels(hist: np.ndarray, origin: np.datetime64, steps: int,
                        params: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-lead day-piece level estimate ``[steps]`` + piece ids ``[steps]``.

    ``lw`` for a day piece = mean over the piece's leads ``l`` of ``hist[l]``,
    i.e. the *same clock time one week earlier* (valid because ``hist`` spans
    exactly ``[t-7d, t-15min]``).  ``day_lw_regime`` additionally multiplies by a
    clipped week-over-week ratio only when the recent 24h mean deviates from the
    week mean by more than ``gate`` (defensive regime adaptation).

    Returns NaN levels when the history is shorter than the horizon or too sparse;
    callers then leave the prediction unchanged.
    """
    p = dict(DAY_DEFAULT_PARAMS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})
    steps = int(steps)
    inv, uniq = _day_ids(origin, steps)
    x = np.asarray(hist, dtype=np.float64).ravel()
    if x.size < steps or x.size < 2 * DAY_SLOTS:
        return np.full(steps, np.nan), inv
    hmean = float(np.nanmean(x))
    r24 = float(np.nanmean(x[-DAY_SLOTS:]))
    ratio = r24 / hmean if np.isfinite(hmean) and hmean > 1e-6 else np.nan
    lo, hi = p.get("clip", (0.82, 1.22))
    method = str(p.get("method", "day_lw_regime")).lower()
    lv_piece = np.full(uniq.size, np.nan)
    for pid in range(uniq.size):
        leads = np.where(inv == pid)[0]
        seg = x[leads]
        seg = seg[np.isfinite(seg)]
        if seg.size < 0.6 * leads.size:
            continue
        lw = float(np.mean(seg))
        if method == "day_lw":
            lv = lw
        elif method == "day_lw_mul":
            lv = lw * float(np.clip(ratio, lo, hi)) ** float(p["damp"]) \
                if np.isfinite(ratio) else lw
        elif method == "day_lw_add":
            lv = lw + float(p["damp"]) * (r24 - hmean) if np.isfinite(hmean) else lw
        elif method == "day_lw_regime":
            if np.isfinite(ratio) and abs(ratio - 1.0) > float(p["gate"]):
                lv = lw * float(np.clip(ratio, lo, hi)) ** float(p["damp"])
            else:
                lv = lw
        else:
            raise ValueError(f"unknown day method {method!r}")
        lv_piece[pid] = lv
    return lv_piece[inv], inv


def _infer_piece_ids(target_levels: np.ndarray) -> np.ndarray:
    """Fallback piece ids for one row: new piece when the target level changes."""
    tgt = np.asarray(target_levels, np.float64)
    ids = np.zeros(tgt.size, dtype=np.int64)
    cur = 0
    for i in range(1, tgt.size):
        a, b = tgt[i - 1], tgt[i]
        same = (np.isfinite(a) and np.isfinite(b) and abs(a - b) <= 1e-9 * max(abs(a), 1.0)) \
            or (not np.isfinite(a) and not np.isfinite(b))
        if not same:
            cur += 1
        ids[i] = cur
    return ids


def apply_day_levels(prediction: np.ndarray, target_levels: np.ndarray,
                     gamma: float, piece_ids: np.ndarray | None = None) -> np.ndarray:
    """Per-day-piece shrinkage correction, per-lead target levels.

    ``out_piece = pred_piece * (1 + gamma * (target_piece_mean / pred_piece_mean - 1))``

    Parameters
    ----------
    prediction : (O, H) or (H,) array; NaNs kept.
    target_levels : same shape as prediction; per-lead target level (the day
        estimate broadcast to every lead of its day piece).  NaNs mean "leave
        this lead unchanged" (missing-day fallback).
    gamma : shrinkage in [0, 1]; 0 returns a copy.
    piece_ids : (O, H) or (H,) int array, same id = same day piece.  If omitted
        it is inferred from value changes in ``target_levels`` (preferred: pass
        the ids returned by :func:`estimate_day_levels`).
    """
    pred = np.array(prediction, dtype=np.float64, copy=True)
    tgt = np.asarray(target_levels, dtype=np.float64)
    single = pred.ndim == 1
    if single:
        pred = pred[None, :]
    tgt2 = np.asarray(tgt, np.float64)
    if tgt2.ndim == 1:
        tgt2 = np.broadcast_to(tgt2, pred.shape).copy()
    ids = None if piece_ids is None else np.asarray(piece_ids, np.int64)
    if ids is not None and ids.ndim == 1:
        ids = np.broadcast_to(ids, pred.shape).copy()
    g = float(gamma)
    if not (g > 0.0):
        return pred[0] if single else pred
    out = pred.copy()
    for r in range(out.shape[0]):
        rid = None if ids is None else ids[r]
        groups = (_infer_piece_ids(tgt2[r]) if rid is None else rid)
        for pid in np.unique(groups):
            cols = np.where(groups == pid)[0]
            lv = tgt2[r, cols[0]]
            if not np.isfinite(lv):
                continue
            seg = pred[r, cols]
            fin = np.isfinite(seg)
            if not fin.any():
                continue
            m = float(np.mean(seg[fin]))
            if not (m > 1e-6):
                continue
            out[r, cols] = seg * (1.0 + g * (lv / m - 1.0))
    out = np.maximum(out, 0.0)
    return out[0] if single else out


def estimate_targets(hist: np.ndarray, origin: np.datetime64, steps: int,
                     rule: dict) -> tuple[np.ndarray, np.ndarray | None]:
    """Frozen-rule dispatcher: (per-lead target levels, piece ids or None)."""
    kind = str(rule.get("kind", "window")).lower()
    if kind == "window":
        val = estimate_level(hist, steps, rule.get("params"), horizon_dow(origin, steps))
        return np.full(int(steps), val), None
    if kind == "day":
        return estimate_day_levels(hist, origin, steps, rule.get("params"))
    raise ValueError(f"unknown level-correction kind {kind!r}")


def correct_prediction(prediction: np.ndarray, hist: np.ndarray,
                       origin: np.datetime64, steps: int, rule: dict,
                       gamma: float | None = None) -> np.ndarray:
    """Apply one frozen rule to one origin's prediction row (or a batch).

    ``rule`` = {"kind": "window"|"day", "gamma": float, "params": {...}}.
    """
    g = float(rule["gamma"] if gamma is None else gamma)
    levels, ids = estimate_targets(hist, origin, steps, rule)
    if str(rule.get("kind", "window")).lower() == "window":
        return apply_level(prediction, levels[0], g)
    return apply_day_levels(prediction, levels, g, ids)
