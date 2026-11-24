"""Level / regime estimation library for long-horizon window-level corrections.

Research line: level-lab.  Causal contract
-----------------------------------------
At origin ``t`` the newest available power observation is ``t - 15min``; at most
672 points (= 7 days) of history may be used: ``[t-672*15min, t-15min]``
(``panel_tools.history_window`` convention).  Every estimator below only sees
that history plus a *frozen* weekday-factor table estimated from training data
(no future labels at inference).

Target of a level estimator is the **mean of the actual power over the forecast
window** ``[t, t+steps*15min)`` (steps = 1/16/96/288 for 15min/4h/24h/3d).

The correction is multiplicative:

    pred' = pred * (L_target / mean(pred_window))

which keeps every value non-negative and makes the output window mean exactly
``L_target`` (when ``mean(pred_window) > 0``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STEP = pd.Timedelta(minutes=15)
DAY_SLOTS = 96
CONTEXT_POINTS = 672
HORIZONS = {"15min": 1, "4h": 16, "24h": 96, "3d": 288}


# --------------------------------------------------------------------------- #
# basic helpers
# --------------------------------------------------------------------------- #
def mape(actual, pred, valid, threshold: float = 1.0) -> float:
    """Official MAPE (%) mirroring ``src/standardized/metrics.score``."""
    a = np.asarray(actual, float)
    p = np.asarray(pred, float)
    m = (np.asarray(valid, bool) & np.isfinite(a) & np.isfinite(p)
         & (np.abs(a) > threshold))
    if not m.any():
        return float("nan")
    return float(100.0 * np.mean(np.abs(p[m] - a[m]) / np.abs(a[m])))


def level_mape(level_est, actual_window_mean) -> float:
    """Mean absolute percentage error of a window-mean (level) estimate."""
    e = np.asarray(level_est, float)
    a = np.asarray(actual_window_mean, float)
    m = np.isfinite(e) & np.isfinite(a) & (np.abs(a) > 1.0)
    if not m.any():
        return float("nan")
    return float(np.mean(np.abs(e[m] - a[m]) / np.abs(a[m])) * 100.0)


def load_power_frame(path: str = "data/processed/standard_inputs/seren/power.parquet") -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.set_index("timestamp").sort_index()


class PowerLevel:
    """History access + level estimators on a continuous 15-minute power grid."""

    def __init__(self, frame: pd.DataFrame, value_col: str = "total_power_kw"):
        idx = pd.DatetimeIndex(frame.index)
        # data is on a strict 15-minute grid; position arithmetic is exact
        assert (idx[1:] - idx[:-1] == STEP).all(), "grid must be continuous 15min"
        self.index = idx
        self.power = frame[value_col].to_numpy(float)
        self.pos_of_origin = {ts: i for i, ts in enumerate(idx)}
        # calendar daily means (available for diagnostics / frozen factors)
        days = idx.normalize()
        s = pd.Series(self.power, index=days)
        self.daily = s.groupby(level=0).mean()
        self.daily_count = s.groupby(level=0).count()

    # -- origin / history -------------------------------------------------- #
    def origin_pos(self, origin: pd.Timestamp) -> int:
        return int(self.index.get_indexer([pd.Timestamp(origin)], method="ffill")[0])

    def history(self, origin: pd.Timestamp) -> np.ndarray:
        """672 (or fewer) points ending at origin-15min; still contains NaN gaps."""
        p = self.origin_pos(origin)
        return self.power[max(0, p - CONTEXT_POINTS):p]

    # -- estimators of the *next-window mean* ------------------------------ #
    @staticmethod
    def est_last_days(hist: np.ndarray, days: float) -> float:
        n = int(round(days * DAY_SLOTS))
        x = hist[-n:]
        x = x[np.isfinite(x)]
        return float(np.mean(x)) if len(x) else float("nan")

    @staticmethod
    def est_ewma_daily(hist: np.ndarray, halflife_days: float) -> float:
        x = hist[np.isfinite(hist)]
        if len(x) == 0:
            return float("nan")
        k = len(x) // DAY_SLOTS
        if k < 2:
            return float(np.mean(x))
        blocks = x[len(x) - k * DAY_SLOTS:].reshape(k, DAY_SLOTS).mean(axis=1)
        blocks = blocks[np.isfinite(blocks)]
        if len(blocks) == 0:
            return float("nan")
        w = 0.5 ** (np.arange(len(blocks))[::-1] / float(halflife_days))
        return float(np.sum(blocks * w) / np.sum(w))

    @staticmethod
    def est_trend(hist: np.ndarray, damp: float) -> float:
        """last-k1 level damped toward last-k0 level: L0*(L1/L0)^damp."""
        x = hist[np.isfinite(hist)]
        if len(x) >= DAY_SLOTS:
            l1 = float(np.mean(x[-DAY_SLOTS:]))
        else:
            l1 = float(np.mean(x))
        x3 = x[-3 * DAY_SLOTS:] if len(x) > 3 * DAY_SLOTS else x
        l3 = float(np.mean(x3))
        x7 = x[-7 * DAY_SLOTS:] if len(x) > 7 * DAY_SLOTS else x
        l7 = float(np.mean(x7))
        base = l7 if len(x) > 3 * DAY_SLOTS else l3
        if base <= 1e-6:
            return l1
        return float(base * (l1 / base) ** damp)

    @staticmethod
    def est_regime_blend(hist: np.ndarray, gamma: float, damp: float = 1.0) -> float:
        """Jump-aware: last7 level scaled by damped recent-vs-week ratio."""
        x = hist[np.isfinite(hist)]
        if len(x) < 2 * DAY_SLOTS:
            return float(np.mean(x)) if len(x) else float("nan")
        l1 = float(np.mean(x[-DAY_SLOTS:]))
        l7 = float(np.mean(x[-7 * DAY_SLOTS:]))
        if l7 <= 1e-6:
            return l1
        ratio = l1 / l7
        # only adapt when the ratio is clearly outside the normal band
        excess = np.sign(ratio - 1.0) * max(abs(ratio - 1.0) - gamma, 0.0)
        return float(l7 * (1.0 + damp * excess))

    # ------------------------------------------------------------------ #
    # weekday factor model (frozen factors estimated on training data)
    # ------------------------------------------------------------------ #
    @staticmethod
    def frozen_weekday_factors(power: np.ndarray, index: pd.DatetimeIndex,
                               start: pd.Timestamp, end: pd.Timestamp,
                               min_days: int = 14) -> np.ndarray:
        """Additive-log weekday factors ``f[dow]`` (mean 0 over a week).

        ``log(daily_mean) = a + f[dow] + slow drift``; slow drift is removed by
        centring each 7-day block, then averaging per weekday.  Estimated only
        on ``[start, end)`` labels (training period).
        """
        s = pd.Series(power, index=pd.DatetimeIndex(index))
        daily = s.groupby(index.normalize()).mean()
        daily = daily[(daily.index >= start) & (daily.index < end)].dropna()
        if len(daily) < min_days:
            return np.zeros(7)
        logs = np.log(daily.to_numpy(float))
        dow = daily.index.dayofweek.to_numpy()
        acc = {d: [] for d in range(7)}
        # centred 7-day windows (each weekday appears once per block)
        for i in range(len(logs) - 6):
            block = logs[i:i + 7]
            b = block - np.mean(block)
            for j in range(7):
                acc[int(dow[i + j])].append(float(b[j]))
        f = np.zeros(7)
        for d in range(7):
            if acc[d]:
                f[d] = float(np.mean(acc[d]))
        return f - np.mean(f)

    # -- window mean composed from weekday factors ----------------------- #
    def est_weekday_adjusted(self, origin: pd.Timestamp, steps: int,
                             factors: np.ndarray) -> float:
        """last7 mean adjusted for the weekday mix of the *future* window.

        The last 672 observed points contain every weekday once (7 days), so the
        raw last7 mean is weekday-composition neutral.  The future window may
        not be: multiply by ``mean(exp(f[dow(slot)]))`` over its slots.
        """
        hist = self.history(origin)
        x = hist[np.isfinite(hist)]
        if len(x) < 4 * DAY_SLOTS:
            return float("nan")
        base = float(np.mean(x[-CONTEXT_POINTS:]))
        slots = pd.date_range(pd.Timestamp(origin), periods=steps, freq=STEP)
        wd = slots.dayofweek.to_numpy()
        rel = float(np.mean(np.exp(factors[wd])))
        return float(base * rel)

    # -- day-level decomposition (3d only) ------------------------------- #
    def day_piece_targets(self, origin: pd.Timestamp, steps: int,
                          factors: np.ndarray | None = None,
                          lam: float = 1.0) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
        """History-only target mean for each calendar-day piece of the window.

        Returns ``(targets, pieces)`` where ``pieces`` are
        ``(target_day_index, slot_start_inclusive, slot_end_exclusive)`` and
        ``targets[i]`` is the estimated mean of the *actual* power over that
        piece.  ``lam=1`` uses only history; ``lam<1`` is handled by caller when a
        prediction mean is available.

        Estimation: level base = last-k-day mean (k=3), then per-calendar-day
        multiplier ``exp(f[dow])`` (composition); within a partial calendar day
        the target is multiplied by the ratio of the *intraday profile* over the
        included hours (profile = last-7-day hour-of-day medians).
        """
        hist = self.history(origin)
        x = hist[np.isfinite(hist)]
        if len(x) < 3 * DAY_SLOTS:
            return np.array([]), []
        base = float(np.mean(x[-3 * DAY_SLOTS:]))
        # hour-of-day profile from last 7 observed days (aligned to origin time)
        k = len(x) // DAY_SLOTS
        blocks = x[len(x) - k * DAY_SLOTS:].reshape(k, DAY_SLOTS)
        hour_prof = np.nanmedian(blocks, axis=0)
        hp = np.where(np.isfinite(hour_prof), hour_prof, base)
        hp = hp / max(float(np.mean(hp)), 1e-6)
        # last-7-segment intraday composition (one full day aligned to origin)
        comp_hist = float(np.mean(hp))
        first = pd.Timestamp(origin)
        slots = first + np.arange(steps) * STEP
        days = slots.normalize()
        pieces: list[tuple[int, int, int]] = []
        start = 0
        for i in range(1, steps + 1):
            if i == steps or days[i] != days[start]:
                pieces.append((int(days[start].dayofweek), start, i))
                start = i
        targets = np.empty(len(pieces))
        for j, (wd, a, b) in enumerate(pieces):
            hours = slots[a:b].hour.to_numpy()
            minutes = slots[a:b].minute.to_numpy()
            slot_idx = (hours * 60 + minutes) // 15
            intraday = float(np.mean(hp[slot_idx]))
            f = float(np.exp(factors[wd])) if factors is not None else 1.0
            # base was a 3-day mean -> divide by mean composition of the same
            # 3-day trailing window is ~neutral; weekday/intraday factors add
            targets[j] = base * f * intraday / comp_hist
        return targets, pieces


# --------------------------------------------------------------------------- #
# correction application
# --------------------------------------------------------------------------- #
def apply_level(prediction: np.ndarray, target_level: np.ndarray,
                min_valid_frac: float = 0.5) -> np.ndarray:
    """Rescale each prediction row so that its finite mean equals target_level.

    ``prediction``: ``(O, H)``; ``target_level``: ``(O,)`` or ``(O,1)``.
    Rows whose mean is NaN/<=0 or whose finite fraction is too small are
    returned unchanged (safe fallback).  Output is non-negative.
    """
    pred = np.array(prediction, float, copy=True)
    tgt = np.asarray(target_level, float).reshape(-1)
    O, H = pred.shape
    for i in range(O):
        row = pred[i]
        finite = np.isfinite(row)
        if finite.mean() < min_valid_frac:
            continue
        cur = float(np.mean(row[finite]))
        t = tgt[i]
        if not np.isfinite(cur) or cur <= 1e-6 or not np.isfinite(t):
            continue
        row[finite] = row[finite] * (t / cur)
        pred[i] = np.maximum(row, 0.0)
    return pred


def apply_daywise_level(prediction: np.ndarray, origin: pd.Timestamp,
                        targets: np.ndarray, pieces: list[tuple[int, int, int]],
                        lam: float = 1.0, min_valid_frac: float = 0.5) -> np.ndarray:
    """Rescale a 3d prediction row piecewise to ``lam*hist + (1-lam)*pred_piece``.

    ``pieces`` / ``targets`` come from ``PowerLevel.day_piece_targets``.
    Falls back to unchanged on empty pieces / bad rows.
    """
    pred = np.array(prediction, float, copy=True)
    if len(pieces) == 0:
        return pred
    O, H = pred.shape
    row = pred[0]
    finite = np.isfinite(row)
    if finite.mean() < min_valid_frac:
        return pred
    for j, (_, a, b) in enumerate(pieces):
        seg = row[a:b]
        fin = np.isfinite(seg)
        if fin.sum() == 0:
            continue
        cur = float(np.mean(seg[fin]))
        t = lam * targets[j] + (1.0 - lam) * cur
        if cur <= 1e-6 or not np.isfinite(t):
            continue
        seg[fin] = seg[fin] * (t / cur)
    pred[0] = np.maximum(row, 0.0)
    return pred
