"""Stage 3: day-piece level correction (3d / 24h), dev-window selection only.

Motivation: a 3-day window is not one shape -- it is 3 calendar days with very
different weekday composition (Mon..Sun) and the *level* of each day is more
predictable than the level of the whole window, because (a) weekday effects and
(b) the recent level can be anchored to the same weekday one week earlier.

For every origin we split the forecast window at UTC midnights:

    piece 0: slots from the origin up to midnight   (partial day)
    piece 1..k: full calendar days
    last piece: partial day up to the horizon end

For each piece on calendar date D with weekday dow(D) we estimate a piece level

    L_D = recent_level(recent_days) * exp(weekday_factor[D]) 
          (optionally) blended with the mean of the last N same-weekday days

and correct the piece's prediction with the same shrinkage formula as
``levelcorr.apply_level`` (piece mean -> L_D with gamma).

All estimators are causal: ``recent_level`` and the same-weekday history only use
labels < origin (newest = origin-15min); weekday factors are frozen per dev
window from labels < train_end.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import levelcorr as LC  # noqa: E402
import panel_tools as pt  # noqa: E402
import stage2_eval as S2  # noqa: E402

OUT = Path("results/research/level_lab")
WINDOWS = list(S2.DEV_WINDOWS)  # dev only


def _recent_level(values: np.ndarray, end: int, days: float) -> float:
    n = int(round(days * LC.DAY_SLOTS))
    seg = values[max(0, end - n):end]
    seg = seg[np.isfinite(seg)]
    return float(np.mean(seg)) if seg.size else float("nan")


def _same_weekday_level(daily: pd.Series, origin: pd.Timestamp, dow: int, weeks: int) -> float:
    """Mean of the last ``weeks`` daily means with the same weekday, before origin."""
    hist = daily[(daily.index < origin.normalize())]
    same = hist[hist.index.dayofweek == dow]
    if len(same) >= 1:
        return float(np.mean(same.to_numpy()[-weeks:]))
    return float("nan")


def day_pieces(origin: pd.Timestamp, steps: int) -> list[tuple[str, np.ndarray]]:
    """(calendar date iso, slot indices) pieces of the forecast window."""
    targets = pd.date_range(origin, periods=steps, freq="15min")
    dates = targets.normalize()
    pieces: list[tuple[str, np.ndarray]] = []
    for d in pd.unique(dates):
        idx = np.where(dates == d)[0]
        pieces.append((str(d.date()), idx))
    return pieces


def piece_levels(values: np.ndarray, daily: pd.Series, end_pos: int, origin: pd.Timestamp,
                 steps: int, factors: np.ndarray, params: dict) -> tuple[list[np.ndarray], list[float]]:
    pieces = day_pieces(origin, steps)
    out_lv: list[float] = []
    for name, idx in pieces:
        d = pd.Timestamp(name, tz="UTC")
        dow = d.dayofweek
        recent = _recent_level(values, end_pos, params["recent_days"])
        wf = float(np.exp(factors[dow])) if params.get("use_weekday", True) else 1.0
        lv = recent * wf
        if params.get("same_weekday_weeks", 0) > 0:
            sw = _same_weekday_level(daily, origin, dow, int(params["same_weekday_weeks"]))
            w = float(params.get("same_weekday_w", 0.5))
            if np.isfinite(sw) and np.isfinite(lv):
                lv = (1 - w) * lv + w * sw
        out_lv.append(lv)
    return [idx for _, idx in pieces], out_lv


def apply_piece_correction(pred: np.ndarray, piece_idx: list[np.ndarray],
                           piece_lv: list[float], gamma: float) -> np.ndarray:
    """Gamma-shrink each day-piece mean toward its level estimate."""
    out = np.array(pred, np.float64, copy=True)
    for idx, lv in zip(piece_idx, piece_lv):
        if not np.isfinite(lv):
            continue
        seg = out[idx]
        finite = np.isfinite(seg)
        if not finite.any():
            continue
        m = float(np.mean(seg[finite]))
        if m <= 1e-6:
            continue
        out[idx] = seg * (1.0 + gamma * (lv / m - 1.0))
    return np.maximum(out, 0.0)


def main() -> None:
    frame = pt.load_power_frame()
    values = frame["total_power_kw"].to_numpy(np.float64)
    daily = frame["total_power_kw"].groupby(frame.index.normalize()).mean()
    report: dict = {"windows": {}}
    PARAMS = {
        # name -> params
        "day_last3": {"recent_days": 3.0, "use_weekday": False},
        "day_last7": {"recent_days": 7.0, "use_weekday": False},
        "day_last3_wd": {"recent_days": 3.0, "use_weekday": True},
        "day_last7_wd": {"recent_days": 7.0, "use_weekday": True},
        "day_last3_sw1": {"recent_days": 3.0, "use_weekday": True,
                          "same_weekday_weeks": 1, "same_weekday_w": 0.5},
        "day_last7_sw2": {"recent_days": 7.0, "use_weekday": True,
                          "same_weekday_weeks": 2, "same_weekday_w": 0.5},
        "day_sw2": {"recent_days": 7.0, "use_weekday": False,
                    "same_weekday_weeks": 2, "same_weekday_w": 1.0},
    }
    GAMMAS = (0.25, 0.5, 0.75, 1.0)
    for window, train_end in S2.DEV_WINDOWS.items():
        factors = S2.window_factors(frame, train_end)
        wrep = {"horizons": {}}
        print(f"\n=== {window} ===")
        for horizon in ("24h", "3d"):
            panel = pt.load_panel(window, horizon)
            tab = S2.build_origin_table(panel, frame)
            pred = panel.member("main_equal_weights")
            base = panel.mape(pred)
            hrep = {"base": base, "corrected": {}}
            for name, params in PARAMS.items():
                row = {}
                for g in GAMMAS:
                    out = np.array(pred, np.float64, copy=True)
                    for i, end in enumerate(tab["end_pos"]):
                        if end <= 0:
                            continue
                        pidx, plv = piece_levels(values, daily, int(end), tab["origins"][i],
                                                 panel.steps, factors, params)
                        out[i] = apply_piece_correction(pred[i], pidx, plv, g)
                    row[str(g)] = panel.mape(out)
                hrep["corrected"][name] = row
            wrep["horizons"][horizon] = hrep
            best = max(((base - v, n, g) for n, r in hrep["corrected"].items() for g, v in r.items()))
            print(f"  {horizon}: base={base:.3f}  best {best[1]} g={best[2]} -> {base-best[0]:.3f} (+{best[0]:.3f})")
            for n, r in hrep["corrected"].items():
                print(f"     {n:14s} " + "  ".join(f"g{g}:{v:.3f}" for g, v in r.items()))
        report["windows"][window] = wrep
    (OUT / "stage3_daylevel_dev.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print("saved stage3_daylevel_dev.json")


if __name__ == "__main__":
    main()
