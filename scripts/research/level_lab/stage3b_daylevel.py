"""Stage 3b: regime-adaptive day-piece level correction (dev selection only).

Stage 3a showed that a *same-weekday historical day level* is near-oracle in
stable weeks (w1/w4/w5) but breaks when the level steps (w2).  The fix is to let
the level adapt: estimate the week-over-week ratio from recent days and apply it
to the same-weekday historical level of each future calendar day:

    sw(D)     = mean of the last ``weeks`` daily means with the same weekday as D
    ratio     = robust (median) of  daily_mean(day) / sw(day)  over last
                ``ratio_days`` complete days
    L_D       = sw(D) * ratio                      (full-day level)
    L_piece   = L_D * profile_piece / profile_day  (optional partial-day fix)

All of it is causal (labels < origin).  Grid over weeks, ratio_days, partial_fix,
gamma; evaluation on dev_w1..w5 only.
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
GAMMAS = (0.25, 0.5, 0.75, 1.0)
GRID = [
    {"weeks": 1, "ratio_days": 0, "partial_fix": False},
    {"weeks": 2, "ratio_days": 0, "partial_fix": False},
    {"weeks": 2, "ratio_days": 0, "partial_fix": True},
    {"weeks": 2, "ratio_days": 1, "partial_fix": True},
    {"weeks": 2, "ratio_days": 2, "partial_fix": True},
    {"weeks": 2, "ratio_days": 3, "partial_fix": True},
    {"weeks": 2, "ratio_days": 1, "partial_fix": False},
    {"weeks": 2, "ratio_days": 2, "partial_fix": False},
    {"weeks": 2, "ratio_days": 3, "partial_fix": False},
    {"weeks": 1, "ratio_days": 2, "partial_fix": True},
    {"weeks": 3, "ratio_days": 2, "partial_fix": True},
]


def pname(p: dict) -> str:
    return f"w{p['weeks']}_r{p['ratio_days']}" + ("_pf" if p["partial_fix"] else "")


def day_levels(values: np.ndarray, daily: pd.Series, origin: pd.Timestamp, end_pos: int,
               steps: int, params: dict) -> tuple[list[np.ndarray], list[float]]:
    """Return piece slot indices and their target mean levels."""
    ts = pd.date_range(origin, periods=steps, freq="15min")
    dates = ts.normalize()
    # robust recent week-over-week ratio
    ratio = 1.0
    if params["ratio_days"] > 0:
        rs = []
        for j in range(1, params["ratio_days"] + 1):
            d = origin.normalize() - pd.Timedelta(days=j)
            if d not in daily.index or not np.isfinite(daily.loc[d]):
                continue
            sw = _sw_level(daily, d, params["weeks"])
            if np.isfinite(sw) and sw > 1e-6:
                rs.append(float(daily.loc[d]) / sw)
        if rs:
            ratio = float(np.median(rs))
            ratio = float(np.clip(ratio, 0.75, 1.25))
    # per-day estimate
    uniq = pd.unique(dates)
    piece_idx: list[np.ndarray] = []
    piece_lv: list[float] = []
    for d in uniq:
        d = pd.Timestamp(d)
        k = np.where(dates == d)[0]
        piece_idx.append(k)
        sw = _sw_level(daily, d, params["weeks"])
        if not np.isfinite(sw):
            sw = float(np.nanmean(values[max(0, end_pos - 7 * 96):end_pos]))
        lv = sw * ratio
        # partial-day profile fix: scale full-day level to the piece's shape share
        if params["partial_fix"] and len(k) < 96:
            k0 = int(round((d - origin).total_seconds() / 900.0))
            start = end_pos + k0
            rel = np.asarray(k - k0, dtype=int)
            prof_pieces, prof_days = [], []
            for w in range(1, params["weeks"] + 2):
                s = start - 96 * 7 * w
                if s < 0 or s + 96 > len(values):
                    continue
                day = values[s:s + 96]
                if np.isfinite(day).sum() < 60:
                    continue
                prof_days.append(np.nanmean(day))
                if np.isfinite(day[rel]).sum() == len(rel):
                    prof_pieces.append(np.nanmean(day[rel]))
            if prof_days and prof_pieces:
                pd_mean = float(np.mean(prof_days))
                pp_mean = float(np.mean(prof_pieces))
                if pd_mean > 1e-6:
                    lv *= pp_mean / pd_mean
        piece_lv.append(float(lv))
    return piece_idx, piece_lv


def _sw_level(daily: pd.Series, d: pd.Timestamp, weeks: int) -> float:
    """Mean daily level of the last ``weeks`` same-weekday days before date d."""
    hist = daily[daily.index < d.normalize()]
    same = hist[hist.index.dayofweek == d.dayofweek]
    if len(same) == 0:
        return float("nan")
    return float(np.mean(same.to_numpy()[-weeks:]))


def apply_piece_correction(pred: np.ndarray, piece_idx, piece_lv, gamma: float) -> np.ndarray:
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
    report: dict = {"configs": [pname(p) for p in GRID], "gammas": list(GAMMAS), "windows": {}}
    for window, train_end in S2.DEV_WINDOWS.items():
        wrep = {"horizons": {}}
        print(f"\n=== {window} ===")
        for horizon in ("24h", "3d"):
            panel = pt.load_panel(window, horizon)
            tab = S2.build_origin_table(panel, frame)
            pred = panel.member("main_equal_weights")
            base = panel.mape(pred)
            hrep = {"base": base, "corrected": {}}
            # pre-compute pieces once per origin (indices identical across configs)
            pieces = []
            for i, end in enumerate(tab["end_pos"]):
                if end <= 0:
                    pieces.append((None, None))
                    continue
                pieces.append((i, end))
            for p in GRID:
                name = pname(p)
                hrep["corrected"][name] = {}
                for g in GAMMAS:
                    out = np.array(pred, np.float64, copy=True)
                    for i, end in pieces:
                        if i is None:
                            continue
                        pidx, plv = day_levels(values, daily, tab["origins"][i], end,
                                                panel.steps, p)
                        out[i] = apply_piece_correction(pred[i], pidx, plv, g)
                    hrep["corrected"][name][str(g)] = panel.mape(out)
            wrep["horizons"][horizon] = hrep
            best = max(((base - v, n, g) for n, r in hrep["corrected"].items()
                        for g, v in r.items()))
            print(f"  {horizon}: base={base:.3f}  best {best[1]} g={best[2]} -> {base-best[0]:.3f} (+{best[0]:.3f})")
            for n, r in hrep["corrected"].items():
                print(f"     {n:12s} " + "  ".join(f"g{g}:{v:.3f}" for g, v in r.items()))
        report["windows"][window] = wrep
    (OUT / "stage3b_daylevel_dev.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print("saved stage3b_daylevel_dev.json")


if __name__ == "__main__":
    main()
