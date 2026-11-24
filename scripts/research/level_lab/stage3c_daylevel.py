"""Stage 3c: day-piece level correction -- families, both bases, dev selection.

Bases: ``main_equal_weights`` and the production main fusion
``equal3 = mean(chronos2, tirex2, hdsf_local)`` (Lead decision 2024-11-24).

Families (all causal, labels < origin, history newest = origin-15min):
  sw*ratio   L_D = mean(last `weeks` same-weekday daily means) * median recent
             day/week ratio (over `ratio_days` days, clipped to [0.8, 1.25])
  meta       L_D = median(sw*ratio, last1, last3, last7)
  mix        L_D = 0.5*sw*ratio + 0.5*last1
  trend      L_D = sw + damp * Theil-Sen slope per day * days_ahead
  blend      L_D = 0.5*sw*ratio + 0.5*last7
Partial day pieces are rescaled by their historical shape share of a full day.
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
import panel_tools as pt  # noqa: E402
import stage2_eval as S2  # noqa: E402

OUT = Path("results/research/level_lab")
GAMMAS = (0.25, 0.5, 0.75, 1.0)

CONFIGS = [
    {"name": "sw2_r0", "kind": "sw", "weeks": 2, "ratio_days": 0, "clip": (0.80, 1.25)},
    {"name": "sw2_r2", "kind": "sw", "weeks": 2, "ratio_days": 2, "clip": (0.80, 1.25)},
    {"name": "sw2_r3", "kind": "sw", "weeks": 2, "ratio_days": 3, "clip": (0.80, 1.25)},
    {"name": "sw1_r2", "kind": "sw", "weeks": 1, "ratio_days": 2, "clip": (0.80, 1.25)},
    {"name": "meta_sw2r2", "kind": "meta", "weeks": 2, "ratio_days": 2, "clip": (0.80, 1.25)},
    {"name": "meta_sw2r3", "kind": "meta", "weeks": 2, "ratio_days": 3, "clip": (0.80, 1.25)},
    {"name": "mix_sw2r2", "kind": "mix", "weeks": 2, "ratio_days": 2, "clip": (0.80, 1.25)},
    {"name": "trend05", "kind": "trend", "weeks": 2, "ratio_days": 2, "clip": (0.80, 1.25),
     "damp": 0.5},
    {"name": "trend10", "kind": "trend", "weeks": 2, "ratio_days": 2, "clip": (0.80, 1.25),
     "damp": 1.0},
    {"name": "blend_sw2r2_l7", "kind": "blend", "weeks": 2, "ratio_days": 2,
     "clip": (0.80, 1.25)},
]


def _sw_level(daily: pd.Series, d: pd.Timestamp, weeks: int) -> float:
    hist = daily[daily.index < d.normalize()]
    same = hist[hist.index.dayofweek == d.dayofweek]
    if len(same) == 0:
        return float("nan")
    return float(np.mean(same.to_numpy()[-weeks:]))


def _recent_ratio(daily: pd.Series, origin: pd.Timestamp, weeks: int, days: int,
                  clip: tuple[float, float]) -> float:
    if days <= 0:
        return 1.0
    rs = []
    for j in range(1, days + 1):
        d = origin.normalize() - pd.Timedelta(days=j)
        if d not in daily.index or not np.isfinite(daily.loc[d]):
            continue
        sw = _sw_level(daily, d, weeks)
        if np.isfinite(sw) and sw > 1e-6:
            rs.append(float(daily.loc[d]) / sw)
    if not rs:
        return 1.0
    return float(np.clip(np.median(rs), clip[0], clip[1]))


def _recent_days_mean(values: np.ndarray, end_pos: int, n: int) -> float:
    seg = values[max(0, end_pos - n):end_pos]
    seg = seg[np.isfinite(seg)]
    return float(np.mean(seg)) if seg.size else float("nan")


def _theil_sen(daily: pd.Series, origin: pd.Timestamp, span: int) -> tuple[float, float]:
    """Robust (intercept at origin, slope per day) using last ``span`` daily means."""
    hist = daily[daily.index < origin.normalize()].dropna()
    if len(hist) < 4:
        return float("nan"), 0.0
    y = hist.to_numpy()[-span:]
    x = np.arange(len(y), dtype=float)
    slopes = []
    for i in range(len(y)):
        for j in range(i + 1, len(y)):
            dx = x[j] - x[i]
            if dx > 0:
                slopes.append((y[j] - y[i]) / dx)
    slope = float(np.median(slopes)) if slopes else 0.0
    intercept = float(np.median(y - slope * x))
    return intercept, slope


def _profile_scale(values: np.ndarray, end_pos: int, start_of_day: int,
                   rel: np.ndarray, weeks: int) -> float:
    """piece mean / full-day mean from the last ``weeks`` same-weekday days."""
    prof_pieces, prof_days = [], []
    for w in range(1, weeks + 2):
        s = start_of_day - 96 * 7 * w
        if s < 0 or s + 96 > len(values):
            continue
        day = values[s:s + 96]
        if np.isfinite(day).sum() < 60:
            continue
        prof_days.append(np.nanmean(day))
        if np.isfinite(day[rel]).sum() == len(rel):
            prof_pieces.append(np.nanmean(day[rel]))
    if not prof_days or not prof_pieces:
        return 1.0
    pd_mean = float(np.mean(prof_days))
    pp_mean = float(np.mean(prof_pieces))
    return pp_mean / pd_mean if pd_mean > 1e-6 else 1.0


def day_targets(values: np.ndarray, daily: pd.Series, origin: pd.Timestamp, end_pos: int,
                steps: int, cfg: dict) -> tuple[list[np.ndarray], list[float]]:
    ts = pd.date_range(origin, periods=steps, freq="15min")
    dates = ts.normalize()
    ratio = _recent_ratio(daily, origin, cfg["weeks"], cfg["ratio_days"], cfg["clip"])
    l1 = _recent_days_mean(values, end_pos, 96)
    l3 = _recent_days_mean(values, end_pos, 3 * 96)
    l7 = _recent_days_mean(values, end_pos, 7 * 96)
    l14 = _recent_days_mean(values, end_pos, 14 * 96)
    _, slope = _theil_sen(daily, origin, 14)
    piece_idx, piece_lv = [], []
    for d in pd.unique(dates):
        d = pd.Timestamp(d)
        k = np.where(dates == d)[0]
        piece_idx.append(k)
        sw = _sw_level(daily, d, cfg["weeks"])
        if not np.isfinite(sw):
            sw = l7
        swr = sw * ratio
        kind = cfg["kind"]
        if kind == "sw":
            lv = swr
        elif kind == "mix":
            lv = 0.5 * swr + 0.5 * l1
        elif kind == "blend":
            lv = 0.5 * swr + 0.5 * l7
        elif kind == "meta":
            cand = [swr, l1, l3, l7]
            cand = [c for c in cand if np.isfinite(c)]
            lv = float(np.median(cand)) if cand else np.nan
        elif kind == "trend":
            days_ahead = (d - origin.normalize()).days
            # sw refers to days 1-3 weeks back; bring the slope forward from the
            # centre of the fitting window (~7 days before origin)
            centre_offset = days_ahead + 7.0
            lv = swr + cfg["damp"] * slope * centre_offset * 0.5
        else:
            raise ValueError(kind)
        # partial-day shape fix
        if len(k) < 96:
            k0 = int(round((d - origin).total_seconds() / 900.0))
            start = end_pos + k0
            rel = np.asarray(k - k0, dtype=int)
            lv *= _profile_scale(values, end_pos, start, rel, cfg["weeks"])
        piece_lv.append(float(lv))
    return piece_idx, piece_lv


def apply_piece(pred: np.ndarray, piece_idx, piece_lv, gamma: float) -> np.ndarray:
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


def equal3(panel) -> np.ndarray:
    names = []
    for n in ("chronos2", "tirex2", "hdsf_local"):
        if n in panel.members:
            names.append(n)
    if len(names) < 2:
        raise KeyError(f"equal3 members missing: {panel.members}")
    return np.nanmean(np.stack([panel.member(n) for n in names], axis=0), axis=0)


def main() -> None:
    frame = pt.load_power_frame()
    values = frame["total_power_kw"].to_numpy(np.float64)
    daily = frame["total_power_kw"].groupby(frame.index.normalize()).mean()
    report: dict = {"configs": [c["name"] for c in CONFIGS], "gammas": list(GAMMAS),
                    "windows": {}}
    for window, train_end in S2.DEV_WINDOWS.items():
        wrep = {"horizons": {}}
        print(f"\n=== {window} ===")
        for horizon in ("24h", "3d"):
            panel = pt.load_panel(window, horizon)
            tab = S2.build_origin_table(panel, frame)
            bases = {"main_equal": panel.member("main_equal_weights"), "equal3": equal3(panel)}
            hrep = {"base": {k: panel.mape(v) for k, v in bases.items()}, "corrected": {}}
            origins = tab["origins"]
            ends = tab["end_pos"]
            for cfg in CONFIGS:
                name = cfg["name"]
                hrep["corrected"][name] = {}
                targets = [None] * len(ends)
                for i, end in enumerate(ends):
                    if end > 0:
                        targets[i] = day_targets(values, daily, origins[i], int(end),
                                                 panel.steps, cfg)
                for base_name, pred in bases.items():
                    row = {}
                    for g in GAMMAS:
                        out = np.array(pred, np.float64, copy=True)
                        for i, tgt in enumerate(targets):
                            if tgt is not None:
                                out[i] = apply_piece(pred[i], tgt[0], tgt[1], g)
                        row[str(g)] = panel.mape(out)
                    hrep["corrected"][name][base_name] = row
            wrep["horizons"][horizon] = hrep
            for base_name in bases:
                base = hrep["base"][base_name]
                best = max(((base - v, n, g) for n, r in hrep["corrected"].items()
                            for g, v in r[base_name].items()))
                print(f"  {horizon} {base_name}: base={base:.3f}  best {best[1]} g={best[2]} "
                      f"-> {base - best[0]:.3f} (+{best[0]:.3f})")
            for n, r in hrep["corrected"].items():
                print(f"     {n:16s} e3: " + "  ".join(
                    f"g{g}:{v:.3f}" for g, v in r["equal3"].items()))
        report["windows"][window] = wrep
    (OUT / "stage3c_daylevel_dev.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print("saved stage3c_daylevel_dev.json")


if __name__ == "__main__":
    main()
