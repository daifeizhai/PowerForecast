"""Stage 3d: CAUSAL day-piece level correction restricted to the 672-point
history window [origin-7d, origin-15min] (production context contract).

Only last-week same-clock-of-day slots are used as the day-level reference:
for target lead l (time origin + l*15min) the slot at the identical clock time
one week earlier is history[672 - 672 + l] = history[l] when the history slice is
values[end-672:end] (end = last label position <= origin). This is exact and
causal, needs no calendar table beyond the origin timestamp, and works for
partial day pieces without any profile correction.

Estimator families (piece level L_D):
  lw            = mean(history[l] for l in piece leads)
  lw_mul_{d}    = lw * clip(r, 0.82, 1.22)^d,  r = mean(history[-96:]) / mean(history)
  lw_add_{d}    = lw + d * (mean(history[-96:]) - mean(history))
  lw_regime_g   = lw_mul_1 if |r-1|>g else lw          (regime gate)
  lw_gate_{g}   = lw_mul_1 if |r-1|<=g else lw           (wide gate)
Window-level (scalar) conservative rules are also evaluated for reference.

Correction (same as stage3): out_piece = pred_piece * (1 + gamma*(L_D/mean(pred_piece) - 1)).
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
GAMMAS = (0.1, 0.15, 0.2, 0.25, 0.5, 0.75, 1.0)
CTX = 672


def _nanmean(a):
    a = np.asarray(a, np.float64)
    a = a[np.isfinite(a)]
    return float(np.mean(a)) if a.size else float("nan")


def piece_layout(origin_np: np.datetime64, steps: int):
    """(piece_id per lead, list of lead-index arrays)."""
    ts = origin_np.astype("datetime64[ns]") + np.arange(steps) * np.timedelta64(15, "m")
    days = ts.astype("datetime64[D]")
    uniq, inv = np.unique(days, return_inverse=True)
    idx = [np.where(inv == p)[0] for p in range(len(uniq))]
    return inv, idx


def piece_levels(hist: np.ndarray, layout, cfg: dict):
    """[steps] piece-level broadcast array (NaN where not available)."""
    inv, idx = layout
    lv_piece = np.full(len(idx), np.nan)
    hmean = _nanmean(hist)
    r24 = _nanmean(hist[-96:])
    r = r24 / hmean if np.isfinite(hmean) and hmean > 1e-6 else np.nan
    for p, k in enumerate(idx):
        if k.size == 0:
            continue
        seg = hist[k] if k[-1] < len(hist) else None
        if seg is None:
            # need a slice per lead; fall back to per-lead lookup
            vals = [hist[l] if l < len(hist) else np.nan for l in k]
            seg = np.asarray(vals, np.float64)
        seg = seg[np.isfinite(seg)]
        if seg.size < 0.6 * k.size:
            continue
        lw = float(np.mean(seg))
        fam = cfg["family"]
        if fam == "lw":
            lv = lw
        elif fam.startswith("lw_mul_"):
            d = cfg["damp"]
            rr = np.clip(r, cfg.get("lo", 0.82), cfg.get("hi", 1.22))
            lv = lw * (rr ** d) if np.isfinite(rr) else lw
        elif fam.startswith("lw_add_"):
            d = cfg["damp"]
            lv = lw + d * (r24 - hmean) if np.isfinite(hmean) else lw
        elif fam == "lw_regime":
            g = cfg["gate"]
            rr = np.clip(r, cfg.get("lo", 0.82), cfg.get("hi", 1.22))
            lv = lw * rr if (np.isfinite(r) and abs(r - 1.0) > g) else lw
        elif fam == "lw_gate":
            g = cfg["gate"]
            rr = np.clip(r, cfg.get("lo", 0.82), cfg.get("hi", 1.22))
            lv = lw * rr if (np.isfinite(r) and abs(r - 1.0) <= g) else lw
        elif fam == "lw_mix_window":
            # blend last-week piece level with window-level level estimate
            wparams = cfg["wparams"]
            wl = LC.estimate_level(hist, len(hist), wparams)
            lv = 0.5 * lw + 0.5 * wl if np.isfinite(wl) else lw
        else:
            raise ValueError(fam)
        lv_piece[p] = lv
    return lv_piece[inv]


def apply_day(pred: np.ndarray, levels: np.ndarray, layout, gamma: float) -> np.ndarray:
    out = np.array(pred, np.float64, copy=True)
    inv, idx = layout
    for p, k in enumerate(idx):
        lv = levels[k[0]]
        if not np.isfinite(lv):
            continue
        seg = pred[k]
        fin = np.isfinite(seg)
        if not fin.any():
            continue
        m = float(np.mean(seg[fin]))
        if m <= 1e-6:
            continue
        out[k] = seg * (1.0 + gamma * (lv / m - 1.0))
    return np.maximum(out, 0.0)


def apply_window(pred: np.ndarray, level: float, gamma: float) -> np.ndarray:
    out = np.array(pred, np.float64, copy=True)
    if not np.isfinite(level):
        return out
    ref = _nanmean(pred)
    if not np.isfinite(ref) or ref <= 1e-6:
        return out
    return np.maximum(pred * (1.0 + gamma * (level / ref - 1.0)), 0.0)


DAY_CONFIGS = [
    {"name": "lw", "family": "lw"},
    {"name": "lw_mul_d5", "family": "lw_mul_", "damp": 0.5},
    {"name": "lw_mul_d10", "family": "lw_mul_", "damp": 1.0},
    {"name": "lw_mul_d5c10", "family": "lw_mul_", "damp": 0.5, "lo": 0.90, "hi": 1.10},
    {"name": "lw_add_d5", "family": "lw_add_", "damp": 0.5},
    {"name": "lw_add_d10", "family": "lw_add_", "damp": 1.0},
    {"name": "lw_regime_g05", "family": "lw_regime", "gate": 0.05},
    {"name": "lw_regime_g10", "family": "lw_regime", "gate": 0.10},
    {"name": "lw_gate_g05", "family": "lw_gate", "gate": 0.05},
]

WIN_ESTIMATORS = {
    "last1": {"est": "last", "days": 1.0},
    "last3": {"est": "last", "days": 3.0},
    "last7": {"est": "last", "days": 7.0},
    "blend_w50": {"est": "blend", "w": 0.5},
    "blend_w75": {"est": "blend", "w": 0.75},
    "regime_g002": {"est": "regime", "jump_gamma": 0.02},
    "regime_g005": {"est": "regime", "jump_gamma": 0.05},
    "median7": {"est": "median", "days": 7.0},
}


def equal3(panel):
    if "hdsf_equal_weights" in panel.members:
        direct = panel.member("hdsf_equal_weights")
        # use direct member; also verify against three-member mean
    names = [n for n in ("chronos2", "tirex2", "hdsf_local") if n in panel.members]
    mean3 = np.nanmean(np.stack([panel.member(n) for n in names], axis=0), axis=0)
    return mean3


def main() -> None:
    frame = pt.load_power_frame()
    values = frame["total_power_kw"].to_numpy(np.float64)
    report = {"day_configs": [c["name"] for c in DAY_CONFIGS],
              "gammas": list(GAMMAS),
              "window_estimators": list(WIN_ESTIMATORS),
              "windows": {}}
    for window, train_end in S2.DEV_WINDOWS.items():
        wrep = {"horizons": {}}
        print(f"\n=== {window} ===")
        for horizon in ("24h", "3d"):
            panel = pt.load_panel(window, horizon)
            tab = S2.build_origin_table(panel, frame)
            steps = panel.steps
            origins = tab["origins"]
            ends = tab["end_pos"]
            bases = {"main_equal": panel.member("main_equal_weights"),
                     "equal3": equal3(panel)}
            hrep = {"base": {k: panel.mape(v) for k, v in bases.items()},
                    "day": {}, "window": {}, "level_acc": {}}
            layouts, hists = [], []
            for i, end in enumerate(ends):
                o = origins[i]
                if hasattr(o, "tz") and o.tz is not None:
                    o = o.tz_convert("UTC").tz_localize(None)
                onp = np.datetime64(pd.Timestamp(o).to_datetime64())
                h = values[max(0, int(end) - CTX):int(end)]
                layouts.append(piece_layout(onp, steps))
                hists.append(h)
            # piece-level accuracy table (per-origin mean over pieces of level err)
            acc = {}
            for cfg in DAY_CONFIGS:
                errs = []
                for i in range(len(ends)):
                    if np.isfinite(bases["equal3"][i]).sum() == 0:
                        continue
                    lv = piece_levels(hists[i], layouts[i], cfg)
                    act, val = panel.actual[i], panel.valid[i]
                    for p, k in enumerate(layouts[i][1]):
                        if not np.isfinite(lv[k[0]]):
                            continue
                        m = val[k] & np.isfinite(act[k]) & (np.abs(act[k]) > 1.0)
                        if m.sum() < 0.5 * k.size:
                            continue
                        tm = float(np.mean(act[k][m]))
                        if tm > 1e-6:
                            errs.append(abs(lv[k[0]] - tm) / tm)
                acc[cfg["name"]] = 100.0 * float(np.mean(errs)) if errs else float("nan")
            for name, prm in WIN_ESTIMATORS.items():
                lv = np.array([LC.estimate_level(hists[i], steps, prm) for i in range(len(ends))])
                errs = []
                for i in range(len(ends)):
                    if not np.isfinite(lv[i]):
                        continue
                    act, val = panel.actual[i], panel.valid[i]
                    m = val & np.isfinite(act) & (np.abs(act) > 1.0)
                    if m.sum() < 0.5 * steps:
                        continue
                    tm = float(np.mean(act[m]))
                    if tm > 1e-6:
                        errs.append(abs(lv[i] - tm) / tm)
                acc[name] = 100.0 * float(np.mean(errs)) if errs else float("nan")
            hrep["level_acc"] = {k: round(v, 4) for k, v in acc.items()}
            print(f"  {horizon}: base {hrep['base']}  level acc: "
                  + " ".join(f"{k}={v:.2f}" for k, v in acc.items() if v == v))
            # gamma sweeps
            for cfg in DAY_CONFIGS:
                row = {}
                for bname, pred in bases.items():
                    row[bname] = {}
                    for g in GAMMAS:
                        out = np.array(pred, np.float64, copy=True)
                        for i in range(len(ends)):
                            if not np.isfinite(pred[i]).any():
                                continue
                            lv = piece_levels(hists[i], layouts[i], cfg)
                            out[i] = apply_day(pred[i], lv, layouts[i], g)
                        row[bname][str(g)] = panel.mape(out)
                hrep["day"][cfg["name"]] = row
            for name, prm in WIN_ESTIMATORS.items():
                lv = np.array([LC.estimate_level(hists[i], steps, prm) for i in range(len(ends))])
                row = {}
                for bname, pred in bases.items():
                    row[bname] = {}
                    for g in GAMMAS:
                        out = np.array([apply_window(pred[i], lv[i], g)
                                        for i in range(len(ends))], np.float64)
                        row[bname][str(g)] = panel.mape(out)
                hrep["window"][name] = row
            wrep["horizons"][horizon] = hrep
        report["windows"][window] = wrep
    (OUT / "stage3d_daylevel_dev.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print("\nsaved stage3d_daylevel_dev.json")


if __name__ == "__main__":
    main()
