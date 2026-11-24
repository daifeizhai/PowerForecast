"""Stage 2: level-estimator x shrinkage-gamma sweep on the shared panels.

Evaluation protocol (fixed with the Lead):
* official MAPE = ``panel_tools.Panel.mape`` (valid & |actual| > 1.0 kW).
* level accuracy per origin = ``|L - actual_window_mean| / actual_window_mean``,
  where ``actual_window_mean`` = mean of the *valid* target slots of that origin
  (NaNs skipped) -- the per-origin convention of probe4/probe5.
* correction: ``out = (1-g)*pred + g*pred*(L/mean(pred))`` (identical to
  probe5's shape x level gamma blend; g=0 is a no-op).
* selection only on dev_w1..dev_w5.  August is *not* touched by this script;
  it is evaluated once in ``stage3_confirm.py`` after the rule is frozen.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))  # scripts/research (panel_tools)
import levelcorr as LC  # noqa: E402
import panel_tools as pt  # noqa: E402

OUT = Path("results/research/level_lab")
OUT.mkdir(parents=True, exist_ok=True)

DEV_WINDOWS = {
    "dev_w1": "2023-06-19T00:00:00Z",
    "dev_w2": "2023-06-26T00:00:00Z",
    "dev_w3": "2023-07-03T00:00:00Z",
    "dev_w4": "2023-07-10T00:00:00Z",
    "dev_w5": "2023-07-17T00:00:00Z",
}
DATA_START = pd.Timestamp("2023-05-14T16:00:00Z")
HORIZONS = ("24h", "3d")
MODELS = ("main_equal_weights", "hdsf", "hdsf_equal_weights")
GAMMAS = (0.0, 0.25, 0.5, 0.75, 1.0)
STEPS = {"15min": 1, "4h": 16, "24h": 96, "3d": 288}

# estimator grid: name -> params for levelcorr.estimate_level
ESTIMATORS: dict[str, dict] = {
    "last1": {"est": "last", "days": 1.0, "weekday_mix": False},
    "last2": {"est": "last", "days": 2.0, "weekday_mix": False},
    "last3": {"est": "last", "days": 3.0, "weekday_mix": False},
    "last5": {"est": "last", "days": 5.0, "weekday_mix": False},
    "last7": {"est": "last", "days": 7.0, "weekday_mix": False},
    "median3": {"est": "median", "days": 3, "weekday_mix": False},
    "median7": {"est": "median", "days": 7, "weekday_mix": False},
    "ewma_h2": {"est": "ewma", "halflife_days": 2.0, "weekday_mix": False},
    "ewma_h5": {"est": "ewma", "halflife_days": 5.0, "weekday_mix": False},
    "trend_d025": {"est": "trend", "damp": 0.25, "weekday_mix": False},
    "trend_d05": {"est": "trend", "damp": 0.5, "weekday_mix": False},
    "trend_d10": {"est": "trend", "damp": 1.0, "weekday_mix": False},
    "regime_g002": {"est": "regime", "jump_gamma": 0.02, "damp": 1.0, "weekday_mix": False},
    "regime_g005": {"est": "regime", "jump_gamma": 0.05, "damp": 1.0, "weekday_mix": False},
    "regime_g002_h": {"est": "regime", "jump_gamma": 0.02, "damp": 0.5, "weekday_mix": False},
    "blend_w25": {"est": "blend", "w": 0.25, "weekday_mix": False},
    "blend_w50": {"est": "blend", "w": 0.50, "weekday_mix": False},
    "blend_w75": {"est": "blend", "w": 0.75, "weekday_mix": False},
    "wd_last7": {"est": "last", "days": 7.0, "weekday_mix": True},
    "wd_blend50": {"est": "blend", "w": 0.5, "weekday_mix": True},
    "wd_median7": {"est": "median", "days": 7, "weekday_mix": True},
}


def window_factors(pl: pd.DataFrame, train_end: str) -> np.ndarray:
    """Frozen weekday log factors from labels in [DATA_START, train_end)."""
    s = pl["total_power_kw"]
    daily = s.groupby(s.index.normalize()).mean()
    daily = daily[(daily.index >= DATA_START) & (daily.index < pd.Timestamp(train_end))].dropna()
    if len(daily) < 14:
        return np.zeros(7)
    logs = np.log(daily.to_numpy(float))
    dow = daily.index.dayofweek.to_numpy()
    acc = {d: [] for d in range(7)}
    for i in range(len(logs) - 6):
        block = logs[i:i + 7] - np.mean(logs[i:i + 7])
        for j in range(7):
            acc[int(dow[i + j])].append(float(block[j]))
    f = np.array([np.mean(acc[d]) if acc[d] else 0.0 for d in range(7)])
    return f - np.mean(f)


def build_origin_table(panel, pl: pd.DataFrame) -> dict:
    """Per-origin: history slice, future weekday vector, actual window mean."""
    origins = pd.DatetimeIndex(panel.origins).tz_localize("UTC") \
        if pd.DatetimeIndex(panel.origins).tz is None else pd.DatetimeIndex(panel.origins)
    values = pl["total_power_kw"].to_numpy(np.float64)
    idx = pl.index
    end_pos = idx.get_indexer(origins, method="ffill")
    steps = panel.steps
    act, frac = np.full(len(origins), np.nan), np.zeros(len(origins))
    for i in range(len(origins)):
        keep = panel.valid[i] & np.isfinite(panel.actual[i])
        frac[i] = keep.mean()
        if keep.any():
            act[i] = float(np.mean(panel.actual[i][keep]))
    return {"origins": origins, "end_pos": end_pos, "actual_mean": act,
            "valid_frac": frac, "steps": steps}


def levels_for(pl_df: pd.DataFrame, tab: dict, params: dict) -> np.ndarray:
    values = pl_df["total_power_kw"].to_numpy(np.float64)
    steps = tab["steps"]
    out = np.full(len(tab["origins"]), np.nan)
    for i, end in enumerate(tab["end_pos"]):
        if end <= 0:
            continue
        hist = values[max(0, end - LC.CONTEXT_POINTS):end]
        dow = LC.horizon_dow(tab["origins"][i].to_datetime64(), steps)
        out[i] = LC.estimate_level(hist, steps, params, future_dow=dow)
    return out


def level_accuracy(level: np.ndarray, actual: np.ndarray) -> dict:
    m = np.isfinite(level) & np.isfinite(actual) & (np.abs(actual) > 1.0)
    if not m.any():
        return {"n": 0, "mape": float("nan")}
    rel = np.abs(level[m] - actual[m]) / np.abs(actual[m])
    return {"n": int(m.sum()), "mape": float(100.0 * np.mean(rel))}


def main() -> None:
    pl = pt.load_power_frame()
    report: dict = {"windows": {}}
    for window, train_end in DEV_WINDOWS.items():
        factors = window_factors(pl, train_end)
        wrep = {"train_end": train_end, "weekday_factors": [float(v) for v in factors],
                "horizons": {}}
        print(f"\n=== {window}  train_end={train_end} ===")
        for horizon in HORIZONS:
            panel = pt.load_panel(window, horizon)
            tab = build_origin_table(panel, pl)
            hrep = {"n_origins": len(tab["origins"]),
                    "mean_valid_frac": float(np.mean(tab["valid_frac"])),
                    "base": {}, "levels": {}, "corrected": {}}
            for model in MODELS:
                hrep["base"][model] = panel.mape(panel.member(model))
            levels: dict[str, np.ndarray] = {}
            for name, params in ESTIMATORS.items():
                params = dict(params)
                params["weekday_factors"] = factors
                level = levels_for(pl, tab, params)
                levels[name] = level
                hrep["levels"][name] = level_accuracy(level, tab["actual_mean"])
                hrep["corrected"][name] = {}
                for model in MODELS:
                    pred = panel.member(model)
                    row = {}
                    for g in GAMMAS:
                        out = LC.apply_level(pred, level, g)
                        row[str(g)] = panel.mape(out)
                    hrep["corrected"][name][model] = row
            wrep["horizons"][horizon] = hrep
            # console: level accuracy ranking + best gamma per estimator (main_equal)
            print(f"  {horizon}: n={len(tab['origins'])}  base main_equal="
                  f"{hrep['base']['main_equal_weights']:.4f}")
            rank = sorted(((v["mape"], k) for k, v in hrep["levels"].items()),
                          key=lambda kv: kv[0])
            print("    level MAPE (per-origin, %): " +
                  "  ".join(f"{k}={v:.2f}" for v, k in rank))
            me = hrep["corrected"]
            best = []
            for est, by_model in me.items():
                d = by_model["main_equal_weights"]
                base = hrep["base"]["main_equal_weights"]
                b = min(((v, g) for g, v in d.items()), key=lambda t: t[0])
                best.append((b[0] - base, est, b[1], b[0]))
            best.sort()
            print("    best gamma (main_equal): " + "  ".join(
                f"{est}:g={g}" for _, est, g, _ in best[:6]))
            print("    -> " + "  ".join(
                f"{est} g={g} MAPE={v:.3f} (d={dv:+.3f})"
                for dv, est, g, v in best[:6]))
        report["windows"][window] = wrep

    (OUT / "stage2_dev.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"\nsaved {OUT / 'stage2_dev.json'}")


if __name__ == "__main__":
    main()
