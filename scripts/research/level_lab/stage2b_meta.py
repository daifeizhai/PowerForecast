"""Stage 2b: meta / gated level estimators on the dev windows.

Motivation (stage 2 + Lead probe5): no single history estimator wins in every
window, because the dev weeks contain regime steps: last7 lags on a falling
level (dev_w2/dev_w3), last1 is too noisy on calm weeks (dev_w1).  Two ideas:

1. *meta estimators*: median / trimmed mean across diverse estimators, which
   shrinks variance without committing to a single window length;
2. *gating*: only trust the long-window (last7-style) estimator while the recent
   level is, causally, consistent with it -- ``|last1/last7-1| <= thr`` -- and
   fall back to a short-window estimator or gamma=0 otherwise.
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
MODELS = ("main_equal_weights", "hdsf", "hdsf_equal_weights")


# --------------------------------------------------------------------------- #
# raw per-origin features (causal, newest obs = origin - 15min)
# --------------------------------------------------------------------------- #
def origin_features(pl: pd.DataFrame, tab: dict) -> dict[str, np.ndarray]:
    values = pl["total_power_kw"].to_numpy(np.float64)
    n = len(tab["origins"])
    feats = {k: np.full(n, np.nan) for k in
             ("l1", "l3", "l7", "med3", "med7", "ewma5", "trend05", "regime002",
              "regime005", "weekday_rel")}
    wd = np.zeros(n)
    for i, end in enumerate(tab["end_pos"]):
        if end <= 0:
            continue
        hist = values[max(0, end - LC.CONTEXT_POINTS):end]
        x = hist[np.isfinite(hist)]
        if x.size == 0:
            continue
        k = x.size // LC.DAY_SLOTS
        blocks = x[x.size - k * LC.DAY_SLOTS:].reshape(k, LC.DAY_SLOTS).mean(axis=1) if k else x
        feats["l1"][i] = float(np.mean(x[-LC.DAY_SLOTS:]))
        feats["l3"][i] = float(np.mean(x[-3 * LC.DAY_SLOTS:]))
        feats["l7"][i] = float(np.mean(x[-7 * LC.DAY_SLOTS:]))
        feats["med3"][i] = float(np.median(blocks[-3:])) if k else np.nan
        feats["med7"][i] = float(np.median(blocks[-7:])) if k else np.nan
        if len(blocks) >= 2:
            w = 0.5 ** (np.arange(len(blocks))[::-1] / 5.0)
            feats["ewma5"][i] = float(np.sum(blocks * w) / np.sum(w))
        l1, l7 = feats["l1"][i], feats["l7"][i]
        feats["trend05"][i] = l7 * (l1 / l7) ** 0.5 if l7 > 1e-6 else l1
        r = l1 / l7 if l7 > 1e-6 else 1.0
        feats["regime002"][i] = l7 * (1.0 + np.sign(r - 1) * max(abs(r - 1) - 0.02, 0.0))
        feats["regime005"][i] = l7 * (1.0 + np.sign(r - 1) * max(abs(r - 1) - 0.05, 0.0))
        # weekday composition of *this* origin's future window, mean(exp(f[dow]))
        dow = LC.horizon_dow(tab["origins"][i].to_datetime64(), tab["steps"])
        f = np.asarray(tab["factors"], np.float64)
        wd[i] = float(np.mean(np.exp(f[dow])))
        feats["weekday_rel"][i] = wd[i]
    feats["r17"] = feats["l1"] / feats["l7"]
    return feats


def meta_levels(feats: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Meta estimators + gated variants, all causal per origin."""
    l1, l3, l7 = feats["l1"], feats["l3"], feats["l7"]
    med3, med7 = feats["med3"], feats["med7"]
    e5, t05 = feats["ewma5"], feats["trend05"]
    reg2, reg5 = feats["regime002"], feats["regime005"]
    r = feats["r17"]
    stack = np.vstack([l1, l3, l7, med3, med7, e5, t05])
    out: dict[str, np.ndarray] = {}
    with np.errstate(invalid="ignore"):
        out["med_all"] = np.nanmedian(stack, axis=0)
        out["med_17"] = np.nanmedian(np.vstack([l1, l7]), axis=0)
        # trimmed mean of the 7 estimators (drop min + max per origin)
        s = np.sort(stack, axis=0)
        out["trim_all"] = np.nanmean(s[1:-1], axis=0)
        # gated: use last7 only while the recent level agrees with it
        for thr in (0.03, 0.05, 0.08):
            gate = np.isfinite(r) & (np.abs(r - 1.0) <= thr)
            lev = np.where(gate, l7, np.where(np.isfinite(l1), l1, l7))
            out[f"gate{int(thr*100):02d}_l7l1"] = lev
            # gamma-gate: keep last7 level but remember the gate (gamma=0 when shut)
            out[f"g7only_gate{int(thr*100):02d}"] = l7
        # regime estimators already contain the dead-band logic
        out["regime002"] = reg2
        out["regime005"] = reg5
        out["blend17_50"] = 0.5 * l1 + 0.5 * l7
    return out


def load_windows() -> dict[str, dict]:
    out = {}
    frame = pt.load_power_frame()
    pl = frame
    for window, train_end in S2.DEV_WINDOWS.items():
        factors = S2.window_factors(pl, train_end)
        out[window] = {"factors": factors, "train_end": train_end}
    return out


def main() -> None:
    frame = pt.load_power_frame()
    window_meta = load_windows()
    report: dict = {"windows": {}}
    # gate multipliers: name -> (threshold or None, base-level-name)
    GATED = {
        "g7only_gate03": (0.03, "l7"), "g7only_gate05": (0.05, "l7"),
        "g7only_gate08": (0.08, "l7"),
        "med7_gate05": (0.05, "med7"), "med7_gate08": (0.08, "med7"),
    }
    for window in S2.DEV_WINDOWS:
        factors = window_meta[window]["factors"]
        wrep = {"horizons": {}}
        print(f"\n=== {window} ===")
        for horizon in S2.HORIZONS:
            panel = pt.load_panel(window, horizon)
            tab = S2.build_origin_table(panel, frame)
            tab["factors"] = factors
            feats = origin_features(frame, tab)
            levels = meta_levels(feats)
            # gated variants: level = base when gate open, base still used but
            # gamma scaled by gate
            for name, (thr, base_name) in GATED.items():
                base = levels[base_name] if base_name in levels else feats[{"l7": "l7", "med7": "med7"}[base_name]]
                levels[name] = base
            hrep = {"base": {}, "level_mape": {}, "corrected": {}}
            for model in MODELS:
                hrep["base"][model] = panel.mape(panel.member(model))
            for name, lev in levels.items():
                m = np.isfinite(lev) & np.isfinite(tab["actual_mean"]) & (tab["actual_mean"] > 1.0)
                hrep["level_mape"][name] = float(100 * np.mean(
                    np.abs(lev[m] - tab["actual_mean"][m]) / tab["actual_mean"][m])) if m.any() else np.nan
                hrep["corrected"][name] = {}
                for model in MODELS:
                    pred = panel.member(model)
                    row = {}
                    for g in GAMMAS:
                        if name in GATED:
                            thr, _ = GATED[name]
                            gate = np.isfinite(feats["r17"]) & (np.abs(feats["r17"] - 1.0) <= thr)
                            eff_g = g * gate.astype(float)
                            out = LC.apply_level(pred, lev, 1.0, gamma_per_row=eff_g) \
                                if "gamma_per_row" in LC.apply_level.__code__.co_varnames \
                                else _apply_gated(pred, lev, eff_g)
                        else:
                            out = LC.apply_level(pred, lev, g)
                        row[str(g)] = panel.mape(out)
                    hrep["corrected"][name][model] = row
            wrep["horizons"][horizon] = hrep
            base = hrep["base"]["main_equal_weights"]
            best = []
            for name, by_model in hrep["corrected"].items():
                d = by_model["main_equal_weights"]
                b = max(((base - v, g) for g, v in d.items()))
                best.append((b[0], name, b[1]))
            best.sort(reverse=True)
            print(f"  {horizon}: base={base:.3f} best: " + "  ".join(
                f"{n} g={g} (+{dv:.2f})" for dv, n, g in best[:8]))
        report["windows"][window] = wrep
    (OUT / "stage2b_meta.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print("saved stage2b_meta.json")


def _apply_gated(pred: np.ndarray, level: np.ndarray, gamma_per_row: np.ndarray) -> np.ndarray:
    """Same as levelcorr.apply_level but with a per-row gamma."""
    pred = np.array(pred, float, copy=True)
    with np.errstate(invalid="ignore"):
        finite = np.isfinite(pred)
        cnt = finite.sum(axis=1)
        mean = np.where(cnt > 0, np.where(finite, pred, 0).sum(axis=1) / np.maximum(cnt, 1), np.nan)
    ok = np.isfinite(mean) & (mean > 1e-6) & np.isfinite(level) & np.isfinite(gamma_per_row)
    scale = np.ones(pred.shape[0])
    scale[ok] = 1.0 + gamma_per_row[ok] * (level[ok] / mean[ok] - 1.0)
    return np.maximum(pred * scale[:, None], 0.0)


if __name__ == "__main__":
    main()
