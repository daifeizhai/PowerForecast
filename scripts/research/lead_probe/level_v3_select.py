"""Select level-correction rule variants on dev_w1..w5 only (August = diagnostic).

Uses the frozen dev/august panels (test windows, equal3 = mean(chronos2,tirex2,hdsf_local)),
the production ``src.prediction.level.correct`` and the production fixed-alpha auxiliary
stacking semantics (per-row mask fallback).  Selection rule mirrors the documented v2
acceptance: maximise dev five-window mean gain, reject any window with regression
> 0.05pp, then report (never select on) August once.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/research"))

import panel_tools as pt  # noqa: E402
from src.prediction.level import correct as correct_levels, resolve_params  # noqa: E402

load_power_frame = pt.load_power_frame

PANEL = ROOT / "results/research/panel"
DEV = ["dev_w1", "dev_w2", "dev_w3", "dev_w4", "dev_w5"]
PAIRS = (("24h", "window"), ("24h", "day"), ("3d", "day"))


def load_panel(window, horizon):
    z = np.load(PANEL / window / f"{horizon}.npz", allow_pickle=True)
    members = [str(m) for m in z["members"]]
    return {
        "origins": z["origins_ns"],
        "targets": z["targets_ns"],
        "valid": z["valid"].astype(bool),
        "actual": z["actual"].astype(np.float64),
        "pred": z["predictions"].astype(np.float64),
        "members": members,
    }


def mape(actual, pred, valid, threshold=1.0):
    mask = valid & np.isfinite(actual) & np.isfinite(pred) & (np.abs(actual) > threshold)
    if not mask.any():
        return float("nan")
    return float(100.0 * np.mean(np.abs(actual[mask] - pred[mask]) / np.abs(actual[mask])))


def histories(power, index_values, origins_ns):
    history = np.full((origins_ns.size, 672), np.nan)
    for row, origin in enumerate(origins_ns):
        pos = int(np.searchsorted(index_values, origin))
        lo = pos - 672
        if lo < 0:
            continue
        history[row] = power[lo:pos]
    return history


def stack_aux(base, aux_values, alpha):
    """Production fixed-alpha row semantics: mean of available fields, or passthrough."""
    out = base.copy()
    for row in range(base.shape[0]):
        values = aux_values[row][np.isfinite(aux_values[row])]
        if values.size == 0:
            continue
        out[row] = (1.0 - alpha) * base[row] + alpha * float(np.mean(values))
    return out


def evaluate(window, horizon, kind, params, alpha, frame, cache):
    data = cache[(window, horizon)]
    base = data["base"]
    key = (kind, json.dumps(params, sort_keys=True))
    if key not in data["levels"]:
        data["levels"][key] = correct_levels(
            data["history"], 672, data["targets"], data["base"], params)
    leveled = data["levels"][key]
    if alpha > 0:
        leveled = stack_aux(leveled, data["aux"], alpha)
    return mape(data["actual"], leveled, data["valid"])


def main():
    frame = load_power_frame()
    frame = frame.sort_index()
    index_values = frame.index.to_numpy("datetime64[ns]").astype(np.int64)
    power = frame["total_power_kw"].to_numpy(dtype=np.float64)
    cache = {}
    for window in DEV + ["august"]:
        for horizon in ("24h", "3d"):
            data = load_panel(window, horizon)
            members = data["members"]
            data["base"] = np.nanmean(np.stack([
                data["pred"][:, :, members.index(name)]
                for name in ("chronos2", "tirex2", "hdsf_local")
                if name in members
            ], axis=2), axis=2)
            aux_idx = [i for i, name in enumerate(members) if name.startswith("aux_")]
            data["aux"] = data["pred"][:, :, aux_idx] if aux_idx else np.full(data["base"].shape + (0,), np.nan)
            data["history"] = histories(power, index_values, data["origins"])
            data["levels"] = {}
            cache[(window, horizon)] = data

    candidates = []
    for horizon, kind in PAIRS:
        if kind == "window":
            est_grid = [{"est": "blend", "w": w} for w in (0.2, 0.3, 0.4, 0.5, 0.6)]
            gamma_grid = (0.15, 0.2, 0.25, 0.3, 0.35)
            alpha_grid = (0.0, 0.05, 0.1, 0.15)
            for est in est_grid:
                for gamma in gamma_grid:
                    for alpha in alpha_grid:
                        params = resolve_params({**est, "kind": "window", "gamma": gamma})
                        candidates.append((horizon, kind, est, gamma, alpha, params))
        else:  # 24h day variant / 3d day variants
            if horizon == "24h":
                method_grid = ({"method": "day_lw_regime", "gate": g} for g in (0.10, 0.15))
                gamma_grid = (0.1, 0.15, 0.2, 0.25)
                alpha_grid = (0.0, 0.05, 0.1)
            else:
                method_grid = ({"method": "day_lw_regime", "gate": g} for g in (0.05, 0.10, 0.15, 0.20))
                gamma_grid = (0.15, 0.2, 0.25, 0.3, 0.35)
                alpha_grid = (0.05, 0.1, 0.15, 0.2)
            for method in method_grid:
                for gamma in gamma_grid:
                    for alpha in alpha_grid:
                        params = resolve_params({**method, "kind": "day", "gamma": gamma})
                        candidates.append((horizon, kind, method, gamma, alpha, params))

    rows = []
    base_map = {}
    for window in DEV + ["august"]:
        for horizon in ("24h", "3d"):
            data = cache[(window, horizon)]
            base_map[(window, horizon)] = mape(data["actual"], data["base"], data["valid"])
    for horizon, kind, label, gamma, alpha, params in candidates:
        values = {w: evaluate(w, horizon, kind, params, alpha, frame=None, cache=cache) for w in DEV}
        deltas = [base_map[(w, horizon)] - values[w] for w in DEV]
        mean = float(np.mean(deltas))
        worst = float(np.min(deltas))
        august = evaluate("august", horizon, kind, params, alpha, frame=None, cache=cache)
        rows.append({
            "horizon": horizon, "kind": kind, "label": label, "gamma": gamma, "alpha": alpha,
            "dev_mean_delta": mean, "dev_worst_delta": worst,
            "dev_values": {w: values[w] for w in DEV},
            "august_mape": august,
            "august_delta": base_map[("august", horizon)] - august,
        })

    out = {
        "protocol": "select on dev_w1..w5 test panels, August diagnostic only",
        "base": {f"{w}/{h}": v for (w, h), v in base_map.items()},
        "candidates": rows,
    }
    path = ROOT / "results/research/lead_probe/level_v3_select.json"
    path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    for horizon in ("24h", "3d"):
        subset = [r for r in rows if r["horizon"] == horizon and r["dev_worst_delta"] >= -0.05]
        subset.sort(key=lambda r: r["dev_mean_delta"], reverse=True)
        print(f"===== {horizon} (dev worst >= -0.05), base dev=", [round(base_map[(w, horizon)], 4) for w in DEV])
        for r in subset[:12]:
            print("  mean=%+.4f worst=%+.4f gamma=%-4s alpha=%-4s %s %s august=%.4f (delta %+.4f)" % (
                r["dev_mean_delta"], r["dev_worst_delta"], r["gamma"], r["alpha"],
                r["kind"], r["label"], r["august_mape"], r["august_delta"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
