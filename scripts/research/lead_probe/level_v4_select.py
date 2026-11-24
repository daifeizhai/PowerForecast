"""Round-3 offline study: extra causal level estimators for 24h / 3d (dev-only selection).

Fast version: level arrays are computed once per (window, horizon, level-spec) and then reused
across gamma / alpha, so the whole grid runs in ~1-2 minutes.

Production v3 reference (dev five-window mean gain / worst window gain / August diagnostic):
24h: +0.1867 / +0.0798 / 6.1119 ; 3d: +0.6287 / +0.0694 / 6.3300.

New causal estimators (offline only; port to `src/prediction/level.py` only if they win on
dev_w1..w5 with worst >= -0.05pp):

* window/"clock": level = mean over target timestamps of the same-clock value from the last
  available week, optionally ratio-scaled and/or blended with the production window level.
* day/"blend": per-day-piece level = a * same-clock last-week mean + (1-a) * recent 1-day mean.
* day/"momentum": blend * (recent 24h / last 48h mean)^damp for day-over-day trend.
* day/"ratio_blend": blend rescaled by clipped recent/level ratio when |ratio-1| > gate.

Selection rule mirrors v2/v3: maximise dev five-window mean gain, reject any dev window that
regresses more than 0.05pp vs equal3; August is diagnostic only (never selected on).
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
WEEK = 672
DAY = 96
EPS = 1e-6


def load_panel(window, horizon):
    z = np.load(PANEL / window / f"{horizon}.npz", allow_pickle=True)
    return {
        "origins": z["origins_ns"],
        "targets": z["targets_ns"],
        "valid": z["valid"].astype(bool),
        "actual": z["actual"].astype(np.float64),
        "pred": z["predictions"].astype(np.float64),
        "members": [str(m) for m in z["members"]],
    }


def mape(actual, pred, valid, threshold=1.0):
    mask = valid & np.isfinite(actual) & np.isfinite(pred) & (np.abs(actual) > threshold)
    if not mask.any():
        return float("nan")
    return float(100.0 * np.mean(np.abs(actual[mask] - pred[mask]) / np.abs(actual[mask])))


def histories(power, index_values, origins_ns):
    out = np.full((origins_ns.size, WEEK), np.nan)
    for row, origin in enumerate(origins_ns):
        pos = int(np.searchsorted(index_values, origin))
        lo = pos - WEEK
        if lo >= 0:
            out[row] = power[lo:pos]
    return out


def finite_mean(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if values.size else float("nan")


def day_piece_layout(targets_row):
    days = np.asarray(targets_row, dtype="datetime64[ns]").astype("datetime64[D]")
    unique, inverse = np.unique(days, return_inverse=True)
    return inverse, [np.where(inverse == p)[0] for p in range(len(unique))]


def build_cache():
    frame = load_power_frame().sort_index()
    index_values = frame.index.to_numpy("datetime64[ns]").astype(np.int64)
    power = frame["total_power_kw"].to_numpy(dtype=np.float64)
    cache = {}
    for window in DEV + ["august"]:
        for horizon in ("24h", "3d"):
            data = load_panel(window, horizon)
            members = data["members"]
            data["base"] = np.nanmean(np.stack([
                data["pred"][:, :, members.index(name)]
                for name in ("chronos2", "tirex2", "hdsf_local") if name in members
            ], axis=2), axis=2)
            aux_idx = [i for i, name in enumerate(members) if name.startswith("aux_")]
            if aux_idx:
                aux = data["pred"][:, :, aux_idx]
                with np.errstate(invalid="ignore"):
                    data["auxmean"] = np.nanmean(aux, axis=2)
                    data["has_aux"] = np.isfinite(aux).any(axis=2)
            else:
                data["auxmean"] = np.full(data["base"].shape, np.nan)
                data["has_aux"] = np.zeros(data["base"].shape, dtype=bool)
            data["history"] = histories(power, index_values, data["origins"])
            data["maps"] = {}
            cache[(window, horizon)] = data
    return cache


def stack_aux_array(leveled, data, alpha):
    if alpha <= 0:
        return leveled
    out = leveled.copy()
    out[data["has_aux"]] = ((1.0 - alpha) * leveled[data["has_aux"]]
                            + alpha * data["auxmean"][data["has_aux"]])
    return out


def score(leveled, data):
    return mape(data["actual"], leveled, data["valid"])


# ---------------------------------------------------------------- window family
def window_clock_levels(history, targets, mode, blend, ratio_damp, clip=(0.82, 1.22)):
    batch, steps = targets.shape
    window = history[:, -WEEK:]
    offset = WEEK - steps
    clock = np.full(batch, np.nan)
    for row in range(batch):
        clock[row] = finite_mean(window[row, offset:offset + steps])
    last1 = np.nanmean(history[:, -DAY:], axis=1)
    last7 = np.nanmean(window, axis=1)
    prod = 0.4 * last1 + 0.6 * last7
    level = clock.copy()
    if mode == "ratio":
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.where(last7 > EPS, last1 / last7, np.nan)
        ratio = np.clip(ratio, *clip)
        level = clock * np.where(np.isfinite(ratio), ratio ** ratio_damp, 1.0)
    good = np.isfinite(prod) & np.isfinite(level)
    out = np.where(good, (1.0 - blend) * prod + blend * level,
                   np.where(np.isfinite(prod), prod, level))
    return out


def apply_single_levels(prediction, levels, gamma):
    mean = np.nanmean(prediction, axis=1)
    scale = np.ones(prediction.shape[0])
    ok = np.isfinite(levels) & np.isfinite(mean) & (mean > EPS)
    scale[ok] = 1.0 + gamma * (levels[ok] / mean[ok] - 1.0)
    return np.maximum(prediction * scale[:, None], 0.0)


# ---------------------------------------------------------------- day family
def day_levels_v4(history, targets, spec):
    batch, steps = targets.shape
    levels = np.full((batch, steps), np.nan)
    window = history[:, -WEEK:]
    last1 = np.nanmean(history[:, -DAY:], axis=1)
    last2 = np.nanmean(history[:, -2 * DAY:], axis=1)
    last7 = np.nanmean(window, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.clip(np.where(last7 > EPS, last1 / last7, np.nan), *spec["clip"])
        trend = np.clip(np.where(last2 > EPS, last1 / last2, np.nan), 0.9, 1.1)
    for row in range(batch):
        _, pieces = day_piece_layout(targets[row])
        for piece in pieces:
            seg = window[row, piece]
            finite = np.isfinite(seg)
            if int(finite.sum()) < max(1, int(np.ceil(0.6 * piece.size))):
                continue
            lastweek = float(np.mean(seg[finite]))
            blend = spec["blend"]
            if np.isfinite(last1[row]):
                level = blend * lastweek + (1.0 - blend) * last1[row]
            else:
                level = lastweek
            method = spec["method"]
            if method == "momentum":
                if spec["ratio"] and np.isfinite(trend[row]):
                    level *= trend[row] ** spec["damp"]
            elif method == "ratio_blend":
                if spec["ratio"] and np.isfinite(ratio[row]) and abs(ratio[row] - 1.0) > spec["gate"]:
                    level *= ratio[row] ** spec["damp"]
            elif method != "blend":
                raise ValueError(method)
            levels[row, piece] = level
    return levels


def apply_day_levels(prediction, levels, gamma, targets):
    out = prediction.copy()
    for row in range(out.shape[0]):
        _, pieces = day_piece_layout(targets[row])
        for piece in pieces:
            level = levels[row, piece[0]]
            if not np.isfinite(level):
                continue
            mean = finite_mean(out[row, piece])
            if not np.isfinite(mean) or mean <= EPS:
                continue
            out[row, piece] = out[row, piece] * (1.0 + gamma * (level / mean - 1.0))
    return np.maximum(out, 0.0)


def get_levels(data, horizon, spec):
    if spec["family"] == "prod":
        key = ("prod", json.dumps(spec["params"], sort_keys=True, default=str))
    elif spec["family"] == "clock":
        key = ("clock", spec["mode"], spec["blend"], spec["ratio_damp"])
    else:
        key = ("day", json.dumps(spec["params"], sort_keys=True, default=str))
    if key in data["maps"]:
        return data["maps"][key]
    if spec["family"] == "prod":
        levels = ("prod", spec["params"])
    elif spec["family"] == "clock":
        levels = ("clock", window_clock_levels(data["history"], data["targets"],
                                               spec["mode"], spec["blend"], spec["ratio_damp"]))
    else:
        levels = ("day", day_levels_v4(data["history"], data["targets"], spec["params"]))
    data["maps"][key] = levels
    return levels


def evaluate(data, horizon, spec):
    kind, levels = get_levels(data, horizon, spec)
    if kind == "prod":
        leveled = correct_levels(data["history"], WEEK, data["targets"], data["base"], levels)
    elif kind == "clock":
        leveled = apply_single_levels(data["base"], levels, spec["gamma"])
    else:
        leveled = apply_day_levels(data["base"], levels, spec["gamma"], data["targets"])
    return score(stack_aux_array(leveled, data, spec["alpha"]), data)


def main():
    cache = build_cache()
    base_map = {(w, h): score(cache[(w, h)]["base"], cache[(w, h)])
                for w in DEV + ["august"] for h in ("24h", "3d")}

    specs = [
        ("24h", {"family": "prod", "alpha": 0.15,
                 "params": resolve_params({"kind": "window", "est": "blend", "w": 0.4, "gamma": 0.25})}),
        ("3d", {"family": "prod", "alpha": 0.20,
                "params": resolve_params({"kind": "day", "method": "day_lw_regime",
                                          "gate": 0.15, "gamma": 0.30})}),
    ]
    for mode in ("clock", "ratio"):
        for blend in (0.0, 0.25, 0.5, 0.75, 1.0):
            for rd in (0.5, 1.0):
                for gamma in (0.1, 0.15, 0.2, 0.25, 0.3):
                    for alpha in (0.0, 0.1, 0.15, 0.2):
                        specs.append(("24h", {"family": "clock", "mode": mode, "blend": blend,
                                              "ratio_damp": rd, "gamma": gamma, "alpha": alpha}))
    for method in ("blend", "momentum", "ratio_blend"):
        for blend in (0.25, 0.5, 0.75):
            for ratio_on in (False, True):
                for gamma in (0.15, 0.2, 0.25, 0.3, 0.35):
                    for alpha in (0.05, 0.1, 0.15, 0.2, 0.25):
                        specs.append(("3d", {"family": "day", "gamma": gamma, "alpha": alpha,
                                             "params": {"method": method, "blend": blend,
                                                        "ratio": ratio_on, "gate": 0.15, "damp": 0.5,
                                                        "clip": (0.82, 1.22)}}))
    # Re-grid the *production* rule families under production-consistent per-cell auxiliary
    # semantics (the v3 selection used row-scalar aux stacking, which understates the gain).
    for w in (0.2, 0.3, 0.4, 0.5, 0.6):
        for gamma in (0.15, 0.2, 0.25, 0.3, 0.35):
            for alpha in (0.0, 0.05, 0.1, 0.15, 0.2, 0.25):
                specs.append(("24h", {"family": "prod", "alpha": alpha,
                                      "params": resolve_params({"kind": "window", "est": "blend",
                                                                "w": w, "gamma": gamma})}))
    for gate in (0.05, 0.1, 0.15, 0.2):
        for gamma in (0.2, 0.25, 0.3, 0.35, 0.4):
            for alpha in (0.1, 0.15, 0.2, 0.25, 0.3):
                specs.append(("3d", {"family": "prod", "alpha": alpha,
                                     "params": resolve_params({"kind": "day", "method": "day_lw_regime",
                                                               "gate": gate, "gamma": gamma})}))

    rows = []
    for horizon, spec in specs:
        values = {w: evaluate(cache[(w, horizon)], horizon, spec) for w in DEV}
        deltas = [base_map[(w, horizon)] - values[w] for w in DEV]
        august = evaluate(cache[("august", horizon)], horizon, spec)
        rows.append({
            "horizon": horizon,
            "label": spec["family"],
            "spec": spec,
            "dev_values": values,
            "dev_mean_delta": float(np.mean(deltas)),
            "dev_worst_delta": float(np.min(deltas)),
            "august_mape": august,
            "august_delta": base_map[("august", horizon)] - august,
        })

    out = {"protocol": "select on dev_w1..w5 test panels only; August diagnostic",
           "base": {f"{w}/{h}": v for (w, h), v in base_map.items()},
           "candidates": rows}
    path = ROOT / "results/research/lead_probe/level_v4_select.json"
    path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")

    for horizon in ("24h", "3d"):
        prod = [r for r in rows if r["horizon"] == horizon and r["label"] == "prod"][0]
        subset = [r for r in rows if r["horizon"] == horizon and r["label"] != "prod"]
        subset.sort(key=lambda r: r["dev_mean_delta"], reverse=True)
        print(f"===== {horizon}: base dev", [round(base_map[(w, horizon)], 4) for w in DEV])
        print("  prod-v3 mean=%+.4f worst=%+.4f august=%.4f" % (
            prod["dev_mean_delta"], prod["dev_worst_delta"], prod["august_mape"]))
        strict = [r for r in subset if r["dev_worst_delta"] >= -0.05]
        for r in strict[:8]:
            print("  PASS mean=%+.4f worst=%+.4f aug=%.4f %s" % (
                r["dev_mean_delta"], r["dev_worst_delta"], r["august_mape"],
                json.dumps(r["spec"], default=str)))
        for r in subset[:5]:
            print("  top  mean=%+.4f worst=%+.4f aug=%.4f %s" % (
                r["dev_mean_delta"], r["dev_worst_delta"], r["august_mape"],
                json.dumps(r["spec"], default=str)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
