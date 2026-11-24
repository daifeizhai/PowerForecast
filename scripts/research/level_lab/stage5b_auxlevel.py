"""Round-3b: are the aux-layer members useful as level estimators?

Finding: panel members `aux_gpu_utilization` / `aux_cpu_utilization` / `aux_memory_utilization`
are NOT utilization forecasts -- their scale is kW (min 550, median 743, max 887), i.e. they are
power predictions from the auxiliary-augmented HDSF variants (same as `without_*_utilization`).
So "aux forecast of utilization" cannot be built from the current panels. What we CAN test is
using their window-mean (their implied level) as an alternative level target, alone or blended
with the v3 causal-history level.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "research"))
sys.path.insert(0, str(HERE))
import panel_tools as pt  # noqa: E402
import levelcorr as LC  # noqa: E402
import stage5_util as S5  # noqa: E402

OUT = S5.OUT
DEV = S5.DEV
WINDOWS = S5.WINDOWS
HORIZONS = S5.HORIZONS


def v3_levels(hist, origin_np, steps, horizon):
    """v3 causal-history level: scalar (24h) or per-piece array (3d)."""
    rule = S5.RULES[horizon]
    if rule["kind"] == "window":
        return LC.estimate_level(hist, steps, rule["params"])
    levels, piece_ids = LC.estimate_day_levels(hist, origin_np, steps, rule["params"])
    return levels, piece_ids


def piece_means(arr, piece_ids):
    out = np.full(arr.shape, np.nan)
    for pid in np.unique(piece_ids):
        m = piece_ids == pid
        v = arr[m]
        v = v[np.isfinite(v)]
        if v.size:
            out[m] = float(np.mean(v))
    return out


def evaluate(panel, frame, horizon, target_mode, aux_names, kappa=None):
    """Apply level correction where level target = mix(v3, aux-window-mean) and run aux blend.

    target_mode: 'v3' | 'aux' | 'mix_{25,50,75}' | 'ratio_clip'
    """
    pred = S5.equal3(panel)
    aux = S5.aux_mean(panel)
    origins_tz = pd.DatetimeIndex(panel.origins).tz_localize("UTC")
    idx = frame.index
    pos = idx.get_indexer(origins_tz, method="ffill")
    power = frame["total_power_kw"].to_numpy(np.float64)
    steps = panel.steps
    gamma = S5.RULES[horizon]["gamma"]
    O = pred.shape[0]
    out = pred.copy()
    for i, p in enumerate(pos):
        hist = power[max(0, p - 672):p]
        origin_np = origins_tz[i].to_datetime64()
        if horizon == "24h":
            L = v3_levels(hist, origin_np, steps, horizon)
            aux_mean = float(np.nanmean(np.stack(
                [panel.member(n)[i] for n in aux_names], axis=0)))
            if target_mode == "v3":
                L2 = L
            elif target_mode == "aux":
                L2 = aux_mean
            elif target_mode.startswith("mix"):
                k = int(target_mode[4:]) / 100.0
                L2 = (1.0 - k) * L + k * aux_mean
            elif target_mode == "ratio_clip":
                L2 = L * np.clip(aux_mean / L if np.isfinite(L) and L > 0 else 1.0, 0.85, 1.20)
            else:
                raise ValueError(target_mode)
            ref = np.nanmean(pred[i])
            if np.isfinite(ref) and ref > 0 and np.isfinite(L2):
                out[i] = pred[i] * (1.0 + gamma * (L2 / ref - 1.0))
        else:
            levels, piece_ids = v3_levels(hist, origin_np, steps, horizon)
            stack = []
            for n in aux_names:
                a = panel.member(n)[i]
                stack.append(piece_means(a, piece_ids))
            aux_piece = np.nanmean(np.stack(stack, axis=0), axis=0)
            if target_mode == "v3":
                tgt = levels
            elif target_mode == "aux":
                tgt = aux_piece
            elif target_mode.startswith("mix"):
                k = int(target_mode[4:]) / 100.0
                tgt = (1.0 - k) * levels + k * aux_piece
            elif target_mode == "ratio_clip":
                r = np.where((levels > 0) & np.isfinite(levels), aux_piece / levels, 1.0)
                tgt = levels * np.clip(r, 0.85, 1.20)
            else:
                raise ValueError(target_mode)
            row = out[i]
            for pid in np.unique(piece_ids):
                m = piece_ids == pid
                t = tgt[m]
                t = t[np.isfinite(t)]
                ref = np.nanmean(row[m])
                if t.size and np.isfinite(ref) and ref > 0:
                    row[m] = row[m] * (1.0 + gamma * (float(np.mean(t)) / ref - 1.0))
            out[i] = row
    out = np.clip(out, 0.0, None)
    return S5.blend(out, aux, S5.ALPHA[horizon])


def main() -> None:
    frame = pt.load_power_frame()
    report = {"note": "aux_* panel members are kW power predictions, not utilization forecasts",
              "windows": {}, "dev_summary": {}}
    for window in WINDOWS:
        report["windows"][window] = {}
        for horizon in HORIZONS:
            panel = pt.load_panel(window, horizon)
            aux_names = [n for n in S5.AUX_FIELDS.values() if n in panel.members]
            row = {"equal3": round(float(panel.mape(S5.equal3(panel))), 4)}
            base_pred = evaluate(panel, frame, horizon, "v3", aux_names)
            row["v3_base"] = round(float(panel.mape(base_pred)), 4)
            for mode, names, tag in (
                    ("aux", ["aux_gpu_utilization"], "aux_gpu_level"),
                    ("aux", aux_names, "aux_all_level"),
                    ("mix_25", aux_names, "mix25_level"),
                    ("mix_50", aux_names, "mix50_level"),
                    ("mix_75", aux_names, "mix75_level"),
                    ("ratio_clip", ["aux_gpu_utilization"], "aux_gpu_ratio"),
                    ("ratio_clip", aux_names, "aux_all_ratio")):
                cand = evaluate(panel, frame, horizon, mode, names)
                row[tag] = round(float(panel.mape(cand)), 4)
            report["windows"][window][horizon] = row

    print(f"{'h':5s} {'variant':16s} {'dev_mean':>9s} {'delta':>8s} {'worst':>8s} "
          f"{'wins':>5s} {'aug':>8s} {'aug_d':>8s}")
    for horizon in HORIZONS:
        rows = [report["windows"][w][horizon] for w in DEV]
        base_mean = float(np.mean([r["v3_base"] for r in rows]))
        base_aug = report["windows"]["august"][horizon]["v3_base"]
        print(f"{horizon:5s} {'v3_base':16s} {base_mean:9.4f} {0.0:+8.4f} {0.0:+8.4f} "
              f"{0:5d} {base_aug:8.4f} {0.0:+8.4f}")
        summary = {"v3_base": {"dev_mean": round(base_mean, 4), "august": round(base_aug, 4)}}
        tags = [k for k in rows[0] if k not in ("equal3", "v3_base")]
        for tag in tags:
            vals = [r[tag] for r in rows]
            ds = [r["v3_base"] - r[tag] for r in rows]
            mean_d = float(np.mean(ds))
            worst = float(min(ds))
            aug = report["windows"]["august"][horizon][tag]
            summary[tag] = {"dev_mean_mape": round(float(np.mean(vals)), 4),
                            "dev_mean_delta_vs_base": round(mean_d, 4),
                            "dev_worst_delta_vs_base": round(worst, 4),
                            "wins": int(sum(1 for d in ds if d > 0)),
                            "august": aug, "august_delta_vs_base": round(base_aug - aug, 4),
                            "dev_pass": bool(mean_d > 0 and worst >= -0.05)}
            print(f"{horizon:5s} {tag:16s} {summary[tag]['dev_mean_mape']:9.4f} {mean_d:+8.4f} "
                  f"{worst:+8.4f} {summary[tag]['wins']:5d} {aug:8.4f} "
                  f"{base_aug - aug:+8.4f}")
        report["dev_summary"][horizon] = summary
    (OUT / "stage5b_auxlevel.json").write_text(json.dumps(report, indent=1, default=float),
                                              encoding="utf-8")
    print("\nsaved", OUT / "stage5b_auxlevel.json")


if __name__ == "__main__":
    main()

