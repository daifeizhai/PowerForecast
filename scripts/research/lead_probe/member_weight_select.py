"""Select fixed member weights for the hdsf_equal blend on dev windows only.

Equal weights over (chronos2, tirex2, hdsf_local) are the current production choice.
This probe asks whether a fixed simplex weight vector (one per horizon, selected on
dev_w1..w5 with the production level/aux stack applied) improves the dev mean without
a material worst-window regression.  August is diagnostic only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/research"))
sys.path.insert(0, str(ROOT))

from panel_tools import HORIZONS, load_panel, load_power_frame  # noqa: E402
from src.prediction import level as level_mod  # noqa: E402

WINDOWS = ["dev_w1", "dev_w2", "dev_w3", "dev_w4", "dev_w5"]
MEMBER_NAMES = ("chronos2", "tirex2", "hdsf_local")
OUT = ROOT / "results/research/lead_probe/member_weight_select.json"

LEVEL_V3 = {
    "24h": {"kind": "window", "est": "blend", "w": 0.40, "gamma": 0.25},
    "3d": {"kind": "day", "method": "day_lw_regime", "gate": 0.15,
           "clip": [0.82, 1.22], "gamma": 0.30},
}

ALPHA_V3 = {"15min": 0.25, "4h": 0.25, "24h": 0.15, "3d": 0.20}


def window_history(frame, origin, points=672):
    idx = frame.index.get_indexer([origin])[0]
    return frame.iloc[idx - points: idx]["total_power_kw"].to_numpy(dtype=float)


def main():
    frame = load_power_frame()
    grid = [(a / 20, b / 20) for a in range(21) for b in range(21)]
    grid = [(w1, w2) for w1, w2 in grid if w1 + w2 <= 1.0 + 1e-9]
    results = {}
    for horizon in HORIZONS:
        panels = {w: load_panel(w, horizon) for w in WINDOWS}
        panels["august"] = load_panel("august", horizon)
        members = {}
        equal = {}
        multipliers = {}
        for window, panel in panels.items():
            cols = [panel.predictions[:, :, panel.members.index(n)] for n in MEMBER_NAMES]
            member_stack = np.stack(cols, axis=2)
            members[window] = member_stack
            equal[window] = member_stack.mean(axis=2)
        params = LEVEL_V3.get(horizon)
        if params is not None:
            params = level_mod.resolve_params(params)
            for window, panel in panels.items():
                hist = np.stack([window_history(frame, origin) for origin in panel.origins])
                corrected = level_mod.correct(hist, 672, panel.targets, equal[window], params)
                multipliers[window] = np.where(equal[window] > 0, corrected / equal[window], 1.0)

        def evaluate(weight_vector):
            mapes = {}
            blended_map = {}
            for window, panel in panels.items():
                blend = np.einsum("ohm,m->oh", members[window], np.asarray(weight_vector))
                if window in multipliers:
                    blend = blend * multipliers[window]
                aux_names = [n for n in panel.members if n.startswith("aux_")]
                alpha = ALPHA_V3[horizon]
                if alpha > 0 and aux_names:
                    aux = panel.predictions[:, :, [panel.members.index(n) for n in aux_names]].mean(axis=2)
                    blend = (1.0 - alpha) * blend + alpha * aux
                blend = np.maximum(np.nan_to_num(blend, nan=0.0), 0.0)
                mapes[window] = panel.mape(blend)
                blended_map[window] = blend
            return mapes

        equal_mapes = evaluate((1 / 3, 1 / 3, 1 / 3))
        scored = []
        for w1, w2 in grid:
            weights = (w1, w2, 1.0 - w1 - w2)
            mapes = evaluate(weights)
            deltas = [equal_mapes[w] - mapes[w] for w in WINDOWS]
            scored.append({
                "weights": weights,
                "dev_mean_improve": float(np.mean(deltas)),
                "dev_worst_improve": float(min(deltas)),
                "dev_values": mapes,
                "august": mapes["august"],
                "august_improve": float(equal_mapes["august"] - mapes["august"]),
            })
        scored.sort(key=lambda row: row["dev_mean_improve"], reverse=True)
        results[horizon] = {
            "equal": {"dev_values": equal_mapes,
                      "dev_mean": float(np.mean([equal_mapes[w] for w in WINDOWS])),
                      "august": equal_mapes["august"]},
            "top": scored[:15],
        }
        print("==", horizon)
        print("  equal dev mean %.4f august %.4f" % (
            results[horizon]["equal"]["dev_mean"], results[horizon]["equal"]["august"]))
        for row in scored[:6]:
            print("   w=%.2f/%.2f/%.2f improve %+0.4f worst %+0.4f aug %+0.4f" % (
                *row["weights"], row["dev_mean_improve"], row["dev_worst_improve"],
                row["august_improve"]))
    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
