"""Verify the production level module reproduces the frozen offline rule.

Compares ``src.prediction.level.correct`` (production, contract-clean) against
the level-lab frozen corrected predictions on the August panel.  Members are the
production equal3 blend (chronos2, tirex2, hdsf_local).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "research"))

import panel_tools as pt  # noqa: E402
from src.prediction.level import correct, resolve_params  # noqa: E402

RULES = {
    "24h": {"kind": "window", "est": "blend", "w": 0.5, "gamma": 0.10},
    "3d": {"kind": "day", "method": "day_lw_regime", "gate": 0.10,
           "clip": [0.82, 1.22], "gamma": 0.15},
}
MEMBERS = ("chronos2", "tirex2", "hdsf_local")


def main() -> None:
    frame = pt.load_power_frame()
    report = {}
    for horizon, steps in (("24h", 96), ("3d", 288)):
        panel = pt.load_panel("august", horizon)
        equal3 = np.nanmean(np.stack([panel.member(name) for name in MEMBERS]), axis=0)
        frozen = np.load(ROOT / f"results/research/level_lab/corrected/august_{horizon}.npz")
        index = frame.index.to_numpy().astype("datetime64[ns]")
        offsets = np.searchsorted(index, panel.origins.astype("datetime64[ns]"))
        history = np.stack([frame.iloc[max(0, off - 672):off]["total_power_kw"].to_numpy(float)
                            for off in offsets])
        targets = np.asarray(panel.targets).astype("datetime64[ns]")
        params = resolve_params(RULES[horizon])
        mine = correct(history, 672, targets, equal3, params)
        theirs = np.asarray(frozen["pred_equal3_frozen"], dtype=np.float64)
        diff = np.abs(mine - theirs)
        base = panel.mape(equal3)
        report[horizon] = {
            "base_equal3_mape": base,
            "mine_mape": panel.mape(mine),
            "level_lab_frozen_mape": panel.mape(theirs),
            "max_abs_diff_kw": float(diff.max()),
            "max_rel_diff": float((diff / np.maximum(np.abs(theirs), 1.)).max()),
            "mean_abs_diff_kw": float(diff.mean()),
        }
        print(horizon, report[horizon])
    (ROOT / "results/research/lead_probe/level_port_check.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
