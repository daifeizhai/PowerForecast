"""Does the validation-selected auxiliary policy transfer to the test window?

Panel member semantics (established from src/prediction/method.py:193-198,
src/standardized/pipeline.py:182, and cross-checks on the panels):
  hdsf / main_power / without_all_auxiliary : pre-aux HDSF prediction
  standard_power                            : FINAL production prediction
                                              (pre-aux main blended with the
                                              calibrated aux policy)
  aux_<field>                               : auxiliary tree direct prediction
  without_<field>                           : main prediction when that field's
                                              policy is dropped (alpha -> 0)

So test delta = MAPE(standard_power) - MAPE(hdsf) is the realised aux gain,
validation delta = min validation_MAPE pattern - power_only validation_MAPE is
what calibration selected.  Comparing them across windows tells us whether the
aux layer's validation gains are real or noise.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "research"))
from panel_tools import load_panel  # noqa: E402

RUNS = {
    "dev_w1": ROOT / "results/research/dev_runs/20261124T082633Z_4128d9",
    "dev_w2": ROOT / "results/research/dev_runs/20261124T082633Z_a4428b",
    "dev_w3": ROOT / "results/research/dev_runs/20261124T083003Z_6da488",
    "dev_w4": ROOT / "results/research/dev_runs/20261124T083403Z_ec1b1d",
    "dev_w5": ROOT / "results/research/dev_runs/20261124T083413Z_527884",
    "august": ROOT / "results/runs/20261123T082136Z_669de9",
}
HORIZONS = ["15min", "4h", "24h", "3d"]
FIELDS = ["gpu_utilization", "cpu_utilization", "memory_utilization"]


def main() -> None:
    out = {"rows": [], "summary": {}}
    for window, run in RUNS.items():
        if not (run / "deploy/model/model.json").exists():
            continue
        model = json.loads((run / "deploy/model/model.json").read_text(encoding="utf-8"))
        for h in HORIZONS:
            panel_path = ROOT / "results/research/panel" / window / f"{h}.npz"
            if not panel_path.exists():
                continue
            p = load_panel(window, h)
            hd = p.mape(p.member("hdsf"))
            sp = p.mape(p.member("standard_power"))
            pol = model.get("policies", {}).get(h, {})
            base_val = pol.get("power_only", {}).get("validation_MAPE")
            best_val, best_pol = None, None
            for key, v in pol.items():
                vm = v.get("validation_MAPE")
                if vm is not None and (best_val is None or vm < best_val - 1e-12):
                    best_val, best_pol = vm, v
            per_field = {}
            for f in FIELDS:
                name = "without_" + f
                if name in p.members:
                    per_field[f] = p.mape(p.member(name)) - sp  # >0: dropping field helps
            row = {
                "window": window, "horizon": h,
                "hdsf_pre_aux": hd, "standard_power": sp, "test_delta": sp - hd,
                "val_power": base_val, "val_selected": best_val,
                "val_delta": (best_val - base_val) if best_val is not None else None,
                "selected_fields": (best_pol or {}).get("fields", []),
                "selected_alpha": (best_pol or {}).get("auxiliary_weight", 0.0),
                "drop_field_delta": per_field,
            }
            out["rows"].append(row)
            print(f"{window:8s} {h:6s} hdsf={hd:7.4f} final={sp:7.4f} "
                  f"d_test={sp-hd:+7.4f}  d_val={(best_val-base_val) if best_val is not None else 0:+7.4f} "
                  f"sel={row['selected_fields']} a={row['selected_alpha']}")

    # aggregate: test delta vs validation delta correlation
    rows = [r for r in out["rows"] if r["val_delta"] is not None]
    dv = np.array([r["val_delta"] for r in rows])
    dt = np.array([r["test_delta"] for r in rows])
    out["summary"] = {
        "n": len(rows),
        "mean_val_delta": float(dv.mean()),
        "mean_test_delta": float(dt.mean()),
        "corr": float(np.corrcoef(dv, dt)[0, 1]) if len(rows) > 2 else None,
        "test_delta_by_window": {
            w: {r["horizon"]: r["test_delta"] for r in rows if r["window"] == w}
            for w in dict.fromkeys(r["window"] for r in rows)
        },
        "mean_test_delta_by_window": {
            w: float(np.mean([r["test_delta"] for r in rows if r["window"] == w]))
            for w in dict.fromkeys(r["window"] for r in rows)
        },
        "mean_test_delta_by_horizon": {
            h: float(np.mean([r["test_delta"] for r in rows if r["horizon"] == h]))
            for h in HORIZONS
        },
    }
    print(json.dumps(out["summary"], indent=1))
    OUT = ROOT / "results" / "research" / "fusion_lab"
    (OUT / "aux_transfer.json").write_text(json.dumps(out, indent=1, ensure_ascii=False),
                                           encoding="utf-8")
    print("wrote", OUT / "aux_transfer.json")


if __name__ == "__main__":
    main()
