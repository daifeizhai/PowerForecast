"""Reproduce production HDSF offline and validate against frozen run 669de9.

Anchors:
  1. fit on the production validation week (2023-07-24 .. 2023-08-01, stride 1,
     members chronos2/tirex2 + hdsf_local) must recover the frozen weights and
     mix stored in results/runs/20261123T082136Z_669de9/deploy/model/model.json.
  2. applying those weights to the august panel members must reproduce the
     panel's hdsf / hdsf_foundation_only / hdsf_with_local / hdsf_global_weights
     / hdsf_equal_weights predictions and their official MAPE.

Usage: .venv\\Scripts\\python.exe scripts/research/fusion_lab/repro.py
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

import hdsf_core as H  # noqa: E402
from panel_tools import load_panel, load_power_frame  # noqa: E402

PROJECT = HERE.parents[2]
RUN = PROJECT / "results/runs/20261123T082136Z_669de9"
VALIDATION = PROJECT / "results/seren_member_fusion/20261124_validation/validation_members.npz"
OUT = PROJECT / "results/research/fusion_lab"
HORIZONS = {"15min": 1, "4h": 16, "24h": 96, "3d": 288}


def load_validation():
    """Rebuild the production validation batch from validation_members.npz.

    Schema of that file: ``<h>__origins`` datetime64, ``<h>__targets`` float64
    observed power labels, ``<h>__valid`` label mask, ``<h>__available`` target
    timestamps, ``<h>__predictions`` (O, H, 3) for [chronos2, tirex2, hdsf_local].
    """
    z = np.load(VALIDATION)
    out = {}
    for horizon in HORIZONS:
        actual = z[f"{horizon}__targets"].astype(np.float64)
        valid = z[f"{horizon}__valid"].astype(bool) & np.isfinite(actual)
        out[horizon] = dict(
            origins=z[f"{horizon}__origins"],
            targets=z[f"{horizon}__available"],
            valid=valid,
            actual=actual,
            predictions=z[f"{horizon}__predictions"].astype(np.float64),
        )
    return out


def official_mape(actual, prediction, valid, threshold=1.0):
    keep = valid & np.isfinite(actual) & (np.abs(actual) > threshold)
    return float(100.0 * np.mean(np.abs(actual[keep] - prediction[keep]) / np.abs(actual[keep])))


def frozen_states():
    model = json.loads((RUN / "deploy/model/model.json").read_text(encoding="utf-8"))
    return {h: model["hdsf_states"][h]["calibration"] for h in HORIZONS}


def main():
    frozen = frozen_states()
    val = load_validation()
    names = ["chronos2", "tirex2", "hdsf_local"]
    report = {}

    for horizon in HORIZONS:
        data = val[horizon]
        pred = data["predictions"]
        components = {"chronos2": pred[:, :, 0], "tirex2": pred[:, :, 1]}
        local = pred[:, :, 2]
        state = H.fit_hdsf(components, local, data["origins"], data["actual"], data["valid"])
        ref = frozen[horizon]
        ref_f = np.asarray(ref["foundation"], float)
        ref_b = np.asarray(ref["with_local"], float)
        ref_g = np.asarray(ref["global_weights"], float)
        diffs = {
            "foundation": float(np.abs(np.asarray(state["foundation"]) - ref_f).max()),
            "with_local": float(np.abs(np.asarray(state["with_local"]) - ref_b).max()),
            "global_weights": float(np.abs(np.asarray(state["global_weights"]) - ref_g).max()),
            "mix": float(abs(state["mix"] - float(ref["mix"]))),
            "cv_mape": float(abs(state["cv_mape"] - float(ref["cv_mape"]))),
            "cv_origins": int(state["cv_covered_origins"] - int(ref["cv_covered_origins"])),
        }
        if horizon == "15min":
            print("frozen 15min foundation", ref_f, "with_local", ref_b)
            print("repro  15min foundation", np.round(state["foundation"], 6),
                  "with_local", np.round(state["with_local"], 6))
        # validation member MAPEs for the record
        vm = {n: official_mape(data["actual"], pred[:, :, i], data["valid"])
              for i, n in enumerate(names)}
        vm["main_equal_weights"] = official_mape(
            data["actual"], components["chronos2"] / 2 + components["tirex2"] / 2, data["valid"])
        report[horizon] = dict(diffs=diffs, validation_mape=vm,
                               frozen_mix=float(ref["mix"]), repro_mix=state["mix"])
        print(f"[{horizon}] weight max-abs-diff {diffs} validation_mape "
              f"{ {k: round(v, 4) for k, v in vm.items()} }")

    # ---- August confirmation: apply reproduced state to panel members ----
    august = {}
    for horizon in HORIZONS:
        data = val[horizon]
        components = {"chronos2": data["predictions"][:, :, 0],
                      "tirex2": data["predictions"][:, :, 1]}
        local = data["predictions"][:, :, 2]
        state = H.fit_hdsf(components, local, data["origins"], data["actual"], data["valid"])
        panel = load_panel("august", horizon)
        members = {name: panel.member(name) for name in (
            "chronos2", "tirex2", "hdsf_local", "hdsf", "hdsf_foundation_only",
            "hdsf_with_local", "hdsf_global_weights", "hdsf_equal_weights",
            "main_equal_weights")}
        pred = H.predict_hdsf({"chronos2": members["chronos2"], "tirex2": members["tirex2"]},
                              members["hdsf_local"], state)
        rows = {}
        for name in ("hdsf", "hdsf_foundation_only", "hdsf_with_local",
                     "hdsf_global_weights", "hdsf_equal_weights", "main_equal_weights"):
            produced = {"main_equal_weights": pred["main_equal_weights"],
                        "hdsf_equal_weights": pred["hdsf_equal_weights"]}.get(
                            name, pred.get(name, pred["main_equal_weights"]))
            diff = float(np.nanmax(np.abs(produced - members[name])))
            rows[name] = dict(
                repro_mape=official_mape(panel.actual, produced, panel.valid),
                panel_mape=official_mape(panel.actual, members[name], panel.valid),
                max_abs_pred_diff=diff,
            )
        august[horizon] = rows
        print(f"[august {horizon}]")
        for name, row in rows.items():
            print(f"   {name:24s} repro={row['repro_mape']:.4f} panel={row['panel_mape']:.4f} "
                  f"maxdiff={row['max_abs_pred_diff']:.3e}")

    OUT.mkdir(parents=True, exist_ok=True)
    payload = dict(frozen_states={
        h: {k: (np.asarray(v).tolist() if isinstance(v, np.ndarray) else v)
            for k, v in frozen[h].items()} for h in HORIZONS},
        report=report, august=august)
    (OUT / "repro.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", OUT / "repro.json")


if __name__ == "__main__":
    main()
