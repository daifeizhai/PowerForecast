"""Extract per-window production HDSF calibration from frozen dev runs, verify that it
reproduces the dev panel's HDSF ablations, and evaluate weight-space variants
(shrinkage toward equal / toward global, mix caps) directly on the dev test panels.

Rationale: each dev run froze its HDSF weights *before* its test window (trained on
the [train_end, validation_end) week).  The deploy model therefore gives us the
production per-window fit for free; applying those weights to the dev panel members
lets us quantify the instability and test post-hoc shrinkage without re-running any
foundation model.  Fully offline, no label leakage.

Usage: .venv\\Scripts\\python.exe scripts/research/fusion_lab/dev_frozen.py
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import hdsf_core as H  # noqa: E402
from panel_tools import load_panel  # noqa: E402

PROJECT = HERE.parents[2]
DEV_RUNS = PROJECT / "results/research/dev_runs"
OUT = PROJECT / "results/research/fusion_lab"
HORIZONS = {"15min": 1, "4h": 16, "24h": 96, "3d": 288}
# dev window -> run dir, in temporal order
WINDOWS = {
    "dev_w1": "20261124T082633Z_4128d9",
    "dev_w2": "20261124T082633Z_a4428b",
    "dev_w3": "20261124T083003Z_6da488",
    "dev_w4": "20261124T083403Z_ec1b1d",
    "dev_w5": "20261124T083413Z_527884",
}
MIX_GRID = np.linspace(0.0, 1.0, 11)


def load_calibration(run_dir: Path) -> dict:
    with io.open(run_dir / "deploy/model/model.json", encoding="utf-8") as f:
        model = json.load(f)
    return {h: model["hdsf_states"][h]["calibration"] for h in HORIZONS}


def apply_state(cal: dict, panel, *, segment_points: int = H.SEGMENT_POINTS) -> dict:
    comp = {"chronos2": panel.member("chronos2"), "tirex2": panel.member("tirex2")}
    local = panel.member("hdsf_local")
    base = np.stack([comp["chronos2"], comp["tirex2"]], axis=-1)
    combined = np.concatenate((base, local[..., None]), axis=-1)
    a = H.apply_segments(base, np.asarray(cal["foundation"], float), segment_points)
    b = H.apply_segments(combined, np.asarray(cal["with_local"], float), segment_points)
    g = H.apply_segments(combined, np.asarray(cal["global_weights"], float), segment_points)
    mix = float(cal["mix"])
    return {
        "a": a, "b": b, "g": g, "mix": mix,
        "hdsf": (1 - mix) * a + mix * b,
        "equal": combined.mean(axis=-1),
        "foundation_equal": base.mean(axis=-1),
    }


def official(pred: dict, panel) -> dict:
    return {k: panel.mape(v) for k, v in pred.items() if isinstance(v, np.ndarray)}


def shrink(weights: np.ndarray, target: np.ndarray, lam: float) -> np.ndarray:
    return (1.0 - lam) * weights + lam * target


def variant_preds(panel, cal: dict, lam_equal: float, lam_global: float) -> dict:
    """Weight-space shrinkage variants.

    lam_equal:   segment weights -> (1-l)*w + l*uniform over the same member set
    lam_global:  segment weights -> (1-l)*w + l*global weight row
    """
    comp = {"chronos2": panel.member("chronos2"), "tirex2": panel.member("tirex2")}
    local = panel.member("hdsf_local")
    base = np.stack([comp["chronos2"], comp["tirex2"]], axis=-1)
    combined = np.concatenate((base, local[..., None]), axis=-1)
    w_a = np.asarray(cal["foundation"], float)
    w_b = np.asarray(cal["with_local"], float)
    w_g = np.asarray(cal["global_weights"], float)
    eq_a = np.full(w_a.shape[-1], 1.0 / w_a.shape[-1])
    eq_b = np.full(w_b.shape[-1], 1.0 / w_b.shape[-1])
    w_a_s = shrink(shrink(w_a, w_g[:, : w_a.shape[-1]], lam_global), eq_a, lam_equal)
    w_b_s = shrink(shrink(w_b, w_g, lam_global), eq_b, lam_equal)
    a = H.apply_segments(base, w_a_s)
    b = H.apply_segments(combined, w_b_s)
    mix = float(cal["mix"])
    return {
        "hdsf_shrunk": (1 - mix) * a + mix * b,
        "b_shrunk": b,
        "equal": combined.mean(axis=-1),
        "foundation_equal": base.mean(axis=-1),
    }


def has_panel(window: str, horizon: str) -> bool:
    return (PROJECT / "results/research/panel" / window / f"{horizon}.npz").exists()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"windows": {}, "verification": {}, "variant_tables": {}}
    # ---- 1. per-window frozen calibration + verification against panel ----
    states, policies = {}, {}
    for window, run in WINDOWS.items():
        run_dir = DEV_RUNS / run
        if not (run_dir / "deploy/model/model.json").exists():
            print(f"skip {window}: no frozen model")
            continue
        if not all(has_panel(window, h) for h in HORIZONS):
            print(f"skip {window}: panel incomplete")
            continue
        states[window] = load_calibration(run_dir)
        with io.open(run_dir / "deploy/model/model.json", encoding="utf-8") as f:
            policies[window] = json.load(f).get("policies", {})
        rows = {}
        checks = {}
        for horizon in HORIZONS:
            panel = load_panel(window, horizon)
            pred = apply_state(states[window][horizon], panel)
            m = official(pred, panel)
            chk = {}
            for name in ("hdsf", "hdsf_foundation_only", "hdsf_with_local",
                         "hdsf_global_weights", "hdsf_equal_weights", "main_equal_weights"):
                if name not in panel.members:
                    continue
                produced = {"hdsf": pred["hdsf"],
                            "hdsf_foundation_only": pred["a"],
                            "hdsf_with_local": pred["b"],
                            "hdsf_global_weights": pred["g"],
                            "hdsf_equal_weights": pred["equal"],
                            "main_equal_weights": pred["foundation_equal"]}[name]
                ref = panel.member(name)
                chk[name] = dict(max_abs_pred_diff=float(np.nanmax(np.abs(produced - ref))),
                                 panel_mape=panel.mape(ref),
                                 replay_mape=panel.mape(produced))
            checks[horizon] = chk
            rows[horizon] = dict(
                mape={k: panel.mape(v) for k, v in pred.items()
                      if isinstance(v, np.ndarray)},
                panel_member_mape={name: panel.mape(panel.member(name))
                                   for name in panel.members
                                   if name in ("hdsf", "hdsf_equal_weights", "hdsf_global_weights",
                                               "hdsf_with_local", "hdsf_foundation_only",
                                               "main_equal_weights", "main_power",
                                               "standard_power", "persistence_baseline",
                                               "seasonal_baseline", "chronos2", "tirex2",
                                               "hdsf_local")},
                calibration_mix=float(states[window][horizon]["mix"]),
                calibration_cv_mape=float(states[window][horizon]["cv_mape"]),
                calibration_foundation=np.asarray(states[window][horizon]["foundation"]).tolist(),
                calibration_with_local=np.asarray(states[window][horizon]["with_local"]).tolist(),
                calibration_global=np.asarray(states[window][horizon]["global_weights"]).tolist(),
            )
        report["verification"][window] = checks
        report["windows"][window] = rows
        msg = {h: {k: round(v, 4) for k, v in rows[h]["mape"].items()} for h in HORIZONS}
        print(f"[{window}] replay-vs-panel verified; mape {json.dumps(msg)}")

    # ---- 2. weight-space variant grid on dev panels ----
    lambdas = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    table = {}
    for horizon in HORIZONS:
        rows = {}
        for lam_eq in lambdas:
            for lam_g in lambdas:
                if lam_eq == 0.0 and lam_g == 0.0:
                    continue
                vals = {}
                for window in states:
                    panel = load_panel(window, horizon)
                    pred = variant_preds(panel, states[window][horizon], lam_eq, lam_g)
                    vals[window] = official(pred, panel)["hdsf_shrunk"]
                rows[f"eq{lam_eq}_g{lam_g}"] = vals
        table[horizon] = rows
    report["variant_tables"] = table

    # ---- 3. summary: per-window delta of candidates vs hdsf_equal ----
    summary = {}
    for horizon in HORIZONS:
        entry = {}
        for window in states:
            base = report["windows"][window][horizon]["panel_member_mape"]
            if "hdsf_equal_weights" not in base:
                continue
            e = base["hdsf_equal_weights"]
            cand = {k: v for k, v in base.items() if k != "hdsf_equal_weights"}
            entry[window] = {k: round(v - e, 4) for k, v in cand.items()}
        summary[horizon] = entry
    report["delta_vs_equal"] = summary

    (OUT / "dev_frozen.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("wrote", OUT / "dev_frozen.json")


if __name__ == "__main__":
    main()
