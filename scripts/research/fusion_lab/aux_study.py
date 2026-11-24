"""Auxiliary-layer v2 study on research panels.

Semantics (verified from src/prediction/method.py:193-198 and
src/standardized/pipeline.py:182):
  main_power == without_all_auxiliary  (pre-aux main model prediction)
  aux_<field>                          (auxiliary tree direct prediction)
  hdsf / hdsf_equal_weights ...        (final = main blended with aux policy)
  without_<field>                      (main prediction with that aux dropped)

For a row whose available aux fields are the ones in ``fields``:
  final = main*(1-a) + a * sum_f w_f*aux_f ,  sum_f w_f = 1.

The goal: check whether validation-selected alpha/fields transfer to the test
window, and evaluate safer fixed priors (alpha cap, field subsets,
level-only vs shape-only use of the auxiliary signal).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "research"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from panel_tools import load_panel  # noqa: E402

OUT = ROOT / "results" / "research" / "fusion_lab"
AUX = ["gpu_utilization", "cpu_utilization", "memory_utilization"]
RUNS = {
    "dev_w1": ROOT / "results/research/dev_runs/20261124T082633Z_4128d9",
    "dev_w2": ROOT / "results/research/dev_runs/20261124T082633Z_a4428b",
    "dev_w3": ROOT / "results/research/dev_runs/20261124T083003Z_6da488",
    "dev_w4": ROOT / "results/research/dev_runs/20261124T083403Z_ec1b1d",
    "dev_w5": ROOT / "results/research/dev_runs/20261124T083413Z_527884",
    "august": ROOT / "results/runs/20261123T082136Z_669de9",
}
HORIZONS = ["15min", "4h", "24h", "3d"]


def blend(main, aux_preds, weights, alpha):
    """main*(1-a)+a*sum_f w_f aux_f, non-negative clip (same as fusion.blend)."""
    aux = np.zeros_like(main)
    for f, w in weights.items():
        if w:
            aux += w * aux_preds[f]
    out = main * (1.0 - alpha) + alpha * aux
    return np.maximum(out, 0.0)


def level_shape(main, aux_preds, weights, alpha, mode):
    """mode='level': keep main shape, move level towards aux (per origin).
    mode='shape': keep main level, move shape towards aux (per origin)."""
    aux = np.zeros_like(main)
    for f, w in weights.items():
        if w:
            aux += w * aux_preds[f]
    valid = np.isfinite(main) & np.isfinite(aux)
    m = main.copy()
    a = aux.copy()
    # per-origin mean over leads where both are finite
    wgt = valid.astype(np.float64)
    cnt = wgt.sum(axis=1, keepdims=True)
    cnt[cnt == 0] = 1.0
    m_mean = (np.where(valid, main, 0.0).sum(axis=1, keepdims=True)) / cnt
    a_mean = (np.where(valid, aux, 0.0).sum(axis=1, keepdims=True)) / cnt
    if mode == "level":
        # final = main + alpha*(aux - main) level shift only
        out = main + alpha * (a_mean - m_mean)
    else:  # shape
        out = main + alpha * ((aux - a_mean) - (main - m_mean))
    return np.maximum(np.where(valid, out, main), 0.0)


def policy_for_run(run: Path, horizon: str):
    model = json.loads((run / "deploy/model/model.json").read_text(encoding="utf-8"))
    pol = model.get("policies", {}).get(horizon, {})
    return pol


def selected_policy(pol, present_fields):
    """Pick the pattern whose field set == present_fields, else power_only."""
    key = "+".join(present_fields)
    if key in pol:
        return pol[key]
    return pol.get("power_only", {"fields": [], "field_weights": {}, "auxiliary_weight": 0.0})


def main() -> None:
    report = {"windows": {}, "strategies": {}, "policy_transfer": {}}
    for window, run in RUNS.items():
        if not (run / "deploy/model/model.json").exists():
            print(f"[skip] {window}: no deploy model")
            continue
        report["windows"][window] = {}
        for h in HORIZONS:
            panel_path = ROOT / "results/research/panel" / window / f"{h}.npz"
            if not panel_path.exists():
                print(f"[skip] {window} {h}: no panel")
                continue
            p = load_panel(window, h)
            main = p.member("without_all_auxiliary")
            assert np.allclose(main, p.member("main_power"), atol=1e-5), "main_power != without_all"
            present = [f for f in AUX if "aux_" + f in p.members]
            aux_preds = {f: p.member("aux_" + f) for f in present}
            pol = policy_for_run(run, h)
            sel = selected_policy(pol, present)
            base = p.mape(main)
            rows = {}

            # --- strategies ---
            strategies = {}
            # S1: production selected policy (reconstruct)
            if sel["fields"]:
                fw = {f: sel["field_weights"].get(f, 0.0) for f in present}
                strategies["prod_selected"] = blend(main, aux_preds, fw, sel["auxiliary_weight"])
            else:
                strategies["prod_selected"] = main
            # fixed priors
            fieldsets = {
                "gpu": {"gpu_utilization": 1.0},
                "gpu+cpu": {"gpu_utilization": 0.5, "cpu_utilization": 0.5},
                "all3": {f: 1.0 / 3.0 for f in present},
            }
            for fs_name, fw in fieldsets.items():
                if any(f not in aux_preds for f in fw):
                    continue
                total = sum(fw.values())
                fw = {f: v / total for f, v in fw.items()}
                for alpha in (0.1, 0.25, 0.5):
                    strategies[f"blend_{fs_name}_a{alpha}"] = blend(
                        main, aux_preds, fw, alpha
                    )
                for mode in ("level", "shape"):
                    for alpha in (0.25, 0.5):
                        strategies[f"{mode}_{fs_name}_a{alpha}"] = level_shape(
                            main, aux_preds, fw, alpha, mode
                        )

            # validation-selected policy values from the frozen model
            val_sel = sel.get("validation_MAPE", base)
            val_power = pol.get("power_only", {}).get("validation_MAPE", base)
            for name, pred in strategies.items():
                rows[name] = p.mape(pred)
            report["windows"][window][h] = {
                "power_only_test": base,
                "aux_fields": present,
                "selected": {"fields": sel["fields"], "alpha": sel["auxiliary_weight"],
                             "validation_MAPE": val_sel, "power_only_validation_MAPE": val_power},
                "test": rows,
            }
            # verify the replayed production policy against the final member
            # (standard_power = post-aux prediction; hdsf/main_power are pre-aux)
            if sel["fields"] and "standard_power" in p.members:
                fin = p.member("standard_power")
                diff = float(np.max(np.abs(strategies["prod_selected"] - fin)))
                report["windows"][window][h]["prod_repro_maxdiff"] = diff
                report["windows"][window][h]["prod_repro_mape_diff"] = (
                    p.mape(strategies["prod_selected"]) - p.mape(fin))
            print(f"{window} {h}: base={base:.4f} prod={rows['prod_selected']:.4f} "
                  f"({len(present)} aux fields)")
            for name in sorted(rows):
                print(f"    {name:26s} {rows[name]:.4f}  d={rows[name]-base:+.4f}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "aux_study.json").write_text(json.dumps(report, indent=1, ensure_ascii=False),
                                        encoding="utf-8")
    print("wrote", OUT / "aux_study.json")


if __name__ == "__main__":
    main()

