"""Final production-candidate combo table: equal3 main fusion + level (frozen, level-lab)
+ auxiliary fixed-alpha, per Lead 17:08/17:11 decisions.

- 15min: aux alpha=0.25 (fields all_present_equal, applied on equal3)
- 4h   : aux alpha=0.25
- 24h  : level only (frozen: window blend w=0.5 gamma=0.10); aux OFF
- 3d   : level frozen (day_lw_regime gate=0.10 gamma=0.15) then aux alpha=0.1

Level-corrected predictions come from level-lab's frozen dump
results/research/level_lab/corrected/<window>_<horizon>.npz (key pred_equal3_frozen),
so this script only applies the aux step and builds the comparison tables.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "research"))
import panel_tools as pt  # noqa: E402

OUT = ROOT / "results" / "research" / "fusion_lab"
OUT.mkdir(parents=True, exist_ok=True)
CORR = ROOT / "results" / "research" / "level_lab" / "corrected"
AUX = ("cpu_utilization", "gpu_utilization", "memory_utilization")
DEV = ("dev_w1", "dev_w2", "dev_w3", "dev_w4", "dev_w5")
WINDOWS = DEV + ("august",)
ALPHA = {"15min": 0.25, "4h": 0.25, "24h": 0.0, "3d": 0.1}


def equal3(panel):
    return np.nanmean(np.stack([panel.member(n) for n in ("chronos2", "tirex2", "hdsf_local")],
                               axis=0), axis=0)


def aux_mean(panel):
    cols = [panel.member("aux_" + f) for f in AUX if ("aux_" + f) in panel.members]
    return np.nanmean(np.stack(cols, axis=0), axis=0) if cols else None


def blend(main, aux, alpha):
    if aux is None or alpha <= 0:
        return main
    return np.clip(main * (1.0 - alpha) + alpha * aux, 0.0, None)


def main() -> None:
    report = {"config": {"main_fusion": "hdsf_equal", "aux": {"mode": "fixed_alpha",
              "fields": "all_present_equal", "alpha": ALPHA}}, "windows": {}, "verify_level": {}}
    for horizon in ("15min", "4h", "24h", "3d"):
        report["windows"][horizon] = {}
        for window in WINDOWS:
            panel = pt.load_panel(window, horizon)
            eq = equal3(panel)
            m_eq = float(panel.mape(eq))
            row = {"equal3": round(m_eq, 4)}
            if horizon in ("15min", "4h"):
                final = blend(eq, aux_mean(panel), ALPHA[horizon])
                src = "aux"
            else:
                d = np.load(CORR / f"{window}_{horizon}.npz")
                assert len(d["origins"]) == len(panel.origins), (window, horizon)
                froz = np.array(d["pred_equal3_frozen"], np.float64)
                m_lv = float(panel.mape(froz))
                report["verify_level"][f"{window}_{horizon}"] = round(m_lv, 4)
                if horizon == "24h":
                    final = froz
                else:
                    final = blend(froz, aux_mean(panel), ALPHA["3d"])
                row["level"] = round(m_lv, 4)
                src = horizon
            m_fin = float(panel.mape(final))
            row["final"] = round(m_fin, 4)
            row["d_eq"] = round(m_fin - m_eq, 4)
            for other, name in (("main_equal_weights", "main_equal"), ("hdsf", "hdsf"),
                                ("standard_power", "standard")):
                if other in panel.members:
                    row["d_" + name] = round(m_fin - float(panel.mape(panel.member(other))), 4)
            row["source"] = src
            report["windows"][horizon][window] = row
    # dev aggregates
    report["dev_summary"] = {}
    print(f"{'h':6s} {'window':9s} {'equal3':>7s} {'final':>7s} {'d_eq':>7s} "
          f"{'d_main':>7s} {'d_hdsf':>7s}")
    for horizon in ("15min", "4h", "24h", "3d"):
        rows = [report["windows"][horizon][w] for w in DEV]
        agg = {
            "mean_equal3": round(float(np.mean([r["equal3"] for r in rows])), 4),
            "mean_final": round(float(np.mean([r["final"] for r in rows])), 4),
            "mean_d_eq": round(float(np.mean([r["d_eq"] for r in rows])), 4),
            "worst_d_eq": round(float(np.max([r["d_eq"] for r in rows])), 4),
            "wins": int(sum(1 for r in rows if r["d_eq"] < 0)),
            "august": report["windows"][horizon]["august"],
        }
        report["dev_summary"][horizon] = agg
        for w in DEV:
            r = report["windows"][horizon][w]
            print(f"{horizon:6s} {w:9s} {r['equal3']:7.4f} {r['final']:7.4f} "
                  f"{r['d_eq']:+7.4f} {r.get('d_main_equal', float('nan')):+7.4f} "
                  f"{r.get('d_hdsf', float('nan')):+7.4f}")
        a = agg["august"]
        print(f"{horizon:6s} {'august':9s} {a['equal3']:7.4f} {a['final']:7.4f} "
              f"{a['d_eq']:+7.4f} {a.get('d_main_equal', float('nan')):+7.4f} "
              f"{a.get('d_hdsf', float('nan')):+7.4f}")
        print(f"       dev mean: eq={agg['mean_equal3']} final={agg['mean_final']} "
              f"d_eq={agg['mean_d_eq']:+} worst={agg['worst_d_eq']:+} wins={agg['wins']}/5")
        if horizon in ("24h", "3d"):
            bad = [(w, round(report["verify_level"][f"{w}_{horizon}"], 4)) for w in DEV]
            print(f"       level verify: {bad}")
    (OUT / "final_combo.json").write_text(json.dumps(report, indent=1, default=float),
                                          encoding="utf-8")
    lines = ["| horizon | window | equal3 | final | delta vs equal3 | delta vs main_equal "
             "| delta vs hdsf |", "|---|---|---|---|---|---|---|"]
    for horizon in ("15min", "4h", "24h", "3d"):
        for w in DEV + ("august",):
            r = report["windows"][horizon][w]
            lines.append(f"| {horizon} | {w} | {r['equal3']:.4f} | {r['final']:.4f} | "
                         f"{r['d_eq']:+.4f} | {r.get('d_main_equal', 0):+.4f} | "
                         f"{r.get('d_hdsf', 0):+.4f} |")
            if w == "august":
                lines.append("")
    (OUT / "final_combo_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nsaved final_combo.json / final_combo_table.md")


if __name__ == "__main__":
    main()
