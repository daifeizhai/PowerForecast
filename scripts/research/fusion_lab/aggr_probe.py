"""Optional upgrade probe (Lead decision only, NOT adopted): frozen level rule is the
acceptance-safe version; level-lab also dumped `pred_equal3_aggr` in corrected npz
(24h blend w=0.5 gamma=0.20; 3d day_lw_regime gamma=0.20).

This script quantifies both dev five windows and the (already frozen by level-lab)
august confirmation for the aggressive variant, with the same aux stacking order:
24h = level only (aux off), 3d = level then aux alpha=0.1.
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
CORR = ROOT / "results" / "research" / "level_lab" / "corrected"
AUX = ("cpu_utilization", "gpu_utilization", "memory_utilization")
DEV = ("dev_w1", "dev_w2", "dev_w3", "dev_w4", "dev_w5")
WINDOWS = DEV + ("august",)


def equal3(panel):
    return np.nanmean(np.stack([panel.member(n) for n in ("chronos2", "tirex2", "hdsf_local")],
                               axis=0), axis=0)


def aux_mean(panel):
    cols = [panel.member("aux_" + f) for f in AUX if ("aux_" + f) in panel.members]
    return np.nanmean(np.stack(cols, axis=0), axis=0) if cols else None


def main() -> None:
    report = {"variant": "aggr", "windows": {}}
    for horizon, alpha in (("24h", 0.0), ("3d", 0.1)):
        report["windows"][horizon] = {}
        for window in WINDOWS:
            panel = pt.load_panel(window, horizon)
            eq = equal3(panel)
            d = np.load(CORR / f"{window}_{horizon}.npz")
            aggr = np.array(d["pred_equal3_aggr"], np.float64)
            froz = np.array(d["pred_equal3_frozen"], np.float64)
            if alpha > 0:
                aux = aux_mean(panel)
                aggr = np.clip(aggr * (1.0 - alpha) + alpha * aux, 0.0, None)
            m_eq = float(panel.mape(eq))
            m_froz = float(panel.mape(froz))
            m_aggr = float(panel.mape(aggr))
            report["windows"][horizon][window] = {
                "equal3": round(m_eq, 4), "frozen": round(m_froz, 4),
                "aggr": round(m_aggr, 4),
                "d_aggr_vs_eq": round(m_aggr - m_eq, 4),
                "d_aggr_vs_frozen": round(m_aggr - m_froz, 4),
            }
    print(f"{'h':5s} {'window':9s} {'equal3':>7s} {'frozen':>7s} {'aggr':>7s} "
          f"{'d_vs_eq':>8s} {'d_vs_frozen':>11s}")
    for horizon in ("24h", "3d"):
        ds = []
        for window in WINDOWS:
            r = report["windows"][horizon][window]
            if window in DEV:
                ds.append(r["d_aggr_vs_eq"])
            print(f"{horizon:5s} {window:9s} {r['equal3']:7.4f} {r['frozen']:7.4f} "
                  f"{r['aggr']:7.4f} {r['d_aggr_vs_eq']:+8.4f} "
                  f"{r['d_aggr_vs_frozen']:+11.4f}")
        report["dev_summary_" + horizon] = {
            "mean_d_aggr_vs_eq": round(float(np.mean(ds)), 4),
            "worst_d_aggr_vs_eq": round(float(np.max(ds)), 4),
            "august_d_aggr_vs_frozen":
                report["windows"][horizon]["august"]["d_aggr_vs_frozen"],
        }
        print(f"       dev mean {report['dev_summary_' + horizon]['mean_d_aggr_vs_eq']:+} "
              f"worst {report['dev_summary_' + horizon]['worst_d_aggr_vs_eq']:+}")
    (OUT / "aggr_probe.json").write_text(json.dumps(report, indent=1, default=float),
                                        encoding="utf-8")
    print("\nsaved aggr_probe.json")


if __name__ == "__main__":
    main()
