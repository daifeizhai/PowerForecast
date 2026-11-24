"""Auxiliary rules applied on top of the robust fusion candidate (equal weights).

The first aux study used the production pre-aux main (`without_all_auxiliary`,
i.e. HDSF).  This script re-runs the same fixed-rule grid with
main = `hdsf_equal_weights` (3-member equal blend) which is the simplest
robust fusion baseline, and checks whether aux still helps there.

Writes results/research/fusion_lab/aux_on_equal.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "research"))
from panel_tools import load_panel  # noqa: E402

OUT = ROOT / "results" / "research" / "fusion_lab"
AUX = ["gpu_utilization", "cpu_utilization", "memory_utilization"]
DEV = ["dev_w1", "dev_w2", "dev_w3", "dev_w4", "dev_w5"]
ORDER = DEV + ["august"]
HORIZONS = ["15min", "4h", "24h", "3d"]
MAINS = {"equal": "hdsf_equal_weights", "hdsf": "hdsf"}
STABLE_TOL = 0.02


def blend(main, aux_terms, alpha):
    out = main * (1.0 - alpha)
    for w, a in aux_terms:
        out += alpha * w * a
    return np.maximum(out, 0.0)


def level_shape(main, aux, alpha, mode):
    valid = np.isfinite(main) & np.isfinite(aux)
    wgt = valid.astype(np.float64)
    cnt = wgt.sum(axis=1, keepdims=True)
    cnt[cnt == 0] = 1.0
    m_mean = (np.where(valid, main, 0.0).sum(axis=1, keepdims=True)) / cnt
    a_mean = (np.where(valid, aux, 0.0).sum(axis=1, keepdims=True)) / cnt
    if mode == "level":
        out = main + alpha * (a_mean - m_mean)
    else:
        out = main + alpha * ((aux - a_mean) - (main - m_mean))
    return np.maximum(np.where(valid, out, main), 0.0)


def main() -> None:
    report = {"power_only": {}, "test": {}}
    for window in ORDER:
        for h in HORIZONS:
            try:
                p = load_panel(window, h)
            except FileNotFoundError:
                continue
            present = [f for f in AUX if "aux_" + f in p.members]
            for main_name, member in MAINS.items():
                if member not in p.members:
                    continue
                m = p.member(member)
                base = p.mape(m)
                report["power_only"][f"{window}|{h}|{main_name}"] = base
                if not present:
                    continue
                fieldsets = {
                    "all": [(1.0 / len(present), p.member("aux_" + f))
                            for f in present],
                }
                if "gpu_utilization" in present:
                    fieldsets["gpu"] = [(1.0, p.member("aux_gpu_utilization"))]
                if "cpu_utilization" in present and "gpu_utilization" in present:
                    fieldsets["gpu+cpu"] = [(0.5, p.member("aux_gpu_utilization")),
                                            (0.5, p.member("aux_cpu_utilization"))]
                for fs_name, terms in fieldsets.items():
                    aux = sum(w * a for w, a in terms)
                    for alpha in (0.1, 0.25, 0.5):
                        key = f"blend_{fs_name}_a{alpha}"
                        report["test"][f"{window}|{h}|{main_name}|{key}"] = p.mape(
                            blend(m, [(1.0, aux)], alpha))
                    for mode in ("level", "shape"):
                        for alpha in (0.25, 0.5):
                            key = f"{mode}_{fs_name}_a{alpha}"
                            report["test"][f"{window}|{h}|{main_name}|{key}"] = p.mape(
                                level_shape(m, aux, alpha, mode))
            print(f"{window} {h}: mains="
                  + ", ".join(f"{k}={report['power_only'].get(f'{window}|{h}|{k}', float('nan')):.4f}"
                              for k in MAINS))

    # aggregate dev results
    summary = {}
    for main_name in MAINS:
        for h in HORIZONS:
            rules: set[str] = set()
            for w in DEV:
                for k in report["test"]:
                    parts = k.split("|")
                    if parts[0] == w and parts[1] == h and parts[2] == main_name:
                        rules.add(parts[3])
            rows = {}
            for r in rules:
                vals, deltas, ok = {}, {}, True
                for w in DEV:
                    k = f"{w}|{h}|{main_name}|{r}"
                    base = report["power_only"].get(f"{w}|{h}|{main_name}")
                    if k not in report["test"] or base is None:
                        ok = False
                        break
                    vals[w] = report["test"][k]
                    deltas[w] = vals[w] - base
                if not ok:
                    continue
                aug = report["test"].get(f"august|{h}|{main_name}|{r}")
                aug_base = report["power_only"].get(f"august|{h}|{main_name}")
                rows[r] = {
                    "dev_mean": float(np.mean(list(vals.values()))),
                    "dev_delta_mean": float(np.mean(list(deltas.values()))),
                    "dev_delta_worst": float(np.max(list(deltas.values()))),
                    "dev_delta_by_window": deltas,
                    "august_delta": None if aug is None or aug_base is None
                    else float(aug - aug_base),
                }
            if not rows:
                continue
            stable = {k: v for k, v in rows.items() if v["dev_delta_worst"] <= STABLE_TOL}
            best = min(stable.items(), key=lambda kv: kv[1]["dev_delta_mean"],
                       default=(None, None))
            summary[f"{h}|{main_name}"] = {
                "rules": rows,
                "dev_stable_best": None if best[0] is None else best[0],
                "dev_stable_best_delta": None if best[1] is None
                else best[1]["dev_delta_mean"],
            }
    report["summary"] = summary
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "aux_on_equal.json").write_text(json.dumps(report, indent=1,
                                                      ensure_ascii=False), encoding="utf-8")
    for key, s in summary.items():
        h, main_name = key.split("|")
        b = s["dev_stable_best"]
        if b:
            v = s["rules"][b]
            print(f"{h:5s} main={main_name:6s} best={b:20s} "
                  f"dev d={v['dev_delta_mean']:+7.4f} worst={v['dev_delta_worst']:+7.4f} "
                  f"aug d={v['august_delta']:+.4f}" if v["august_delta"] is not None
                  else f"{h:5s} main={main_name:6s} best={b}")
    print("wrote", OUT / "aux_on_equal.json")


if __name__ == "__main__":
    main()
