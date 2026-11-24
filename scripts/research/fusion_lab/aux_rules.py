"""Auxiliary-policy v2: stability of fixed rules across the five dev windows.

Reads results/research/fusion_lab/aux_study.json (per-window test MAPE for
many fixed blend/level/shape rules), aggregates the dev windows per horizon,
and reports each rule's mean delta vs pre-aux main, worst-window delta, and
august confirmation.  The decision uses dev only; august is printed last.

Writes results/research/fusion_lab/aux_rules.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUT = Path("results/research/fusion_lab")
DEV = ["dev_w1", "dev_w2", "dev_w3", "dev_w4", "dev_w5"]
ORDER = DEV + ["august"]
HORIZONS = ["15min", "4h", "24h", "3d"]
# a rule is "stable" when it never loses more than this on any dev window
STABLE_TOL = 0.02


def main() -> None:
    study = json.loads((OUT / "aux_study.json").read_text(encoding="utf-8"))
    report = {"per_horizon": {}, "summary": {}}
    for h in HORIZONS:
        rules = set()
        rows = {}
        for w in ORDER:
            row = study["windows"].get(w, {}).get(h)
            if not row:
                continue
            rows[w] = row
            rules |= set(row["test"])
        if not rows:
            continue
        cands = sorted(rules)
        table = {}
        skipped = []
        for r in cands:
            have = [w for w in DEV if w in rows and r in rows[w]["test"]]
            if len(have) != len(DEV):
                skipped.append(r)
                continue
            vals = {w: rows[w]["test"][r] for w in DEV}
            base = {w: rows[w]["power_only_test"] for w in DEV}
            deltas = {w: vals[w] - base[w] for w in DEV}
            aug = rows.get("august", {}).get("test", {}).get(r)
            table[r] = {
                "dev_mean": float(np.mean(list(vals.values()))),
                "dev_delta_mean": float(np.mean(list(deltas.values()))),
                "dev_delta_worst": float(np.max(list(deltas.values()))),
                "dev_delta_by_window": deltas,
                "august_delta": None if aug is None else float(aug - rows["august"]["power_only_test"]),
            }
        if skipped:
            print(f"[{h}] skipped rules missing from some dev window: {skipped}")
        # dev-only stable ranking: best mean among rules that never lose more
        # than STABLE_TOL on any dev window; fall back to no-aux (delta 0).
        stable = {k: v for k, v in table.items() if v["dev_delta_worst"] <= STABLE_TOL}
        best = min(stable.items(), key=lambda kv: kv[1]["dev_delta_mean"],
                   default=(None, {"dev_delta_mean": 0.0}))
        report["per_horizon"][h] = {
            "power_only_test": {w: rows[w]["power_only_test"] for w in DEV},
            "rules": table,
            "dev_stable_best": None if best[0] is None else best[0],
            "dev_stable_best_delta": best[1]["dev_delta_mean"],
            "prod_selected_delta_dev": table.get("prod_selected", {}),
        }
        print(f"\n== {h} ==  typical power_only dev MAPE "
              f"{np.mean([rows[w]['power_only_test'] for w in DEV]):.4f}")
        for r in ("prod_selected", best[0]):
            if r and r in table:
                v = table[r]
                print(f"  {'*' if r == best[0] else ' '} {r:24s} "
                      f"dev d={v['dev_delta_mean']:+7.4f} worst={v['dev_delta_worst']:+7.4f} "
                      f"aug d={v['august_delta']:+7.4f}" if v["august_delta"] is not None
                      else f"  {'*' if r == best[0] else ' '} {r:24s} "
                           f"dev d={v['dev_delta_mean']:+7.4f} worst={v['dev_delta_worst']:+7.4f}")
        # top-5 stable rules by dev mean
        top = sorted(stable.items(), key=lambda kv: kv[1]["dev_delta_mean"])[:5]
        for r, v in top:
            print(f"    stable {r:24s} dev d={v['dev_delta_mean']:+7.4f} "
                  f"worst={v['dev_delta_worst']:+7.4f}")
            print(f"             by window " +
                  " ".join(f"{w.replace('dev_w', 'w')}={v['dev_delta_by_window'][w]:+.3f}"
                           for w in DEV))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "aux_rules.json").write_text(json.dumps(report, indent=1, ensure_ascii=False),
                                        encoding="utf-8")
    print("\nwrote", OUT / "aux_rules.json")


if __name__ == "__main__":
    main()
