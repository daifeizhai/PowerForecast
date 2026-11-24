"""Dev-window member MAPE table (all panels), delta vs hdsf_equal_weights.

Cheap screening of which panel members are systematically better/worse than the
robust equal baseline across the five dev windows; no fitting required.
Writes results/research/fusion_lab/member_table.json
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
DEV = ["dev_w1", "dev_w2", "dev_w3", "dev_w4", "dev_w5"]
ORDER = DEV + ["august"]
HORIZONS = ["15min", "4h", "24h", "3d"]


def main() -> None:
    out = {"windows": {}, "summary": {}}
    names: set[str] = set()
    for w in ORDER:
        for h in HORIZONS:
            try:
                p = load_panel(w, h)
            except FileNotFoundError:
                continue
            row = {m: float(p.mape(p.member(m))) for m in p.members}
            out["windows"].setdefault(w, {})[h] = row
            names |= set(row)
    for h in HORIZONS:
        per_member = {}
        for m in sorted(names):
            vals = []
            for w in DEV:
                r = out["windows"].get(w, {}).get(h, {}).get(m)
                if r is None:
                    vals = []
                    break
                vals.append(r)
            if not vals:
                continue
            aug = out["windows"].get("august", {}).get(h, {}).get(m)
            eq = out["windows"]["dev_w1"][h].get("hdsf_equal_weights")
            deltas = [v - out["windows"][w][h]["hdsf_equal_weights"]
                      for w, v in zip(DEV, vals)]
            per_member[m] = {
                "dev_mean": float(np.mean(vals)),
                "dev_delta_vs_equal_mean": float(np.mean(deltas)),
                "dev_delta_vs_equal_worst": float(np.max(deltas)),
                "dev_delta_by_window": dict(zip(DEV, deltas)),
                "august": aug,
                "august_delta_vs_equal": None if aug is None
                else float(aug - out["windows"]["august"][h]["hdsf_equal_weights"]),
            }
        out["summary"][h] = per_member
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "member_table.json").write_text(json.dumps(out, indent=1, ensure_ascii=False),
                                           encoding="utf-8")
    for h, members in out["summary"].items():
        print(f"\n== {h} ==")
        rows = sorted(members.items(), key=lambda kv: kv[1]["dev_mean"])
        for m, v in rows:
            d = v["dev_delta_vs_equal_mean"]
            worst = v["dev_delta_vs_equal_worst"]
            aug = v["august_delta_vs_equal"]
            augs = "  n/a" if aug is None else f"{aug:+.4f}"
            print(f"  {m:24s} dev={v['dev_mean']:8.4f} d_eq={d:+7.4f} "
                  f"worst={worst:+7.4f} aug_d={augs}")
    print("\nwrote", OUT / "member_table.json")


if __name__ == "__main__":
    main()
