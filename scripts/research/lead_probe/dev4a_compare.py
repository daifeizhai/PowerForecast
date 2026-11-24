"""Compare dev4a production runs (24h aux alpha .20, 3d gamma .35 / alpha .25) with dev2 v3.

Both sets ran the same five dev windows with the same protocol; the only difference is
the level-correction gamma and the fixed auxiliary alpha overrides.  The decision rule is
production dev mean improvement with no window regression beyond 0.05pp.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
NEW_ROOT = ROOT / "results/research/dev4a_runs"
OLD_ROOT = ROOT / "results/research/dev2_runs"
CONFIG_DIR = ROOT / "configs/research"
OUT = ROOT / "results/research/lead_probe/dev4a_compare.json"

WINDOWS = ["dev_w1", "dev_w2", "dev_w3", "dev_w4", "dev_w5"]
HORIZONS = ["15min", "4h", "24h", "3d"]


def window_end(name):
    config = yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    return str(config["protocol"]["test_end"])


def latest_runs(root):
    targets = {name: window_end(name) for name in WINDOWS}
    found = {}
    for run_dir in sorted(root.glob("*")):
        if not (run_dir / "metrics.csv").is_file():
            continue
        try:
            manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
            end = str(manifest["config"]["protocol"]["test_end"])
        except Exception:
            continue
        for name, test_end in targets.items():
            if end == test_end:
                found[name] = run_dir
    return found


def metrics(run_dir):
    table = pd.read_csv(run_dir / "metrics.csv")
    return {(row.horizon, row.model): float(row.MAPE) for row in table.itertuples()}


def main():
    new_runs = latest_runs(NEW_ROOT)
    old_runs = latest_runs(OLD_ROOT)
    print("dev4a runs:", {k: v.name for k, v in new_runs.items()})
    print("v3 baseline runs:", {k: v.name for k, v in old_runs.items()})
    if len(new_runs) != len(WINDOWS) or len(old_runs) != len(WINDOWS):
        print("runs not complete yet")
        return 1

    table = {h: {} for h in HORIZONS}
    for name in WINDOWS:
        new = metrics(new_runs[name])
        old = metrics(old_runs[name])
        for h in HORIZONS:
            table[h][name] = {
                "dev4a_standard_power": new.get((h, "standard_power")),
                "v3_standard_power": old.get((h, "standard_power")),
                "dev4a_main_power_no_level": new.get((h, "main_power_no_level")),
                "dev4a_hdsf_equal_weights": new.get((h, "hdsf_equal_weights")),
            }

    summary = {}
    for h in HORIZONS:
        new_vals = [table[h][w]["dev4a_standard_power"] for w in WINDOWS]
        old_vals = [table[h][w]["v3_standard_power"] for w in WINDOWS]
        deltas = [o - n for o, n in zip(old_vals, new_vals)]
        summary[h] = {
            "dev4a_mean": sum(new_vals) / len(new_vals),
            "v3_mean": sum(old_vals) / len(old_vals),
            "mean_improvement": sum(deltas) / len(deltas),
            "worst_window_improvement": min(deltas),
            "window_improvements": dict(zip(WINDOWS, deltas)),
        }
    OUT.write_text(json.dumps({"table": table, "summary": summary}, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    for h in HORIZONS:
        s = summary[h]
        print("== %-5s dev4a mean %.4f vs v3 %.4f  improve %+0.4f  worst %+0.4f" % (
            h, s["dev4a_mean"], s["v3_mean"], s["mean_improvement"], s["worst_window_improvement"]))
        for w in WINDOWS:
            print("   %s %.4f (v3 %.4f)" % (w, table[h][w]["dev4a_standard_power"],
                                            table[h][w]["v3_standard_power"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
