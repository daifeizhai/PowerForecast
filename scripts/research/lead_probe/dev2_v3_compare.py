"""Compare the v3 dev2 five-window production runs against the offline selection.

Reads every completed run under ``results/research/dev2_runs`` (test_end maps a run
to dev_w1..w5), extracts ``standard_power`` test MAPE and the level/aux diagnostics,
then prints/writes the dev five-window table next to the published v2 numbers and
the offline v3 candidate expectation (``level_v3_select.json``).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
DEV2_ROOT = ROOT / "results/research/dev2_runs"
OLD_ROOT = ROOT / "results/research/dev_runs"
CONFIG_DIR = ROOT / "configs/research"
PROBE = ROOT / "results/research/lead_probe/level_v3_select.json"
OUT = ROOT / "results/research/lead_probe/dev2_v3_compare.json"

WINDOWS = ["dev_w1", "dev_w2", "dev_w3", "dev_w4", "dev_w5"]
HORIZONS = ["15min", "4h", "24h", "3d"]


def window_end(name):
    config = yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    return str(config["protocol"]["test_end"])


def run_test_end(run_dir):
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    return str(manifest["config"]["protocol"]["test_end"])


def metrics(run_dir):
    table = pd.read_csv(run_dir / "metrics.csv")
    return {(row.horizon, row.model): float(row.MAPE) for row in table.itertuples()}


def latest_runs(root):
    found = {}
    targets = {name: window_end(name) for name in WINDOWS}
    for run_dir in sorted(root.glob("*")):
        if not (run_dir / "metrics.csv").is_file():
            continue
        try:
            end = run_test_end(run_dir)
        except Exception:
            continue
        for name, test_end in targets.items():
            if end == test_end:
                found[name] = run_dir
    return found


def main():
    new_runs = latest_runs(DEV2_ROOT)
    old_runs = latest_runs(OLD_ROOT)
    print("new runs:", {k: v.name for k, v in new_runs.items()})
    print("old runs:", {k: v.name for k, v in old_runs.items()})
    if len(new_runs) != len(WINDOWS):
        print("not all dev2 windows completed yet")
        return 1

    probe = json.loads(PROBE.read_text(encoding="utf-8"))
    expectation = {}
    for row in probe["candidates"]:
        if row["horizon"] == "24h" and row["kind"] == "window" \
                and abs(row["label"]["w"] - 0.4) < 1e-9 \
                and abs(row["gamma"] - 0.25) < 1e-9 and abs(row["alpha"] - 0.15) < 1e-9:
            expectation["24h"] = row["dev_values"]
        if row["horizon"] == "3d" and row["kind"] == "day" \
                and row["label"].get("gate") == 0.15 \
                and abs(row["gamma"] - 0.30) < 1e-9 and abs(row["alpha"] - 0.20) < 1e-9:
            expectation["3d"] = row["dev_values"]

    table = {h: {} for h in HORIZONS}
    for name in WINDOWS:
        new = metrics(new_runs[name])
        old = metrics(old_runs[name]) if name in old_runs else {}
        for h in HORIZONS:
            table[h][name] = {
                "v3_standard_power": new.get((h, "standard_power")),
                "v3_main_power_no_level": new.get((h, "main_power_no_level")),
                "v3_hdsf_equal_weights": new.get((h, "hdsf_equal_weights")),
                "v2_old_standard_power": old.get((h, "standard_power")),
                "offline_v3_expectation": (expectation.get(h) or {}).get(name),
            }

    summary = {}
    for h in HORIZONS:
        new_vals = [table[h][w]["v3_standard_power"] for w in WINDOWS]
        old_vals = [table[h][w]["v2_old_standard_power"] for w in WINDOWS]
        deltas = [o - n for o, n in zip(old_vals, new_vals) if o is not None and n is not None]
        summary[h] = {
            "v3_mean": (sum(new_vals) / len(new_vals)) if all(v is not None for v in new_vals) else None,
            "old_mean": (sum(old_vals) / len(old_vals)) if all(v is not None for v in old_vals) else None,
            "mean_delta_old_minus_v3": (sum(deltas) / len(deltas)) if deltas else None,
            "worst_window_delta": min(deltas) if deltas else None,
        }
    result = {"table": table, "summary": summary,
              "expectation": expectation}
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    for h in HORIZONS:
        print("==", h)
        for w in WINDOWS:
            row = table[h][w]
            print("  %s v3=%.4f (no_level=%.4f, equal3=%.4f) old=%.4f offline=%.4f" % (
                w, row["v3_standard_power"] or float("nan"),
                row["v3_main_power_no_level"] or float("nan"),
                row["v3_hdsf_equal_weights"] or float("nan"),
                row["v2_old_standard_power"] or float("nan"),
                row["offline_v3_expectation"] or float("nan")))
    return 0


def summary_vals(values):
    return [v for v in values if v is not None]


if __name__ == "__main__":
    sys.exit(main())

