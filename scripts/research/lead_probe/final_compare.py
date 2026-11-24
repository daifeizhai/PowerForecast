"""Assemble the final A/B table: previous production vs v2 on dev windows and August.

Previous production = frozen run 20261123T082136Z_669de9 style (fitted HDSF main
fusion + validation-selected auxiliary alpha).  The five old dev runs use the same
method; the dev2 runs use the v2 config (hdsf_equal + fixed_alpha + frozen level).
August v2 numbers come from the production run when available, otherwise from the
offline final_combo.json (which ignores the node pool, i.e. a lower bound for the
production run).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
HORIZONS = ("15min", "4h", "24h", "3d")
OLD_DEV = {
    "dev_w1": "20261124T082633Z_4128d9",
    "dev_w2": "20261124T082633Z_a4428b",
    "dev_w3": "20261124T083003Z_6da488",
    "dev_w4": "20261124T083403Z_ec1b1d",
    "dev_w5": "20261124T083413Z_527884",
}
AUGUST_OLD = "20261123T082136Z_669de9"


def metrics(run_dir: Path) -> dict:
    table = pd.read_csv(run_dir / "metrics.csv")
    out = {}
    for _, row in table.iterrows():
        out[(row["horizon"], row["model"])] = float(row["MAPE"])
    return out


def window_of(run_dir: Path) -> str | None:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    end = manifest["config"]["protocol"]["train_end"]
    mapping = {
        "2023-06-19T00:00:00Z": "dev_w1",
        "2023-06-26T00:00:00Z": "dev_w2",
        "2023-07-03T00:00:00Z": "dev_w3",
        "2023-07-10T00:00:00Z": "dev_w4",
        "2023-07-17T00:00:00Z": "dev_w5",
    }
    return mapping.get(end)


def main() -> None:
    table = {}
    # previous production on the five dev windows
    for window, run_id in OLD_DEV.items():
        m = metrics(ROOT / "results/research/dev_runs" / run_id)
        table[(window, "old")] = {h: {"hdsf": m.get((h, "hdsf")),
                                     "main_equal": m.get((h, "main_equal_weights")),
                                     "final": m.get((h, "standard_power"))} for h in HORIZONS}
    # v2 dev2 windows
    for run_dir in sorted((ROOT / "results/research/dev2_runs").iterdir()):
        window = window_of(run_dir)
        if window is None or not (run_dir / "metrics.csv").is_file():
            continue
        m = metrics(run_dir)
        table[(window, "v2")] = {"run_id": run_dir.name,
                                 **{h: {"equal3": m.get((h, "hdsf_equal_weights")),
                                        "final": m.get((h, "standard_power")),
                                        "main_power": m.get((h, "main_power"))} for h in HORIZONS}}
    # August: previous production + offline v2
    m = metrics(ROOT / "results/runs" / AUGUST_OLD)
    table[("august", "old")] = {h: {"hdsf": m.get((h, "hdsf")),
                                    "main_equal": m.get((h, "main_equal_weights")),
                                    "final": m.get((h, "standard_power"))} for h in HORIZONS}
    combo = json.loads((ROOT / "results/research/fusion_lab/final_combo.json").read_text(encoding="utf-8"))
    table[("august", "offline_v2")] = {h: combo["windows"][h]["august"] for h in HORIZONS}
    # summary: old vs v2 means over dev windows
    summary = {}
    for h in HORIZONS:
        old = [table[(w, "old")][h]["final"] for w in OLD_DEV]
        new = [table[(w, "v2")][h]["final"] for w in OLD_DEV if (w, "v2") in table]
        summary[h] = {
            "old_dev_mean": sum(old) / len(old) if old else None,
            "v2_dev_mean": sum(new) / len(new) if new else None,
            "old_windows": old,
            "v2_windows": new,
        }
    out = {"table": {f"{k[0]}/{k[1]}": v for k, v in table.items()}, "summary": summary}
    target = ROOT / "results/research/lead_probe/final_compare.json"
    target.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
