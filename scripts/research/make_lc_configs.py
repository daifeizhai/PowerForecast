"""Generate long-context screening configs (goal round 3).

Question: does a 14-day (1344-point) history improve the *shape* of 24h/3d
forecasts versus the production 7-day (672-point) contract?  This is a purely
config-level experiment (no code change) used only for screening: evaluation
runs on a 4-hour origin grid (``evaluation_stride_points: 16``) while training
keeps the production stride 1, so the only changed variable is the history
length.  Baseline numbers are recomputed from the frozen panels on exactly the
same origin subset.

Usage:
    .venv\\Scripts\\python.exe scripts/research/make_lc_configs.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.utils import load_config  # noqa: E402

SOURCE = ROOT / "configs" / "research"
TARGET = SOURCE
OUTPUT_ROOT = "results/research/lc_runs"
CONTEXT = 1344


def build(window: int) -> dict:
    config = load_config(SOURCE / f"dev2_w{window}.yaml")
    config["context_points"] = CONTEXT
    config["output_root"] = OUTPUT_ROOT
    config["main"]["cpu_threads"] = 3
    config["batch_size"] = 8
    config["protocol"]["train_stride_points"] = 1
    config["protocol"]["evaluation_stride_points"] = 16
    config.pop("supplemental_training", None)
    return config


def main() -> int:
    for window in range(1, 6):
        config = build(window)
        path = TARGET / f"lc_w{window}.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
        print(f"wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
