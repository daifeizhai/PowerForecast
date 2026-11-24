"""Generate the v2 (equal3 + level correction + robust auxiliary) configs.

The base protocol is the canonical ``standard_acmetrace.yaml`` so a v2 run is
directly comparable with the frozen 20261123T082136Z_669de9 run.  Five rolling
development windows mirror ``configs/research/dev_w*.yaml`` so the new method
can be compared window by window against the stored HDSF baselines.
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
BASE = yaml.safe_load((ROOT / "configs/experiments/standard_acmetrace.yaml").read_text(encoding="utf-8"))


def v2_config(*, output_root: str, windows: bool) -> dict:
    config = copy.deepcopy(BASE)
    config["output_root"] = output_root
    config["main"]["fusion"] = "hdsf_equal"
    config["level_correction"] = {
        "enabled": True,
        "horizons": {
            # Selected on dev_w1..w5 only (2026-11-24 v3 grid, see
            # results/research/lead_probe/level_v3_select.json); August confirmed
            # once. Rule: max dev five-window mean gain subject to every dev window
            # improving by >= 0.05pp.
            "24h": {"kind": "window", "est": "blend", "w": 0.40, "gamma": 0.25},
            "3d": {"kind": "day", "method": "day_lw_regime", "gate": 0.15,
                   "clip": [0.82, 1.22], "gamma": 0.30},
        },
    }
    config.setdefault("auxiliary", {})["selection"] = {
        "mode": "fixed_alpha",
        "fields": "all_present_equal",
        "alpha": 0.25,
        "horizon_overrides": {"15min": 0.25, "4h": 0.25, "24h": 0.15, "3d": 0.20},
    }
    config["auxiliary"]["enabled"] = True
    config["supplemental_training"] = {
        "manifest": "data/processed/standard_inputs/seren_nodes_train_20261102/training_pool.json",
        "stride_points": 16,
        "min_coverage": 0.8,
    }
    if windows:
        config["protocol"]["evaluation_stride_points"] = 4
        # Keep the training anchor density identical to the frozen dev runs and
        # the final protocol (stride 1); only issuance cadence is coarser here.
        config["protocol"]["train_stride_points"] = 1
        # The frozen node pool manifest ends at the canonical train_end (07-24);
        # rolling windows end earlier, so pool training would see future weeks.
        config.pop("supplemental_training", None)
    return config


def rolling(config: dict, train_end: str, validation_end: str, test_end: str) -> dict:
    out = copy.deepcopy(config)
    out["protocol"].update(train_end=train_end, validation_end=validation_end, test_end=test_end)
    return out


WINDOWS = {
    "dev2_w1": ("2023-06-19T00:00:00Z", "2023-06-26T00:00:00Z", "2023-07-03T00:00:00Z"),
    "dev2_w2": ("2023-06-26T00:00:00Z", "2023-07-03T00:00:00Z", "2023-07-10T00:00:00Z"),
    "dev2_w3": ("2023-07-03T00:00:00Z", "2023-07-10T00:00:00Z", "2023-07-17T00:00:00Z"),
    "dev2_w4": ("2023-07-10T00:00:00Z", "2023-07-17T00:00:00Z", "2023-07-24T00:00:00Z"),
    "dev2_w5": ("2023-07-17T00:00:00Z", "2023-07-24T00:00:00Z", "2023-08-01T00:00:00Z"),
}


def main() -> None:
    research = ROOT / "configs/research"
    base = v2_config(output_root="results/research/dev2_runs", windows=True)
    for name, (train_end, validation_end, test_end) in WINDOWS.items():
        config = rolling(base, train_end, validation_end, test_end)
        (research / f"{name}.yaml").write_text(
            yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
    final = v2_config(output_root="results/runs", windows=False)
    final["protocol"]["evaluation_stride_points"] = 1
    final["protocol"]["train_stride_points"] = 1
    (ROOT / "configs/experiments/standard_acmetrace_v2.yaml").write_text(
        yaml.safe_dump(final, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    print("written", len(WINDOWS) + 1, "configs")


if __name__ == "__main__":
    main()
