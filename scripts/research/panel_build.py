"""Build the shared member panel from completed standardized runs.

The panel stores per (window, horizon) member predictions, labels and validity
masks so research workstreams can evaluate ideas offline without re-running the
foundation models. Sources:

* ``august`` -- the canonical native-stride test replay
  ``results/runs/20261123T082136Z_669de9`` (test window 2023-08-01 -> 08-09).
* ``dev_w1..dev_w5`` -- rolling one-hour-stride dev windows produced by
  ``configs/research/dev_w*.yaml`` under ``results/research/dev_runs``.

Usage:
    python scripts/research/panel_build.py --august 20261123T082136Z_669de9
    python scripts/research/panel_build.py --dev-all
    python scripts/research/panel_build.py --window august --run <run-id-or-path>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from panel_tools import HORIZONS, PANEL_ROOT, STEP

DEV_RUNS = Path("results/research/dev_runs")
DEV_CONFIGS = Path("configs/research")


def horizon_steps(config: dict, horizon: str) -> int:
    spec = config["horizons"][horizon]
    return int(spec["steps"] if isinstance(spec, dict) else spec)


def _dev_window_names() -> dict[str, str]:
    """Map test_end ISO string -> dev window name from configs/research/dev_w*.yaml."""
    names: dict[str, str] = {}
    for path in sorted(DEV_CONFIGS.glob("dev_w*.yaml")):
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        protocol = config["protocol"]
        names[pd.Timestamp(protocol["test_end"]).isoformat()] = path.stem
    return names


def load_run(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    config = manifest["config"]
    stride = int(config["protocol"].get("evaluation_stride_points", 1))
    frame = pd.read_parquet(run_dir / "predictions.parquet")
    out: dict[str, dict] = {}
    for horizon in [h for h in HORIZONS if h in config["horizons"]]:
        part = frame[frame["horizon"] == horizon].copy()
        if part.empty:
            continue
        steps = horizon_steps(config, horizon)
        models = sorted(part["model"].unique().tolist())
        # Stable origin grid (sorted unique issuance times).
        _, origins = pd.factorize(part["origin_timestamp"].sort_values().to_numpy(), sort=True)
        origins = np.asarray(origins)
        oi = pd.factorize(part["origin_timestamp"].to_numpy())[0]
        # Re-index against the sorted origin grid.
        order = np.argsort(origins.astype("datetime64[ns]").astype(np.int64))
        remap = np.empty_like(order)
        remap[order] = np.arange(len(order))
        oi = remap[oi]
        origins = origins[order]
        lead = part["lead"].to_numpy(np.int64) - 1
        if lead.min() < 0 or lead.max() >= steps:
            raise SystemExit(f"{run_dir.name}/{horizon}: lead out of range 1..{steps}")
        predictions = np.full((len(origins), steps, len(models)), np.nan, np.float32)
        midx = {m: i for i, m in enumerate(models)}
        for model in models:
            sel = (part["model"].to_numpy() == model)
            predictions[oi[sel], lead[sel], midx[model]] = part["predicted"].to_numpy(np.float64)[sel]
        actual = np.full((len(origins), steps), np.nan, np.float32)
        valid = np.zeros((len(origins), steps), bool)
        targets = np.zeros((len(origins), steps), np.int64)
        # Labels are model independent: take the first model's rows and verify
        # that every other member reports identical labels at the same cells.
        labels = part[["model", "actual", "valid_label", "timestamp"]].copy()
        labels["oi"] = oi
        labels["lead0"] = lead
        first = labels["model"].to_numpy() == models[0]
        rows = labels[first]
        actual[rows["oi"].to_numpy(), rows["lead0"].to_numpy()] = rows["actual"].to_numpy(np.float64)
        valid[rows["oi"].to_numpy(), rows["lead0"].to_numpy()] = (
            rows["valid_label"].to_numpy(bool) & np.isfinite(rows["actual"].to_numpy(np.float64)))
        targets[rows["oi"].to_numpy(), rows["lead0"].to_numpy()] = (
            rows["timestamp"].to_numpy("datetime64[ns]").astype(np.int64))
        for model in models[1:]:
            other = labels[labels["model"].to_numpy() == model]
            here = actual[other["oi"].to_numpy(), other["lead0"].to_numpy()]
            mine = other["actual"].to_numpy(np.float64)
            same = np.isclose(here, mine, rtol=1e-6, atol=1e-4, equal_nan=True).all()
            same_t = (targets[other["oi"].to_numpy(), other["lead0"].to_numpy()]
                      == other["timestamp"].to_numpy("datetime64[ns]").astype(np.int64)).all()
            if not (same and same_t):
                raise SystemExit(f"{run_dir.name}/{horizon}: label mismatch across members ({model})")
        out[horizon] = dict(
            origins=origins, targets=targets, valid=valid, actual=actual,
            predictions=predictions, members=models, steps=steps, stride=stride,
        )
    return {"run_dir": str(run_dir), "config": config, "manifest": manifest, "horizons": out}


def write_window(window: str, loaded: dict, root: Path = PANEL_ROOT) -> dict:
    target = root / window
    target.mkdir(parents=True, exist_ok=True)
    entry = dict(window=window, run_dir=loaded["run_dir"],
                 origins_by_horizon={}, horizon_steps={})
    for horizon, data in loaded["horizons"].items():
        np.savez_compressed(
            target / f"{horizon}.npz",
            origins_ns=data["origins"].astype("datetime64[ns]").astype(np.int64),
            targets_ns=data["targets"].astype(np.int64),
            valid=data["valid"],
            actual=data["actual"],
            predictions=data["predictions"],
            members=np.array(data["members"], dtype="<U40"),
            window=np.array(window),
            horizon=np.array(horizon),
        )
        entry["origins_by_horizon"][horizon] = int(len(data["origins"]))
        entry["horizon_steps"][horizon] = data["steps"]
        print(f"[panel] {window}/{horizon}: origins={len(data['origins'])} steps={data['steps']} "
              f"members={len(data['members'])}")
    protocol = loaded["config"]["protocol"]
    entry.update(
        stride=int(protocol.get("evaluation_stride_points", 1)),
        test_window=[str(protocol["validation_end"]), str(protocol["test_end"])],
        members=sorted({m for h in loaded["horizons"].values() for m in h["members"]}),
        config_main=loaded["config"].get("main", {}),
        auxiliary=loaded["config"].get("auxiliary", {}),
    )
    (target / "meta.json").write_text(json.dumps(entry, indent=1, ensure_ascii=False), encoding="utf-8")
    return entry


def _update_manifest(entries: list[dict], root: Path = PANEL_ROOT) -> None:
    path = root / "manifest.json"
    existing = json.loads(path.read_text(encoding="utf-8"))["windows"] if path.exists() else []
    by_window = {e["window"]: e for e in existing}
    for entry in entries:
        by_window[entry["window"]] = entry
    payload = dict(
        schema_version=1,
        built_at_utc=pd.Timestamp.now(tz="UTC").isoformat(),
        note=("Member predictions cached from completed standardized runs. "
              "Official MAPE: valid labels with |actual| > 1 kW, mean absolute percentage error. "
              "Prediction at (origin, lead) is available at origin; labels are the 15-minute "
              "cluster-IT power series."),
        windows=[by_window[w] for w in sorted(by_window)],
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the shared member panel")
    parser.add_argument("--window", help="window name (e.g. august, dev_w3)")
    parser.add_argument("--run", help="run id under results/runs or a directory path")
    parser.add_argument("--august", metavar="RUN_ID", help="build the canonical august window")
    parser.add_argument("--dev-all", action="store_true", help="build every dev window that finished")
    parser.add_argument("--root", default=str(PANEL_ROOT))
    args = parser.parse_args()
    root = Path(args.root)
    name_map = _dev_window_names()
    entries: list[dict] = []

    def _resolve(run: str) -> Path:
        candidate = Path(run)
        if not candidate.exists():
            candidate = Path("results/runs") / run
        if not (candidate / "manifest.json").exists():
            raise SystemExit(f"run not found: {run}")
        return candidate

    if args.august:
        run = _resolve(args.august)
        entries.append(write_window("august", load_run(run), root))
        _update_manifest(entries, root)
    if args.window and args.run:
        run = _resolve(args.run)
        entries.append(write_window(args.window, load_run(run), root))
        _update_manifest(entries, root)
    if args.dev_all:
        for run_dir in sorted(DEV_RUNS.iterdir()):
            if not (run_dir / "manifest.json").exists() or not (run_dir / "predictions.parquet").exists():
                continue
            manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
            if manifest.get("status") != "completed":
                continue
            test_end = pd.Timestamp(manifest["config"]["protocol"]["test_end"]).isoformat()
            window = name_map.get(test_end)
            if window is None:
                print(f"[panel] skip {run_dir.name}: unknown test_end {test_end}")
                continue
            entries.append(write_window(window, load_run(run_dir), root))
        _update_manifest(entries, root)


if __name__ == "__main__":
    main()
