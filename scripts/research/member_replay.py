"""Replay saved model members on arbitrary (causal) origin windows.

Given a completed standardized run (with its frozen ``deploy`` bundle), this
script rebuilds member predictions for a requested period so fusion research can
recreate the production protocol offline:

* ``--window-file fit`` -- the run's own validation window
  ``[train_end, validation_end)``: the week HDSF/auxiliary weights are fitted on.
* ``--window-file hindcast`` -- a longer span ending at ``validation_end``
  (or ``--end``), e.g. the last N weeks before the test window.

Output schema mirrors the shared panel (``panel_tools.Panel``), one npz per
horizon:
    origins_ns, targets_ns, valid, actual, predictions, members, window, horizon

Members are the raw component forecasts stored in the bundle (foundation
models), plus the HDSF local LightGBM prediction (``hdsf_local``) and every
auxiliary field prediction (``aux_<field>``) recomputed at each origin.

Usage:
    python scripts/research/member_replay.py --run results/runs/20261123T082136Z_669de9 \
        --window august --kind fit
    python scripts/research/member_replay.py --run results/research/dev_runs/<id> \
        --window dev_w4 --kind hindcast --weeks 4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from panel_tools import CONTEXT_POINTS, HORIZONS, PANEL_ROOT, STEP  # noqa: E402
from src.prediction.contracts import HORIZONS as PREDICTION_HORIZONS  # noqa: E402
from src.prediction.method import PowerForecaster  # noqa: E402
from src.standardized.data import POWER, load_dataset  # noqa: E402
from src.standardized.model_bridge import model_input  # noqa: E402


def _origins(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, stride: int,
             steps: int, latency_minutes: int, context: int = CONTEXT_POINTS,
             min_history_fraction: float = 0.8) -> np.ndarray:
    """Origins whose labels are available by ``end`` (mirrors ``plan_origins``).

    Mirrors the production legality filter as well: enough usable history, the
    last available power slot within two hours, and (implicitly, because the
    window ends at ``end``) labels available before ``end``.  Without this the
    replayed batch trips ``PowerForecaster._validate`` when a data gap (for
    example the 2023-07-11/12 outage) leaves stale recent power.
    """
    grid = frame.index
    last_origin = end - steps * STEP - pd.Timedelta(minutes=latency_minutes)
    first = grid.get_indexer([start], method="bfill")[0]
    last = grid.get_indexer([last_origin], method="ffill")[0]
    if last < first:
        return np.array([], dtype="datetime64[ns]")
    positions = np.arange(first, last + 1, stride)
    good = []
    minimum = max(2, int(context * min_history_fraction))
    for origin in grid[positions]:
        idx = pd.date_range(origin - context * STEP, periods=context, freq=STEP)
        past = frame.reindex(idx)
        usable = past[POWER].notna() & (past[POWER + "__available_at"] <= origin)
        if usable.sum() < minimum:
            continue
        last_slot = idx[usable.to_numpy()][-1]
        if origin - last_slot > pd.Timedelta(hours=2):
            continue
        good.append(origin)
    return pd.DatetimeIndex(good).to_numpy("datetime64[ns]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay saved members on a causal window")
    parser.add_argument("--run", required=True, help="run id under results/runs or directory path")
    parser.add_argument("--window", required=True, help="panel window name (august, dev_w4, ...)")
    parser.add_argument("--kind", default="fit", choices=["fit", "hindcast"])
    parser.add_argument("--weeks", type=int, default=1, help="hindcast length in weeks before end")
    parser.add_argument("--end", help="override end timestamp (ISO); default validation_end")
    parser.add_argument("--stride", type=int, default=4, help="origin stride in 15-minute points")
    parser.add_argument("--root", default=str(PANEL_ROOT))
    args = parser.parse_args()

    run_dir = Path(args.run)
    if not run_dir.exists():
        run_dir = Path("results/runs") / args.run
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    config = manifest["config"]
    protocol = config["protocol"]
    frame, meta, _, _ = load_dataset(config)
    latency = int(protocol.get("latency_minutes", 15))
    deploy = run_dir / "deploy"
    model_dir = deploy / "model" if (deploy / "model" / "model.json").is_file() else deploy
    forecaster = PowerForecaster.load(str(model_dir))

    def _naive(value):
        stamp = pd.Timestamp(value)
        return stamp.tz_convert(None) if stamp.tz is not None else stamp

    end = _naive(args.end if args.end else protocol["validation_end"])
    start = _naive(protocol["train_end"])
    if args.kind == "hindcast":
        start = end - pd.Timedelta(weeks=args.weeks)
    if start < frame.index[0] + CONTEXT_POINTS * STEP:
        start = frame.index[0] + CONTEXT_POINTS * STEP
        print(f"[replay] start clamped to {start}")

    print(f"[replay] {run_dir.name} window={args.window} kind={args.kind} "
          f"start={start} end={end} stride={args.stride}")
    target_dir = Path(args.root) / args.window
    target_dir.mkdir(parents=True, exist_ok=True)
    horizon_meta: dict[str, dict] = {}
    for horizon in HORIZONS:
        steps = PREDICTION_HORIZONS[horizon]
        origins = _origins(frame, start, end, args.stride, steps, latency,
                           context=int(config.get("context_points", CONTEXT_POINTS)),
                           min_history_fraction=float(protocol.get("min_history_fraction", 0.8)))
        if len(origins) == 0:
            print(f"[replay] {horizon}: no origins, skipped")
            continue
        origins_ns = origins.astype(np.int64)
        inputs = model_input(frame, meta, origins_ns, config)
        output = forecaster.predict(inputs, diagnostics=True, ablations=False)
        forecast = output.forecasts[horizon]
        comps = dict(forecast.components)
        names = [n for n in ("chronos2", "tirex2") if n in comps]
        stack = [comps[n] for n in names]
        stack_names = list(names)
        # Local HDSF LightGBM member (trained <= train_end, safe for any later origin).
        states = getattr(forecaster, "_hdsf", None)
        if states and horizon in states:
            _, local = states[horizon]
            local_prediction = forecaster._run(local, inputs, steps)
            stack.append(local_prediction)
            stack_names.append("hdsf_local")
        for name in sorted(comps):
            if name.startswith("aux_"):
                stack.append(comps[name])
                stack_names.append(name)
        predictions = np.stack(stack, axis=-1).astype(np.float32)
        actual = np.full((len(origins), steps), np.nan, np.float32)
        valid = np.zeros((len(origins), steps), bool)
        targets = np.zeros((len(origins), steps), np.int64)
        origin_index = frame.index.get_indexer(origins)
        for i, position in enumerate(origin_index):
            rows = frame.iloc[position:position + steps]
            values = rows[POWER].to_numpy(np.float64)
            keep = np.isfinite(values)
            actual[i, keep] = values[keep]
            valid[i, keep] = True
            targets[i] = rows.index.to_numpy("datetime64[ns]").astype(np.int64)
        np.savez_compressed(
            target_dir / f"{args.kind}_{horizon}.npz",
            origins_ns=origins_ns,
            targets_ns=targets,
            valid=valid,
            actual=actual,
            predictions=predictions,
            members=np.array(stack_names, dtype="<U40"),
            window=np.array(args.window),
            horizon=np.array(horizon),
        )
        horizon_meta[horizon] = dict(origins=int(len(origins)), steps=int(steps),
                                     members=stack_names)
        print(f"[replay] {args.window}/{args.kind}_{horizon}: origins={len(origins)} members={stack_names}")
    meta_path = target_dir / f"{args.kind}_meta.json"
    meta_path.write_text(json.dumps(dict(run_dir=str(run_dir), kind=args.kind,
                                         start=str(start), end=str(end), stride=args.stride,
                                         horizons=horizon_meta), indent=1, ensure_ascii=False),
                         encoding="utf-8")


if __name__ == "__main__":
    main()
