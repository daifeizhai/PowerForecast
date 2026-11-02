"""Expanding temporal folds; each fold selects before its own test interval."""
from __future__ import annotations

import copy
from pathlib import Path

import pandas as pd

from src.data.contracts import ContractError
from src.forecasting.contracts import STEP, iso, timestamp
from src.forecasting.data import prepare_dataset, validate_output
from src.forecasting.pipeline import run_engineering, score_table
from src.utils import make_run_id, read_json, resolve_path, write_json


def fold_protocols(frame, end, *, initial_days=28, validation_days=7, test_days=14):
    if min(initial_days, validation_days, test_days) <= 0:
        raise ContractError("Temporal fold lengths must be positive")
    boundary = frame.index[0] + pd.Timedelta(days=initial_days+validation_days)
    end = min(timestamp(end), frame.index[-1]+STEP)
    folds = []
    while boundary < end:
        stop = min(boundary+pd.Timedelta(days=test_days), end)
        if stop-boundary < 3*pd.Timedelta(days=1): break
        folds.append({"train_end": iso(boundary-pd.Timedelta(days=validation_days)),
                      "validation_end": iso(boundary), "test_end": iso(stop)})
        boundary = stop
    return folds


def run_rolling(config, output="results/rolling"):
    frame, _, _, _ = prepare_dataset(config)
    root = validate_output(config, output)/make_run_id(); root.mkdir(parents=True, exist_ok=False)
    settings = config.get("rolling", {})
    folds = fold_protocols(frame, config["protocol"]["test_end"],
        initial_days=settings.get("initial_days", 28), validation_days=settings.get("validation_days", 7),
        test_days=settings.get("test_days", 14))
    write_json(root/"plan.json", {"folds": folds, "selection": "each fold validation only",
        "already_inspected_trace": True, "cross_center_generalization_tested": False,
        "contexts": settings.get("contexts", [96]), "tree_candidates": [config["tree_candidates"][0]],
        "foundation_enabled": False, "gpu_enabled": False})
    selected_predictions, selected_metrics = [], []
    for index, protocol in enumerate(folds):
        c = copy.deepcopy(config)
        c["protocol"].update(protocol); c["output_root"] = str(root/"fold_runs")
        c["contexts"] = settings.get("contexts", [96]); c["tree_candidates"] = c["tree_candidates"][:1]
        c["max_training_pairs"] = settings.get("max_training_pairs", 60000)
        c["foundation"]["enabled"] = False; c["skip_plots"] = True
        print(f"[temporal fold {index+1}/{len(folds)}] {protocol}", flush=True)
        path = run_engineering(c)
        bundle = read_json(path/"deploy/bundle.json")
        predictions = pd.read_parquet(path/"predictions.parquet")
        metrics = pd.read_csv(path/"metrics.csv")
        chosen = metrics[metrics.selected_on_validation].copy(); chosen["fold"] = index+1
        chosen["test_start"] = protocol["validation_end"]; chosen["test_end"] = protocol["test_end"]
        selected_metrics.append(chosen)
        for horizon, entry in bundle["selected"].items():
            p = predictions[(predictions.horizon == horizon)&(predictions.model == entry["model_id"])].copy()
            p["model"] = "validation_selected_policy"; p["fold"] = index+1
            selected_predictions.append(p)
        # Persistence supplies a causal reference on exactly the same origins.
        p = predictions[predictions.model.str.startswith("persistence_")].copy()
        p["model"] = "persistence"; p["fold"] = index+1; selected_predictions.append(p)
    if not selected_predictions: raise ContractError("No valid rolling folds")
    all_predictions = pd.concat(selected_predictions, ignore_index=True)
    all_predictions.to_parquet(root/"predictions.parquet", index=False)
    metrics = score_table(all_predictions, config["mape_threshold_kw"])
    metrics.to_csv(root/"metrics.csv", index=False)
    pd.concat(selected_metrics, ignore_index=True).to_csv(root/"fold_metrics.csv", index=False)
    write_json(root/"complete.json", {"folds": len(folds), "accuracy_metric": "MAPE",
        "overlapping_horizon_errors_are_not_independent": True})
    print(metrics.to_string(index=False)); print(f"Rolling results: {root}")
    return root
