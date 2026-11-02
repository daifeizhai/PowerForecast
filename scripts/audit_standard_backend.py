"""Audit a completed standard run, real HTTP replay and relocated deployment."""
from __future__ import annotations

import argparse
import copy
import gc
import json
import threading
import urllib.request

import numpy as np
import pandas as pd

from src.forecasting.contracts import STEP, iso
from src.standardized.data import FEATURES, POWER
from src.standardized.runtime import ForecastRuntime, create_server
from src.standardized.pipeline import verify_bundle
from src.utils import make_run_id, read_json, resolve_path, sha256_file, write_json


def audit(run, *, exported=None, output="results/standard_backend_audit"):
    root = resolve_path(run)
    manifest = read_json(root / "manifest.json")
    assert manifest["status"] == "completed" and manifest["experiment_type"] == "standard_power"
    verify_bundle(root / "deploy")
    assert sha256_file(root / "deploy/bundle.json") == read_json(root / "frozen_before_test.json")["bundle_sha256"]
    p = pd.read_parquet(root / "predictions.parquet")
    metrics = pd.read_csv(root / "metrics.csv")
    maximum_metric_error = 0.
    for (horizon, model), part in p.groupby(["horizon", "model"]):
        saved = metrics[(metrics.horizon == horizon) & (metrics.model == model)].iloc[0]
        keep = part.valid_label & np.isfinite(part.actual) & (abs(part.actual) > float(saved.mape_threshold_kw))
        assert np.isfinite(part.predicted[keep]).all()
        computed = 100 * np.mean(abs(part.actual[keep] - part.predicted[keep]) / abs(part.actual[keep]))
        maximum_metric_error = max(maximum_metric_error, abs(computed - saved.MAPE))
        assert int(keep.sum()) == int(saved.mape_n)
    assert maximum_metric_error < 1e-12
    for horizon, part in p.groupby("horizon"):
        reference = part.loc[part.model == "main_power"].reset_index(drop=True)
        for _, candidate in part.groupby("model"):
            candidate = candidate.reset_index(drop=True)
            for column in ("origin_timestamp", "timestamp", "lead", "actual", "valid_label"):
                pd.testing.assert_series_equal(candidate[column], reference[column], check_names=False)
        no_aux = part.loc[part.model == "without_all_auxiliary"].reset_index(drop=True)
        np.testing.assert_array_equal(reference.predicted, no_aux.predicted)
    weights = pd.read_parquet(root / "effective_weights.parquet")
    np.testing.assert_allclose(weights[["main", *FEATURES]].sum(axis=1), 1)
    assert weights.main.min() >= .5 - 1e-12
    frame = pd.read_parquet(resolve_path(manifest["data_cache"]) / "frame.parquet")
    standard = p[p.model == "standard_power"]
    sets = [set(part.origin_timestamp) for _, part in standard.groupby("horizon")]
    common = sorted(set.intersection(*sets))
    origin = pd.Timestamp(common[len(common) // 2])
    context = manifest["config"]["context_points"]
    history = frame.loc[(frame.index >= origin - context * STEP) & (frame.index < origin)]
    observations = []
    for moment, row in history.iterrows():
        record = {"timestamp": iso(moment)}
        for field in (POWER, *FEATURES):
            record[field] = float(row[field]) if pd.notna(row[field]) else None
            record[field + "__available_at"] = iso(row[field + "__available_at"])
        observations.append(record)
    payload = {"issued_at": iso(origin), "horizons": list(manifest["config"]["horizons"]), "observations": observations}

    def compare(reply, model):
        error = 0.
        for horizon, result in reply["forecasts"].items():
            expected = p[(p.model == model) & (p.horizon == horizon) & (p.origin_timestamp == origin)].predicted.to_numpy()
            values = np.array([row[POWER] for row in result["points"]])
            np.testing.assert_allclose(values, expected, rtol=1e-5, atol=1e-4)
            error = max(error, float(np.max(abs(values - expected))))
        return error

    runtime = ForecastRuntime(root / "deploy")
    reply = runtime.forecast(payload)
    direct_error = compare(reply, "standard_power")
    power_only = copy.deepcopy(payload)
    for row in power_only["observations"]:
        for field in FEATURES:
            row.pop(field, None); row.pop(field + "__available_at", None)
    power_reply = runtime.forecast(power_only)
    power_error = compare(power_reply, "main_power")
    assert all(item["effective_weights"]["main"] == 1 for item in power_reply["forecasts"].values())
    poisoned = copy.deepcopy(payload)
    unavailable_count = 0
    for row in poisoned["observations"]:
        if pd.Timestamp(row[POWER + "__available_at"]).tz_localize(None) > origin:
            unavailable_count += 1
            row[POWER] = 1e9
            for field in FEATURES:
                row[field] = 100.
    assert unavailable_count > 0
    poisoned_reply = runtime.forecast(poisoned)
    poisoning_delta = max(abs(a[POWER] - b[POWER]) for horizon in reply["forecasts"]
                          for a, b in zip(reply["forecasts"][horizon]["points"], poisoned_reply["forecasts"][horizon]["points"]))
    assert poisoning_delta < 1e-7
    runtime.models.clear(); del runtime; gc.collect()
    server = create_server(root / "deploy", port=0)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}/v1/forecast",
            data=json.dumps(payload, allow_nan=False).encode("utf-8"), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=180) as response:
            http_reply = json.load(response)
        http_error = compare(http_reply, "standard_power")
    finally:
        server.shutdown(); server.server_close(); worker.join(timeout=5)
    del server, worker; gc.collect()
    moved_error = None
    if exported:
        moved = resolve_path(exported)
        moved_runtime = ForecastRuntime(moved / "deploy")
        assert moved_runtime.record["model_version"] == manifest["run_id"]
        moved_error = compare(moved_runtime.forecast(payload), "standard_power")
        assert not list(moved.rglob("*.parquet"))
    destination = resolve_path(output) / make_run_id()
    destination.mkdir(parents=True, exist_ok=False)
    record = {"run": str(root), "origin": iso(origin), "metric_groups_recomputed": len(metrics),
              "maximum_MAPE_difference_percentage_points": maximum_metric_error,
              "same_origins_timestamps_leads_labels_masks": True, "all_missing_equals_main_exactly_offline": True,
              "direct_offline_max_abs_kw": direct_error, "power_only_offline_max_abs_kw": power_error,
              "unavailable_input_poison_delta_kw": poisoning_delta, "http_offline_max_abs_kw": http_error,
              "exported_offline_max_abs_kw": moved_error, "exported": str(exported) if exported else None,
              "minimum_effective_main_weight": float(weights.main.min()), "temporary_server_closed": True}
    write_json(destination / "audit.json", record)
    print(json.dumps(record, indent=2, ensure_ascii=False))
    print(f"Audit: {destination}")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--exported")
    parser.add_argument("--output", default="results/standard_backend_audit")
    args = parser.parse_args()
    audit(args.run, exported=args.exported, output=args.output)


if __name__ == "__main__":
    main()
