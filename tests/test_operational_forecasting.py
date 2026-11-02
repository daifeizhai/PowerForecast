"""Deployment, revision replay, leakage and portable-training regression tests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.contracts import ContractError
from src.forecasting.contracts import BASE_FEATURES, STEP, build_inputs, iso, labels, origins_for, request_history
from src.forecasting.models import TreeModel
from src.forecasting.service import ObservationStore, ForecastRuntime
from src.utils import load_config, read_json, sha256_file


def metadata():
    return {"dataset_id": "engineering_fixture", "domain_id": "fixture", "site_id": "fixture",
            "feature_registry": {"gpu_utilization": BASE_FEATURES["gpu_utilization"]},
            "label": {"target_scope": "it", "label_origin": "component_sum", "unit": "kW", "unit_verified": False,
                      "measurement_boundary": "test fixture", "sampling_semantics": "15 minute interval mean"}}


def frame(days=20):
    t = np.arange(days*96)
    index = pd.date_range("2023-06-01", periods=len(t), freq="15min")
    return pd.DataFrame({"power_kw": 600+40*np.sin(t/27), "gpu_utilization": 50+15*np.sin(t/27)}, index=index)


def test_live_completed_bins_latency_and_future_availability():
    f = frame(2); origin = f.index[100]
    f.loc[f.index[98], "gpu_utilization__available_at"] = origin+STEP
    x = build_inputs(f, [origin], 1, 96, ["gpu_utilization"], 15, metadata())
    assert np.isnan(x.past_power_kw[0, -1])
    assert not x.past_covariate_mask[0, -2, 0]
    assert x.past_power_valid[0, -2]


def test_future_poisoning_and_missing_masks():
    f = frame(3); origin = f.index[150]
    a = build_inputs(f, [origin], 16, 96, ["gpu_utilization"], 0, metadata())
    changed = f.copy(); changed.loc[origin:, :] = 1e12
    b = build_inputs(changed, [origin], 16, 96, ["gpu_utilization"], 0, metadata())
    np.testing.assert_array_equal(a.past_power_kw, b.past_power_kw)
    np.testing.assert_array_equal(a.past_covariates, b.past_covariates)
    changed.loc[:, "gpu_utilization"] = np.nan
    c = build_inputs(changed, [origin], 16, 96, ["gpu_utilization"], 0, metadata())
    assert not c.past_covariate_mask.any() and np.isnan(c.past_covariates).all()


def test_temporal_folds_are_contiguous_and_expand_training():
    from src.forecasting.rolling import fold_protocols
    f = frame(87)
    folds = fold_protocols(f, f.index[-1]+STEP)
    assert len(folds) == 4
    for previous, current in zip(folds, folds[1:]):
        assert previous["test_end"] == current["validation_end"]
        assert pd.Timestamp(previous["train_end"]) < pd.Timestamp(current["train_end"])
    assert pd.Timestamp(folds[-1]["test_end"]).tz_localize(None) == f.index[-1]+STEP


def test_feature_pruning_preserves_exclusive_early_coverage_and_ignores_future():
    from src.forecasting.data import select_input_features
    f = frame(10)
    f["short"] = np.arange(len(f), dtype=float); f.loc[f.index[:300], "short"] = np.nan
    f["long"] = -np.arange(len(f), dtype=float)
    f["duplicate"] = f["short"]*2
    meta = {"feature_registry": {"short": {}, "long": {}, "duplicate": {}}}
    config = {"protocol": {"latency_minutes": 15, "train_end": iso(f.index[700])}}
    selected, _ = select_input_features(f, meta, config)
    assert selected == ["short", "long"]
    f.loc[f.index[700]:, "duplicate"] = np.sin(np.arange(len(f)-700))
    assert select_input_features(f, meta, config)[0] == selected


def test_engineering_output_guards_resolve_raw_root_ancestry(tmp_path):
    from src.forecasting.data import validate_output
    raw = tmp_path/"original"; raw.mkdir()
    config = {"data": {"raw_root": str(raw)}}
    with pytest.raises(ContractError, match="raw root"):
        validate_output(config, raw/"sub"/".."/"output")
    with pytest.raises(ContractError, match="input artifact"):
        validate_output(config, tmp_path, [tmp_path/"prepared.parquet"])
    assert validate_output(config, tmp_path/"outputs") == (tmp_path/"outputs").resolve()


def test_additional_monitor_aggregation_masks_and_exact_boundaries(tmp_path):
    from src.forecasting.extra_metrics import prepare_extra_metrics_arrow
    raw = tmp_path/"raw"; directory = raw/"data/utilization/seren"; directory.mkdir(parents=True)
    source = directory/"SM_ACTIVE.csv"
    source.write_text("time,gpu1,gpu2\n2023-07-01T00:14:45+00:00,2,\n2023-07-01T00:15:00+00:00,4,6\n", encoding="utf-8")
    path = prepare_extra_metrics_arrow(str(raw), str(tmp_path/"derived"), workers=1)
    result = pd.read_parquet(path/"SM_ACTIVE.parquet")
    np.testing.assert_allclose(result.value, [2, 5])
    np.testing.assert_allclose(result.coverage_ratio, [1/120, 2/120])
    assert result.timestamp.iloc[1] == pd.Timestamp("2023-07-01T00:15:00")
    source.write_text("time,gpu1\n2023-07-01T00:00:00Z,2\n2023-07-01T00:00:00Z,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        prepare_extra_metrics_arrow(str(raw), str(tmp_path/"other"), workers=1)


@pytest.mark.parametrize("defect", ["naive", "future", "duplicate", "range", "override"])
def test_request_validation(defect):
    row = {"timestamp": "2023-07-01T00:00:00Z", "power_kw": 600, "features": {"gpu_utilization": 40}}
    request = {"schema_version": 1, "issued_at": "2023-07-01T00:15:00Z", "observations": [row]}
    if defect == "naive": request["issued_at"] = "2023-07-01T00:15:00"
    if defect == "future": row["timestamp"] = request["issued_at"]
    if defect == "duplicate": request["observations"] = [row, row]
    if defect == "range": row["features"]["gpu_utilization"] = 101
    if defect == "override": row["features"]["power_kw"] = 1
    with pytest.raises(ContractError): request_history(request, metadata()["feature_registry"])


def test_window_tails_are_horizon_specific_and_training_labels_respect_latency():
    f = frame(); cutoff = f.index[12*96]
    short, _ = origins_for(f, f.index[96], cutoff, 1, 96, latency_minutes=15, label_availability=True)
    long, _ = origins_for(f, f.index[96], cutoff, 288, 96, latency_minutes=15, label_availability=True)
    assert short[-1] > long[-1]
    assert long[-1]+288*STEP+pd.Timedelta(15, unit="min") <= cutoff


def test_scale_equivariance_of_portable_tree_model():
    pytest.importorskip("lightgbm")
    f = frame(5); origins = f.index[96:250:4]
    x = build_inputs(f, origins, 1, 96, [], 0, metadata())
    model = TreeModel([], [2, 5, 16, 96], [4, 16, 96], {"num_boost_round": 5, "num_leaves": 3, "min_data_in_leaf": 5})
    model.fit(labels(f, x))
    scaled = f.copy(); scaled.power_kw *= 10
    z = build_inputs(scaled, origins, 1, 96, [], 0, metadata())
    np.testing.assert_allclose(model.predict(z), model.predict(x)*10, rtol=1e-6, atol=1e-5)


def test_revision_store_keeps_origin_visible_history_and_rejects_conflicts(tmp_path):
    store = ObservationStore(tmp_path/"history.sqlite3"); registry = metadata()["feature_registry"]
    original = {"timestamp": "2023-07-01T00:00:00Z", "available_at": "2023-07-01T00:15:00Z", "power_kw": 600}
    corrected = {**original, "available_at": "2023-07-01T00:45:00Z", "power_kw": 700}
    store.append({"series_id": "s", "observations": [original]}, registry)
    store.append({"series_id": "s", "observations": [corrected]}, registry)
    assert store.history("s", "2023-07-01T00:30:00Z")[0]["power_kw"] == 600
    assert store.history("s", "2023-07-01T01:00:00Z")[0]["power_kw"] == 700
    with pytest.raises(ContractError, match="Conflicting"):
        store.append({"series_id": "s", "observations": [{**corrected, "power_kw": 800}]}, registry)


def fixture_config(tmp_path):
    c = load_config("configs/experiments/power_engineering.yaml")
    c["output_root"] = str(tmp_path/"runs"); c["contexts"] = [96]
    c["horizons"] = {"15min": 1, "4h": 16}
    c["tree_candidates"] = [{"num_leaves": 3, "num_boost_round": 4, "min_data_in_leaf": 5}]
    c["max_training_pairs"] = 10000; c["foundation"]["enabled"] = False
    c["protocol"].update(train_end="2023-06-13T00:00:00Z", validation_end="2023-06-17T00:00:00Z", test_end="2023-06-21T00:00:00Z")
    return c


def test_engineering_pipeline_portable_runtime_and_gpu_package(tmp_path, monkeypatch):
    pytest.importorskip("lightgbm"); pytest.importorskip("matplotlib")
    import src.forecasting.pipeline as p
    import src.forecasting.gpu as gpu
    f, meta = frame(), metadata(); cache = tmp_path/"cache"; cache.mkdir()
    (cache/"data_coverage.csv").write_text("field,observed\npower_kw,1920\n", encoding="utf-8")
    (cache/"raw_metric_inventory.csv").write_text("metric,usage\nfixture,prepared\n", encoding="utf-8")
    identity = {"frame_sha256": "fixture-data-identity"}
    loader = lambda c: (f, meta, identity, cache)
    monkeypatch.setattr(p, "prepare_dataset", loader); monkeypatch.setattr(gpu, "prepare_dataset", loader)
    c = fixture_config(tmp_path); path = p.run_engineering(c)
    assert read_json(path/"manifest.json")["status"] == "completed"
    scores = pd.read_csv(path/"metrics.csv")
    assert not set(scores.columns)&{"MAE", "RMSE", "WAPE"}
    assert scores.groupby("horizon").origins.nunique().max() == 1
    assert read_json(path/"frozen_before_test.json")["test_labels_used_for_selection"] is False
    runtime = ForecastRuntime(path/"deploy")
    origin = pd.Timestamp("2023-06-18T00:00:00")
    history = f.loc[(f.index < origin)&(f.index >= origin-96*STEP)]
    observations = [{"timestamp": iso(t), "power_kw": float(row.power_kw), "features": {"gpu_utilization": float(row.gpu_utilization)}} for t, row in history.iterrows()]
    payload = {"schema_version": 1, "series_id": "s", "issued_at": iso(origin), "observations": observations, "horizons": ["15min", "4h"]}
    forecast = runtime.forecast(payload)
    assert forecast["forecasts"]["15min"]["points"][0]["interval_start"] == iso(origin)
    assert len(forecast["forecasts"]["4h"]["points"]) == 16
    from src.forecasting.deployment import export_service
    service = export_service(path/"deploy", tmp_path/"service_exports")
    packaged = ForecastRuntime(service/"deploy").forecast(payload)
    assert packaged == forecast
    assert read_json(service/"service_package.json")["contains_training_or_test_data"] is False
    # A regular tree's zero placeholder is not the learned expert's risk.
    risk_entry = runtime.record["change_risk"]["15min"]
    class RiskProbe:
        kind = "jump_expert"
        def risk(self, inputs): return np.full((inputs.batch_size, inputs.horizon), .73)
    prior_risk_model = runtime.models.get(risk_entry["state"])
    runtime.models[risk_entry["state"]] = RiskProbe()
    if runtime.record["selected"]["15min"]["state"] != risk_entry["state"]:
        probe = runtime.forecast(payload)
        assert probe["forecasts"]["15min"]["points"][0]["change_risk_score"] == .73
    if prior_risk_model is None: runtime.models.pop(risk_entry["state"])
    else: runtime.models[risk_entry["state"]] = prior_risk_model
    from src.forecasting.service import create_server
    import threading
    import urllib.request
    server = create_server(path/"deploy", port=0, database=tmp_path/"http.sqlite3")
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        with urllib.request.urlopen(base+"/health") as response:
            assert json.load(response)["status"] == "ok"
        request = urllib.request.Request(base+"/v1/forecast", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request) as response:
            assert json.load(response)["forecasts"]["15min"]["points"] == forecast["forecasts"]["15min"]["points"]
        ingestion = {"series_id": "s", "issued_at": iso(origin), "received_at": iso(origin),
                     "predict": True, "observations": [{**observations[-2], "available_at": iso(origin)}]}
        request = urllib.request.Request(base+"/v1/observations", data=json.dumps(ingestion).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request) as response:
            result = json.load(response)
            assert result["accepted"] == 1 and "forecast" in result
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=5)
    for row in observations: row["features"] = {}
    assert runtime.forecast(payload)["forecasts"]["15min"]["data_quality"]["degraded"]
    sparse = {**payload, "horizons": ["15min"], "observations": [
        {"timestamp": iso(origin-2*STEP), "power_kw": 10000}]}
    emergency = runtime.forecast(sparse)["forecasts"]["15min"]
    assert emergency["model_kind"] == "persistence"
    assert emergency["data_quality"]["domain_shift_flag"]
    package = gpu.export_training_package(c, tmp_path/"gpu_exports")
    record = gpu.verify_package(package)
    assert record["contains_test_labels"] is False
    exported = pd.read_parquet(package/"training_data/frame.parquet")
    assert exported.index.max()+STEP+pd.Timedelta(15, unit="min") <= pd.Timestamp("2023-06-17")
    state_file = next((path/"deploy/models").glob("*.json"))
    state_file.write_text(state_file.read_text(encoding="utf-8")+" ", encoding="utf-8")
    with pytest.raises(ContractError, match="hash mismatch"): ForecastRuntime(path/"deploy")


def test_tcn_state_roundtrip_and_future_unavailable_inputs():
    pytest.importorskip("torch")
    from src.forecasting.sequence import SequenceModel, make_network
    f = frame(3); inputs = build_inputs(f, f.index[96:100], 1, 96, ["gpu_utilization"], 0, metadata())
    model = SequenceModel(["gpu_utilization"], context=96, horizon=1, width=4)
    model.center = np.array([600., 50.]); model.scale = np.array([20., 10.]); model.target_scale = 600.
    model.network = make_network(6, 4, 96, 1); model.training_device = "cpu"
    restored = SequenceModel.from_state(model.state_dict())
    np.testing.assert_array_equal(model.predict(inputs), restored.predict(inputs))


def test_gpu_requires_explicit_cpu_mode_before_any_training(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import src.forecasting.gpu as gpu
    monkeypatch.setattr(gpu, "verify_package", lambda _: {})
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="NVIDIA"):
        gpu.train_gpu(tmp_path)
