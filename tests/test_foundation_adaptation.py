"""Causal sampling, checkpoint recovery, early stopping and TiRex covariates."""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.data.contracts import ContractError
from src.forecasting.contracts import BASE_FEATURES, STEP, build_inputs
from src.forecasting.foundation_training import (Example, NodePool, NodeSampler, cluster_example,
    cluster_features, masked_mape, train_stage)
from src.forecasting.models import FoundationModel, restore_model


def fixture():
    times = pd.date_range("2023-06-01", periods=15*96, freq="15min")
    k = np.arange(len(times))
    f = pd.DataFrame({"power_kw": 600+20*np.sin(k/12), "gpu_utilization": 50+10*np.sin(k/12),
                      "node_cpu_utilization": np.nan}, index=times)
    meta = {"feature_registry": {n: BASE_FEATURES[n] for n in f if n != "power_kw"},
            "model_features": ["gpu_utilization", "node_cpu_utilization"],
            "label": {"target_scope": "it", "label_origin": "component_sum", "measurement_boundary": "fixture",
                      "sampling_semantics": "15 minute mean"}}
    c = {"seed": 1, "mape_threshold_kw": 1., "protocol": {"train_end": "2023-06-11T00:00:00Z",
        "validation_end": "2023-06-14T00:00:00Z", "test_end": "2023-06-16T00:00:00Z",
        "latency_minutes": 15, "min_history_fraction": .8, "train_stride_points": 1, "evaluation_stride_points": 1}}
    return f, meta, c


def test_feature_ranking_and_input_ignore_future_and_unavailable_bins():
    f, meta, config = fixture()
    features, rows = cluster_features(f, meta, config, 8)
    assert features == ["gpu_utilization"]
    training = f.loc[f.index+2*STEP <= pd.Timestamp("2023-06-11")]
    x, y = training.gpu_utilization.iloc[:-2], training.power_kw.iloc[2:]
    assert rows[0]["correlation_available_forecast_power"] == pytest.approx(np.corrcoef(x, y)[0,1])
    changed = f.copy()
    changed.loc[changed.index >= pd.Timestamp("2023-06-10T23:45:00"), :] = 1e12
    assert cluster_features(changed, meta, config, 8) == (features, rows)
    origin = pd.Timestamp("2023-06-13")
    a = cluster_example(f, meta, config, origin, 16, 96, features)
    changed = f.copy(); changed.loc[changed.index >= origin-STEP, :] = 1e12
    b = cluster_example(changed, meta, config, origin, 16, 96, features)
    np.testing.assert_array_equal(a.power, b.power)
    np.testing.assert_array_equal(a.covariates, b.covariates)
    assert np.isnan(a.covariates[:, -1]).all()


def test_node_pool_and_epoch_respect_available_history_and_missingness(tmp_path):
    n, nodes = 192, 3
    minute = np.ones((n*15, nodes, 2), dtype="float32")
    minute[:15, 0] = np.nan
    minute[:, :, 0] = np.arange(n*15)[:, None] % 100
    minute[:15, 0] = np.nan
    power = np.full((n, nodes), 2., dtype="float32"); power[:, 2] = np.nan
    np.save(tmp_path/"metric.npy", minute); np.save(tmp_path/"power.npy", power)
    start = pd.Timestamp("2023-06-01").value
    panel = {"cache_root": str(tmp_path), "start_ns": start, "power_file": "power.npy",
             "metrics": [{"name": "GPU_UTIL", "file": "metric.npy", "channels": ["mean", "std"]}]}
    cfg = {"protocol": {"train_end": "2023-06-02T00:00:00Z", "latency_minutes": 15}}
    pool = NodePool(panel, cfg, tmp_path/"pooled", feature_limit=2)
    assert pool.stop == 95 and np.isnan(pool.values[0, 0]).all()
    sampler = NodeSampler(pool, 16, 12, seed=2)
    while True:
        try: sampler.next()
        except StopIteration: break
    audit = sampler.audit()
    assert audit["all_planned_windows_consumed"] and audit["nodes_sampled"] == 2
    assert audit["distinct_supervised_node_labels"] > 0
    a = pool.example(0, 48, 16, 12)
    # Only in-memory copies are poisoned; never overwrite an mmap cache.
    pool.power = np.array(pool.power); pool.values = np.array(pool.values)
    pool.power[47:] = 1e10; pool.values[47:] = 1e10
    b = pool.example(0, 48, 16, 12)
    np.testing.assert_array_equal(a.power, b.power)
    np.testing.assert_array_equal(a.covariates, b.covariates)


class ToySampler:
    def __init__(self): self.rng = np.random.default_rng(7); self.count = 0
    def next(self):
        x = self.rng.uniform(1, 2); self.count += 1
        return Example(np.array([x], dtype="float32"), np.empty((0, 1), dtype="float32"), np.array([x+2], dtype="float32"), .01)
    def state(self): return {"rng": self.rng.bit_generator.state, "count": self.count}
    def restore(self, state): self.rng.bit_generator.state = state["rng"]; self.count = state["count"]
    def audit(self): return {"samples": self.count}


def toy_backend(seed=3):
    torch = pytest.importorskip("torch")
    torch.manual_seed(seed)
    native = torch.nn.Sequential(torch.nn.Linear(1, 4), torch.nn.Dropout(.2), torch.nn.Linear(4, 1))
    return SimpleNamespace(native=native, device="cpu", point=lambda es: native(torch.tensor(np.stack([e.power for e in es]))))


def test_checkpoint_restores_optimizer_sampler_and_rng_exactly(tmp_path):
    torch = pytest.importorskip("torch")
    identity = {"phase": "fixture", "data": "fixed"}
    uninterrupted = toy_backend()
    train_stage(uninterrupted, ToySampler(), tmp_path/"full", steps=4, identity=identity, eval_every=2)
    interrupted = toy_backend()
    train_stage(interrupted, ToySampler(), tmp_path/"partial", steps=2, identity=identity, eval_every=2)
    restored = toy_backend(999)
    train_stage(restored, ToySampler(), tmp_path/"resume", steps=4, identity=identity, eval_every=2,
                resume=tmp_path/"partial/step_000002.pt")
    for a, b in zip(uninterrupted.native.parameters(), restored.native.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert json.loads((tmp_path/"resume/audit.json").read_text())["sampler"]["samples"] == 4
    with pytest.raises(ContractError, match="identity differs"):
        train_stage(toy_backend(), ToySampler(), tmp_path/"wrong", steps=4, identity={"phase": "wrong"},
                    resume=tmp_path/"partial/step_000002.pt")


def test_mape_early_stop_restores_step_zero_and_masks_small_targets(tmp_path):
    torch = pytest.importorskip("torch")
    backend = toy_backend(); initial = copy.deepcopy(backend.native.state_dict())
    scores = iter([1., 2., 3.])
    audit = train_stage(backend, ToySampler(), tmp_path/"early", steps=10, identity={"phase": "fixture"},
                        evaluate_fn=lambda: next(scores), eval_every=1, patience=2)
    assert audit["steps_completed"] == 2
    for name, value in backend.native.state_dict().items(): torch.testing.assert_close(value, initial[name], rtol=0, atol=0)
    prediction = torch.tensor([[10., 10000., 10000.]], requires_grad=True)
    loss = masked_mape(prediction, [Example(np.ones(2), np.empty((0,2)), np.array([20., 0., np.nan]), 1.)])
    assert float(loss.detach()) == .5
    loss.backward(); assert prediction.grad[0,1:].count_nonzero() == 0


def test_new_tirex_receives_past_covariates_legacy_bundle_stays_univariate(tmp_path):
    torch = pytest.importorskip("torch"); pytest.importorskip("tirex2")
    f, meta, _ = fixture()
    x = build_inputs(f, [f.index[150]], 16, 96, ["gpu_utilization"], 15, meta)
    class Wrapper:
        quantiles = torch.tensor([.1,.2,.3,.4,.5,.6,.7,.8,.9])
        def forecast(self, series, prediction_length, **kw):
            self.series = series
            return [np.full((1,9,prediction_length), 600., dtype="float32") for _ in series]
    modern = FoundationModel("tirex2", checkpoint=tmp_path, features=["gpu_utilization"], max_horizon=16)
    modern.model = Wrapper(); modern.predict(x)
    assert modern.model.series[0].past_covariates.shape == (1,96)
    assert modern.model.series[0].future_covariates is None
    assert torch.isnan(modern.model.series[0].past_covariates[0,-1])
    old = restore_model({"kind":"tirex2", "checkpoint":str(tmp_path), "features":["gpu_utilization"], "max_horizon":16, "jobs":1})
    old.model = Wrapper(); old.predict(x)
    assert old.model.series[0].past_covariates is None


def test_normal_entrypoint_forwards_gpu_bundle(monkeypatch):
    import scripts.run_experiment as runner
    import src.forecasting.pipeline as pipeline
    called = []
    monkeypatch.setattr(runner, "load_experiment_config", lambda _: {"experiment_type": "power_engineering"})
    monkeypatch.setattr(pipeline, "run_engineering", lambda config, **kwargs: called.append(kwargs))
    assert runner.main(["--config", "fixture", "--gpu-bundle", "returned/deploy"]) == 0
    assert called == [{"gpu_bundle": "returned/deploy"}]


def test_forecast_cache_keeps_per_horizon_weights_and_input_fields_distinct(tmp_path):
    from src.forecasting.models import foundation_forecast_identity
    a = FoundationModel("chronos2", checkpoint=tmp_path/"short", features=["gpu_utilization"], max_horizon=1)
    b = FoundationModel("chronos2", checkpoint=tmp_path/"long", features=["gpu_utilization"], max_horizon=16)
    c = FoundationModel("chronos2", checkpoint=tmp_path/"long", features=[], max_horizon=16)
    assert foundation_forecast_identity(a, 1, 96)[0] == 1
    assert foundation_forecast_identity(b, 1, 96)[0] == 16
    assert len({foundation_forecast_identity(m,1,96)[1] for m in (a,b,c)}) == 3
    assert foundation_forecast_identity(b,1,96) == foundation_forecast_identity(b,16,96)


def test_service_does_not_reuse_short_model_for_long_curve():
    from src.forecasting.service import ForecastRuntime
    from src.forecasting.contracts import iso
    f, meta, _ = fixture(); origin = f.index[150]; calls = []
    class Model:
        kind = "chronos2"
        def __init__(self, name, h): self.name, self.max_horizon = name, h
        def state_dict(self): return {"kind": self.kind, "checkpoint": self.name, "max_horizon": self.max_horizon}
        def predict(self, inputs):
            calls.append((self.name, inputs.horizon))
            return np.full((inputs.batch_size, inputs.horizon), 600+self.max_horizon)
    entries = {h: {"model_id": name, "state": name, "kind": "chronos2", "context": 96,
                   "residual_q05": -1, "residual_q95": 1, "calibration_n": 100}
               for h, name in (("15min", "short"), ("4h", "long"))}
    runtime = object.__new__(ForecastRuntime)
    runtime.record = {"target": {"target_scope": "it"}, "feature_registry": meta["feature_registry"],
        "horizons": {"15min": 1, "4h": 16}, "selected": entries, "fallback": entries, "emergency_fallback": entries,
        "latency_minutes": 15, "power_training_range": [500, 700], "model_version": "fixture"}
    runtime.metadata = meta
    models = {"short": Model("short", 1), "long": Model("long", 16)}
    runtime.model = lambda entry: models[entry["model_id"]]
    payload = {"schema_version": 1, "series_id": "fixture", "issued_at": iso(origin), "horizons": ["15min", "4h"],
        "observations": [{"timestamp": iso(t), "power_kw": float(row.power_kw),
                          "features": {"gpu_utilization": float(row.gpu_utilization)}} for t, row in f.iloc[54:150].iterrows()]}
    result = runtime._forecast(payload)
    assert calls == [("short",1), ("long",16)]
    assert result["forecasts"]["15min"]["points"][0]["power_kw"] == 601
    assert result["forecasts"]["4h"]["points"][0]["power_kw"] == 616


def test_reexport_verified_data_without_raw_disk_rejects_changed_cutoffs(tmp_path, monkeypatch):
    import src.forecasting.gpu as gpu
    from src.utils import load_config, read_json, sha256_file
    f, meta, settings = fixture()
    meta.update(dataset_id="fixture", domain_id="fixture", site_id="fixture")
    node_root = tmp_path/"source_nodes"; node_root.mkdir()
    np.save(node_root/"metric.npy", np.ones((len(f)*15,2,1), dtype="float32"))
    np.save(node_root/"power.npy", np.ones((len(f),2), dtype="float32"))
    from src.utils import write_json
    write_json(node_root/"complete.json", {"files": {n: sha256_file(node_root/n) for n in ("metric.npy", "power.npy")}})
    meta["node_panel"] = {"cache_root": str(node_root), "start_ns": f.index[0].value, "nodes": ["a","b"],
        "power_file": "power.npy", "metrics": [{"name": "GPU_UTIL", "file": "metric.npy", "channels": ["mean"]}]}
    config = load_config("configs/experiments/power_engineering.yaml")
    config["protocol"].update(settings["protocol"])
    monkeypatch.setattr(gpu, "prepare_dataset", lambda _: (f, meta, {"frame_sha256": "fixture"}, tmp_path))
    original = gpu.export_training_package(config, tmp_path/"original")
    original_manifest_hash = sha256_file(original/"training_package.json")
    def missing_raw(_): raise FileNotFoundError("raw disk detached")
    monkeypatch.setattr(gpu, "prepare_dataset", missing_raw)
    reused = gpu.export_training_package(config, tmp_path/"reused", reuse_package=original)
    assert not (original/"training_data/node_panel/complete.json").exists()
    assert sha256_file(original/"training_data/node_panel/power.npy") == sha256_file(reused/"training_data/node_panel/power.npy")
    assert sha256_file(original/"training_data/frame.parquet") == sha256_file(reused/"training_data/frame.parquet")
    assert read_json(original/"training_package.json")["training_identity"] == read_json(reused/"training_package.json")["training_identity"]
    assert sha256_file(original/"training_package.json") == original_manifest_hash
    changed = copy.deepcopy(config); changed["protocol"]["train_end"] = "2023-06-10T00:00:00Z"
    with pytest.raises(ContractError, match="identical chronological"):
        gpu.export_training_package(changed, tmp_path/"bad", reuse_package=original)
