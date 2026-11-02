"""Device identity, native boundaries, structural missingness and rich cache integrity."""
import numpy as np
import pandas as pd
import pytest

from src.forecasting.rich_data import BinReducer, prepare_rich
from src.utils import read_json


def test_rich_cache_preserves_equal_mean_different_dynamics(tmp_path, monkeypatch):
    import src.forecasting.data as data
    raw = tmp_path/"raw"; metrics = raw/"data/utilization/seren"; metrics.mkdir(parents=True)
    time = pd.date_range("2023-07-01", periods=61, freq="15s", tz="UTC")
    source = metrics/"GPU_UTIL.csv"
    pd.DataFrame({"Time": time.astype(str), "node-0": np.arange(61)%2*100, "node-1": np.full(61, 50)}).to_csv(source, index=False)
    pd.DataFrame({"Time": time.astype(str), "node-0": np.zeros(61), "node-1": np.full(61, 100)}).to_csv(metrics/"POWER_USAGE.csv", index=False)
    frame = pd.DataFrame({"power_kw": [10., 11.]}, index=pd.date_range("2023-07-01", periods=2, freq="15min"))
    monkeypatch.setattr(data, "prepare_dataset", lambda c: (frame, {}, {}, tmp_path))
    powers = tmp_path/"powers.parquet"
    pd.DataFrame({"timestamp": frame.index, "cluster_id": "seren", "level": "server", "device_id": "node", "power_kw": [10., 11.], "valid": True, "coverage_ratio": 1.}).to_parquet(powers)
    from src.utils import write_json
    meta = tmp_path/"power.json"; write_json(meta, {"node_sets": {"ipmi_only_node_list": []}})
    config = {"data": {"raw_root": str(raw), "power_nodes": str(powers), "power_metadata": str(meta), "min_feature_coverage": .5},
              "rich": {"allow_fixture": True, "cache_root": str(tmp_path/"cache")}}
    root = prepare_rich(config, workers=1)
    d = np.load(root/"GPU_UTIL_devices_15min.npy")
    np.testing.assert_allclose(d[0, :, 0], [50, 50])
    np.testing.assert_allclose(d[0, :, 1], [50, 0])
    assert np.isnan(d[1]).all()  # one native sample is not a completed, covered bin
    minutes = np.load(root/"GPU_UTIL_minute.npy")
    np.testing.assert_allclose(minutes[0, 0], [50, np.sqrt(1250), .25])
    assert np.isnan(minutes[15]).all()
    assert read_json(root/"panel.json")["nodes"] == ["node"]
    assert read_json(root/"complete.json")["raw_rows_read"] == 122
    gpu_power = np.load(root/"POWER_USAGE_devices_15min.npy")
    assert np.isnan(gpu_power[0, 0]).all()
    assert gpu_power[0, 1, 0] == 100
    assert np.load(root/"POWER_USAGE_minute.npy")[0, 0, 0] == 100
    summary = pd.read_parquet(root/"summary.parquet")
    assert summary.iloc[0].rich_gpu_util_temporal_std == 25
    assert prepare_rich(config, workers=1) == root
    with (root/"summary.parquet").open("ab") as handle: handle.write(b"tamper")
    from src.data.contracts import ContractError
    with pytest.raises(ContractError, match="checksum"):
        prepare_rich(config, workers=1)


def test_partial_bins_cross_batch_boundaries_without_loss():
    output = []
    r = BinReducer(1, lambda b, s, q, c, h, n: output.append((b, s.copy(), c.copy(), n)))
    def add(bins, values):
        v = np.array(values, float)[:, None]
        r.add(np.array(bins), v, v*v, np.ones_like(v, dtype=int), np.zeros_like(v, dtype=int), np.ones(len(v), int))
    add([0, 1], [2, 3]); add([1, 2], [4, 5]); r.finish()
    assert [a[0] for a in output] == [0, 1, 2]
    assert output[1][1][0] == 7 and output[1][2][0] == 2 and output[1][3] == 2


def test_training_thresholds_ignore_not_yet_available_last_training_bin():
    from src.forecasting.data import training_power_reference
    from src.forecasting.contracts import iso
    f = pd.DataFrame({"power_kw": np.arange(200,dtype=float)+500}, index=pd.date_range("2023-07-01",periods=200,freq="15min"))
    c = {"protocol": {"train_end": iso(f.index[100]), "latency_minutes": 15}}
    before = training_power_reference(f,c).copy()
    f.loc[f.index[99]:,"power_kw"] = 1e12
    pd.testing.assert_series_equal(before,training_power_reference(f,c))
    assert before.index[-1] == f.index[98]


def node_fixture(tmp_path):
    from src.forecasting.contracts import BASE_FEATURES
    times = pd.date_range("2023-07-01", periods=192, freq="15min")
    frame = pd.DataFrame({"power_kw": 600+10*np.sin(np.arange(192)/5), "gpu_utilization": 50.}, index=times)
    panel = {"cache_root": str(tmp_path), "start_ns": int(times[0].value), "nodes": ["n1", "n2"],
             "metrics": [{"name": "GPU_UTIL", "file": "minute.npy", "channels": ["mean", "std"]}], "power_file": "power.npy"}
    minute = np.ones((192*15, 2, 2), dtype="float32")
    minute[..., 0] *= 50; minute[..., 1] *= 3
    minute[:, 0, 0] += np.sin(np.arange(len(minute))/20)
    powers = np.column_stack([2+.1*np.sin(np.arange(192)/5), 3+.2*np.cos(np.arange(192)/5)]).astype("float32")
    np.save(tmp_path/"minute.npy", minute); np.save(tmp_path/"power.npy", powers)
    meta = {"dataset_id": "node_fixture", "domain_id": "fixture", "site_id": "fixture", "node_panel": panel,
            "feature_registry": {"gpu_utilization": BASE_FEATURES["gpu_utilization"]},
            "label": {"target_scope": "it", "label_origin": "component_sum", "unit": "kW", "unit_verified": False,
                      "measurement_boundary": "fixture only", "sampling_semantics": "15 minute mean"}}
    return frame, panel, meta


def test_node_input_replay_serving_and_future_poisoning_agree(tmp_path):
    from src.forecasting.node_inputs import attach_panel, attach_request, fields, training_node_statistics, mapped
    from src.forecasting.contracts import build_inputs, iso
    f, panel, meta = node_fixture(tmp_path); origin = f.index[120]
    base = build_inputs(f, [origin], 16, 96, ["gpu_utilization"], 15, meta)
    x = attach_panel(base, panel, 15)
    first = origin-pd.Timedelta(minutes=75)
    rows = []
    for i, t in enumerate(pd.date_range(first, periods=60, freq="min")):
        rows.append({"timestamp": iso(t), "nodes": {n: dict(zip(fields(panel), map(float, x.metadata["node_history"]["values"][0, i, j]))) for j,n in enumerate(panel["nodes"])}})
    p = x.metadata["node_history"]["last_power_kw"][0]
    payload = {"node_observations": rows, "node_power_observations": [{"timestamp": iso(origin-pd.Timedelta(minutes=30)), "node_id": n, "power_kw": float(p[j])} for j,n in enumerate(panel["nodes"])]}
    live = attach_request(base, payload, panel, 15)
    np.testing.assert_array_equal(live.metadata["node_history"]["values"], x.metadata["node_history"]["values"])
    np.testing.assert_array_equal(live.metadata["node_history"]["last_power_kw"], x.metadata["node_history"]["last_power_kw"])
    before = training_node_statistics(panel, origin, 15)
    minute = np.load(tmp_path/"minute.npy"); minute[(origin.value-panel["start_ns"])//60_000_000_000-15:] = 1e8
    powers = np.load(tmp_path/"power.npy"); powers[119:] = 1e8
    changed = tmp_path/"poisoned"; changed.mkdir()
    np.save(changed/"minute.npy", minute); np.save(changed/"power.npy", powers)
    changed_panel = {**panel, "cache_root": str(changed)}
    poisoned = attach_panel(base, changed_panel, 15)
    np.testing.assert_array_equal(poisoned.metadata["node_history"]["values"], x.metadata["node_history"]["values"])
    np.testing.assert_array_equal(poisoned.metadata["node_history"]["last_power_kw"], x.metadata["node_history"]["last_power_kw"])
    after = training_node_statistics(changed_panel, origin, 15)
    for a,b in zip(before, after): np.testing.assert_array_equal(a,b)
    payload["node_observations"][0]["timestamp"] = iso(origin)
    from src.data.contracts import ContractError
    with pytest.raises(ContractError, match="precede"):
        attach_request(base, payload, panel, 15)


def test_node_model_learns_and_roundtrips_with_permutation_invariance(tmp_path):
    torch = pytest.importorskip("torch")
    from src.forecasting.node_sequence import NodeSequenceModel
    from src.forecasting.node_inputs import attach_panel, fields
    from src.forecasting.contracts import build_inputs, iso
    f, panel, meta = node_fixture(tmp_path)
    config = {"protocol": {"latency_minutes": 15, "train_end": iso(f.index[150])}}
    model = NodeSequenceModel(["gpu_utilization"], fields(panel), context=96, horizon=1, width=4)
    torch.manual_seed(model.params["seed"])
    initial_fast = model._make().fast.blocks[0].a.weight.detach().clone()
    model.fit_streaming(f, meta, config, f.index[100:140:2], f.index[150:160:2], epochs=1, batch_size=4, device="cpu")
    x = attach_panel(build_inputs(f, f.index[160:162], 1, 96, ["gpu_utilization"], 15, meta), panel, 15)
    assert model.training_log[0]["validation_MAPE"] >= 0
    expected = model.predict(x)
    restored = NodeSequenceModel.from_state(model.state_dict())
    np.testing.assert_array_equal(restored.predict(x), expected)
    node = x.metadata["node_history"]
    node["values"] = node["values"][:, :, ::-1].copy(); node["last_power_kw"] = node["last_power_kw"][:, ::-1].copy()
    np.testing.assert_allclose(restored.predict(x), expected, atol=1e-5)
    # Zero residual initialization must not leave the fast encoder permanently dead.
    assert not torch.allclose(model.network.fast.blocks[0].a.weight.detach(), initial_fast)
    # The same node model must work through the actual public forecast interface.
    from src.utils import write_json, sha256_file
    from src.forecasting.service import ForecastRuntime
    bundle = tmp_path/"deploy"; bundle.mkdir()
    write_json(bundle/"node.json", model.state_dict()); write_json(bundle/"fallback.json", {"kind": "persistence"})
    write_json(bundle/"metadata.json", {**meta, "model_features": ["gpu_utilization"]})
    entry = {"model_id": "node_fixture", "kind": "node_tcn", "state": "node.json", "context": 96,
             "residual_q05": -10, "residual_q95": 10, "calibration_n": 10}
    fallback = {**entry, "model_id": "persistence", "kind": "persistence", "state": "fallback.json"}
    write_json(bundle/"bundle.json", {"schema_version": 1, "model_version": "node_unit_test", "target": meta["label"],
        "horizons": {"15min": 1}, "selected": {"15min": entry}, "fallback": {"15min": fallback},
        "emergency_fallback": {"15min": fallback}, "feature_registry": meta["feature_registry"], "latency_minutes": 15,
        "power_training_range": [500, 700], "files": {p.name: sha256_file(p) for p in bundle.iterdir()}})
    origin = f.index[160]
    request = {"schema_version": 1, "series_id": "fixture", "issued_at": iso(origin), "horizons": ["15min"],
        "observations": [{"timestamp": iso(t), "power_kw": float(row.power_kw), "features": {"gpu_utilization": float(row.gpu_utilization)}} for t,row in f.loc[origin-pd.Timedelta(minutes=96*15):origin-pd.Timedelta(minutes=15)].iterrows()],
        "node_observations": [{"timestamp": iso(t), "nodes": {n: dict(zip(fields(panel), map(float, node["values"][0, i, j]))) for j,n in enumerate(panel["nodes"])}} for i,t in enumerate(pd.date_range(origin-pd.Timedelta(minutes=75), periods=60, freq="min"))],
        "node_power_observations": [{"timestamp": iso(origin-pd.Timedelta(minutes=30)), "node_id": n, "power_kw": float(node["last_power_kw"][0, j])} for j,n in enumerate(panel["nodes"])]}
    result = ForecastRuntime(bundle).forecast(request)
    np.testing.assert_allclose(result["forecasts"]["15min"]["points"][0]["power_kw"], expected[0,0], atol=1e-4)
    request.pop("node_observations")
    degraded = ForecastRuntime(bundle).forecast(request)
    assert degraded["forecasts"]["15min"]["model_kind"] == "persistence"


def test_gpu_panel_export_rejects_even_manifested_future_minute_data(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import src.forecasting.gpu as gpu
    from src.utils import write_json, sha256_file
    f, panel, meta = node_fixture(tmp_path)
    times = pd.date_range("2023-07-01", periods=20*96, freq="15min")
    f = pd.DataFrame({"power_kw": 600., "gpu_utilization": np.arange(len(times))%100}, index=times)
    np.save(tmp_path/"minute.npy", np.ones((len(times)*15,2,2), dtype="float32"))
    np.save(tmp_path/"power.npy", np.ones((len(times),2), dtype="float32"))
    write_json(tmp_path/"complete.json", {"files": {n: sha256_file(tmp_path/n) for n in ("minute.npy", "power.npy")}})
    monkeypatch.setattr(gpu, "prepare_dataset", lambda c: (f, meta, {"frame_sha256": "fixture"}, tmp_path))
    from src.utils import load_config
    c = load_config("configs/experiments/power_rich.yaml")
    c["protocol"].update(train_end="2023-07-13T00:00:00Z", validation_end="2023-07-17T00:00:00Z", test_end="2023-07-21T00:00:00Z")
    package = gpu.export_training_package(c, tmp_path/"export")
    exported = package/"training_data/node_panel/minute.npy"
    arr = np.load(exported)
    assert len(arr) == 16*1440-15
    changed = np.concatenate([arr, arr[:1]], axis=0); del arr
    np.save(exported, changed)
    manifest = read_json(package/"training_package.json")
    manifest["files"]["training_data/node_panel/minute.npy"] = sha256_file(exported)
    write_json(package/"training_package.json", manifest)
    from src.data.contracts import ContractError
    with pytest.raises(ContractError, match="unavailable/test"):
        gpu.train_gpu(package, engine="node_tcn", cpu_smoke=True, output=tmp_path/"gpu_runs")
