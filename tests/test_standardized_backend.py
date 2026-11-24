"""Fixed-schema, no-upsampling, missing-field and frozen-backend regressions."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from src.data.contracts import ContractError
from src.prediction import PowerModelTrainer
from src.prediction.fusion import apply_policies, calibrate
from src.standardized.bundle import verify_bundle
from src.standardized.data import FEATURES, POWER, load_dataset, normalize_frame, plan_origins, protect_output
from src.standardized.model_bridge import method_config, model_input
from src.standardized.pipeline import run_standard
from src.standardized.runtime import ForecastRuntime, export_backend
from src.standardized.time_grid import STEP, iso
from src.utils import read_json


def raw_frame(points=96 * 12, frequency="15min"):
    t = np.arange(points)
    return pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=points, freq=frequency),
                         POWER: 500 + 50 * np.sin(t / 13), "gpu_utilization": 50 + 20 * np.sin((t + 1) / 13),
                         "cpu_utilization": 30 + 10 * np.cos(t / 19)})


def config(tmp_path, data=None):
    source = tmp_path / "input.parquet"
    (raw_frame() if data is None else data).to_parquet(source, index=False)
    return {"experiment_type": "standard_power", "schema_version": 1, "seed": 20261102,
            "data": {"path": str(source), "timezone": "UTC", "interval": "15min", "dataset_id": "another_center"},
            "dataset_cache": str(tmp_path / "prepared"), "output_root": str(tmp_path / "runs"),
            "protocol": {"train_end": "2024-01-07T00:00:00Z", "validation_end": "2024-01-09T00:00:00Z",
                         "test_end": "2024-01-13T00:00:00Z", "latency_minutes": 15,
                         "train_stride_points": 4, "evaluation_stride_points": 8, "min_history_fraction": .8},
            "context_points": 96, "horizons": {"15min": 1, "4h": 16}, "mape_threshold_kw": 1., "batch_size": 32,
            "main": {"models": ["persistence"]},
            "auxiliary": {"weight_grid": [0, .25, .5], "max_training_pairs": 3000,
                          "tree": {"num_leaves": 3, "num_boost_round": 5, "min_data_in_leaf": 10}}}


def test_fixed_fields_optional_absence_and_unknown_values_do_not_change_power():
    raw = raw_frame(100)[["timestamp", POWER]]
    plain, _ = normalize_frame(raw, {"timezone": "UTC"})
    noisy = raw.assign(unrelated="do not use", gpu_utilization=-99, cpu_utilization=200)
    extended, audit = normalize_frame(noisy, {"timezone": "UTC"})
    pd.testing.assert_series_equal(plain[POWER], extended[POWER])
    assert extended[list(FEATURES)].isna().all().all()
    assert "unrelated" in audit["ignored_columns"]


@pytest.mark.parametrize("interval", ["10min", "30min", "1h", "2min", "0min"])
def test_coarse_and_non_dividing_intervals_cannot_be_split(interval):
    with pytest.raises(ContractError, match="不能拆分"):
        normalize_frame(raw_frame(10), {"timezone": "UTC", "interval": interval})


def test_finer_aggregation_exact_boundary_missing_and_availability():
    raw = raw_frame(6, "5min")
    raw[POWER] = [1, 2, 3, 10, np.nan, 30]
    result, _ = normalize_frame(raw, {"timezone": "UTC", "interval": "5min"}, latency_minutes=15)
    assert result[POWER].iloc[0] == 2
    assert pd.isna(result[POWER].iloc[1])
    assert result[POWER + "__available_at"].iloc[0] == pd.Timestamp("2024-01-01 00:30")
    # Missing labels never become a false average or an interpolated label.
    raw = raw.drop(index=[3, 4, 5])
    raw = pd.concat([raw, raw.iloc[[0]].assign(timestamp=pd.Timestamp("2024-01-01 00:30"), total_power_kw=7)])
    result, _ = normalize_frame(raw, {"timezone": "UTC", "interval": "5min"})
    assert pd.isna(result.loc["2024-01-01 00:15", POWER])


def test_units_alias_mapping_and_optional_different_cadence():
    raw = raw_frame(5).rename(columns={POWER: "measured_load", "gpu_utilization": "gpu_ratio"})
    raw.measured_load *= 1000
    raw.gpu_ratio /= 100
    result, audit = normalize_frame(raw, {"timezone": "UTC", "columns": {POWER: "measured_load", "gpu_utilization": "gpu_ratio"},
        "units": {POWER: "W", "gpu_utilization": "fraction"}, "field_intervals": {"cpu_utilization": "30min"}})
    np.testing.assert_allclose(result[POWER], raw_frame(5)[POWER])
    np.testing.assert_allclose(result.gpu_utilization, raw_frame(5).gpu_utilization)
    assert result.cpu_utilization.isna().all()
    assert next(row for row in audit["fields"] if row["field"] == "cpu_utilization")["reason"] == "different_interval_not_split"


def test_optional_ambiguity_is_disabled_while_power_ambiguity_is_rejected():
    raw = raw_frame(10).assign(node_cpu_utilization=40)
    result, _ = normalize_frame(raw, {"timezone": "UTC"})
    assert result.cpu_utilization.isna().all()
    with pytest.raises(ContractError, match="匹配到多列"):
        normalize_frame(raw.assign(power_kw=raw[POWER]), {"timezone": "UTC"})


def test_reject_missing_power_duplicate_timestamp_jitter_and_missing_timezone():
    raw = raw_frame(10)
    with pytest.raises(ContractError, match="必须提供总功率"):
        normalize_frame(raw.drop(columns=POWER), {"timezone": "UTC"})
    with pytest.raises(ContractError, match="重复时间"):
        normalize_frame(pd.concat([raw, raw.iloc[[0]]]), {"timezone": "UTC"})
    bad = raw.copy(); bad.loc[0, "timestamp"] += pd.Timedelta(seconds=1)
    with pytest.raises(ContractError, match="偏离"):
        normalize_frame(bad, {"timezone": "UTC"})
    with pytest.raises(ContractError, match="缺少时区"):
        normalize_frame(raw, {})


def test_timezone_end_stamps_and_real_zeros():
    raw = raw_frame(4)
    raw.timestamp = pd.date_range("2024-01-01T08:15:00+08:00", periods=4, freq="15min")
    raw.gpu_utilization = 0
    result, _ = normalize_frame(raw, {"timestamp_position": "end"})
    assert result.index[0] == pd.Timestamp("2024-01-01")
    assert (result.gpu_utilization == 0).all()


def test_available_time_cannot_leak_to_inputs_and_training_boundaries(tmp_path):
    c = config(tmp_path)
    raw = raw_frame()
    raw["gpu_utilization__available_at"] = raw.timestamp + pd.Timedelta(days=30)
    raw.to_parquet(c["data"]["path"], index=False)
    frame, _, _, _ = load_dataset(c)
    origin = frame.index[200]
    x = model_input(frame, [origin], c)
    assert np.isfinite(x.past_total_power_kw[0, -2]) and np.isnan(x.past_total_power_kw[0, -1])
    assert np.isnan(x.past_features["gpu_utilization"]).all()
    changed = frame.copy()
    changed.loc[origin - STEP:, [POWER, *FEATURES]] = 1e12
    xx = model_input(changed, [origin], c)
    np.testing.assert_array_equal(x.past_total_power_kw, xx.past_total_power_kw)
    for field in FEATURES:
        np.testing.assert_array_equal(x.past_features[field], xx.past_features[field])
    train = plan_origins(frame, c, "train", 16)
    assert train[-1] + 16 * STEP + pd.Timedelta(minutes=15) <= pd.Timestamp("2024-01-07")


def test_bad_optional_availability_does_not_break_power():
    raw = raw_frame(5)
    raw["gpu_utilization__available_at"] = "garbage"
    frame, _ = normalize_frame(raw, {"timezone": "UTC"})
    assert frame.gpu_utilization.isna().all() and frame[POWER].notna().all()


def test_missing_field_policies_renormalize_and_all_missing_is_exact_main():
    main = np.full((10, 2), 100.)
    aux = {"gpu_utilization": np.full_like(main, 120), "cpu_utilization": np.full_like(main, 116)}
    quality = {name: np.ones(10) for name in FEATURES}
    y = np.full_like(main, 108); valid = np.ones_like(main, dtype=bool)
    policies = calibrate(main, aux, quality, y, valid, {"mape_threshold_kw": 1})
    all_present, weights = apply_policies(main, aux, quality, policies)
    assert np.mean(abs(y - all_present)) < np.mean(abs(y - main))
    assert np.all(weights["main"] >= .5)
    missing, weights = apply_policies(main, aux, quality, policies, drop=("gpu_utilization",))
    assert (weights["gpu_utilization"] == 0).all()
    np.testing.assert_allclose(sum(weights.values()), 1.)
    no_aux, _ = apply_policies(main, aux, quality, policies, drop=FEATURES)
    np.testing.assert_array_equal(main, no_aux)
    quality["gpu_utilization"][:] = 0
    quality["cpu_utilization"][:] = 0
    np.testing.assert_array_equal(apply_policies(main, aux, quality, policies)[0], main)


def test_output_and_cache_corruption_guards(tmp_path):
    c = config(tmp_path)
    _, _, _, cache = load_dataset(c)
    (cache / "metadata.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ContractError, match="哈希"):
        load_dataset(c)
    with pytest.raises(ContractError, match="原始数据目录"):
        protect_output(tmp_path / "original/sub/../output", raw_root=tmp_path / "original")
    with pytest.raises(ContractError, match="覆盖输入"):
        protect_output(tmp_path, [c["data"]["path"]])


def test_target_metadata_rejects_utilization_as_power(tmp_path):
    c = config(tmp_path)
    c["target"] = {"label_origin": "power_utilization"}
    with pytest.raises(ContractError, match="label_origin=power_utilization"):
        load_dataset(c)


def test_default_models_are_both_foundations_without_silent_substitution(tmp_path):
    from src.utils import load_config
    c = load_config("configs/experiments/standard_power.yaml")
    assert c["main"]["models"] == ["chronos2", "tirex2"]
    c["main"]["weights_cache"] = str(tmp_path / "empty_weights")
    with pytest.raises(FileNotFoundError):
        PowerModelTrainer(method_config(c))


@pytest.fixture(scope="module")
def completed(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("standard_backend")
    c = config(tmp_path)
    path = run_standard(c)
    return c, path


def test_full_run_metrics_freeze_missing_fields_and_source_independence(completed):
    c, path = completed
    assert read_json(path / "manifest.json")["status"] == "completed"
    assert read_json(path / "test_report.json")["all_missing_aux_equals_main_exactly"]
    p = pd.read_parquet(path / "predictions.parquet")
    for horizon, part in p.groupby("horizon"):
        main = part[part.model == "main_power"].reset_index(drop=True)
        no_aux = part[part.model == "without_all_auxiliary"].reset_index(drop=True)
        np.testing.assert_array_equal(main.predicted, no_aux.predicted)
        for _, candidate in part.groupby("model"):
            for field in ("origin_timestamp", "timestamp", "lead", "actual", "valid_label"):
                np.testing.assert_array_equal(candidate[field].to_numpy(), main[field].to_numpy())
    weights = pd.read_parquet(path / "effective_weights.parquet")
    np.testing.assert_allclose(weights[["main", *FEATURES]].sum(axis=1), 1)
    assert weights.main.min() >= .5
    assert "acmetrace" not in json.dumps(read_json(path / "deploy/metadata.json")).lower()


def test_frozen_runtime_equals_offline_and_handles_power_only(completed):
    c, path = completed
    raw = pd.read_parquet(c["data"]["path"])
    runtime = ForecastRuntime(path / "deploy")
    origin = pd.Timestamp("2024-01-10")
    rows = raw[(raw.timestamp >= origin - 96 * STEP) & (raw.timestamp < origin)].copy()
    rows.timestamp = rows.timestamp.map(iso)
    payload = {"issued_at": iso(origin), "horizons": ["15min", "4h"], "observations": rows.to_dict("records")}
    reply = runtime.forecast(payload)
    p = pd.read_parquet(path / "predictions.parquet")
    expected = p[(p.model == "standard_power") & (p.origin_timestamp == origin) & (p.horizon == "4h")].predicted
    np.testing.assert_allclose([row[POWER] for row in reply["forecasts"]["4h"]["points"]], expected, rtol=1e-6, atol=1e-5)
    for row in payload["observations"]:
        for field in FEATURES:
            row.pop(field, None)
    power_only = runtime.forecast(payload)
    assert power_only["forecasts"]["4h"]["effective_weights"]["main"] == 1
    assert power_only["forecasts"]["4h"]["available_auxiliary_fields"] == []
    payload["observations"].append({"timestamp": iso(origin), POWER: 500})
    with pytest.raises(ContractError, match="不能输入未来"):
        runtime.forecast(payload)


def test_relocated_export_needs_no_training_inputs_and_detects_tampering(completed, tmp_path):
    _, path = completed
    output = export_backend(path / "deploy", tmp_path / "portable")
    assert (output / "requirements-runtime.txt").exists()
    assert not list(output.rglob("*.parquet"))
    assert (output / "src/standardized/web/index.html").is_file()
    assert not (output / "src/standardized/pipeline.py").exists()
    assert not (output / "scripts/run_experiment.py").exists()
    raw = raw_frame(96)
    origin = raw.timestamp.iloc[-1] + 2 * STEP
    raw.timestamp = raw.timestamp.map(iso)
    source = tmp_path / "request.json"
    source.write_text(json.dumps({"issued_at": iso(origin), "observations": raw.to_dict("records")}), encoding="utf-8")
    response = tmp_path / "response.json"
    dependencies = [entry for entry in sys.path if Path(entry).name.lower() == "site-packages"]
    launcher = f"import runpy, sys; sys.path.extend({dependencies!r}); runpy.run_module('scripts.standard_power', run_name='__main__')"
    child = subprocess.run(
        [sys.executable, "-IB", "-c", "import sys; sys.path.insert(0, '.'); " + launcher,
         "forecast", "--bundle", "deploy", "--input", str(source), "--output", str(response)],
        cwd=output, capture_output=True, timeout=90,
    )
    assert child.returncode == 0, child.stderr.decode("utf-8", errors="replace")
    assert read_json(response)["forecasts"]["15min"]["points"][0]["interval_start"] == iso(origin)
    model = next((output / "deploy/model/models").glob("*.json"))
    model.write_text("{}", encoding="utf-8")
    with pytest.raises(ContractError, match="哈希"):
        verify_bundle(output / "deploy")


def test_normal_entrypoint_runs_standard_backend_and_displays_saved_mape(tmp_path, capsys):
    from scripts.run_experiment import main
    c = config(tmp_path, raw_frame()[["timestamp", POWER]])
    c["horizons"] = {"15min": 1}
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(c), encoding="utf-8")
    assert main(["--config", str(p)]) == 0
    run = next(Path(c["output_root"]).iterdir())
    assert main(["--results", str(run)]) == 0
    assert main(["--results", "latest", "--output", c["output_root"]]) == 0
    assert "MAPE" in capsys.readouterr().out


def test_normal_entrypoint_missing_input_has_readable_error(tmp_path, capsys):
    from scripts.run_experiment import main
    c = config(tmp_path)
    c["data"]["path"] = str(tmp_path / "missing.csv")
    path = tmp_path / "missing.yaml"
    path.write_text(yaml.safe_dump(c), encoding="utf-8")
    assert main(["--config", str(path)]) == 1
    assert "missing.csv" in capsys.readouterr().err


def test_hdsf_standard_cli_freezes_and_replays_all_horizons(tmp_path, capsys):
    from scripts.run_experiment import main

    raw = raw_frame(96 * 24)
    c = config(tmp_path, raw)
    c['main'] = {'models': ['persistence', 'seasonal'], 'fusion': 'hdsf'}
    c['horizons'] = {'15min': 1, '4h': 16, '24h': 96, '3d': 288}
    c['protocol'].update(validation_end='2024-01-17T00:00:00Z', test_end='2024-01-25T00:00:00Z',
                         evaluation_stride_points=16, train_stride_points=16)
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(c, sort_keys=False), encoding='utf-8')
    assert main(['--config', str(path)]) == 0
    run = next(Path(c['output_root']).iterdir())
    assert main(['--results', str(run)]) == 0
    assert 'HDSF' in capsys.readouterr().out

    state = read_json(run / 'deploy/model/model.json')
    assert set(state['hdsf_states']) == set(c['horizons'])
    for horizon, expected_segments in zip(c['horizons'], (1, 1, 2, 6)):
        entry = state['hdsf_states'][horizon]
        assert len(entry['calibration']['with_local']) == expected_segments
        assert read_json(run / 'deploy/model' / entry['local'])['params']['features'] == []
    assert read_json(run / 'test_report.json')['restored_before_test']
    assert not read_json(run / 'test_report.json')['test_used_for_selection']
    assert read_json(run / 'deploy/bundle.json')['main_fusion'] == 'hdsf'

    runtime = ForecastRuntime(run / 'deploy')
    origin = pd.Timestamp('2024-01-17')
    history = raw[(raw.timestamp >= origin - 96 * STEP) & (raw.timestamp < origin)].copy()
    history.timestamp = history.timestamp.map(iso)
    payload = {'issued_at': iso(origin), 'observations': history.to_dict('records')}
    reply = runtime.forecast(payload)
    power_only = runtime.forecast({**payload, 'observations': history[['timestamp', POWER]].to_dict('records')})
    predictions = pd.read_parquet(run / 'predictions.parquet')
    for horizon, forecast in reply['forecasts'].items():
        matching = predictions[(predictions.origin_timestamp == origin) & (predictions.horizon == horizon)]
        assert forecast['effective_weights']['main'] >= .5
        assert power_only['forecasts'][horizon]['effective_weights']['main'] == 1.
        for method, curve in (('standard_power', forecast), ('hdsf', power_only['forecasts'][horizon])):
            expected = matching.loc[matching.model == method, 'predicted']
            assert len(expected) == c['horizons'][horizon]
            np.testing.assert_allclose([point[POWER] for point in curve['points']], expected, rtol=1e-6)

    state_path = run / 'deploy/model' / state['hdsf_states']['24h']['local']
    state_path.write_text('{}', encoding='utf-8')
    with pytest.raises(ContractError, match='哈希'):
        ForecastRuntime(run / 'deploy')


def test_http_schema_forecast_and_bad_request(completed):
    import threading
    import urllib.error
    import urllib.request
    from src.standardized.runtime import create_server
    c, path = completed
    server = create_server(path / "deploy", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(url) as response:
            assert response.headers.get_content_type() == "text/html"
            assert b"PowerForecast" in response.read()
        with urllib.request.urlopen(url + "/v1/schema") as response:
            assert POWER in json.load(response)["properties"]["observations"]["items"]["required"]
        raw = pd.read_parquet(c["data"]["path"])
        origin = pd.Timestamp("2024-01-10")
        raw = raw[(raw.timestamp >= origin - 96 * STEP) & (raw.timestamp < origin)].copy()
        raw.timestamp = raw.timestamp.map(iso)
        payload = {"issued_at": iso(origin), "observations": raw.to_dict("records")}
        request = urllib.request.Request(url + "/v1/forecast", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request) as response:
            expected = json.load(response)
            assert POWER in expected["forecasts"]["15min"]["points"][0]

        # At a 15-minute reporting delay the latest usable interval starts 30 minutes before issue.
        csv_history = raw.iloc[:-1].iloc[::-1].copy()
        csv_history.loc[csv_history.index[0], POWER + "__available_at"] = iso(origin + STEP)
        contents = csv_history.to_csv(index=False).encode("utf-8-sig")
        request = urllib.request.Request(url + "/v1/forecast-csv", data=contents, headers={"Content-Type": "text/csv"})
        with urllib.request.urlopen(request) as response:
            csv_reply = json.load(response)
        assert csv_reply["issued_at"] == expected["issued_at"]
        assert csv_reply["uploaded_rows"] == len(csv_history)
        assert csv_reply["history"][-3][POWER] is not None
        assert csv_reply["history"][-2][POWER] is None  # Delayed explicitly.
        assert csv_reply["history"][-1][POWER] is None  # No row for the immediately preceding interval.
        assert set(csv_reply["forecasts"]) == set(c["horizons"])

        contents = b"timestamp,total_power_kw\n2024-01-10T00:00:00,10\n"
        request = urllib.request.Request(url + "/v1/forecast-csv", data=contents, headers={"Content-Type": "text/csv"})
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request)
        assert error.value.code == 400
        assert "缺少时区" in json.load(error.value)["detail"]

        payload["issued_at"] = "2024-01-10T00:00:01Z"
        request = urllib.request.Request(url + "/v1/forecast", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request)
        assert error.value.code == 400
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=5)
