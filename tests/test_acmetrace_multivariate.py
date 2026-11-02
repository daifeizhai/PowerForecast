"""Adversarial chronology/mask/replay tests; no synthetic research claims."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.acmetrace_multivariate import (
    ALL_FEATURES, STEP, add_labels, build_inputs, guard_output, parse_event_times,
    plan_intraday, replay_job_bins, target_spec, load_prepared,
)
from src.data.contracts import ContractError
from src.evaluation.acmetrace_multivariate import (
    run_suite, validate_config, verify_fairness, verify_suite,
)
from src.models.acmetrace_multivariate import AcmeTraceLightGBM, history_features, mape_score
from src.utils import load_config, read_json, sha256_file, write_json


def metadata():
    return {"label": {"measurement_boundary": "test cluster-IT proxy", "sampling_semantics": "15min interval mean"},
            "readiness": {"ready_for_training": False}, "timezone_metadata": {"timezone_verified": False}}


def frame(points=96 * 16):
    index = pd.date_range("2023-07-01", periods=points, freq="15min")
    t = np.arange(points)
    result = pd.DataFrame({n: 20 + 10*np.sin(t/20 + j) for j, n in enumerate(ALL_FEATURES)}, index=index)
    result["power_kw"] = 500 + 30*np.sin(t/17)
    result["power_coverage"] = 1.0
    return result


def test_completed_interval_and_extra_latency_mask_both_power_and_covariates():
    f = frame(32)
    inputs = build_inputs(f, pd.DatetimeIndex([f.index[8]]), 16, 8, 15, target_spec(metadata()))
    assert np.isnan(inputs.past_power_kw[0, -1])
    assert not inputs.past_power_valid[0, -1]
    assert np.isnan(inputs.past_covariates[0, -1]).all()
    assert not inputs.past_covariate_mask[0, -1].any()
    assert inputs.past_covariate_mask[0, -2].all()
    assert inputs.past_covariate_available_at[0, -2, 0] == inputs.origin_timestamps[0]


def test_future_poisoning_cannot_change_history_features():
    f = frame(64); origins = pd.DatetimeIndex([f.index[20]])
    first = build_inputs(f, origins, 16, 16, 15, target_spec(metadata()))
    changed = f.copy(); changed.loc[origins[0]:, :] = 1e12
    second = build_inputs(changed, origins, 16, 16, 15, target_spec(metadata()))
    x, _ = history_features(first, ALL_FEATURES, [2, 4, 8], [4, 8])
    y, _ = history_features(second, ALL_FEATURES, [2, 4, 8], [4, 8])
    np.testing.assert_array_equal(x, y)
    # A's features must be independent of ALL historical runtime values too.
    changed.loc[:, list(ALL_FEATURES)] = -999999
    third = build_inputs(changed, origins, 16, 16, 15, target_spec(metadata()))
    a, _ = history_features(first, (), [2, 4, 8], [4, 8])
    b, _ = history_features(third, (), [2, 4, 8], [4, 8])
    np.testing.assert_array_equal(a, b)


def test_missing_runtime_is_nan_and_observed_fraction_not_real_zero():
    f = frame(64); f.loc[:, "node_cpu_utilization"] = np.nan
    inputs = build_inputs(f, pd.DatetimeIndex([f.index[20]]), 16, 16, 0, target_spec(metadata()))
    x, names = history_features(inputs, ["node_cpu_utilization"], [2, 4], [4])
    assert np.isnan(x[0, names.index("node_cpu_utilization__lag_2")])
    assert x[0, names.index("node_cpu_utilization__observed_fraction_4")] == 0
    f.loc[:, "node_cpu_utilization"] = 0
    observed = build_inputs(f, pd.DatetimeIndex([f.index[20]]), 16, 16, 0, target_spec(metadata()))
    assert observed.past_covariate_mask[:, :, ALL_FEATURES.index("node_cpu_utilization")].all()


def test_half_open_job_overlap_and_submissions_include_zero_duration():
    events = pd.DataFrame({"job_id": [1, 2, 3, 4], "gpu_num": [2, 4, 8, 16],
        "submit_time": ["2023-07-01T00:00:00Z"] * 4,
        "start_time": ["2023-07-01T00:00:00Z", "2023-07-01T00:16:00Z", "2023-07-01T00:25:00Z", "2023-07-01T00:29:00Z"],
        "end_time": ["2023-07-01T00:15:00Z", "2023-07-01T00:20:00Z", "2023-07-01T00:25:00Z", None]})
    grid = pd.date_range("2023-07-01", periods=3, freq="15min")
    result, audit = replay_job_bins(events, grid)
    assert result.job_active_count.tolist() == [1, 2, 1]
    assert result.job_active_gpu_num.tolist() == [2, 20, 16]
    assert result.job_submitted_count.tolist() == [4, 0, 0]
    assert audit["missing_end"] == 1 and audit["zero_duration"] == 1


def test_future_completion_and_submission_events_do_not_change_past_bins():
    grid = pd.date_range("2023-07-01", periods=5, freq="15min")
    events = pd.DataFrame({"job_id": [1], "gpu_num": [2], "submit_time": ["2023-07-01T00:00:00Z"],
                           "start_time": ["2023-07-01T00:00:00Z"], "end_time": ["2023-07-01T01:30:00Z"]})
    before, _ = replay_job_bins(events, grid)
    events["end_time"] = "2023-07-02T01:30:00Z"
    events = pd.concat([events, pd.DataFrame({"job_id": [2], "gpu_num": [8],
                       "submit_time": ["2023-07-02T00:00:00Z"], "start_time": ["2023-07-02T01:00:00Z"],
                       "end_time": ["2023-07-02T02:00:00Z"]})], ignore_index=True)
    after, _ = replay_job_bins(events, grid)
    pd.testing.assert_frame_equal(before, after)


def test_naive_event_timestamp_and_raw_root_output_are_rejected(tmp_path):
    with pytest.raises(ContractError, match="offset"):
        parse_event_times(pd.Series(["2023-07-01 00:00:00"]))
    raw = (tmp_path / "external_snapshot").resolve()
    with pytest.raises(ContractError, match="raw root"):
        guard_output(raw / "new_results", [], raw)
    input_file = (tmp_path / "data.parquet").resolve()
    with pytest.raises(ContractError, match="input"):
        guard_output(tmp_path, [input_file], raw)


def test_training_complete_horizon_and_label_latency_stay_before_cutoff():
    f = frame(); cutoff = f.index[96*7]
    origins = plan_intraday(f, f.index[96], cutoff, horizon=288, context=96,
                           stride=8, latency_minutes=15, labels_available_by_end=True)
    assert origins[-1] + 288*STEP + pd.Timedelta(minutes=15) <= cutoff
    assert origins[-1] + 296*STEP + pd.Timedelta(minutes=15) > cutoff


def test_mape_excludes_fixed_near_zero_and_does_not_censor_bad_forecasts():
    score = mape_score([0, 0.5, 1, 10, 20, np.nan], [99, 99, 99, 12, 16, 0], [1, 1, 1, 1, 1, 0], 1)
    assert score["MAPE"] == pytest.approx(20)
    assert score["mape_n"] == 2 and score["mape_excluded"] == 3
    assert mape_score([0], [0], [True], 1)["MAPE"] is None
    with pytest.raises(ContractError, match="Nonfinite"):
        mape_score([10], [np.nan], [True], 1)


def test_suite_config_rejects_overlapping_split_and_wrong_horizon():
    c = load_config("configs/experiments/acmetrace_multivariate.yaml")
    c["protocol"]["validation_end"] = c["protocol"]["train_end"]
    with pytest.raises(ContractError, match="chronological"):
        validate_config(c)
    c = load_config("configs/experiments/acmetrace_multivariate.yaml")
    c["horizons"]["3d"] = 16
    with pytest.raises(ContractError, match="Horizon"):
        validate_config(c)


@pytest.mark.parametrize("defect", ["duplicate", "unit", "coverage", "hash", "none"])
def test_prepared_loader_checks_alignment_units_identity_and_masks(tmp_path, defect):
    c = load_config("configs/experiments/acmetrace_multivariate.yaml")
    f = frame(32)
    power = f[["power_kw"]].rename_axis("timestamp").reset_index()
    power["site_id"] = "acmetrace"; power["power_valid"] = True; power["coverage_ratio"] = 1.0
    features = f[list(ALL_FEATURES)].rename_axis("timestamp").reset_index().melt(id_vars="timestamp", var_name="feature_name", value_name="feature_value")
    features["domain_id"] = "acmetrace_seren"; features["observed_mask"] = True; features["coverage_ratio"] = 1.0
    features["unit"] = features.feature_name.map(lambda n: "percent" if "utilization" in n else "unverified_rate" if "_rate" in n else "gpu_count" if n == "job_active_gpu_num" else "count")
    features.loc[0, ["observed_mask", "feature_value"]] = [False, 1e9]
    if defect == "duplicate": features = pd.concat([features, features.iloc[[1]]], ignore_index=True)
    if defect == "unit": features.loc[1, "unit"] = "wrong_unit"
    if defect == "coverage": features.loc[1, "coverage_ratio"] = np.nan
    raw = tmp_path / "raw_snapshot"; raw.mkdir()
    pd.DataFrame({"job_id": [1], "gpu_num": [2], "submit_time": ["2023-07-01T00:00:00Z"],
                  "start_time": ["2023-07-01T00:00:00Z"], "end_time": ["2023-07-01T00:15:00Z"]}).to_csv(raw / "jobs.csv", index=False)
    power.to_parquet(tmp_path / "power.parquet", index=False); features.to_parquet(tmp_path / "features.parquet", index=False)
    meta = metadata()
    meta.update(synthetic=False, bounded_debug=False, domain_id="acmetrace_seren")
    meta["label"].update(target_scope="it", label_origin="component_sum", unit="kW", unit_verified=False)
    meta["artifacts"] = {"power_parquet": {"sha256": sha256_file(tmp_path / "power.parquet")},
                         "features_parquet": {"sha256": "bad" if defect == "hash" else sha256_file(tmp_path / "features.parquet")}}
    write_json(tmp_path / "metadata.json", meta)
    for key, filename in (("power", "power.parquet"), ("features", "features.parquet"), ("metadata", "metadata.json")):
        c["data"][key] = str(tmp_path / filename)
    c["data"].update(raw_root=str(raw), job_trace="jobs.csv")
    c["output_root"] = str(tmp_path / "runs")
    if defect != "none":
        with pytest.raises(ContractError): load_prepared(c)
    else:
        loaded, _, _ = load_prepared(c)
        assert np.isnan(loaded.loc[f.index[0], ALL_FEATURES[0]])


def test_full_lifecycle_fairness_saved_metrics_and_tamper_detection(tmp_path, monkeypatch):
    pytest.importorskip("lightgbm"); pytest.importorskip("matplotlib")
    import src.evaluation.acmetrace_multivariate as runner
    f = frame(); meta = metadata(); identity = {"test": "synthetic engineering fixture"}
    monkeypatch.setattr(runner, "load_prepared", lambda _: (f, meta, {"identity": identity, "job_replay": {"changed_bins_vs_prepared": {}}}))
    c = load_config("configs/experiments/acmetrace_multivariate.yaml")
    c["output_root"] = str(tmp_path / "runs")
    c["protocol"].update(study_start="2023-07-01", train_end="2023-07-07", validation_end="2023-07-11", test_end="2023-07-17",
                         train_stride_points=96, evaluation_stride_points=96)
    c["ablations"] = ["jobs"]
    c["model"]["candidates"] = [{"num_leaves": 3, "num_boost_round": 3, "min_data_in_leaf": 5}]
    # Test fixture outputs are never cited as real research results.
    path = run_suite(c)
    assert read_json(path / "manifest.json")["status"] == "completed"
    predictions = pd.read_parquet(path / "predictions.parquet")
    verify_fairness(predictions)
    scores = pd.read_csv(path / "metrics.csv")
    assert not {"WAPE", "MAE", "RMSE"} & set(scores)
    assert set(scores.model) == {"A", "B", "C", "C_no_jobs", "persistence"}
    assert read_json(path / "test_report.json")["saved_prediction_metrics_exact"]
    # Standalone final-test may only restore; it must never fit or overwrite
    # the original frozen run. Match every forecast exactly (run IDs differ).
    original_fit = AcmeTraceLightGBM.fit
    def forbidden_fit(*args, **kwargs):
        raise AssertionError("Final test must not fit")
    monkeypatch.setattr(AcmeTraceLightGBM, "fit", forbidden_fit)
    restored_path = run_suite(c, phase="final-test", frozen_run=str(path))
    assert restored_path != path
    restored = pd.read_parquet(restored_path / "predictions.parquet")
    pd.testing.assert_frame_equal(predictions.drop(columns="run_id"), restored.drop(columns="run_id"))
    assert (restored_path / "feature_importance.csv").exists()
    assert (restored_path / "lag_correlations_train.csv").exists()
    monkeypatch.setattr(AcmeTraceLightGBM, "fit", original_fit)
    changed = predictions.copy()
    row = changed.index[changed.model == "B"][0]; changed.loc[row, "valid_label"] = False
    with pytest.raises(ContractError, match="different"):
        verify_fairness(changed)
    state = read_json(path / "experiment_state.json")
    child = path / state["models"][0]["path"] / "model_state" / "state.json"
    child.write_text(child.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(Exception, match="SHA256"):
        verify_suite(path, c, identity)
