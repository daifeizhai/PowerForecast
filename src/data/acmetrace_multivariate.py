"""Seren intraday windows with explicit completed-bin availability.

The existing prepared monitor tables are read-only. Only the small job event
table is replayed: the historical float-nanosecond activity product is not used.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.data.contracts import (
    ContractError, ForecastBatch, ForecastInputs, InsufficientDataError,
    LabelOrigin, TargetKind, TargetScope, TargetSpec,
)
from src.utils import read_json, resolve_path, sha256_file

STEP = pd.Timedelta(minutes=15)
FEATURE_GROUPS = {
    "gpu": ("gpu_utilization",),
    "cpu": ("node_cpu_utilization",),
    "memory": ("node_memory_utilization",),
    "network": ("node_ib_receive_rate", "node_ib_send_rate"),
    "jobs": ("job_active_count", "job_active_gpu_num", "job_submitted_count"),
}
ALL_FEATURES = tuple(n for group in FEATURE_GROUPS.values() for n in group)


def utc_stamp(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ContractError("Missing timestamp")
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    if stamp.value % STEP.value:
        raise ContractError(f"Timestamp is not on the 15-minute grid: {stamp}")
    return stamp


def parse_event_times(values: pd.Series) -> pd.DatetimeIndex:
    """Reject timezone guessing; missing event times remain NaT."""
    text = values.astype("string")
    present = text.notna() & text.str.strip().ne("")
    explicit = text.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True, na=False)
    if (present & ~explicit).any():
        raise ContractError("Job timestamps require an explicit UTC offset")
    result = pd.DatetimeIndex(pd.to_datetime(text, utc=True, format="mixed", errors="coerce"))
    if (present.to_numpy() & result.isna()).any():
        raise ContractError("Unparseable job timestamp")
    return result.tz_convert("UTC").tz_localize(None).as_unit("ns")


def replay_job_bins(events: pd.DataFrame, grid: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict]:
    """Count jobs with any positive overlap with [bin_start, bin_end).

    A start is visible at its event time, a completion only at its event time.
    An absent end leaves a started job active; final state/duration/gpu_time are
    never read. This is conditional on prompt scheduler-event delivery, since
    the released trace provides no event-ingestion timestamps.
    """
    if events["job_id"].isna().any() or events["job_id"].duplicated().any():
        raise ContractError("Job IDs must be present and unique")
    submit = parse_event_times(events["submit_time"])
    start = parse_event_times(events["start_time"])
    end = parse_event_times(events["end_time"])
    gpu = pd.to_numeric(events["gpu_num"], errors="coerce").to_numpy(float)
    if not np.isfinite(gpu).all() or (gpu < 0).any():
        raise ContractError("Missing/negative GPU requests cannot be assumed zero")
    if ((~start.isna()) & (~submit.isna()) & (start < submit)).any():
        raise ContractError("A job starts before submission")
    if ((~start.isna()) & (~end.isna()) & (end < start)).any():
        raise ContractError("A job ends before its start")
    first_bin = grid[0].value // STEP.value
    n = len(grid)
    # All arithmetic stays int64 nanoseconds, including exact boundary end-1.
    start_ns, end_ns = start.asi8.copy(), end.asi8.copy()
    end_ns[end.isna()] = grid[-1].value + STEP.value
    valid = (~start.isna()) & (end_ns > start_ns)
    left = start_ns[valid] // STEP.value - first_bin
    right = (end_ns[valid] - 1) // STEP.value - first_bin
    overlaps = (left < n) & (right >= 0)
    left, right = np.maximum(left[overlaps], 0), np.minimum(right[overlaps], n - 1)
    result = pd.DataFrame(index=grid)
    for name, weights in (("job_active_count", np.ones(valid.sum())),
                          ("job_active_gpu_num", gpu[valid])):
        diff = np.zeros(n + 1, float)
        np.add.at(diff, left, weights[overlaps])
        np.add.at(diff, right + 1, -weights[overlaps])
        result[name] = np.cumsum(diff[:-1])
    bins = submit.asi8[~submit.isna()] // STEP.value - first_bin
    result["job_submitted_count"] = np.bincount(bins[(bins >= 0) & (bins < n)], minlength=n)
    return result, {
        "rows": len(events), "missing_start": int(start.isna().sum()),
        "missing_end": int(end.isna().sum()),
        "zero_duration": int(((~start.isna()) & (~end.isna()) & (start == end)).sum()),
        "definition": "any positive overlap with half-open bin; integer nanoseconds",
        "availability_assumption": "scheduler start/end/submission events delivered at event time",
        "unverified": "event ingestion latency and trace completeness; job GPU count is an activity proxy",
    }


def guard_output(root: str | Path, inputs: Sequence[Path], raw_root: Path) -> Path:
    destination = resolve_path(root)
    if destination == raw_root or raw_root in destination.parents:
        raise ContractError(f"Output must stay outside raw root: {destination}")
    if "raw" in [part.lower() for part in destination.parts] and "data" in [part.lower() for part in destination.parts]:
        raise ContractError("Output under data/raw is forbidden")
    for source in inputs:
        if destination == source or destination in source.parents:
            raise ContractError("Output cannot contain an input artifact")
    return destination


def load_prepared(config: Mapping[str, Any]) -> tuple[pd.DataFrame, dict, dict]:
    data = config["data"]
    paths = {name: resolve_path(data[name]) for name in ("power", "features", "metadata")}
    meta = read_json(paths["metadata"])
    label = meta["label"]
    if (meta.get("synthetic") or meta.get("bounded_debug") or
        label.get("target_scope") != "it" or label.get("label_origin") != "component_sum" or
        label.get("unit") != "kW" or label.get("unit_verified") is not False):
        raise ContractError("Expected non-debug Seren cluster-IT proxy with unverified inferred units")
    power = pd.read_parquet(paths["power"])
    stamps = pd.DatetimeIndex(power["timestamp"])
    if stamps.tz is not None or not stamps.is_unique or not stamps.is_monotonic_increasing:
        raise ContractError("Power requires a sorted unique UTC-naive grid")
    if stamps.isna().any() or len(stamps) < 2 or not (np.diff(stamps.asi8) == STEP.value).all():
        raise ContractError("Power grid must be continuous at 15 minutes")
    if power["site_id"].nunique() != 1 or not pd.api.types.is_bool_dtype(power["power_valid"]):
        raise ContractError("Expected one site and an explicit boolean power mask")
    f = pd.read_parquet(paths["features"])
    if (f["domain_id"] != meta["domain_id"]).any() or f.duplicated(["timestamp", "feature_name"]).any():
        raise ContractError("Ambiguous feature domain/timestamp")
    if set(f["feature_name"]) != set(ALL_FEATURES) or not pd.api.types.is_bool_dtype(f["observed_mask"]):
        raise ContractError("Expected all eight prepared features and boolean masks")
    if not pd.DatetimeIndex(f["timestamp"].unique()).difference(stamps).empty:
        raise ContractError("Feature timestamps outside power grid")
    expected_units = {n: ("percent" if "utilization" in n else "unverified_rate" if "_rate" in n else "gpu_count" if n == "job_active_gpu_num" else "count") for n in ALL_FEATURES}
    for name, unit in expected_units.items():
        if set(f.loc[f["feature_name"] == name, "unit"]) != {unit}:
            raise ContractError(f"Unexpected unit for {name}; no implicit unit conversion")
    for values in (power["coverage_ratio"], f["coverage_ratio"]):
        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ContractError("Coverage must be finite and in [0,1]")
    f = f.copy()
    f.loc[~f["observed_mask"] | (f["coverage_ratio"] < data["min_feature_coverage"]), "feature_value"] = np.nan
    if np.isinf(f["feature_value"].to_numpy(float)).any():
        raise ContractError("Infinite runtime feature")
    for name in ALL_FEATURES:
        rows = f["feature_name"] == name
        values = f.loc[rows, "feature_value"]
        if ((values < 0) | ((values > 100) if "utilization" in name else False)).any():
            raise ContractError(f"Out-of-range runtime feature: {name}")
    frame = f.pivot(index="timestamp", columns="feature_name", values="feature_value").reindex(stamps)
    frame["power_kw"] = np.where(power["power_valid"] & (power["coverage_ratio"] >= data["min_power_coverage"]), power["power_kw"], np.nan)
    frame["power_coverage"] = power["coverage_ratio"].to_numpy(float)
    identity = {name: {"path": str(p), "sha256": sha256_file(p)} for name, p in paths.items()}
    for name, key in (("power", "power_parquet"), ("features", "features_parquet")):
        if identity[name]["sha256"] != meta["artifacts"][key]["sha256"]:
            raise ContractError(f"Prepared {name} hash differs from its metadata")
    raw_root = resolve_path(os.environ.get("ACMETRACE_RAW_ROOT", data["raw_root"]))
    job = raw_root / data["job_trace"]
    identity["jobs"] = {"path": str(job), "sha256": sha256_file(job)}
    events = pd.read_csv(job, usecols=["job_id", "gpu_num", "submit_time", "start_time", "end_time"])
    jobs, job_audit = replay_job_bins(events, stamps)
    old_jobs = frame[list(FEATURE_GROUPS["jobs"])].copy()
    frame[list(jobs.columns)] = jobs
    job_audit["changed_bins_vs_prepared"] = {n: int((old_jobs[n] != jobs[n]).sum()) for n in jobs}
    guard_output(config["output_root"], [*paths.values(), job], raw_root)
    return frame, meta, {"identity": identity, "job_replay": job_audit}


def target_spec(meta: Mapping[str, Any]) -> TargetSpec:
    label = meta["label"]
    return TargetSpec(kind=TargetKind.ACTIVE_POWER, scope=TargetScope.IT, unit="kW",
                      label_origin=LabelOrigin.COMPONENT_SUM,
                      measurement_boundary=label["measurement_boundary"],
                      sampling_semantics=label["sampling_semantics"],
                      notes="cluster-IT, inferred W to kW; unit and site timezone unverified")


def build_inputs(frame: pd.DataFrame, origins: pd.DatetimeIndex, horizon: int,
                 context: int, latency_minutes: int, spec: TargetSpec) -> ForecastInputs:
    """Intraday counterpart of windows.py using the same ForecastInputs contract."""
    if latency_minutes < 0 or context < 1 or horizon < 1 or len(origins) < 1:
        raise ContractError("Invalid window dimensions/latency")
    origins = pd.DatetimeIndex([utc_stamp(t) for t in origins])
    if not origins.is_unique or not origins.is_monotonic_increasing:
        raise ContractError("Origins must be sorted and unique")
    history = origins.asi8[:, None] - np.arange(context, 0, -1)[None, :] * STEP.value
    future = origins.asi8[:, None] + np.arange(horizon)[None, :] * STEP.value
    if history.min() < frame.index[0].value or history.max() > frame.index[-1].value:
        raise InsufficientDataError("Context outside data coverage")
    past = frame.reindex(pd.DatetimeIndex(history.ravel()))
    available = history + STEP.value + pd.Timedelta(minutes=latency_minutes).value
    usable = available <= origins.asi8[:, None]
    power = past["power_kw"].to_numpy(float).reshape(history.shape)
    power = np.where(usable, power, np.nan)
    cov = past[list(ALL_FEATURES)].to_numpy(float).reshape(*history.shape, len(ALL_FEATURES))
    cov = np.where(usable[:, :, None], cov, np.nan)
    return ForecastInputs(
        past_power_kw=power, past_power_valid=np.isfinite(power),
        past_timestamps=history.astype("datetime64[ns]"), origin_timestamps=origins.to_numpy(),
        target_timestamps=future.astype("datetime64[ns]"), target_spec=spec,
        domain_ids=("acmetrace_seren",) * len(origins), dataset_id="acmetrace_seren_target",
        past_covariates=cov, past_covariate_mask=np.isfinite(cov), covariate_names=ALL_FEATURES,
        past_covariate_available_at=np.broadcast_to(available[:, :, None], cov.shape).astype("datetime64[ns]"),
        metadata={"reporting_latency_minutes": latency_minutes, "power_available_at_checked": True},
    )


def add_labels(frame: pd.DataFrame, inputs: ForecastInputs) -> ForecastBatch:
    y = frame["power_kw"].reindex(pd.DatetimeIndex(inputs.target_timestamps.ravel())).to_numpy(float).reshape(inputs.target_timestamps.shape)
    return ForecastBatch(inputs=inputs, targets_kw=y, target_valid_mask=np.isfinite(y))


def plan_intraday(frame: pd.DataFrame, start: Any, end: Any, *, horizon: int, context: int,
                  stride: int, latency_minutes: int, labels_available_by_end: bool) -> pd.DatetimeIndex:
    """Half-open split; all H complete target bins must end before its cutoff."""
    start, end = utc_stamp(start), utc_stamp(end)
    if stride < 1 or start >= end:
        raise ContractError("Invalid origin cadence/split")
    extra = pd.Timedelta(minutes=latency_minutes) if labels_available_by_end else pd.Timedelta(0)
    last = end - horizon * STEP - extra
    origins = pd.date_range(start, last, freq=stride * STEP)
    keep = []
    for origin in origins:
        history = frame["power_kw"].reindex(pd.date_range(origin - context * STEP, periods=context, freq=STEP))
        available = history.index + STEP + pd.Timedelta(minutes=latency_minutes) <= origin
        # A history-only rule, shared by every feature group; no test labels used.
        if (history.notna().to_numpy() & available).sum() >= max(2, int(0.8 * context)):
            keep.append(origin)
    if not keep:
        raise InsufficientDataError("No feasible origins; never shorten the requested horizon")
    return pd.DatetimeIndex(keep)
