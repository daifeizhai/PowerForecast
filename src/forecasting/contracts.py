"""The same origin-safe input contract for training, replay and live requests."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.data.contracts import ContractError, ForecastBatch, ForecastInputs, LabelOrigin, TargetKind, TargetScope, TargetSpec

STEP_NS = 900_000_000_000
STEP = pd.Timedelta(STEP_NS, unit="ns")
BASE_FEATURES = {
    "gpu_utilization": {"unit": "percent", "min": 0, "max": 100},
    "node_cpu_utilization": {"unit": "percent", "min": 0, "max": 100},
    "node_memory_utilization": {"unit": "percent", "min": 0, "max": 100},
    "node_ib_receive_rate": {"unit": "unverified_rate", "min": 0},
    "node_ib_send_rate": {"unit": "unverified_rate", "min": 0},
    "job_active_count": {"unit": "count", "min": 0},
    "job_active_gpu_num": {"unit": "gpu_count", "min": 0},
    "job_submitted_count": {"unit": "count", "min": 0},
    "job_queued_count": {"unit": "count", "min": 0},
    "job_queued_gpu_num": {"unit": "gpu_count", "min": 0},
    "job_started_count": {"unit": "count", "min": 0},
    "job_started_gpu_num": {"unit": "gpu_count", "min": 0},
    "server_power_p10_kw": {"unit": "kW_inferred", "min": 0},
    "server_power_p90_kw": {"unit": "kW_inferred", "min": 0},
    "server_reporting_fraction": {"unit": "ratio", "min": 0, "max": 1},
}
HORIZONS = {"15min": 1, "4h": 16, "24h": 96, "3d": 288}


def timestamp(value: Any, *, explicit: bool = False, grid: bool = True) -> pd.Timestamp:
    t = pd.Timestamp(value)
    if pd.isna(t):
        raise ContractError("timestamp must not be missing")
    if explicit and t.tzinfo is None:
        raise ContractError("API timestamps require Z or an explicit UTC offset")
    if t.tzinfo is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    if grid and t.value % STEP_NS:
        raise ContractError("timestamp must be on the 15-minute UTC grid")
    return t


def iso(value: Any) -> str:
    return timestamp(value, grid=False).isoformat() + "Z"


def spec_from_metadata(meta: Mapping[str, Any]) -> TargetSpec:
    label = meta["label"]
    return TargetSpec(kind=TargetKind.ACTIVE_POWER, scope=TargetScope(label.get("target_scope", "it")),
                      unit="kW", label_origin=LabelOrigin(label.get("label_origin", "component_sum")),
                      measurement_boundary=label["measurement_boundary"], sampling_semantics=label["sampling_semantics"],
                      notes=f"unit_verified={label.get('unit_verified', False)}; model target identity is immutable")


def build_inputs(frame: pd.DataFrame, origins: Sequence, h: int, context: int,
                 features: Sequence[str], latency_minutes: int, metadata: dict) -> ForecastInputs:
    if h < 1 or context < 5 or latency_minutes < 0 or not len(origins):
        raise ContractError("Invalid horizon/context/latency")
    if not isinstance(frame.index, pd.DatetimeIndex) or not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ContractError("History must have a sorted, unique DatetimeIndex")
    origin = pd.DatetimeIndex([timestamp(t) for t in origins]).as_unit("ns")
    past_ns = origin.asi8[:, None] - np.arange(context, 0, -1)[None, :] * STEP_NS
    future_ns = origin.asi8[:, None] + np.arange(h)[None, :] * STEP_NS
    history = frame.reindex(pd.DatetimeIndex(past_ns.ravel()))
    default_avail = past_ns + STEP_NS + int(latency_minutes) * 60_000_000_000
    def availability(name):
        column = name + "__available_at"
        if column not in history:
            return default_avail
        values = pd.to_datetime(history[column]).to_numpy(dtype="datetime64[ns]").reshape(past_ns.shape)
        ns = values.astype("int64")
        supplied = ns != np.iinfo("int64").min
        if np.any(supplied & (ns < past_ns + STEP_NS)):
            raise ContractError(f"{name}: interval mean cannot be available before interval end")
        return np.where(supplied, ns, default_avail)
    power = history["power_kw"].to_numpy(float).reshape(past_ns.shape)
    pavail = availability("power_kw")
    power = np.where(pavail <= origin.asi8[:, None], power, np.nan)
    if not np.isfinite(power).any(axis=1).all():
        raise ContractError("No completed, available historical power at this origin")
    cov = np.full((*past_ns.shape, len(features)), np.nan)
    available = np.zeros(cov.shape, dtype="int64")
    for j, name in enumerate(features):
        values = history[name].to_numpy(float).reshape(past_ns.shape) if name in history else np.full(past_ns.shape, np.nan)
        available[:, :, j] = availability(name)
        cov[:, :, j] = np.where(available[:, :, j] <= origin.asi8[:, None], values, np.nan)
    return ForecastInputs(past_power_kw=power, past_power_valid=np.isfinite(power),
        past_timestamps=past_ns.astype("datetime64[ns]"), origin_timestamps=origin.to_numpy(),
        target_timestamps=future_ns.astype("datetime64[ns]"), target_spec=spec_from_metadata(metadata),
        domain_ids=(metadata.get("domain_id", "power_series"),) * len(origin),
        dataset_id=metadata.get("dataset_id", "power_series"),
        past_covariates=cov if features else None, past_covariate_mask=np.isfinite(cov) if features else None,
        past_covariate_available_at=available.astype("datetime64[ns]") if features else None,
        covariate_names=tuple(features), metadata={"power_available_at_checked": True, "latency_minutes": latency_minutes})


def labels(frame: pd.DataFrame, inputs: ForecastInputs) -> ForecastBatch:
    y = frame.power_kw.reindex(pd.DatetimeIndex(inputs.target_timestamps.ravel())).to_numpy(float).reshape(inputs.target_timestamps.shape)
    return ForecastBatch(inputs=inputs, targets_kw=y, target_valid_mask=np.isfinite(y))


def origins_for(frame: pd.DataFrame, start: Any, end: Any, h: int, context: int,
                stride: int = 1, latency_minutes: int = 0, label_availability: bool = False,
                min_history_fraction: float = 0.8) -> tuple[pd.DatetimeIndex, dict]:
    start, end = timestamp(start), timestamp(end)
    start = max(start, frame.index[0] + context * STEP)
    last = end - h * STEP - (pd.Timedelta(latency_minutes, unit="min") if label_availability else pd.Timedelta(0, unit="ns"))
    candidates = pd.date_range(start, last, freq=stride * STEP)
    good = []
    for t in candidates:
        history = frame.power_kw.reindex(pd.date_range(t - context * STEP, periods=context, freq=STEP))
        usable = history.notna().to_numpy() & ((history.index.asi8 + STEP_NS + latency_minutes*60_000_000_000) <= t.value)
        if usable.sum() >= max(2, int(context * min_history_fraction)):
            good.append(t)
    return pd.DatetimeIndex(good), {"candidate_origins": len(candidates), "accepted_origins": len(good),
                                  "rejected_history": len(candidates)-len(good), "stride_points": stride,
                                  "horizon_points": h, "context_points": context, "start": iso(start), "end_exclusive": iso(end)}


def request_history(payload: Mapping[str, Any], registry: Mapping[str, dict], *, max_rows: int = 10000) -> tuple[pd.DataFrame, pd.Timestamp, list[str]]:
    if payload.get("schema_version", 1) != 1:
        raise ContractError("Unsupported input schema_version")
    origin = timestamp(payload["issued_at"], explicit=True)
    rows = payload.get("observations")
    if not isinstance(rows, list) or not 1 <= len(rows) <= max_rows:
        raise ContractError("observations must be a nonempty bounded list")
    records, ignored = [], set()
    for row in rows:
        t = timestamp(row["timestamp"], explicit=True)
        # Future observations are rejected instead of silently being truncated.
        if t >= origin:
            raise ContractError("Observation interval must precede issued_at")
        record = {"timestamp": t}
        if "power_kw" in row.get("features", {}):
            raise ContractError("power_kw belongs at observation level, not inside features")
        for name, value in {"power_kw": row.get("power_kw"), **row.get("features", {})}.items():
            if name != "power_kw" and name not in registry:
                ignored.add(name); continue
            if isinstance(value, bool):
                raise ContractError(f"{name} must be numeric, not boolean")
            v = float(value) if value is not None else np.nan
            rules = registry.get(name, {"min": 0})
            if np.isinf(v) or (np.isfinite(v) and (v < rules.get("min", -np.inf) or v > rules.get("max", np.inf))):
                raise ContractError(f"{name} is out of its declared range")
            record[name] = v
            avail = row.get("feature_available_at", {}).get(name, row.get("available_at"))
            if avail is not None:
                a = timestamp(avail, explicit=True, grid=False)
                if a < t + STEP:
                    raise ContractError("A completed interval cannot be available before its end")
                record[name + "__available_at"] = a
        records.append(record)
    frame = pd.DataFrame(records).set_index("timestamp").sort_index()
    if not frame.index.is_unique:
        raise ContractError("Duplicate observation intervals in request")
    return frame, origin, sorted(ignored)
