"""Translate uploaded CSV observations into the standard online input contract."""
from __future__ import annotations

import csv
import io

import numpy as np
import pandas as pd

from src.data.contracts import ContractError
from src.standardized.data import FIELDS, POWER, parse_times
from src.standardized.time_grid import STEP, iso

MAX_OBSERVATIONS = 10_000
CSV_FIELDS = {"timestamp", "available_at", *FIELDS, *(f"{field}__available_at" for field in FIELDS)}


def parse_csv_observations(contents):
    """Parse uploaded observations without materializing an unbounded time grid."""
    try:
        source = io.StringIO(contents.decode("utf-8-sig"), newline="")
        reader = csv.reader(source, strict=True)
        columns = [column.strip() for column in next(reader, [])]
        if not {"timestamp", POWER}.issubset(columns):
            raise ContractError("CSV 必须包含 timestamp 和 total_power_kw 两列。")
        if len(columns) != len(set(columns)) or any(not column for column in columns):
            raise ContractError("CSV 列名必须非空且唯一。")
        selected = [(i, column) for i, column in enumerate(columns) if column in CSV_FIELDS]
        rows = []
        for values in reader:
            if not values:
                continue
            if len(values) != len(columns):
                raise ContractError(f"CSV 第 {reader.line_num} 行的列数与表头不一致。")
            rows.append({column: values[i].strip() or None for i, column in selected})
            if len(rows) > MAX_OBSERVATIONS:
                raise ContractError(f"CSV 最多支持 {MAX_OBSERVATIONS:,} 行观测。")
    except UnicodeDecodeError as exc:
        raise ContractError("请将 CSV 保存为 UTF-8 编码后再上传。") from exc
    except csv.Error as exc:
        raise ContractError(f"CSV 格式错误（第 {reader.line_num} 行）。") from exc
    if not rows:
        raise ContractError("CSV 需要至少一行观测数据。")

    times = parse_times([row["timestamp"] for row in rows])
    if times.has_duplicates:
        raise ContractError("CSV 有重复时间，每个区间只能提供一行观测。")
    if (times.asi8 % STEP.value).any():
        raise ContractError("timestamp 必须落在 15 分钟网格上，例如 09:00、09:15 或 09:30。")
    return rows, times


def analyze_csv(contents):
    rows, times = parse_csv_observations(contents)
    raw = pd.Series([row[POWER] for row in rows])
    values = pd.to_numeric(raw, errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(values) & (values >= 0)
    if not valid.any():
        raise ContractError("没有有效总功率；请检查 total_power_kw 中的数值。")
    values, observed = values[valid], times[valid]
    peak, low = float(values.max()), float(values.min())
    count = len(values)
    expected = int((times.max() - times.min()) // STEP) + 1
    return {
        "uploaded_rows": len(rows), "valid_points": count, "missing_points": expected - count,
        "invalid_values": int((~valid & raw.notna().to_numpy()).sum()), "coverage": count / expected,
        "start": iso(times.min()), "end": iso(times.max()),
        "mean_kw": float(np.sum(values / count)), "peak_kw": peak, "min_kw": low,
        "peak_at": iso(observed[values == peak].min()), "range_kw": peak - low,
    }


def read_csv_history(contents, context_points, latency_minutes, *, origin=None):
    """Use the file's time axis unless the caller supplies a live origin."""
    rows, times = parse_csv_observations(contents)

    if origin is None:
        origin = times.max() + STEP + pd.Timedelta(minutes=latency_minutes)
    cutoff = origin - context_points * STEP
    history = [row for row, time in zip(rows, times) if cutoff <= time < origin]
    return history, origin, len(rows)


def rolling_replay(frame, origins):
    """Return the newest valid reading available at each historical issuance."""
    valid = np.isfinite(frame[POWER].to_numpy())
    readings = frame.loc[valid, POWER].to_numpy()
    stamps = frame.index[valid].as_unit("ns").asi8
    observed = frame.loc[valid, POWER + "__available_at"]
    arrival = pd.DatetimeIndex(observed).as_unit("ns").asi8
    order = np.argsort(arrival, kind="stable")
    arrival = arrival[order]
    frontier = np.maximum.accumulate(order)
    output = []
    for origin in pd.DatetimeIndex(origins):
        index = np.searchsorted(arrival, origin.value, side="right") - 1
        recent = int(frontier[index]) if index >= 0 else None
        output.append({
            "interval_start": iso(origin),
            "source_interval_start": iso(pd.Timestamp(stamps[recent])) if recent is not None else None,
            POWER: float(readings[recent]) if recent is not None and origin.value - stamps[recent] <= 8 * STEP.value else None,
        })
    return output
