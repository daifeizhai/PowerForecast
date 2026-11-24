"""Translate uploaded CSV observations into the standard online input contract."""
from __future__ import annotations

import csv
import io

import pandas as pd

from src.data.contracts import ContractError
from src.standardized.data import FIELDS, POWER, parse_times
from src.standardized.time_grid import STEP

MAX_OBSERVATIONS = 10_000
CSV_FIELDS = {"timestamp", "available_at", *FIELDS, *(f"{field}__available_at" for field in FIELDS)}


def read_csv_history(contents, context_points, latency_minutes):
    """Use the end of the newest supplied interval and the configured reporting delay."""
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

    origin = times.max() + STEP + pd.Timedelta(minutes=latency_minutes)
    cutoff = origin - context_points * STEP
    # Bound the normalized grid even when a file contains distant historical rows.
    history = [row for row, time in zip(rows, times) if time >= cutoff]
    return history, origin, len(rows)
