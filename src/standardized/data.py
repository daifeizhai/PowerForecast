"""Fixed input fields, aggregation-only time adaptation and causal windows."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.contracts import ContractError, LabelOrigin, TargetKind, TargetScope, TargetSpec
from src.data.loaders import assert_not_raw_path, read_table
from src.prediction import FEATURES
from src.standardized.time_grid import STEP, timestamp
from src.utils import config_digest, read_json, resolve_path, sha256_file, write_json

POWER = "total_power_kw"
FIELDS = (POWER, *FEATURES)
ALIASES = {
    POWER: (POWER, "power_kw", "it_power_kw", "facility_power_kw"),
    "gpu_utilization": ("gpu_utilization", "gpu_util"),
    "cpu_utilization": ("cpu_utilization", "node_cpu_utilization", "cpu_util"),
    "memory_utilization": ("memory_utilization", "node_memory_utilization", "memory_util"),
}
DEFAULT_TARGET = {
    "name": POWER, "unit": "kW", "target_scope": "power_domain",
    "source_quantity": "user_supplied_total", "label_origin": "estimated",
    "unit_verified": False, "measurement_boundary": "User-supplied total-power channel",
    "sampling_semantics": "Mean active power over [timestamp, timestamp + 15min)",
}


def validate_target_metadata(label):
    """Check physical label provenance at ingestion, outside ModelInput."""
    TargetSpec(
        kind=TargetKind.ACTIVE_POWER,
        scope=TargetScope(label.get("target_scope", "it")),
        unit="kW",
        label_origin=LabelOrigin(label.get("label_origin", "component_sum")),
        measurement_boundary=label["measurement_boundary"],
        sampling_semantics=label["sampling_semantics"],
        synthetic=label.get("synthetic", False),
    )


def protect_output(output, inputs=(), raw_root=None):
    dest = assert_not_raw_path(output)
    if raw_root:
        raw = resolve_path(raw_root)
        if dest == raw or raw in dest.parents:
            raise ContractError("输出不能写入原始数据目录。")
    for value in inputs:
        source = resolve_path(value)
        if dest == source or dest in source.parents:
            raise ContractError("输出不能覆盖输入文件或包含输入的目录。")
    return dest


def parse_times(values, timezone=None):
    result = []
    for value in values:
        try:
            t = pd.Timestamp(value)
            if pd.isna(t):
                raise ValueError("missing timestamp")
            if t.tzinfo is None:
                if not timezone:
                    raise ValueError("缺少时区；请在配置中声明timezone或提供Z/时区偏移")
                t = t.tz_localize(timezone, ambiguous="raise", nonexistent="raise")
            result.append(t.tz_convert("UTC").tz_localize(None))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ContractError(f"无法解释时间 {value!r}: {exc}") from exc
    return pd.DatetimeIndex(result).as_unit("ns")


def _column(frame, field, mapping):
    if field in mapping:
        return mapping[field] if mapping[field] in frame else None
    choices = [name for name in ALIASES[field] if name in frame]
    if len(choices) > 1:
        raise ContractError(f"{field}匹配到多列{choices}；请用data.columns明确选择。")
    return choices[0] if choices else None


def normalize_frame(raw, data, *, latency_minutes=15):
    """Each row represents a declared interval mean; never split an interval."""
    if not isinstance(raw, pd.DataFrame) or raw.empty or not raw.columns.is_unique:
        raise ContractError("输入必须是非空且列名不重复的表格。")
    interval = pd.Timedelta(data.get("interval", "15min"))
    if interval <= pd.Timedelta(0) or interval > STEP or STEP.value % interval.value:
        raise ContractError("原始区间必须不大于15分钟，且能整除15分钟；30分钟、1小时或10分钟区间不能拆分。")
    if not np.isfinite(latency_minutes) or latency_minutes < 0:
        raise ContractError("上报延迟必须是非负分钟数。")
    time_column = data.get("timestamp_column", "timestamp")
    if time_column not in raw:
        raise ContractError(f"缺少时间字段{time_column}。")
    times = parse_times(raw[time_column], data.get("timezone"))
    if data.get("timestamp_position", "start") == "end":
        times = times - interval
    elif data.get("timestamp_position", "start") != "start":
        raise ContractError("timestamp_position只能为start或end。")
    if times.has_duplicates:
        raise ContractError("存在重复时间；请先确定每个区间唯一的总功率观测。")
    if (times.asi8 % interval.value).any():
        raise ContractError("时间偏离声明的区间网格；不允许静默四舍五入或切分。")
    order = np.argsort(times.asi8)
    raw = raw.iloc[order].reset_index(drop=True)
    times = times[order]
    bins = times.floor("15min")
    grid = pd.date_range(bins[0], bins[-1], freq=STEP)
    result = pd.DataFrame(index=grid)
    result.index.name = "timestamp"
    expected = STEP.value // interval.value
    coverage = float(data.get("min_coverage", 1.0))
    if not 0 < coverage <= 1:
        raise ContractError("min_coverage必须在(0,1]之间。")
    mapping = data.get("columns", {})
    if set(mapping) - set(FIELDS):
        raise ContractError("data.columns只能映射固定字段：" + ", ".join(FIELDS))
    used, audit = {time_column}, []
    for field in FIELDS:
        try:
            column = _column(raw, field, mapping)
            reason = "" if column else "not_supplied"
        except ContractError:
            if field == POWER:
                raise
            column, reason = None, "ambiguous_optional_columns"
        declared = pd.Timedelta(data.get("field_intervals", {}).get(field, interval))
        if declared != interval:
            if field == POWER:
                raise ContractError("总功率区间与表格interval不一致；请提供真实区间，不能细拆。")
            reason = "different_interval_not_split"
            column = None
        values = np.full(len(raw), np.nan)
        invalid = 0
        available = times + interval + pd.Timedelta(minutes=latency_minutes)
        if column:
            used.add(column)
            values = pd.to_numeric(raw[column], errors="coerce").to_numpy(dtype=float)
            unit = str(data.get("units", {}).get(field, "kW" if field == POWER else "percent")).lower()
            if field == POWER:
                factors = {"w": .001, "kw": 1., "mw": 1000.}
                if unit not in factors:
                    raise ContractError("总功率单位必须为W、kW或MW，不能使用利用率或能量。")
                values *= factors[unit]
            elif unit in ("fraction", "ratio"):
                values *= 100
            elif unit not in ("percent", "%", "pct"):
                reason = "unsupported_optional_unit"
                values[:] = np.nan
            bad = ~np.isfinite(values) | (values < 0)
            if field != POWER:
                bad |= values > 100
            bad |= raw[column].map(lambda x: isinstance(x, (bool, np.bool_))).to_numpy()
            invalid = int((bad & raw[column].notna().to_numpy()).sum())
            values[bad] = np.nan
            availability_col = next((name for name in (field + "__available_at", column + "__available_at", "available_at") if name in raw), None)
            if availability_col:
                used.add(availability_col)
                parsed = []
                for i, value in enumerate(raw[availability_col]):
                    if pd.isna(value):
                        parsed.append(available[i])
                        continue
                    try:
                        moment = parse_times([value], data.get("timezone"))[0]
                        if moment < times[i] + interval:
                            raise ContractError("区间均值不能在区间结束前可用。")
                        parsed.append(moment)
                    except ContractError:
                        if field == POWER:
                            raise
                        values[i] = np.nan
                        parsed.append(available[i])
                        invalid += 1
                available = pd.DatetimeIndex(parsed)
        elif field == POWER:
            raise ContractError("必须提供总功率字段total_power_kw；其他字段都可以省略。")
        series = pd.Series(values, index=bins)
        means = series.groupby(level=0).mean().reindex(grid)
        counts = series.groupby(level=0).count().reindex(grid, fill_value=0)
        result[field] = means.where(counts / expected >= coverage)
        # Even an early subset cannot make an unfinished 15-minute mean available.
        avail = pd.Series(available, index=bins).groupby(level=0).max().reindex(grid)
        conservative = pd.Series(grid + STEP + pd.Timedelta(minutes=latency_minutes), index=grid)
        result[field + "__available_at"] = pd.concat([avail, conservative], axis=1).max(axis=1)
        audit.append({"field": field, "source_column": column, "reason": reason,
                      "invalid_source_values": invalid, "observed_15min": int(result[field].notna().sum()),
                      "total_15min": len(grid), "expected_samples_per_bin": int(expected)})
    if not result[POWER].notna().any():
        raise ContractError("没有有效总功率；请检查功率字段、单位和区间覆盖率。")
    return result, {"schema_version": 1, "frequency": "15min", "native_interval": str(interval),
                    "aggregation_only": True, "interpolation": False, "fields": audit,
                    "ignored_columns": sorted(str(c) for c in set(raw.columns) - used),
                    "missing_slots_retained": True}


def load_dataset(config):
    data = config["data"]
    source = resolve_path(data["path"])
    meta_source = resolve_path(data["metadata"]) if data.get("metadata") else None
    sidecar = read_json(meta_source) if meta_source else {}
    frame, audit = normalize_frame(read_table(source), data, latency_minutes=config["protocol"].get("latency_minutes", 15))
    target = {**DEFAULT_TARGET, **sidecar.get("target", {}), **config.get("target", {})}
    if target["name"] != POWER or target["unit"] != "kW":
        raise ContractError("标准目标名称固定为total_power_kw，标准单位固定为kW。")
    validate_target_metadata(target)
    meta = {"schema_version": 1, "dataset_id": data.get("dataset_id", source.stem),
            "domain_id": data.get("series_id", data.get("dataset_id", source.stem)),
            "label": target, "feature_registry": {name: {"unit": "percent", "min": 0, "max": 100} for name in FEATURES},
            "source_metadata": sidecar}
    identity = {"source_sha256": sha256_file(source), "metadata_sha256": sha256_file(meta_source) if meta_source else None,
                "data_config": data, "target": target, "latency_minutes": config["protocol"].get("latency_minutes", 15)}
    protected = [source, *([meta_source] if meta_source else [])]
    root = protect_output(config.get("dataset_cache", "data/processed/standard"), protected, data.get("raw_root"))
    cache = root / config_digest(identity)[:20]
    if (cache / "complete.json").exists():
        receipt = read_json(cache / "complete.json")
        for name, digest in receipt["files"].items():
            if sha256_file(cache / name) != digest:
                raise ContractError("标准数据缓存哈希不一致，不能静默复用。")
        return pd.read_parquet(cache / "frame.parquet"), read_json(cache / "metadata.json"), receipt, cache
    cache.mkdir(parents=True, exist_ok=False)
    frame.to_parquet(cache / "frame.parquet")
    write_json(cache / "metadata.json", meta)
    write_json(cache / "data_audit.json", audit)
    receipt = {"identity": identity, "audit": audit, "files": {name: sha256_file(cache / name) for name in ("frame.parquet", "metadata.json", "data_audit.json")}}
    write_json(cache / "complete.json", receipt)
    return frame, meta, receipt, cache


def truth(frame, origins, horizon):
    times = pd.DatetimeIndex(origins).asi8[:, None] + np.arange(horizon)[None, :] * STEP.value
    y = frame[POWER].reindex(pd.DatetimeIndex(times.ravel())).to_numpy(float).reshape(times.shape)
    return y, np.isfinite(y), times.astype("datetime64[ns]")


def plan_origins(frame, config, split, horizon):
    p = config["protocol"]
    context = config["context_points"]
    start, end = {"train": (frame.index[0] + context * STEP, p["train_end"]),
                  "validation": (p["train_end"], p["validation_end"]),
                  "test": (p["validation_end"], p["test_end"])}[split]
    start = max(timestamp(start), frame.index[0] + context * STEP)
    end = timestamp(end)
    stride = p.get("train_stride_points", 1) if split == "train" else p.get("evaluation_stride_points", 1)
    origins = pd.date_range(start, end - horizon * STEP, freq=int(stride) * STEP)
    good = []
    latency = p.get("latency_minutes", 15)
    for origin in origins:
        idx = pd.date_range(origin - context * STEP, periods=context, freq=STEP)
        past = frame.reindex(idx)
        usable = past[POWER].notna() & (past[POWER + "__available_at"] <= origin)
        if usable.sum() < max(2, int(context * p.get("min_history_fraction", .8))):
            continue
        last = idx[usable.to_numpy()][-1]
        if origin - last > pd.Timedelta(hours=2):
            continue
        if split != "test":
            labels = frame.reindex(pd.date_range(origin, periods=horizon, freq=STEP))
            present = labels[POWER].notna()
            if (labels.loc[present, POWER + "__available_at"] > end).any():
                continue
            if origin + horizon * STEP + pd.Timedelta(minutes=latency) > end:
                continue
        good.append(origin)
    if not good:
        raise ContractError(f"{split} / {horizon}点没有合法窗口；请提供足够历史并检查时间切分。")
    return pd.DatetimeIndex(good)
