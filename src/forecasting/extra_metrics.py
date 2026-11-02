"""One-pass streaming reduction of remaining raw Seren monitor families.

No raw file is modified. Feature units remain unverified. Duplicate/naive time
axes are rejected, rather than allowing duplicate rows to inflate coverage.
"""
from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

from src.data.acmetrace_multivariate import guard_output
from src.utils import config_digest, read_json, resolve_path, sha256_file, write_json

ALREADY_PREPARED = {"GPU_UTIL", "NODE_CPU_UTILIZATION", "NODE_MEMORY_UTILIZATION", "NODE_IB_RECEIVE", "NODE_IB_SEND", "POWER_USAGE"}


def prepare_extra_metrics(raw_root: str, output_root: str) -> Path:
    import polars as pl
    raw = resolve_path(raw_root)
    paths = sorted(p for p in (raw / "data/utilization/seren").glob("*.csv") if p.stem not in ALREADY_PREPARED)
    if not paths: raise FileNotFoundError("No additional Seren monitor CSVs accessible")
    identity = {p.name: {"bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns} for p in paths}
    root = guard_output(output_root, paths, raw) / config_digest(identity)[:20]
    root.mkdir(parents=True, exist_ok=True)
    for path in paths:
        dest, audit_file = root / (path.stem + ".parquet"), root / (path.stem + ".json")
        if audit_file.exists():
            old = read_json(audit_file)
            if sha256_file(dest) != old["sha256"]: raise ValueError(f"Metric cache corrupted: {path.stem}")
            print(f"[cached metric] {path.stem}", flush=True); continue
        if dest.exists(): raise FileExistsError(f"Review incomplete metric product: {dest}")
        with path.open(encoding="utf-8", newline="") as f:
            header = next(csv.reader(f))
        time_column, devices = header[0], header[1:]
        if not devices or len(set(header)) != len(header): raise ValueError("Ambiguous monitor header")
        print(f"[stream metric] {path.stem} bytes={path.stat().st_size:,} devices={len(devices)}", flush=True)
        source = pl.scan_csv(path, schema_overrides={time_column: pl.String, **{d: pl.Float32 for d in devices}},
                             null_values=["", "nan", "NaN", "null"], infer_schema_length=0, low_memory=True)
        # Selector expressions avoid thousands of duplicated conditional ASTs
        # and quadratic common-expression optimization on ~2000-column CSVs.
        numeric = pl.col(devices)
        reduced = source.select(
            pl.col(time_column).alias("raw_time"),
            pl.sum_horizontal(numeric.fill_null(0)).alias("value_sum"),
            pl.sum_horizontal(numeric.is_not_null().cast(pl.UInt32)).alias("value_count"),
            pl.min_horizontal(numeric).alias("minimum"), pl.max_horizontal(numeric).alias("maximum"),
        ).collect(engine="streaming", optimizations=pl.QueryOptFlags.none())
        if not reduced["value_sum"].is_finite().all():
            raise ValueError(f"{path.name}: nonfinite observations require an explicit source repair")
        explicit = reduced["raw_time"].str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$")
        if not explicit.all(): raise ValueError(f"{path.name}: missing timezone offset")
        times = reduced["raw_time"].str.to_datetime(time_zone="UTC", time_unit="ns", strict=True)
        if times.n_unique() != len(times): raise ValueError(f"{path.name}: duplicate native timestamps")
        # Count native sample slots before binning; actual values only enter completed bins.
        grouped = reduced.with_columns(times.alias("time")).with_columns(pl.col("time").dt.truncate("15m").alias("timestamp")).group_by("timestamp").agg(
            pl.col("value_sum").sum(), pl.col("value_count").sum(), pl.len().alias("native_rows"),
        ).sort("timestamp")
        if grouped["native_rows"].max() > 60: raise ValueError(f"{path.name}: native sampling is denser than the declared 15s")
        grouped = grouped.with_columns(
            pl.when(pl.col("value_count") > 0).then(pl.col("value_sum")/pl.col("value_count")).otherwise(None).alias("value"),
            (pl.col("value_count")/(60*len(devices))).clip(0, 1).alias("coverage_ratio"))
        feature = "monitor_" + path.stem.lower()
        out = grouped.select("timestamp", "value", "coverage_ratio").to_pandas()
        out["timestamp"] = pd.DatetimeIndex(out.timestamp).tz_convert("UTC").tz_localize(None)
        out.to_parquet(dest, index=False)
        audit = {"feature": feature, "source": str(path), "source_identity": identity[path.name],
                 "rows_read": len(reduced), "device_columns": len(devices), "bins": len(out),
                 "raw_min": float(reduced["minimum"].min()), "raw_max": float(reduced["maximum"].max()),
                 "unit": "unverified_native", "unit_verified": False, "statistic": "cluster reporting-device sample mean",
                 "duplicate_timestamps": 0, "explicit_offsets_checked": True, "sha256": sha256_file(dest),
                 "raw_content_hash_verified": False}
        write_json(audit_file, audit)
    write_json(root / "complete.json", {"identity": identity, "metrics": [p.stem for p in paths],
                                        "artifact_hashes": {p.name: sha256_file(p) for p in root.glob("*.parquet")}})
    return root


def prepare_extra_metrics_arrow(raw_root: str, output_root: str, workers: int = 2) -> Path:
    """Bounded-memory Arrow batches; two independent files, never a full wide matrix."""
    import concurrent.futures
    import numpy as np
    import pyarrow as pa
    import pyarrow.csv as arrow_csv
    from src.data.acmetrace_multivariate import parse_event_times
    raw = resolve_path(raw_root)
    paths = sorted(p for p in (raw/"data/utilization/seren").glob("*.csv") if p.stem not in ALREADY_PREPARED)
    if not paths: raise FileNotFoundError("Additional Seren metrics unavailable")
    identity = {p.name: {"bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns} for p in paths}
    root = guard_output(output_root, paths, raw)/config_digest(identity)[:20]
    root.mkdir(parents=True, exist_ok=True)
    def reduce_one(path):
        destination, audit_path = root/(path.stem+".parquet"), root/(path.stem+".json")
        if audit_path.exists():
            if sha256_file(destination) != read_json(audit_path)["sha256"]: raise ValueError("Existing metric cache hash mismatch")
            print(f"[cached metric] {path.stem}", flush=True); return
        if destination.exists(): raise FileExistsError(f"Review incomplete cache: {destination}")
        with path.open(encoding="utf-8", newline="") as handle: header = next(csv.reader(handle))
        if len(header) != len(set(header)): raise ValueError("Duplicate device columns")
        n_devices = len(header)-1
        reader = arrow_csv.open_csv(path, read_options=arrow_csv.ReadOptions(block_size=8*1024*1024),
            convert_options=arrow_csv.ConvertOptions(column_types={header[0]: pa.string(), **{n: pa.float32() for n in header[1:]}}, null_values=["", "nan", "NaN", "null"]))
        totals, counts, native = {}, {}, {}
        previous = None; rows = 0; minimum, maximum = np.inf, -np.inf
        print(f"[Arrow stream] {path.stem} bytes={path.stat().st_size:,} devices={n_devices}", flush=True)
        for batch in reader:
            times = parse_event_times(pd.Series(batch.column(0).to_pylist()))
            ns = times.asi8
            if times.isna().any() or (np.diff(ns) <= 0).any() or (previous is not None and ns[0] <= previous):
                raise ValueError(f"{path.stem}: duplicate/out-of-order/missing native timestamp")
            previous = ns[-1]
            values = np.column_stack([column.to_numpy(zero_copy_only=False) for column in batch.columns[1:]])
            if np.isinf(values).any(): raise ValueError(f"{path.stem}: infinite value")
            finite = np.isfinite(values)
            if finite.any():
                minimum = min(minimum, float(np.nanmin(values))); maximum = max(maximum, float(np.nanmax(values)))
            row_sums = np.nansum(values, axis=1, dtype=np.float64)
            row_counts = finite.sum(axis=1)
            bins = ns//900_000_000_000
            unique, first = np.unique(bins, return_index=True)
            sums = np.add.reduceat(row_sums, first); observed = np.add.reduceat(row_counts, first)
            native_counts = np.diff(np.r_[first, len(bins)])
            for b, s, c, nr in zip(unique, sums, observed, native_counts):
                b = int(b); totals[b] = totals.get(b, 0.0)+float(s)
                counts[b] = counts.get(b, 0)+int(c); native[b] = native.get(b, 0)+int(nr)
            rows += batch.num_rows
        if max(native.values()) > 60: raise ValueError(f"{path.stem}: sampling denser than declared 15 seconds")
        bins = sorted(totals)
        out = pd.DataFrame({"timestamp": pd.to_datetime(np.asarray(bins, dtype="int64")*900, unit="s"),
                            "value": [totals[b]/counts[b] if counts[b] else np.nan for b in bins],
                            "coverage_ratio": [counts[b]/(60*n_devices) for b in bins]})
        out.to_parquet(destination, index=False)
        write_json(audit_path, {"feature": "monitor_"+path.stem.lower(), "source": str(path),
            "source_identity": identity[path.name], "rows_read": rows, "device_columns": n_devices,
            "bins": len(out), "raw_min": minimum, "raw_max": maximum, "unit": "unverified_native",
            "unit_verified": False, "duplicate_timestamps": 0, "explicit_offsets_checked": True,
            "parser": "Arrow 8MiB batches; float32 observations, float64 sums", "sha256": sha256_file(destination),
            "raw_content_hash_verified": False})
        print(f"[metric completed] {path.stem} rows={rows:,} bins={len(out):,}", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(reduce_one, paths): pass
    write_json(root/"complete.json", {"identity": identity, "metrics": [p.stem for p in paths],
        "artifact_hashes": {p.name: sha256_file(p) for p in root.glob("*.parquet")}})
    return root
