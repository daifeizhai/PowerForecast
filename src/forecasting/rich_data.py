"""Read every Seren monitor family, retaining device and minute structure.

Raw CSVs remain immutable. The caches preserve device-level 15min mean/std,
node-level minute mean/std (and GPU saturation), rather than just one mean.
"""
from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.acmetrace_multivariate import parse_event_times
from src.data.contracts import ContractError
from src.forecasting.contracts import STEP_NS
from src.forecasting.data import validate_output
from src.utils import config_digest, read_json, resolve_path, sha256_file, write_json

MINUTE_NS = 60_000_000_000


def node_id(device):
    return device.rsplit("-", 1)[0] if "-" in device else device


class BinReducer:
    """Carry a partial bin across Arrow batches, preserving integer boundaries."""
    def __init__(self, width, emit):
        self.width, self.emit, self.current = width, emit, None
        self.sums = np.zeros(width, dtype="float64")
        self.squares = np.zeros(width, dtype="float64")
        self.counts = np.zeros(width, dtype="int64")
        self.high = np.zeros(width, dtype="int64")
        self.rows = 0

    def add(self, bins, sums, squares, counts, high, row_counts):
        for b, s, q, c, hi, nr in zip(bins, sums, squares, counts, high, row_counts):
            if self.current is not None and b < self.current: raise ContractError("Unordered aggregate bins")
            if self.current is not None and b != self.current:
                self.finish()
            self.current = int(b)
            self.sums += s; self.squares += q; self.counts += c; self.high += hi; self.rows += int(nr)

    def finish(self):
        if self.current is None: return
        self.emit(self.current, self.sums, self.squares, self.counts, self.high, self.rows)
        self.sums.fill(0); self.squares.fill(0); self.counts.fill(0); self.high.fill(0)
        self.rows = 0; self.current = None


def _stats(s, q, c):
    mean = np.divide(s, c, out=np.full(s.shape, np.nan), where=c>0)
    second = np.divide(q, c, out=np.full(s.shape, np.nan), where=c>0)
    return mean, np.sqrt(np.maximum(second-mean*mean, 0))


def prepare_rich(config, *, workers=2):
    from src.forecasting.data import prepare_dataset
    base = {**config, "rich": {"enabled": False}}
    frame, _, _, _ = prepare_dataset(base)
    raw = resolve_path(config["data"]["raw_root"])
    import os
    raw = resolve_path(os.environ.get("ACMETRACE_RAW_ROOT", str(raw)))
    files = sorted((raw/"data/utilization/seren").glob("*.csv"))
    if len(files) != 17 and not config.get("rich", {}).get("allow_fixture", False):
        raise ContractError("Expected the complete 17-family Seren monitor inventory")
    identity = {p.name: {"bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns} for p in files}
    source_gpu = next(p for p in files if p.stem == "GPU_UTIL")
    with source_gpu.open(encoding="utf-8", newline="") as f: header = next(csv.reader(f))
    nodes = sorted({node_id(d) for d in header[1:]})
    recipe = {"version": 2, "source": identity, "nodes": nodes, "start": str(frame.index[0]), "slots": len(frame),
              "min_coverage": config["data"]["min_feature_coverage"]}
    root = validate_output(config, config.get("rich", {}).get("cache_root", "data/processed/operational_rich"), files)/config_digest(recipe)[:20]
    root.mkdir(parents=True, exist_ok=True)
    if (root/"complete.json").exists():
        for name, expected in read_json(root/"complete.json")["files"].items():
            if sha256_file(root/name) != expected: raise ContractError("Rich cache checksum mismatch")
        print(f"[rich cache complete] {root}", flush=True); return root
    write_json(root/"recipe.json", recipe)
    # Version 2 changes only zero/negative POWER_USAGE handling. Preserve and
    # reuse unaffected v1 metric products, rather than rescanning another 61 GB.
    legacy = []
    for file in root.parent.glob("*/recipe.json"):
        previous_recipe = read_json(file)
        if previous_recipe.get("version") == 1 and {k:v for k,v in previous_recipe.items() if k!="version"} == {k:v for k,v in recipe.items() if k!="version"}:
            legacy.append(file.parent)
    start_ns = int(frame.index[0].value); slots = len(frame); minute_slots = 15*slots
    node_index = {n: i for i, n in enumerate(nodes)}
    coverage = config["data"]["min_feature_coverage"]
    def reduce_file(path):
        import pyarrow as pa
        import pyarrow.csv as pacsv
        audit_path = root/(path.stem+".json")
        if not audit_path.exists() and path.stem != "POWER_USAGE":
            import shutil
            for previous in legacy:
                old_audit = previous/audit_path.name
                if not old_audit.exists(): continue
                audit = read_json(old_audit)
                for name, expected in audit["files"].items():
                    if sha256_file(previous/name) != expected: raise ContractError("Legacy rich metric checksum mismatch")
                    if (root/name).exists(): raise FileExistsError("Partial reused rich metric")
                    shutil.copyfile(previous/name, root/name)
                write_json(audit_path, {**audit, "reused_unaffected_metric_from": str(previous)})
                break
        if audit_path.exists():
            audit = read_json(audit_path)
            for name, digest in audit["files"].items():
                if sha256_file(root/name) != digest: raise ContractError("Rich cache checksum mismatch")
            print(f"[rich cached] {path.stem}", flush=True); return audit
        with path.open(encoding="utf-8", newline="") as f: columns = next(csv.reader(f))
        devices = columns[1:]
        if len(columns) != len(set(columns)) or not devices: raise ContractError("Invalid monitor header")
        groups = np.array([node_index[node_id(d)] for d in devices])
        order = np.argsort(groups, kind="stable"); sorted_groups = groups[order]
        used_nodes, group_first, per_node = np.unique(sorted_groups, return_index=True, return_counts=True)
        saturation = path.stem == "GPU_UTIL"; channels = 3 if saturation else 2
        minute_path = root/(path.stem+"_minute.npy")
        device_path = root/(path.stem+"_devices_15min.npy")
        if minute_path.exists() or device_path.exists():
            raise FileExistsError(f"Incomplete rich metric needs review: {path.stem}")
        minute = np.lib.format.open_memmap(minute_path, mode="w+", dtype="float32", shape=(minute_slots, len(nodes), channels))
        device = np.lib.format.open_memmap(device_path, mode="w+", dtype="float32", shape=(slots, len(devices), 2))
        minute[:] = np.nan; device[:] = np.nan
        def emit_device(b, s, q, c, hi, nr):
            if nr > 60: raise ContractError("More than 60 native samples per 15min bin")
            i = b-start_ns//STEP_NS
            if not 0 <= i < slots: return
            mean, std = _stats(s, q, c); mask = c >= 60*coverage
            device[i, :, 0] = np.where(mask, mean, np.nan)
            device[i, :, 1] = np.where(mask, std, np.nan)
        def emit_minute(b, s, q, c, hi, nr):
            if nr > 4: raise ContractError("More than four native samples per minute")
            i = b-start_ns//MINUTE_NS
            if not 0 <= i < minute_slots: return
            mean, std = _stats(s, q, c)
            mask = c >= 4*per_node*coverage
            minute[i, used_nodes, 0] = np.where(mask, mean, np.nan)
            minute[i, used_nodes, 1] = np.where(mask, std, np.nan)
            if saturation:
                fraction = np.divide(hi, c, out=np.full(s.shape, np.nan), where=c>0)
                minute[i, used_nodes, 2] = np.where(mask, fraction, np.nan)
        dev_reducer = BinReducer(len(devices), emit_device)
        min_reducer = BinReducer(len(used_nodes), emit_minute)
        reader = pacsv.open_csv(path, read_options=pacsv.ReadOptions(block_size=8*1024*1024),
            convert_options=pacsv.ConvertOptions(column_types={columns[0]: pa.string(), **{d: pa.float32() for d in devices}},
                null_values=["", "nan", "NaN", "null"]))
        print(f"[rich stream] {path.stem} raw_GB={path.stat().st_size/1e9:.3f} devices={len(devices)}", flush=True)
        rows = 0; previous = None; inside_rows = 0
        for batch in reader:
            ts = parse_event_times(pd.Series(batch.column(0).to_pylist())).asi8
            if (ts==np.iinfo("int64").min).any() or (np.diff(ts)<=0).any() or (previous is not None and ts[0]<=previous): raise ContractError("Missing, duplicate or unordered native timestamps")
            previous = ts[-1]; rows += len(ts)
            values = np.column_stack([a.to_numpy(zero_copy_only=False) for a in batch.columns[1:]])
            if np.isinf(values).any(): raise ContractError("Infinite monitor observations")
            inside = (ts >= start_ns)&(ts < start_ns+slots*STEP_NS)
            inside_rows += int(inside.sum())
            if not inside.any(): continue
            ts = ts[inside]; values = values[inside]
            finite = np.isfinite(values)
            if path.stem == "POWER_USAGE": finite &= values>0
            v = np.where(finite, values, 0).astype("float64")
            squared = v*v
            def aggregate(bins, arrays):
                unique, first = np.unique(bins, return_index=True)
                return unique, [np.add.reduceat(a, first, axis=0) for a in arrays], np.diff(np.r_[first, len(bins)])
            bins, arrays, nr = aggregate(ts//STEP_NS, [v, squared, finite.astype("int64")])
            dev_reducer.add(bins, *arrays, np.zeros_like(arrays[2]), nr)
            s = np.add.reduceat(v[:, order], group_first, axis=1)
            q = np.add.reduceat(squared[:, order], group_first, axis=1)
            c = np.add.reduceat(finite[:, order].astype("int64"), group_first, axis=1)
            high = np.add.reduceat((finite[:, order]&(values[:, order]>=90)).astype("int64"), group_first, axis=1) if saturation else np.zeros_like(c)
            bins, arrays, nr = aggregate(ts//MINUTE_NS, [s, q, c, high])
            min_reducer.add(bins, *arrays, nr)
        dev_reducer.finish(); min_reducer.finish(); minute.flush(); device.flush()
        # CPU features retain cross-device distributions and intra-bin dynamics.
        fields = {}
        m = np.asarray(device[..., 0]); sd = np.asarray(device[..., 1])
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for quantile, label in ((.1, "p10"), (.9, "p90")):
                fields[f"rich_{path.stem.lower()}_{label}"] = np.nanquantile(m, quantile, axis=1)
            fields[f"rich_{path.stem.lower()}_device_std"] = np.nanstd(m, axis=1)
            fields[f"rich_{path.stem.lower()}_temporal_std"] = np.nanmean(sd, axis=1)
            minute_cluster = np.nanmean(np.asarray(minute[..., 0]), axis=1).reshape(slots, 15)
            fields[f"rich_{path.stem.lower()}_tail_delta"] = np.nanmean(minute_cluster[:, -3:], axis=1)-np.nanmean(minute_cluster, axis=1)
            fields[f"rich_{path.stem.lower()}_trend"] = np.nanmean(minute_cluster[:, -5:], axis=1)-np.nanmean(minute_cluster[:, :5], axis=1)
        summary_path = root/(path.stem+"_summary.parquet")
        pd.DataFrame(fields, index=frame.index).to_parquet(summary_path)
        audit = {"metric": path.stem, "raw_bytes": path.stat().st_size, "rows_read": rows,
            "rows_within_label_span": inside_rows, "device_count": len(devices), "node_count": len(used_nodes),
            "device_ids": devices, "minute_channels": ["mean", "std"]+(["high_fraction"] if saturation else []),
            "unit_verified": False, "raw_content_hash_verified": False,
            "files": {p.name: sha256_file(p) for p in (minute_path, device_path, summary_path)}}
        write_json(audit_path, audit)
        print(f"[rich completed] {path.stem} rows={rows:,} retained_devices={len(devices)}", flush=True)
        return audit
    with ThreadPoolExecutor(max_workers=workers) as pool:
        audits = list(pool.map(reduce_file, files))
    powers = pd.read_parquet(resolve_path(config["data"]["power_nodes"]), filters=[("cluster_id", "=", "seren"), ("level", "=", "server")])
    power = np.full((slots, len(nodes)), np.nan, dtype="float32")
    excluded = set(read_json(resolve_path(config["data"]["power_metadata"]))["node_sets"]["ipmi_only_node_list"])
    powers = powers.loc[powers.device_id.isin(nodes)&~powers.device_id.isin(excluded)&powers.valid&(powers.coverage_ratio>=.5)]
    positions = frame.index.get_indexer(pd.DatetimeIndex(powers.timestamp))
    keep = positions>=0
    power[positions[keep], powers.device_id.map(node_index).to_numpy()[keep]] = powers.power_kw.to_numpy()[keep]
    np.save(root/"node_power.npy", power)
    summary = pd.concat([pd.read_parquet(root/(a["metric"]+"_summary.parquet")) for a in audits], axis=1)
    summary.to_parquet(root/"summary.parquet")
    descriptor = {"schema_version": 1, "nodes": nodes, "start_ns": start_ns, "slots_15min": slots,
        "minute_slots": minute_slots, "metrics": [{"name": a["metric"], "file": a["metric"]+"_minute.npy", "channels": a["minute_channels"]} for a in audits],
        "power_file": "node_power.npy", "feature_count": sum(len(a["minute_channels"]) for a in audits)}
    write_json(root/"panel.json", descriptor)
    record = {"recipe": recipe, "raw_source_bytes": sum(a["raw_bytes"] for a in audits),
        "raw_rows_read": sum(a["rows_read"] for a in audits), "raw_content_hash_verified": False,
        "device_summaries_retained_but_not_direct_GPU_inputs": True,
        "GPU_inputs": "minute node mean/std/saturation; historical node power; cluster history",
        "files": {p.name: sha256_file(p) for p in root.iterdir() if p.is_file() and p.name!="complete.json"}}
    write_json(root/"complete.json", record)
    print(f"[rich ready] {root}", flush=True); return root
