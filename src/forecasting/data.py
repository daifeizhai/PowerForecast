"""Versioned full-span AcmeTrace engineering data and auditable usage tables."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.acmetrace_multivariate import load_prepared, parse_event_times, replay_job_bins, guard_output
from src.data.contracts import ContractError
from src.forecasting.contracts import BASE_FEATURES, STEP, timestamp
from src.utils import config_digest, read_json, resolve_path, sha256_file, write_json


def validate_output(config: dict, output, protected=()):
    raw = resolve_path(os.environ.get("ACMETRACE_RAW_ROOT", config.get("data", {}).get("raw_root", "data/raw")))
    return guard_output(output, [resolve_path(p) for p in protected], raw)


def training_identity(identity, protocol):
    payload = {"frame_sha256": identity["frame_sha256"], "protocol": protocol}
    rich = identity.get("identity", {}).get("rich_manifest")
    if rich: payload["rich_panel_manifest_sha256"] = rich["sha256"]
    return config_digest(payload)


def training_power_reference(frame, config):
    """Training thresholds and ranges obey the same reporting cutoff as windows."""
    available = frame.index+STEP+pd.Timedelta(config["protocol"]["latency_minutes"], unit="min")
    return frame.power_kw.loc[available<=timestamp(config["protocol"]["train_end"])]


def prepare_dataset(config: dict) -> tuple[pd.DataFrame, dict, dict, Path]:
    data = config["data"]
    root = resolve_path(config["dataset_cache"])
    sources = {key: resolve_path(data[key]) for key in ("power", "features", "metadata", "power_nodes", "power_metadata")}
    raw_root = resolve_path(os.environ.get("ACMETRACE_RAW_ROOT", data["raw_root"]))
    sources["jobs"] = raw_root / data["job_trace"]
    extra_root = resolve_path(config.get("extra_metrics_cache", "data/processed/operational_extra"))
    completed = sorted(extra_root.glob("*/complete.json"))
    extra_dir = completed[-1].parent if completed else None
    if extra_dir:
        sources["extra_metrics_manifest"] = extra_dir / "complete.json"
    rich_dir = None
    if config.get("rich", {}).get("enabled", False):
        rich_cache = resolve_path(config["rich"].get("cache_root", "data/processed/operational_rich"))
        choices = sorted((p for p in rich_cache.glob("*/complete.json") if read_json(p)["recipe"]["version"]>=2), key=lambda p: p.stat().st_mtime_ns)
        if not choices: raise ContractError("Prepare the complete rich monitor cache before rich training")
        rich_dir = choices[-1].parent
        sources["rich_manifest"] = rich_dir/"complete.json"
    identity = {k: {"sha256": sha256_file(v), "bytes": v.stat().st_size} for k, v in sources.items()}
    recipe = {"version": 1, "data": data, "identity": identity}
    key = config_digest(recipe)[:20]
    destination = guard_output(root, list(sources.values()), raw_root) / key
    if (destination / "complete.json").exists():
        done = read_json(destination / "complete.json")
        if sha256_file(destination / "frame.parquet") != done["frame_sha256"]:
            raise ContractError("Prepared engineering dataset hash mismatch")
        return pd.read_parquet(destination / "frame.parquet"), read_json(destination / "metadata.json"), done, destination
    if destination.exists():
        raise FileExistsError(f"Incomplete data cache must be reviewed, not overwritten: {destination}")
    frame, meta, previous_audit = load_prepared({"data": data, "output_root": config["output_root"]})
    # The full label span is retained. Structural pre-July missingness is never zero-filled.
    events = pd.read_csv(sources["jobs"], usecols=["job_id", "gpu_num", "submit_time", "start_time", "end_time"])
    queued = events.copy()
    queued["start_time"] = events["submit_time"]
    queued["end_time"] = events["start_time"]
    queue, queue_audit = replay_job_bins(queued, frame.index)
    frame["job_queued_count"] = queue.job_active_count
    frame["job_queued_gpu_num"] = queue.job_active_gpu_num
    start = parse_event_times(events.start_time)
    bins = start.floor("15min")
    started = pd.DataFrame({"timestamp": bins, "gpu": pd.to_numeric(events.gpu_num)})
    grouped = started.dropna(subset=["timestamp"]).groupby("timestamp").gpu.agg(["size", "sum"])
    frame["job_started_count"] = grouped["size"].reindex(frame.index, fill_value=0).astype(float)
    frame["job_started_gpu_num"] = grouped["sum"].reindex(frame.index, fill_value=0).astype(float)
    # Reuse the small prepared node power table rather than reparsing IPMI CSVs.
    nodes = pd.read_parquet(sources["power_nodes"], filters=[("cluster_id", "=", "seren"), ("level", "=", "server")],
                            columns=["timestamp", "device_id", "power_kw", "valid", "coverage_ratio"])
    power_meta = read_json(sources["power_metadata"])
    excluded = set(power_meta["node_sets"].get("ipmi_only_node_list", []))
    nodes = nodes.loc[~nodes.device_id.isin(excluded)].copy()
    nodes.loc[~nodes.valid | (nodes.coverage_ratio < 0.5), "power_kw"] = np.nan
    distribution = nodes.groupby("timestamp").power_kw
    frame["server_power_p10_kw"] = distribution.quantile(0.1).reindex(frame.index)
    frame["server_power_p90_kw"] = distribution.quantile(0.9).reindex(frame.index)
    expected_nodes = int(power_meta["node_sets"]["ipmi_intersect_seren_inventory"])
    frame["server_reporting_fraction"] = distribution.count().reindex(frame.index).astype(float) / expected_nodes
    nodes_used = int(nodes.device_id.nunique())
    if nodes_used != expected_nodes:
        raise ContractError("Node statistics do not match the independently specified node cohort")
    registry = {**BASE_FEATURES, **config.get("additional_features", {})}
    # Historical GPU power is an auxiliary signal, never added to the IT label.
    gp = pd.read_parquet(sources["power_nodes"], filters=[("cluster_id", "=", "seren"), ("level", "=", "cluster_gpu_sum")],
                         columns=["timestamp", "power_kw", "valid"])
    if len(gp):
        if gp.timestamp.duplicated().any(): raise ContractError("Ambiguous cluster GPU aggregate")
        frame["gpu_power_sum_kw"] = gp.set_index("timestamp").power_kw.where(gp.set_index("timestamp").valid).reindex(frame.index)
        registry["gpu_power_sum_kw"] = {"unit": "kW_inferred", "min": 0}
    if extra_dir:
        for file in sorted(extra_dir.glob("*.parquet")):
            audit = read_json(file.with_suffix(".json"))
            if sha256_file(file) != audit["sha256"]: raise ContractError("Additional metric cache hash mismatch")
            values = pd.read_parquet(file).set_index("timestamp")
            name = audit["feature"]
            frame[name] = values.value.where(values.coverage_ratio >= data["min_feature_coverage"]).reindex(frame.index)
            registry[name] = {"unit": "unverified_native", "source_metric": file.stem, "unit_verified": False}
    panel = None
    if rich_dir:
        rich_identity = read_json(rich_dir/"complete.json")
        if sha256_file(rich_dir/"summary.parquet") != rich_identity["files"]["summary.parquet"]:
            raise ContractError("Rich summary hash mismatch")
        rich = pd.read_parquet(rich_dir/"summary.parquet").reindex(frame.index)
        frame = frame.join(rich)
        registry.update({name: {"unit": "derived_native_unverified", "unit_verified": False} for name in rich})
        panel = {**read_json(rich_dir/"panel.json"), "cache_root": str(rich_dir)}
    for name in registry:
        if name not in frame:
            frame[name] = np.nan
    # A complete registration of the raw monitor inventory, even when not yet modeled.
    inventory = []
    for cluster in ("seren", "kalos"):
        folder = raw_root / "data" / "utilization" / cluster
        for path in sorted(folder.glob("*.csv")):
            metric = path.stem
            used = cluster == "seren" and (metric in {"GPU_UTIL", "NODE_CPU_UTILIZATION", "NODE_MEMORY_UTILIZATION", "NODE_IB_RECEIVE", "NODE_IB_SEND"} or (extra_dir and (extra_dir / (metric + ".parquet")).exists()))
            inventory.append({"cluster": cluster, "metric": metric, "bytes": path.stat().st_size,
                              "usage": "prepared_runtime_feature" if used else "prepared_power_cache" if metric == "POWER_USAGE" else "registered_not_ingested",
                              "reason": "" if used else "GPU power differs from cluster-IT label" if metric == "POWER_USAGE" else "Requires independent unit/availability/coverage audit before extending the deployed schema"})
    destination.mkdir(parents=True, exist_ok=False)
    frame.to_parquet(destination / "frame.parquet")
    meta = {**meta, "dataset_id": "acmetrace_seren_operational_v1", "feature_registry": registry,
            "engineering_note": "Exploratory cluster-IT; all time slots retained; additional queue and fixed-cohort distribution features",
            "derived_feature_audit": {"queue": queue_audit, "server_nodes_used": nodes_used,
                                      "node_source": "existing 15min power Parquet; no raw IPMI rescan"}}
    if panel: meta["node_panel"] = panel
    write_json(destination / "metadata.json", meta)
    pd.DataFrame(inventory).to_csv(destination / "raw_metric_inventory.csv", index=False)
    quality = []
    for name in ("power_kw", *registry):
        observed = frame[name].notna()
        quality.append({"field": name, "total_slots": len(frame), "observed_slots": int(observed.sum()),
                        "missing_slots": int((~observed).sum()),
                        "first_observed": frame.index[observed][0] if observed.any() else None,
                        "last_observed": frame.index[observed][-1] if observed.any() else None})
    pd.DataFrame(quality).to_csv(destination / "data_coverage.csv", index=False)
    done = {"recipe_sha256": config_digest(recipe), "identity": identity, "frame_sha256": sha256_file(destination / "frame.parquet"),
            "slots": len(frame), "features": list(registry), "audit": previous_audit,
            "first_timestamp": str(frame.index[0]), "last_timestamp": str(frame.index[-1]),
            "raw_unmodeled_fields_are_not_claimed_as_used": True}
    write_json(destination / "complete.json", done)
    return frame, meta, done, destination


def usage_ledger(frame: pd.DataFrame, registry: dict, config: dict, output: Path) -> None:
    """Each slot keeps its calendar identity; overlapping training windows add no raw data."""
    train_end = timestamp(config["protocol"]["train_end"])
    val_end = timestamp(config["protocol"]["validation_end"])
    for_label_end = frame.index + STEP + pd.Timedelta(config["protocol"]["latency_minutes"], unit="min")
    roles = np.where(for_label_end <= train_end, "train", np.where(for_label_end <= val_end, "validation", "test"))
    rows = []
    for name in ("power_kw", *registry):
        values = pd.DataFrame({"date": frame.index.strftime("%Y-%m-%d"), "role": roles,
                               "observed": frame[name].notna().to_numpy()})
        for (date, role), group in values.groupby(["date", "role"]):
            n = int(group.observed.sum())
            rows.append({"field": name, "utc_date": date, "role": role, "slots": len(group),
                         "observed": n, "missing": len(group)-n,
                         "missing_reason": "not in source coverage or masked by source quality; retained as missing" if n < len(group) else ""})
    pd.DataFrame(rows).to_csv(output / "data_usage_by_day.csv", index=False)


def select_input_features(frame: pd.DataFrame, metadata: dict, config: dict):
    """Training-only eligibility and redundant-field pruning; the audit keeps all fields."""
    available = frame.index + STEP + pd.Timedelta(config["protocol"]["latency_minutes"], unit="min")
    training = frame.loc[available <= timestamp(config["protocol"]["train_end"])]
    selected, audit = [], []
    for name in metadata["feature_registry"]:
        values = training[name]
        reason = ""
        if values.notna().sum() < 96: reason = "fewer than 96 training observations"
        elif values.nunique(dropna=True) < 2: reason = "constant in training"
        else:
            for prior in selected:
                pair = training[[prior, name]].dropna()
                # Correlation on a short overlap cannot replace observations
                # outside that overlap (e.g. FB_USED exists before FB_FREE).
                covered = values.notna() & training[prior].notna()
                same_support = bool(covered.equals(values.notna()))
                if same_support and len(pair) >= 96 and abs(pair.iloc[:, 0].corr(pair.iloc[:, 1])) > 0.99999:
                    reason = "training redundancy with " + prior; break
        if not reason: selected.append(name)
        audit.append({"feature": name, "selected": not bool(reason), "reason": reason,
                      "training_observations": int(values.notna().sum())})
    return selected, pd.DataFrame(audit)
