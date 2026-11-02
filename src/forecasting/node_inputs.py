"""Availability-safe node histories shared by GPU training, replay and serving."""
from dataclasses import replace
from functools import lru_cache

import numpy as np
import pandas as pd

from src.data.contracts import ContractError
from src.forecasting.contracts import STEP_NS, timestamp
from src.forecasting.rich_data import MINUTE_NS
from src.utils import resolve_path


@lru_cache(maxsize=64)
def mapped(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def fields(panel):
    return [m["name"]+"__"+c for m in panel["metrics"] for c in m["channels"]]


def attach_panel(inputs, panel, latency_minutes, fast_context=60):
    root = resolve_path(panel["cache_root"])
    origins = pd.DatetimeIndex(inputs.origin_timestamps).asi8
    last = origins-latency_minutes*MINUTE_NS
    times = last[:, None]-np.arange(fast_context, 0, -1)[None, :]*MINUTE_NS
    indices = (times-panel["start_ns"])//MINUTE_NS
    fast = []
    for metric in panel["metrics"]:
        arr = mapped(str(root/metric["file"]))
        valid = (indices>=0)&(indices<arr.shape[0])
        values = np.array(arr[np.clip(indices, 0, arr.shape[0]-1)], copy=True)
        values[~valid] = np.nan; fast.append(values)
    fast = np.concatenate(fast, axis=-1)
    powers = mapped(str(root/panel["power_file"]))
    past = inputs.past_timestamps.astype("datetime64[ns]").astype("int64")
    idx = (past-panel["start_ns"])//STEP_NS
    permitted = (idx>=0)&(idx<len(powers))&(past+STEP_NS+latency_minutes*MINUTE_NS<=origins[:, None])
    values = np.array(powers[np.clip(idx, 0, len(powers)-1)], copy=True)
    values[~permitted] = np.nan
    last_node = last_node_power(values)
    return replace(inputs, metadata={**inputs.metadata, "node_history": {
        "values": fast, "last_power_kw": last_node, "fields": fields(panel), "nodes": panel["nodes"],
        "availability_checked": True}})


def last_node_power(values):
    mask = np.isfinite(values)
    pos = np.arange(values.shape[1])[None, :, None]
    last = np.max(np.where(mask, pos, -1), axis=1)
    out = np.take_along_axis(values, np.maximum(last, 0)[:, None, :], axis=1)[:, 0]
    return np.where(last>=0, out, np.nan)


def node_targets(inputs, panel):
    powers = mapped(str(resolve_path(panel["cache_root"])/panel["power_file"]))
    idx = (pd.DatetimeIndex(inputs.origin_timestamps).asi8-panel["start_ns"])//STEP_NS
    if ((idx<0)|(idx>=len(powers))).any(): raise ContractError("Node target outside the packaged label interval")
    return np.asarray(powers[idx])


def training_node_statistics(panel, train_end, latency_minutes, *, origins=None, fast_context=60):
    """Use every available training observation in bounded chunks; never validation."""
    end = timestamp(train_end).value-latency_minutes*MINUTE_NS
    stop = max(0, int((end-panel["start_ns"])//MINUTE_NS))
    centers, scales, counts, fed_counts = [], [], [], []
    covered = None
    if origins is not None:
        covered = np.zeros(stop, dtype=bool)
        for t in pd.DatetimeIndex(origins).asi8:
            b = int((t-latency_minutes*MINUTE_NS-panel["start_ns"])//MINUTE_NS)
            covered[max(0, b-fast_context):min(stop, b)] = True
    root = resolve_path(panel["cache_root"])
    for metric in panel["metrics"]:
        arr = mapped(str(root/metric["file"])); width = arr.shape[-1]
        s, q, n = np.zeros(width), np.zeros(width), np.zeros(width, dtype="int64")
        used = np.zeros(width, dtype="int64")
        for offset in range(0, min(stop, len(arr)), 1440):
            x = np.asarray(arr[offset:min(offset+1440, stop)], dtype="float64")
            mask = np.isfinite(x); z = np.where(mask, x, 0)
            s += z.sum(axis=(0, 1)); q += (z*z).sum(axis=(0, 1)); n += mask.sum(axis=(0, 1))
            if covered is not None: used += mask[covered[offset:offset+len(mask)]].sum(axis=(0, 1))
        center = np.divide(s, n, out=np.zeros(width), where=n>0)
        variance = np.divide(q, n, out=np.ones(width), where=n>0)-center*center
        centers.extend(center); scales.extend(np.maximum(np.sqrt(np.maximum(variance, 0)), .001)); counts.extend(n)
        fed_counts.extend(used)
    result = (np.array(centers), np.array(scales), np.array(counts))
    if covered is None: return result
    return (*result, {"unique_minute_intervals_in_training_windows": int(covered.sum()),
                     "finite_node_minute_feature_values_in_training_windows": list(map(int, fed_counts)),
                     "these_are_feature_values_not_independent_cluster_labels": True})


def attach_request(inputs, payload, panel, latency_minutes, fast_context=60):
    if inputs.batch_size != 1: raise ContractError("A serving request has one forecast origin")
    origin = pd.Timestamp(inputs.origin_timestamps[0]).value
    names = fields(panel); nodes = panel["nodes"]
    field_index, node_index = {n: i for i, n in enumerate(names)}, {n: i for i, n in enumerate(nodes)}
    first = origin-latency_minutes*MINUTE_NS-fast_context*MINUTE_NS
    fast = np.full((1, fast_context, len(nodes), len(names)), np.nan, dtype="float32")
    seen = set()
    for row in payload.get("node_observations", []):
        t = timestamp(row["timestamp"], explicit=True, grid=False).value
        if t%MINUTE_NS or t>=origin: raise ContractError("Node minute observations must precede origin on a minute grid")
        if t in seen: raise ContractError("Duplicate node minute interval")
        seen.add(t)
        a = timestamp(row.get("available_at", pd.Timestamp(t+MINUTE_NS+latency_minutes*MINUTE_NS)), explicit="available_at" in row, grid=False).value
        if a<t+MINUTE_NS: raise ContractError("Minute values unavailable before interval end")
        i = (t-first)//MINUTE_NS
        if not 0<=i<fast_context or a>origin: continue
        for node, values in row.get("nodes", {}).items():
            if node not in node_index: continue
            for name, value in values.items():
                if name not in field_index: continue
                if isinstance(value, bool): raise ContractError("Node telemetry must be numeric, not boolean")
                v = float(value) if value is not None else np.nan
                if np.isinf(v) or (np.isfinite(v) and v<0): raise ContractError("Invalid node telemetry value")
                if name == "POWER_USAGE__mean" and v == 0: v = np.nan
                if name.endswith("__high_fraction") and v>1: raise ContractError("Saturation fraction exceeds one")
                fast[0, i, node_index[node], field_index[name]] = v
    last = np.full((1, len(nodes)), np.nan, dtype="float32"); latest = np.full(len(nodes), -1, dtype="int64")
    for row in payload.get("node_power_observations", []):
        t = timestamp(row["timestamp"], explicit=True).value
        if t>=origin: raise ContractError("Future node power observation")
        a = timestamp(row.get("available_at", pd.Timestamp(t+STEP_NS+latency_minutes*MINUTE_NS)), explicit="available_at" in row, grid=False).value
        if a<t+STEP_NS: raise ContractError("Node power unavailable before interval end")
        node = row["node_id"]
        if a>origin or t<int(inputs.past_timestamps[0, 0].astype("datetime64[ns]").astype("int64")) or node not in node_index: continue
        j = node_index[node]; value = row.get("power_kw")
        if isinstance(value, bool): raise ContractError("Node power must be numeric, not boolean")
        if value is not None and (not np.isfinite(float(value)) or float(value)<0): raise ContractError("Invalid node power")
        if t>latest[j]: latest[j] = t; last[0, j] = np.nan if value is None or float(value)==0 else float(value)
    if not np.isfinite(fast).any(): raise ContractError("No available node minute telemetry in this request")
    return replace(inputs, metadata={**inputs.metadata, "node_history": {
        "values": fast, "last_power_kw": last, "fields": names, "nodes": nodes, "availability_checked": True}})
