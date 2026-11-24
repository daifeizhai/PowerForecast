"""One-time AcmeTrace adapter: labelled node streams -> fixed-schema training pool."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.contracts import ContractError
from src.standardized.data import POWER, protect_output
from src.standardized.time_grid import STEP, iso, timestamp
from src.utils import read_json, resolve_path, sha256_file, write_json

NODE_FIELDS = {'GPU_UTIL': 'gpu_utilization', 'NODE_CPU_UTILIZATION': 'cpu_utilization',
               'NODE_MEMORY_UTILIZATION': 'memory_utilization'}


def import_node_pool(output, panel, train_end, *, latency_minutes=15, min_coverage=.8):
    path = resolve_path(panel)
    descriptor = read_json(path)
    cutoff = timestamp(train_end, explicit=True)
    if not np.isfinite(latency_minutes) or latency_minutes < 0 or not 0 < min_coverage <= 1:
        raise ContractError('上报延迟和聚合覆盖率无效。')
    root = path.parent
    sources = [path, root / descriptor['power_file']]
    selected = [m for m in descriptor['metrics'] if m['name'] in NODE_FIELDS]
    sources += [root / m['file'] for m in selected]
    out = protect_output(output, sources)
    if out.exists():
        raise FileExistsError('训练池输出已存在，请使用新目录，避免覆盖。')
    power = np.load(sources[1], mmap_mode='r', allow_pickle=False)
    stop = min(len(power), int((cutoff.value - int(latency_minutes * 60_000_000_000) - descriptor['start_ns']) // STEP.value))
    if stop < 96 or power.shape[1] != len(descriptor['nodes']):
        raise ContractError('训练截止前数据不足或节点数量不一致。')
    values = {}
    for metric in selected:
        minute = np.load(root / metric['file'], mmap_mode='r', allow_pickle=False)
        channel = metric['channels'].index('mean')
        v = np.asarray(minute[:stop * 15, :, channel]).reshape(stop, 15, power.shape[1])
        ok = np.isfinite(v) & (v >= 0) & (v <= 100)
        counts = ok.sum(axis=1)
        values[NODE_FIELDS[metric['name']]] = np.divide(np.where(ok, v, 0).sum(axis=1), counts,
            out=np.full(counts.shape, np.nan, dtype='float32'), where=counts >= int(np.ceil(15 * min_coverage)))
    out.mkdir(parents=True, exist_ok=False)
    times = pd.to_datetime(descriptor['start_ns'] + np.arange(stop) * STEP.value)
    entries = []
    for node, name in enumerate(descriptor['nodes']):
        p = np.asarray(power[:stop, node]).copy()
        p[~np.isfinite(p) | (p <= 0)] = np.nan
        if np.isfinite(p).sum() < 96:
            continue
        frame = pd.DataFrame({'timestamp': times, POWER: p, **{f: v[:, node] for f, v in values.items()}})
        file = out / f'series_{node:03d}.parquet'
        frame.to_parquet(file, index=False)
        entries.append({'series_id': 'seren_node_' + name, 'path': file.name, 'sha256': sha256_file(file),
                        'bytes': file.stat().st_size, 'valid_power': int(np.isfinite(p).sum())})
    if not entries:
        raise ContractError('没有真实功率标签，不能将利用率当成功率监督。')
    target = {'name': POWER, 'unit': 'kW', 'target_scope': 'it', 'label_origin': 'measured',
              'source_quantity': 'server_it', 'unit_verified': False,
              'measurement_boundary': 'AcmeTrace node IPMI/server IT power; not cluster or facility power',
              'sampling_semantics': '15-minute interval mean'}
    receipt = {'schema_version': 1, 'frequency': '15min', 'train_end': iso(cutoff), 'latency_minutes': latency_minutes,
               'intervals_per_series': stop, 'target': target, 'min_coverage': min_coverage,
               'series': entries, 'source_files': {str(p): sha256_file(p) for p in sources},
               'fields': [POWER, *values], 'all_source_fields_used': False,
               'boundary': 'Training only; aggregate minute observations inside each 15-minute bin; never upsample',
               'node_labels_are_not_independent_cluster_labels': True}
    write_json(out / 'training_pool.json', receipt)
    print(f"节点训练池：{len(entries)}条序列，{sum(e['valid_power'] for e in entries):,}个有效功率观测；{sum(e['bytes'] for e in entries)/1e9:.4f} GB", flush=True)
    return out / 'training_pool.json'
