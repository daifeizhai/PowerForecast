"""Application-owned multi-series training data; models receive numerical DTOs only."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.contracts import ContractError
from src.forecasting.contracts import STEP, timestamp
from src.standardized.data import POWER, normalize_frame
from src.standardized.model_bridge import training_batches
from src.utils import read_json, resolve_path, sha256_file


def pool_origins(frame, config, horizon, stride):
    """Vectorized planner for the pool's fixed reporting delay, without future reads."""
    context = config['context_points']
    latency = pd.Timedelta(minutes=config['protocol'].get('latency_minutes', 15))
    expected = frame.index + STEP + latency
    if not np.array_equal(frame[POWER + '__available_at'].to_numpy(), expected.to_numpy()):
        raise ContractError('训练池必须使用统一的区间结束加上报延迟；自定义延迟请先转换。')
    cutoff = timestamp(config['protocol']['train_end'])
    if len(frame) == 0 or (expected > cutoff).any():
        raise ContractError('训练池包含截止后才能获得的数据。')
    valid = frame[POWER].notna().to_numpy()
    origins = np.arange(context, len(frame) - horizon + 1, stride, dtype=int)
    delay = int(np.ceil(latency / STEP))
    history_end = origins - delay
    counts = np.r_[0, np.cumsum(valid)]
    history_count = counts[history_end] - counts[origins - context]
    last = np.maximum.accumulate(np.where(valid, np.arange(len(valid)), -len(frame)))
    keep = (history_count >= max(2, int(context * config['protocol'].get('min_history_fraction', .8))))
    keep &= origins - last[history_end - 1] <= 8
    keep &= counts[origins + horizon] > counts[origins]
    return frame.index[origins[keep]]


class TrainingPool:
    def __init__(self, settings, config):
        self.config, self.settings = config, settings
        self.path = resolve_path(settings['manifest'])
        self.record = read_json(self.path)
        self.stride = settings.get('stride_points', 16)
        if not isinstance(self.stride, int) or isinstance(self.stride, bool) or self.stride < 1:
            raise ContractError('训练池采样步长必须为正整数。')
        if self.record.get('schema_version') != 1 or self.record.get('frequency') != '15min':
            raise ContractError('训练池需要schema_version=1和15min频率。')
        if timestamp(self.record['train_end']) != timestamp(config['protocol']['train_end']):
            raise ContractError('训练池截止与本次训练截止不一致；不能复用跨边界数据。')
        if self.record['latency_minutes'] != config['protocol'].get('latency_minutes', 15):
            raise ContractError('训练池与主序列上报延迟不一致。')
        entries = self.record.get('series', [])
        if not entries or len({s['series_id'] for s in entries}) != len(entries):
            raise ContractError('训练池必须包含不重复的序列。')
        for item in entries:
            file = (self.path.parent / item['path']).resolve()
            if self.path.parent not in file.parents or not file.is_file() or sha256_file(file) != item['sha256']:
                raise ContractError('训练池路径越界、文件缺失或哈希变化。')
        self.identity = {'manifest': str(self.path), 'sha256': sha256_file(self.path), 'series': len(entries),
                         'valid_power_observations': sum(s['valid_power'] for s in entries),
                         'bytes': sum(s['bytes'] for s in entries), 'stride_points': self.stride,
                         'node_labels_are_not_independent_cluster_labels': True}
        self.audit = []

    def batches(self, horizon):
        count, nodes = 0, 0
        for item in self.record['series']:
            file = (self.path.parent / item['path']).resolve()
            if sha256_file(file) != item['sha256']:
                raise ContractError('训练期间训练池文件哈希变化。')
            frame, _ = normalize_frame(pd.read_parquet(file), {'interval': '15min', 'min_coverage': 1, 'timezone': 'UTC'},
                                       latency_minutes=self.record['latency_minutes'])
            origins = pool_origins(frame, self.config, self.config['horizons'][horizon], self.stride)
            if not len(origins):
                continue
            nodes += 1
            count += len(origins)
            meta = {'dataset_id': item['series_id'], 'domain_id': item['series_id'], 'label': self.record['target']}
            yield from training_batches(frame, meta, origins, horizon, self.config)
            if nodes % 25 == 0:
                print(f'[扩充训练] {horizon}: 已读取{nodes}条序列、{count:,}个窗口', flush=True)
        if not count:
            raise ContractError('训练池没有满足历史覆盖率和截止限制的窗口。')
        self.audit.append({'horizon': horizon, 'series_consumed': nodes, 'windows_consumed': count,
                           'stride_points': self.stride, 'used_for_validation_or_test': False})
