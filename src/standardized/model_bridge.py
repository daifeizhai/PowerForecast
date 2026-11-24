"""Application-side translation of prepared tables into public model DTOs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.prediction import ModelConfig, ModelInput, SupervisedBatch
from src.standardized.data import FEATURES, POWER, inputs_for, truth
from src.forecasting.contracts import STEP, timestamp


def method_config(config):
    return ModelConfig(context_points=config['context_points'], horizons=tuple(config['horizons']),
        main_models=tuple(config['main']['models']), weights_cache=config['main'].get('weights_cache', 'models/cache'),
        checkpoints=config['main'].get('checkpoints', {}), cpu_threads=config['main'].get('cpu_threads', 4),
        batch_size=config.get('batch_size', 8), seed=config['seed'], mape_threshold_kw=config['mape_threshold_kw'],
        min_history_fraction=config['protocol'].get('min_history_fraction', .8), auxiliary=config.get('auxiliary', {}),
        main_fusion=config['main'].get('fusion', 'equal'), level_correction=config.get('level_correction', {}))


def model_input(frame, meta, origins, config):
    # Existing ingestion contract filters late observations before the numerical API.
    old = inputs_for(frame, meta, origins, 1, config['context_points'], config['protocol'].get('latency_minutes', 15))
    index = pd.DatetimeIndex(old.past_timestamps.ravel())
    available = frame[POWER + '__available_at'].reindex(index).to_numpy(dtype='datetime64[ns]').reshape(old.past_timestamps.shape)
    default = old.past_timestamps.astype('int64') + STEP.value + int(config['protocol'].get('latency_minutes', 15)) * 60_000_000_000
    available = np.where(np.isnat(available), default.astype('datetime64[ns]'), available)
    return ModelInput(np.where(old.past_power_valid, old.past_power_kw, np.nan), old.past_timestamps,
        old.origin_timestamps, available,
        {name: np.where(old.past_covariate_mask[:, :, j], old.past_covariates[:, :, j], np.nan) for j, name in enumerate(FEATURES)},
        {name: old.past_covariate_available_at[:, :, j] for j, name in enumerate(FEATURES)})


def supervised_batch(frame, meta, origins, horizon, config, cutoff):
    h = config['horizons'][horizon]
    inputs = model_input(frame, meta, origins, config)
    y, mask, times = truth(frame, origins, h)
    available = frame[POWER + '__available_at'].reindex(pd.DatetimeIndex(times.ravel())).to_numpy(dtype='datetime64[ns]').reshape(times.shape)
    return SupervisedBatch(inputs, horizon, y, mask, available, timestamp(cutoff).to_datetime64())


def training_batches(frame, meta, origins, horizon, config):
    for offset in range(0, len(origins), 128):
        yield supervised_batch(frame, meta, origins[offset:offset + 128], horizon, config, config['protocol']['train_end'])
