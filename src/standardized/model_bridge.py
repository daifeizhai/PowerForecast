"""Application-side translation of prepared tables into public model DTOs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.contracts import ContractError
from src.prediction import FEATURES, ModelConfig, ModelInput, SupervisedBatch
from src.standardized.data import POWER, truth
from src.standardized.time_grid import STEP, timestamp


def method_config(config):
    return ModelConfig(context_points=config['context_points'], horizons=tuple(config['horizons']),
        main_models=tuple(config['main']['models']), weights_cache=config['main'].get('weights_cache', 'models/cache'),
        checkpoints=config['main'].get('checkpoints', {}), cpu_threads=config['main'].get('cpu_threads', 4),
        batch_size=config.get('batch_size', 8), seed=config['seed'], mape_threshold_kw=config['mape_threshold_kw'],
        min_history_fraction=config['protocol'].get('min_history_fraction', .8), auxiliary=config.get('auxiliary', {}),
        main_fusion=config['main'].get('fusion', 'equal'), level_correction=config.get('level_correction', {}))


def model_input(frame, origins, config):
    """Build the public numerical input from canonical application observations."""
    if not isinstance(frame.index, pd.DatetimeIndex) or not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ContractError("History must have a sorted, unique DatetimeIndex")
    origin_index = pd.DatetimeIndex([timestamp(origin) for origin in origins]).as_unit("ns")
    offsets = np.arange(config["context_points"], 0, -1) * STEP.value
    history_times = (origin_index.asi8[:, None] - offsets).astype("datetime64[ns]")
    window = frame.reindex(pd.DatetimeIndex(history_times.ravel()))
    interval_end = history_times + STEP.to_timedelta64()
    latency = int(config["protocol"].get("latency_minutes", 15))
    default_availability = interval_end + np.timedelta64(latency, "m")
    values, availability = {}, {}
    for field in (POWER, *FEATURES):
        if field not in window:
            if field == POWER:
                raise ContractError("History requires total_power_kw")
            continue
        source_times = window.get(field + "__available_at")
        field_times = default_availability
        if source_times is not None:
            supplied = pd.to_datetime(source_times).to_numpy(dtype="datetime64[ns]").reshape(history_times.shape)
            if (supplied < interval_end).any():
                raise ContractError(f"{field}: interval mean cannot be available before interval end")
            field_times = np.where(np.isnat(supplied), default_availability, supplied)
        field_values = window[field].to_numpy(float).reshape(history_times.shape)
        values[field] = np.where(field_times <= origin_index.to_numpy()[:, None], field_values, np.nan)
        availability[field] = field_times
    if not np.isfinite(values[POWER]).any(axis=1).all():
        raise ContractError("No completed, available historical power at this origin")
    return ModelInput(values.pop(POWER), history_times, origin_index.to_numpy(), availability.pop(POWER),
                      values, availability)


def supervised_batch(frame, origins, horizon, config, cutoff):
    h = config['horizons'][horizon]
    inputs = model_input(frame, origins, config)
    y, mask, times = truth(frame, origins, h)
    available = frame[POWER + '__available_at'].reindex(pd.DatetimeIndex(times.ravel())).to_numpy(dtype='datetime64[ns]').reshape(times.shape)
    return SupervisedBatch(inputs, horizon, y, mask, available, timestamp(cutoff).to_datetime64())


def training_batches(frame, origins, horizon, config):
    for offset in range(0, len(origins), 128):
        yield supervised_batch(frame, origins[offset:offset + 128], horizon, config, config['protocol']['train_end'])
