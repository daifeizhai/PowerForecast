"""Runtime composition of a level model and a wave-shape model.

The hybrid keeps the level (daily/4h mean) of the base package and replaces
only the zero-mean shape with the shape package.  This is an application-layer
composition: both members remain frozen and independently verifiable.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.prediction import HorizonForecast, ModelOutput, PowerForecaster
from src.utils import resolve_path
from src.standardized.seren_path import calibrate, coordinate, fitted_wave


def _groups(timestamps: np.ndarray, horizon: int) -> list[np.ndarray]:
    if horizon == 16:
        return [np.arange(16)]
    days = pd.DatetimeIndex(timestamps).normalize()
    return [np.flatnonzero(days == day) for day in days.unique()]


def _combine(base: np.ndarray, shape: np.ndarray, timestamps: np.ndarray, alpha: float) -> np.ndarray:
    out = np.array(base, dtype=float, copy=True)
    for group in _groups(timestamps, len(base)):
        if not len(group):
            continue
        b = float(np.nanmean(base[group]))
        s = np.asarray(shape[group], dtype=float)
        out[group] = b + alpha * (s - float(np.nanmean(s)))
    return np.maximum(out, 0.0)


class HybridPowerForecaster:
    def __init__(self, base: PowerForecaster, shape: PowerForecaster, *, alpha: dict, mode: dict, version: str,
                 unified_path: dict | None = None):
        self.base = base
        self.shape = shape
        self.alpha = {str(k): float(v) for k, v in alpha.items()}
        self.mode = {str(k): str(v) for k, v in mode.items()}
        self.model_version = version
        self.unified_path = dict(unified_path) if unified_path is not None else None
        if self.unified_path is not None:
            spec = self.unified_path
            if not (0 <= spec["short_wave_weight"] <= 1 and 1 <= spec["fade_24"] <= 96 and
                    1 <= spec["fade_4"] <= 16 and spec["anchor_slots"] > 0 and
                    0 <= spec["mid_gain"] <= 3 and 0 <= spec["fine_weight"] <= 1):
                raise ValueError("V3 unified path configuration is invalid")
            if "fitted_wave_weights" in spec:
                weights = np.asarray(spec["fitted_wave_weights"], dtype=float)
                if weights.shape != (4,) or not np.isfinite(weights).all() or (np.abs(weights) > 1.5).any():
                    raise ValueError("V3 fitted-wave weights are invalid")

    @property
    def config(self):
        return self.base.config

    @classmethod
    def load(cls, record: dict):
        base_path = Path(resolve_path(record["base"]))
        shape_path = Path(resolve_path(record["shape"]))
        base_model = base_path / "model" if (base_path / "model").is_dir() else base_path
        shape_model = shape_path / "model" if (shape_path / "model").is_dir() else shape_path
        return cls(PowerForecaster.load(base_model), PowerForecaster.load(shape_model),
                   alpha=record.get("alpha", {}), mode=record.get("mode", {}), version=record["version"],
                   unified_path=record.get("unified_path"))

    def predict(self, inputs, *, horizons=None, diagnostics=False, ablations=False):
        requested = tuple(horizons) if horizons is not None else self.config.horizons
        needed = self.config.horizons if self.unified_path is not None else requested
        base = self.base.predict(inputs, horizons=needed, diagnostics=diagnostics, ablations=ablations)
        shape = self.shape.predict(inputs, horizons=needed)
        unified = None
        if self.unified_path is not None:
            spec = self.unified_path
            history = inputs.past_total_power_kw
            latest = np.where(np.isfinite(history), np.arange(history.shape[1]), -1).max(axis=1)
            last = history[np.arange(len(history)), latest, None]
            reference = {name: base.forecasts[name].total_power_kw for name in ("4h", "24h", "3d")}
            short = shape.forecasts["3d"].total_power_kw
            trajectory = coordinate(reference, short, last, spec)
            unified = calibrate(trajectory, short, spec["mid_gain"], spec["fine_weight"])
            if "fitted_wave_weights" in spec:
                waveform = {key: shape.forecasts[key].total_power_kw for key in ("4h", "24h", "3d")}
                unified = fitted_wave(unified, waveform, history, spec["fitted_wave_weights"])
            insufficient = np.array([bool(reason) for reason in base.forecasts["3d"].fallback])
            unified[insufficient] = last[insufficient]
        answers = {}
        for name in requested:
            b = base.forecasts[name]
            s = shape.forecasts[name]
            mode = self.mode.get(name, "hybrid")
            if unified is not None:
                values = unified[:, :b.total_power_kw.shape[1]]
            elif mode == "shape":
                values = s.total_power_kw
            else:
                alpha = self.alpha.get(name, 0.0)
                values = np.stack([
                    _combine(b.total_power_kw[i], s.total_power_kw[i], b.target_timestamps[i], alpha)
                    for i in range(len(b.total_power_kw))
                ])
            components = dict(b.components) if diagnostics else {}
            if diagnostics:
                components["seren_v3_reference"] = b.total_power_kw
                components["shape_wave"] = s.total_power_kw
            answers[name] = HorizonForecast(
                values, b.target_timestamps, b.effective_weights, b.available_fields,
                b.history_valid_fraction, b.fallback, components,
            )
        return ModelOutput(answers, self.model_version)

    def close(self):
        self.base.close()
        self.shape.close()
