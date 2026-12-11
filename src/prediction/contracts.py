"""Public, dataset-free numerical contract of the forecasting method."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from types import MappingProxyType
from typing import Mapping

import numpy as np

from src.data.contracts import (ContractError, ForecastInputs, LabelOrigin, TargetKind, TargetScope, TargetSpec)

STEP_NS = 900_000_000_000
FEATURES = ("gpu_utilization", "cpu_utilization", "memory_utilization")
HORIZONS = {"15min": 1, "4h": 16, "24h": 96, "3d": 288}
SUPPORTED_BACKBONES = ("chronos2", "tirex2", "timesfm", "persistence", "seasonal", "functional_wave", "multiscale_wave")


def freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({k: freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze(v) for v in value)
    return value


def thaw(value):
    if isinstance(value, Mapping):
        return {k: thaw(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(thaw(v) for v in value)
    return value


def readonly(value, dtype, ndim, name):
    array = np.array(value, dtype=dtype, copy=True)
    if array.ndim != ndim:
        raise ContractError(f"{name}需要{ndim}维数组，实际为{array.shape}。")
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class ModelInput:
    """Only origin-available history. No dataset, file path or future label."""

    past_total_power_kw: np.ndarray  # [B,L], NaN means missing
    history_timestamps: np.ndarray  # [B,L], UTC datetime64[ns]
    origin_timestamps: np.ndarray  # [B], UTC datetime64[ns]
    power_available_at: np.ndarray  # [B,L]
    past_features: Mapping[str, np.ndarray] = field(default_factory=dict)
    feature_available_at: Mapping[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self):
        if np.asarray(self.past_total_power_kw).dtype.kind == 'b':
            raise ContractError('功率需要数值，不能使用布尔值。')
        power = readonly(self.past_total_power_kw, float, 2, "past_total_power_kw")
        times = readonly(self.history_timestamps, "datetime64[ns]", 2, "history_timestamps")
        origins = readonly(self.origin_timestamps, "datetime64[ns]", 1, "origin_timestamps")
        available = readonly(self.power_available_at, "datetime64[ns]", 2, "power_available_at")
        b, length = power.shape
        if b < 1 or length < 5 or times.shape != power.shape or available.shape != power.shape or len(origins) != b:
            raise ContractError("模型输入批次/历史形状不一致，或没有足够历史位置。")
        if np.isnat(times).any() or np.isnat(origins).any() or (origins.astype('int64') % STEP_NS).any():
            raise ContractError("模型时间必须为有效UTC 15分钟网格。")
        expected = origins.astype('int64')[:, None] - np.arange(length, 0, -1)[None, :] * STEP_NS
        if not np.array_equal(times.astype('int64'), expected):
            raise ContractError("模型只接受连续15分钟历史位置；聚合、时区转换和补网格属于接入层。")
        self._validate_values(power, available, times, origins, "总功率", upper=None)
        if not np.isfinite(power).any(axis=1).all():
            raise ContractError("每条模型输入至少需要一个已可用的历史功率。")
        if set(self.past_features) - set(FEATURES) or set(self.feature_available_at) - set(FEATURES):
            raise ContractError("模型仅接受固定GPU/CPU/内存利用率字段，未知字段应由接入层处理。")
        values, availability = {}, {}
        for name in FEATURES:
            v = readonly(self.past_features.get(name, np.full(power.shape, np.nan)), float, 2, name)
            a = readonly(self.feature_available_at.get(name, times.astype('int64') + STEP_NS), "datetime64[ns]", 2, name + " availability")
            if v.shape != power.shape or a.shape != power.shape:
                raise ContractError(f"{name}的历史形状与功率不一致。")
            self._validate_values(v, a, times, origins, name, upper=100)
            values[name], availability[name] = v, a
        for name, value in (("past_total_power_kw", power), ("history_timestamps", times),
                            ("origin_timestamps", origins), ("power_available_at", available)):
            object.__setattr__(self, name, value)
        object.__setattr__(self, "past_features", MappingProxyType(values))
        object.__setattr__(self, "feature_available_at", MappingProxyType(availability))

    @staticmethod
    def _validate_values(values, available, times, origins, name, upper):
        valid = np.isfinite(values)
        if np.isinf(values).any() or (values[valid] < 0).any() or (upper is not None and (values[valid] > upper).any()):
            raise ContractError(f"{name}超出模型数值范围；缺测必须用NaN，不能用无穷大。")
        if (valid & (np.isnat(available) | (available < times + np.timedelta64(15, 'm')) |
                     (available > origins[:, None]))).any():
            raise ContractError(f"{name}含尚不可用的有效观测；接入层必须先按起报时刻屏蔽。")

    @property
    def batch_size(self): return self.past_total_power_kw.shape[0]

    @property
    def context_points(self): return self.past_total_power_kw.shape[1]

    @property
    def history_valid_fraction(self): return np.isfinite(self.past_total_power_kw).mean(axis=1)

    def target_timestamps(self, horizon):
        return (self.origin_timestamps.astype('int64')[:, None] + np.arange(horizon)[None, :] * STEP_NS).astype('datetime64[ns]')

    def take(self, indices):
        ids = np.atleast_1d(np.arange(self.batch_size)[indices])
        return ModelInput(self.past_total_power_kw[ids], self.history_timestamps[ids], self.origin_timestamps[ids],
                          self.power_available_at[ids], {n: v[ids] for n, v in self.past_features.items()},
                          {n: v[ids] for n, v in self.feature_available_at.items()})

    def without_features(self, fields=FEATURES):
        return ModelInput(self.past_total_power_kw, self.history_timestamps, self.origin_timestamps, self.power_available_at,
                          {n: v for n, v in self.past_features.items() if n not in fields},
                          {n: v for n, v in self.feature_available_at.items() if n not in fields})

    def power_signatures(self):
        return tuple(sha256(self.past_total_power_kw[i].tobytes() + self.history_timestamps[i].tobytes() +
                            self.origin_timestamps[i].tobytes()).hexdigest() for i in range(self.batch_size))

    def _backend_inputs(self, horizon):
        """Private bridge to the shared numerical backend contract, never file I/O."""
        cov = np.stack([self.past_features[n] for n in FEATURES], axis=-1)
        return ForecastInputs(past_power_kw=self.past_total_power_kw, past_power_valid=np.isfinite(self.past_total_power_kw),
            past_timestamps=self.history_timestamps, origin_timestamps=self.origin_timestamps,
            target_timestamps=self.target_timestamps(horizon), target_spec=TargetSpec(
                kind=TargetKind.ACTIVE_POWER, scope=TargetScope.POWER_DOMAIN, unit="kW", label_origin=LabelOrigin.ESTIMATED,
                measurement_boundary="Numerical model input; actual provenance is retained by the application",
                sampling_semantics="15-minute interval mean"), domain_ids=("model_input",) * self.batch_size,
            dataset_id="model_input", past_covariates=cov, past_covariate_mask=np.isfinite(cov),
            past_covariate_available_at=np.stack([self.feature_available_at[n] for n in FEATURES], axis=-1), covariate_names=FEATURES)


@dataclass(frozen=True)
class SupervisedBatch:
    """Offline-only labels, separated from ModelInput and checked against cutoff."""

    inputs: ModelInput
    horizon: str
    targets_kw: np.ndarray
    valid_mask: np.ndarray
    label_available_at: np.ndarray
    cutoff: np.datetime64

    def __post_init__(self):
        if not isinstance(self.inputs, ModelInput) or self.horizon not in HORIZONS:
            raise ContractError("监督批次需要ModelInput和合法跨度。")
        shape = (self.inputs.batch_size, HORIZONS[self.horizon])
        y = readonly(self.targets_kw, float, 2, "targets_kw")
        mask = readonly(self.valid_mask, bool, 2, "valid_mask")
        available = readonly(self.label_available_at, 'datetime64[ns]', 2, 'label_available_at')
        cutoff = np.datetime64(self.cutoff, 'ns')
        if y.shape != shape or mask.shape != shape or available.shape != shape or np.isnat(cutoff):
            raise ContractError("监督标签形状或截止时间无效。")
        end = self.inputs.target_timestamps(shape[1]) + np.timedelta64(15, 'm')
        if (mask & (~np.isfinite(y) | np.isnat(available) | (available < end) | (available > cutoff))).any():
            raise ContractError("有效监督标签尚未在训练/验证截止前可用。")
        for name, value in (("targets_kw", y), ("valid_mask", mask), ("label_available_at", available), ("cutoff", cutoff)):
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class ModelConfig:
    context_points: int = 672
    horizons: tuple[str, ...] = ("15min", "4h", "24h", "3d")
    main_models: tuple[str, ...] = ("chronos2", "tirex2")
    weights_cache: str = "models/cache"
    checkpoints: Mapping[str, str] = field(default_factory=dict)
    cpu_threads: int = 4
    batch_size: int = 8
    seed: int = 20261102
    mape_threshold_kw: float = 1.
    min_history_fraction: float = .8
    auxiliary: Mapping = field(default_factory=dict)
    main_fusion: str = 'equal'
    level_correction: Mapping = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.context_points, int) or isinstance(self.context_points, bool) or self.context_points < 96 or not self.horizons or len(set(self.horizons)) != len(self.horizons) or set(self.horizons) - set(HORIZONS):
            raise ContractError("模型历史至少96点，输出跨度必须为固定15分钟跨度。")
        if not self.main_models or len(set(self.main_models)) != len(self.main_models) or set(self.main_models) - set(SUPPORTED_BACKBONES):
            raise ContractError("主模型未注册或重复。")
        if self.main_fusion not in ('equal', 'hdsf', 'hdsf_equal'):
            raise ContractError('主模型融合策略必须为equal、hdsf或hdsf_equal。')
        if not isinstance(self.auxiliary, Mapping) or not isinstance(self.level_correction, Mapping):
            raise ContractError('辅助后端与水平校正设置必须是映射。')
        if self.level_correction and not isinstance(self.level_correction.get('enabled'), bool):
            raise ContractError('水平校正设置必须显式给出enabled布尔开关。')
        if not isinstance(self.batch_size, int) or not isinstance(self.cpu_threads, int) or self.batch_size < 1 or self.cpu_threads < 1 or not 0 < self.min_history_fraction <= 1:
            raise ContractError("模型批次、线程或历史覆盖要求无效。")
        if not np.isfinite(self.mape_threshold_kw) or self.mape_threshold_kw < 0:
            raise ContractError("模型MAPE阈值必须非负且有限。")
        object.__setattr__(self, 'horizons', tuple(self.horizons))
        object.__setattr__(self, 'main_models', tuple(self.main_models))
        object.__setattr__(self, 'checkpoints', freeze(self.checkpoints))
        object.__setattr__(self, 'auxiliary', freeze(self.auxiliary))
        object.__setattr__(self, 'level_correction', freeze(self.level_correction))

    @property
    def maximum_horizon(self): return max(HORIZONS[n] for n in self.horizons)

    def as_dict(self):
        return {name: thaw(value) for name, value in vars(self).items()}


@dataclass(frozen=True)
class HorizonForecast:
    total_power_kw: np.ndarray
    target_timestamps: np.ndarray
    effective_weights: Mapping[str, np.ndarray]
    available_fields: tuple[tuple[str, ...], ...]
    history_valid_fraction: np.ndarray
    fallback: tuple[str | None, ...]
    components: Mapping[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self):
        power = readonly(self.total_power_kw, float, 2, 'predicted total power')
        times = readonly(self.target_timestamps, 'datetime64[ns]', 2, 'target timestamps')
        if power.shape != times.shape or not np.isfinite(power).all() or (power < 0).any():
            raise ContractError("模型输出必须为形状一致、有限、非负的15分钟功率序列。")
        if np.isnat(times).any() or (times.astype('int64') % STEP_NS).any() or (times.shape[1] > 1 and (np.diff(times.astype('int64'), axis=1) != STEP_NS).any()):
            raise ContractError("模型输出时间必须是连续15分钟区间起点。")
        weights = {n: readonly(v, float, 1, 'weight ' + n) for n, v in self.effective_weights.items()}
        if set(weights) != {"main", *FEATURES} or any(v.shape != (len(power),) for v in weights.values()):
            raise ContractError("模型有效权重字段或批次不一致。")
        if any(not np.isfinite(v).all() or (v < 0).any() or (v > 1).any() for v in weights.values()) or not np.allclose(sum(weights.values()), 1, rtol=0, atol=1e-10):
            raise ContractError("模型权重必须非负、有限并归一。")
        if (weights['main'] < .5 - 1e-12).any() or len(self.fallback) != len(power) or len(self.available_fields) != len(power):
            raise ContractError("模型主功率权重或质量状态无效。")
        components = {n: readonly(v, float, 2, n) for n, v in self.components.items()}
        if any(v.shape != power.shape or not np.isfinite(v).all() for v in components.values()):
            raise ContractError("诊断分量与预测形状不一致。")
        object.__setattr__(self, 'total_power_kw', power)
        object.__setattr__(self, 'target_timestamps', times)
        object.__setattr__(self, 'effective_weights', MappingProxyType(weights))
        object.__setattr__(self, 'components', MappingProxyType(components))
        object.__setattr__(self, 'history_valid_fraction', readonly(self.history_valid_fraction, float, 1, 'history coverage'))


@dataclass(frozen=True)
class ModelOutput:
    forecasts: Mapping[str, HorizonForecast]
    model_version: str
    unit: str = "kW"
    frequency: str = "15min"

    def __post_init__(self):
        if self.unit != 'kW' or self.frequency != '15min' or not self.forecasts:
            raise ContractError("模型输出单位固定kW、频率固定15min。")
        if any(n not in HORIZONS or v.total_power_kw.shape[1] != HORIZONS[n] for n, v in self.forecasts.items()):
            raise ContractError("输出跨度名称与点数不一致。")
        object.__setattr__(self, 'forecasts', MappingProxyType(dict(self.forecasts)))
