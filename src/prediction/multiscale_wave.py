"""Portable multi-horizon power curve with a shared, coherent quarter-hour grid."""
from __future__ import annotations

import numpy as np

from src.prediction.functional_wave import describe_history


def design(history, origin_ns, horizon):
    old, scale, last = describe_history(history)
    z = np.where(np.isfinite(history),history/scale[:,None]-1,np.nan)
    rows = np.arange(len(z))
    phases = origin_ns // 900_000_000_000
    angle = phases * (2*np.pi/96)
    weekday = (phases//96+3)%7
    powers, differences = [], []
    for span in (4,16,48,96,192):
        window = z[:,-span:]
        finite = np.isfinite(window)
        avg = np.where(finite,window,0).sum(1)/finite.sum(1).clip(min=1)
        std = np.sqrt(np.where(finite,(window-avg[:,None])**2,0).sum(1)/finite.sum(1).clip(min=1))
        powers.extend((avg,std))
        previous = z[:,-span*2:-span]
        flag = np.isfinite(previous)
        before = np.where(flag,previous,0).sum(1)/flag.sum(1).clip(min=1)
        differences.append(avg-before)
    features = np.column_stack([old,*powers,*differences,np.sin(angle),np.cos(angle),
                                np.sin(weekday*2*np.pi/7),np.cos(weekday*2*np.pi/7)])
    profile = z.reshape(-1,7,96)
    flag = np.isfinite(profile)
    day_weights = np.arange(1,8)[None,:,None]
    past = np.where(flag,profile*day_weights,0).sum(1)/np.where(flag,day_weights,0).sum(1).clip(min=1)
    slot = np.arange(horizon)%96
    seasonal = (past-past.mean(1,keepdims=True))[:,slot]
    recent = (last/scale-1)[:,None]
    decay = np.exp(-np.arange(horizon)/16.)[None,:]
    # This reference uses observed history and the known forecast lead only.
    anchors = {
        "persistence": np.broadcast_to(recent,(len(rows),horizon)),
        "seasonal": decay*recent+(1-decay)*seasonal,
    }
    return features,scale,anchors


def predict_segment(x, scale, anchors, params, end, start=0):
    base = anchors[params["anchor"]][:,start:end]
    if "weights" in params:
        standardized = np.clip((x-params["xmean"])/params["xscale"],-6,6)
        correction = standardized@params["weights"]+params["bias"]
        mean = correction.mean(1,keepdims=True)
        base = base + params["strength"]*(mean+params["shape_gain"]*(correction-mean))
    return np.maximum(0,scale[:,None]*(1+base))


def join(prefix, suffix):
    if not prefix.shape[1]:
        return suffix
    adjustment = (prefix[:,-1]-suffix[:,0])[:,None]
    decay = .5*np.exp(-np.arange(suffix.shape[1])/4.)
    return np.concatenate((prefix,np.maximum(0,suffix+adjustment*decay)),axis=1)


def _smoothed(values, width):
    radius = width // 2
    padded = np.pad(values, ((0, 0), (radius, radius)), mode="edge")
    sums = np.cumsum(np.pad(padded, ((0, 0), (1, 0))), axis=1)
    return (sums[:, width:] - sums[:, :-width]) / width


def waveform_features(history, forecast):
    """Signed shape terms derived only from already available power and model outputs."""
    days = history[:, -3 * 96:].reshape(-1, 3, 96)
    valid = np.isfinite(days)
    profile = np.where(valid, days, 0.).sum(1) / valid.sum(1).clip(min=1)
    profile = np.where(valid.any(1), profile, forecast[:, :1])
    latest_day = np.where(valid[:, -1], days[:, -1], profile)
    latest_day = np.tile(latest_day, (1, 3))
    profile = np.tile(profile, (1, 3))
    short = latest_day - _smoothed(latest_day, 9)
    medium = _smoothed(latest_day, 9) - _smoothed(latest_day, 33)
    typical = profile - _smoothed(profile, 33)
    model = forecast - _smoothed(forecast, 13)
    fade = 1. - np.exp(-np.arange(forecast.shape[1]) / 3.)
    return np.stack((short, medium, typical, model), axis=-1) * fade[None, :, None]


class MultiscaleWaveModel:
    kind = "multiscale_wave"

    def __init__(self, blocks, short_heads=None, wave_weights=None):
        self.wave_weights = None if wave_weights is None else np.asarray(wave_weights, dtype=float)
        if self.wave_weights is not None:
            if self.wave_weights.shape != (4,) or not np.isfinite(self.wave_weights).all() or short_heads:
                raise ValueError("Invalid frozen waveform calibration")
        self.short_heads = {
            int(h): {k: np.asarray(v,float) if isinstance(v,list) else v for k,v in head.items()}
            for h,head in (short_heads or {}).items()
        }
        if set(self.short_heads) - {16,96}:
            raise ValueError("Short-wave refinement only supports 4 and 24 hours")
        self.blocks = [
            {key: np.asarray(value,float) if key in {"weights","bias","xmean","xscale"} else value
             for key,value in block.items()}
            for block in blocks
        ]
        if [b["end"] for b in self.blocks] != [1,16,96,288]:
            raise ValueError("Multiscale bundle requires boundaries 1, 16, 96 and 288")

    def predict(self,inputs):
        history = np.where(inputs.past_power_valid,inputs.past_power_kw,np.nan)
        starts = inputs.target_timestamps[:,0].astype("datetime64[ns]").astype(np.int64)
        prediction = self.predict_numeric(history,starts,inputs.horizon)
        head = self.short_heads.get(inputs.horizon)
        # A short-wave head needs at least one optional covariate.  Without
        # one, return the frozen base curve exactly (no hidden shape guess).
        if head and (inputs.past_covariates is None or inputs.past_covariates.shape[-1] == 0):
            head = None
        if head:
            from src.prediction.short_wave_heads import features, predict_head
            return predict_head(features(history,starts,inputs.past_covariates,inputs.horizon),prediction,head)
        return prediction

    def predict_numeric(self,history,starts,horizon):
        x,scale,anchors = design(history,starts,288)
        result, start = np.empty((len(x),0)),0
        for block in self.blocks:
            end = block["end"]
            result = join(result,predict_segment(x,scale,anchors,block,end,start))
            start = end
            if end >= horizon and self.wave_weights is None:
                break
        if self.wave_weights is not None:
            result = np.maximum(0., result + waveform_features(history, result) @ self.wave_weights)
        return result[:, :horizon]

    def state_dict(self):
        out = dict(kind=self.kind,blocks=[{key: value.tolist() if isinstance(value,np.ndarray) else value
                                         for key,value in block.items()} for block in self.blocks])
        if self.wave_weights is not None:
            out["wave_weights"] = self.wave_weights.tolist()
        if self.short_heads:
            out["short_heads"] = {
                str(h): {k: v.tolist() if isinstance(v,np.ndarray) else v for k,v in head.items()}
                for h,head in self.short_heads.items()
            }
        return out
