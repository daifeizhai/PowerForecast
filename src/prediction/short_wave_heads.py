"""Fixed-issuance short-wave regression and assembly."""
from __future__ import annotations

import numpy as np

from src.prediction.multiscale_wave import design


def features(power, starts, covariates, span):
    x,scale,_ = design(power,starts,span)
    values = []
    for width in (4,16,32,96):
        recent = covariates[:,-width:,:]/100.
        known = np.isfinite(recent)
        level = np.where(known,recent,0).sum(1)/known.sum(1).clip(min=1)
        previous = covariates[:,-2*width:-width,:]/100.
        present = np.isfinite(previous)
        last = np.where(present,previous,0).sum(1)/present.sum(1).clip(min=1)
        # Availability masks carry the meaning of a missing auxiliary field.
        change = np.where(known.any(1)&present.any(1),level-last,0)
        values.extend([level,change,known.mean(1)])
    # Keep auxiliary inputs optional, in the fixed configured feature order.
    return x,np.column_stack(values),scale


def actor(inputs, h):
    cov = np.stack(tuple(inputs.past_features.values()),axis=-1)
    return features(inputs.past_total_power_kw,inputs.origin_timestamps.astype("int64"),cov,h)


def combine_features(x, extra, mode):
    if mode=="power":
        return x
    if mode=="gpu":
        return np.column_stack((x,extra[:,::3]))
    return np.column_stack((x,extra))


def transform(x, spec):
    z = np.clip((x-spec["location"])/spec["scale"],-5.,5.)
    if "projection" in spec:
        nonlinearity = np.cos(z@spec["projection"]+spec["phase"])
        z = np.column_stack((.4*z,np.sqrt(2.)*nonlinearity))
    return z


def predict_head(parts, reference, spec):
    power,cov,scale = parts
    x = combine_features(power,cov,spec["mode"])
    p = 1+transform(x,spec)@spec["weights"]+spec["bias"]
    mean_fitted = p.mean(1,keepdims=True)*scale[:,None]
    mean_reference = reference.mean(1,keepdims=True)
    trained_shape = (p-p.mean(1,keepdims=True))*scale[:,None]
    ref_shape = reference-mean_reference
    center = mean_reference+spec["level_mix"]*(mean_fitted-mean_reference)
    shape = (1-spec["shape_mix"])*ref_shape+spec["shape_mix"]*spec["shape_gain"]*trained_shape
    # Complete absence of the requested covariate falls back exactly to the base curve.
    if spec["mode"]=="gpu":
        available = np.any(cov[:,2*3::9]>0,axis=1)
    elif spec["mode"]=="all":
        available = np.any(cov.reshape(len(cov),4,3,3)[:,:,2,:]>0,axis=(1,2))
    else:
        available = np.ones(len(cov),bool)
    return np.where(available[:,None],np.maximum(0,center+shape),reference)
