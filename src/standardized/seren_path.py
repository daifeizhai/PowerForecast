"""Shared Seren trajectory and calibration used by replay and deployment."""
from __future__ import annotations

import numpy as np


def _mean(values, width):
    half=width//2
    padded=np.pad(values,((0,0),(half,half)),mode='edge')
    sums=np.cumsum(np.pad(padded,((0,0),(1,0))),axis=1)
    return (sums[:,width:]-sums[:,:-width])/width


def coordinate(reference, short, last, spec):
    path=reference['3d'].copy()
    path+=(short-path)*spec['short_wave_weight']
    for key,n,fade in (('24h',96,spec['fade_24']),('4h',16,spec['fade_4'])):
        taper=np.ones(n)
        taper[-fade:]=.5*(1+np.cos(np.linspace(0,np.pi,fade+1)[1:]))
        path[:,:n]+=taper*(reference[key]-path[:,:n])
    if spec['anchor_slots']:
        anchor=np.exp(-np.arange(288)/spec['anchor_slots'])
        path+=(last-path)*anchor
    return np.maximum(path,0.)


def calibrate(path, short, mid_gain, fine_weight):
    """Amplify the predicted mid-scale motion and borrow short-model residuals."""
    if mid_gain==1. and fine_weight==0.:
        return path.copy()
    mid=_mean(path,9)-_mean(path,41)
    fine=short-_mean(short,9)
    fade=1.-np.exp(-np.arange(288)/4.)
    return np.maximum(0.,path+fade*((mid_gain-1.)*mid+fine_weight*fine))


def _short_component(shape, width):
    values = shape["3d"] - _mean(shape["3d"], width)
    for name, count, fade in (("24h", 96, 24), ("4h", 16, 5)):
        taper = np.ones(count)
        taper[-fade:] = .5 * (1 + np.cos(np.linspace(0, np.pi, fade + 1)[1:]))
        component = shape[name] - _mean(shape[name], width)
        values[:, :count] += taper * (component - values[:, :count])
    return values


def fitted_wave(path, shape, observed_history, weights):
    """Apply only the four coefficients fitted against observed Seren trajectories."""
    rapid = _short_component(shape, 9)
    mid = _short_component(shape, 33) - rapid
    base = path - _mean(path, 9)
    period = np.tile(np.minimum(np.arange(96) - 96, -2), 3)
    lag = observed_history[:, period]
    lag = np.where(np.isfinite(lag), lag, _mean(path, 33))
    seasonal = lag - _mean(lag, 17)
    fade = 1. - np.exp(-np.arange(288) / 3.)
    terms = np.stack((rapid, mid, base, seasonal), axis=-1) * fade[None, :, None]
    return np.maximum(0., path + terms @ np.asarray(weights))
