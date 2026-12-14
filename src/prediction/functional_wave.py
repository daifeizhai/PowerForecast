"""Portable causal low-rank curve forecast."""
from __future__ import annotations

import numpy as np


def describe_history(history):
    values=np.asarray(history,dtype=float)
    known=np.isfinite(values)
    level=np.where(known[:,-96:],values[:,-96:],0).sum(1)/known[:,-96:].sum(1).clip(min=1)
    level=np.where(level>1e-8,level,1.)
    normalized=values/level[:,None]-1
    last=values[np.arange(len(values)),np.where(known,np.arange(values.shape[1]),0).max(1)]
    last=np.where(np.isfinite(last),last,level)
    # A causal representation at quarter-hour, hourly and four-hour scales.
    def pool(x, block):
        w=x.reshape(len(x),-1,block); flag=np.isfinite(w)
        return np.where(flag,w,0.).sum(2)/flag.sum(2).clip(min=1),flag.mean(2)
    recent, recent_cov=pool(normalized[:,-16:],1)
    hourly,hour_cov=pool(normalized[:,-128:],4)
    coarse,_=pool(normalized[:,-672:],16)
    features=np.column_stack([recent,recent_cov,hourly,hour_cov,coarse,last/level-1])
    return features,level,last


def base_curve(history,horizon,level,last):
    x=history.reshape(len(history),-1,96)
    valid=np.isfinite(x)
    profile=np.where(valid,x,0).sum(1)/valid.sum(1).clip(min=1)
    profile=np.where(valid.any(1),profile,level[:,None]); shape=profile-profile.mean(1,keepdims=True)
    steps=np.arange(horizon); decay=np.exp(-steps/20.)[None]
    return decay*last[:,None]+(1-decay)*(level[:,None]+.45*shape[:,steps%96])


def design(history, origin_ns, horizon):
    x,scale,last=describe_history(history)
    steps=origin_ns//900_000_000_000
    daily=2*np.pi*(steps%96)/96
    weekly=2*np.pi*((steps//96+3)%7)/7
    x=np.column_stack([x,np.sin(daily),np.cos(daily),np.sin(weekly),np.cos(weekly),np.ones(len(x))])
    return x,scale,base_curve(history,horizon,scale,last)


class FunctionalWaveModel:
    kind='functional_wave'

    def __init__(self,coefficient,horizon,mix):
        self.coefficient=np.asarray(coefficient,dtype=float)
        self.horizon=int(horizon); self.mix=float(mix)

    def predict(self,inputs):
        history=np.where(inputs.past_power_valid,inputs.past_power_kw,np.nan)
        origins=inputs.target_timestamps[:,0].astype('datetime64[ns]').astype(np.int64)
        return self.predict_numeric(history,origins)[:,:inputs.horizon]

    def predict_numeric(self,history,origins):
        x,scale,anchor=design(history,origins,self.horizon)
        residual=x@self.coefficient
        return np.maximum(0,anchor+self.mix*scale[:,None]*residual)

    def state_dict(self):
        return dict(kind=self.kind,coefficient=self.coefficient.tolist(),horizon=self.horizon,mix=self.mix)
