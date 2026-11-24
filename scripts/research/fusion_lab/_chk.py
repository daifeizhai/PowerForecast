import json, numpy as np, pandas as pd, sys
from pathlib import Path
sys.path.insert(0,'scripts/research/fusion_lab'); sys.path.insert(0,'scripts/research')
import panel_tools as pt, level_utils as LU
stage=json.load(open('results/research/level_lab/stage2_dev.json',encoding='utf-8'))
frame=pt.load_power_frame()
ests={'last7':{'est':'last','days':7.0,'weekday_mix':False},'trend_d05':{'est':'trend','damp':0.5,'weekday_mix':False},'median7':{'est':'median','days':7,'weekday_mix':False}}
for w in ['dev_w1','dev_w2','dev_w3']:
    panel=pt.load_panel(w,'24h')
    eq=panel.member('hdsf_equal_weights')
    hists=[pt.history_window(frame,pd.Timestamp(o,tz='UTC'))['total_power_kw'].to_numpy(float) for o in panel.origins]
    for est,params in ests.items():
        lev=np.array([LU.estimate_level(h,panel.steps,params,future_dow=LU.horizon_dow(o,panel.steps)) for h,o in zip(hists,panel.origins)])
        for g in (0.25,0.5):
            mine=panel.mape(LU.apply_level(eq,lev,g))
            theirs=stage['windows'][w]['horizons']['24h']['corrected'][est]['hdsf_equal_weights'][str(g)]
            print(w,est,g,round(mine,4),round(theirs,4),'diff',round(mine-theirs,4))
