"""Audit legacy training statistics' availability and repair validation geometry.

Weights and historical artifacts remain unchanged. Only validation scores are
recomputed after dropping origins earlier than all fitted statistics existed.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecasting.contracts import STEP, iso, timestamp
from src.forecasting.pipeline import actual_matrix, load_bundle_model, plan, window
from src.utils import config_digest, read_json, resolve_path, write_json


def audit(runs):
    foundation_cache = {}
    for run in runs:
        root=resolve_path(run); record=read_json(root/"deploy/bundle.json"); config=record["config"]
        frame=pd.read_parquet(resolve_path(read_json(root/"manifest.json")["data_cache"])/"frame.parquet")
        meta=read_json(root/"deploy/metadata.json")
        cut=timestamp(config["protocol"]["train_end"])
        legacy=frame.power_kw.loc[frame.index<cut]
        availability=legacy.index[-1]+STEP+pd.Timedelta(config["protocol"]["latency_minutes"],unit="min")
        candidate=pd.read_csv(root/"validation_selection.csv")
        candidate=candidate[candidate.status=="frozen_candidate"]
        rows=[]; decisions=[]
        for h,steps in config["horizons"].items():
            origins,_=plan(config,frame,"validation",steps,max(config["contexts"]))
            y,mask,_=actual_matrix(frame,origins,steps)
            valid=mask&(np.abs(y)>record["mape_threshold_kw"])
            n=int(valid.sum()); removed=origins<availability
            if not removed.any():continue
            first_y=y[removed]; first_valid=valid[removed]
            n_removed=int(first_valid.sum())
            for row in candidate[candidate.horizon==h].itertuples():
                relative="models/"+row.model+".json"; state=read_json(root/"deploy"/relative)
                kind=state["kind"]
                if kind in ("chronos2","tirex2","timesfm"):
                    prefix=state["checkpoint"].rstrip("/")+"/"
                    weights={Path(k).name:v for k,v in record["files"].items() if k.startswith(prefix)}
                    key=config_digest({"weights":weights,"kind":kind,"features":state["features"],"max_horizon":state["max_horizon"],"context":state["context_points"]})
                    if key not in foundation_cache:foundation_cache[key]=load_bundle_model(root/"deploy",relative)
                    model=foundation_cache[key]; context=state["context_points"]
                else:
                    model=load_bundle_model(root/"deploy",relative)
                    context=max(state["params"]["lags"]+state["params"]["rolling"]) if "params" in state else 96
                inputs=window(config,frame,meta,origins[removed],steps,context)
                pred=np.maximum(model.predict(inputs),0)
                contribution=float((np.abs((first_y-pred)[first_valid]/first_y[first_valid])*100).sum())
                corrected=(float(row.validation_MAPE)*n-contribution)/(n-n_removed)
                rows.append({"horizon":h,"model":row.model,"original_validation_MAPE":float(row.validation_MAPE),
                    "causal_validation_MAPE":corrected,"removed_origins":int(removed.sum()),"removed_points":n_removed,
                    "causal_validation_start":iso(availability)})
            group=[r for r in rows if r["horizon"]==h]
            best=min(group,key=lambda r:r["causal_validation_MAPE"])["model"]
            recorded=record["selected"][h]["model_id"]
            decisions.append({"horizon":h,"recorded_selected":recorded,"causal_selected":best,"selection_unchanged":best==recorded})
        result={"legacy_statistics_available_at":iso(availability),"recorded_train_end":iso(cut),
            "test_origins_after_statistics_available":timestamp(config["protocol"]["validation_end"])>=availability,
            "all_family_choices_unchanged_after_removing_early_validation":all(d["selection_unchanged"] for d in decisions),
            "decisions":decisions,"model_weights_and_test_predictions_modified":False,
            "future_code_fixed_to_clip_statistics_at_availability":True,
            "scope":"family selection audit; original raw validation scores retained, report causal scores separately"}
        destination=root/"training_boundary_audit"
        destination.mkdir(exist_ok=False)
        pd.DataFrame(rows).to_csv(destination/"causal_validation_scores.csv",index=False)
        write_json(destination/"audit.json",result)
        print(root.name,result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--runs",nargs="+",required=True)
    audit(p.parse_args().runs)
