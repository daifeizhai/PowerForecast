"""Real-data CPU-smoke inference QA; never promote the smoke model to research."""
import argparse
import json
import shutil
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecasting.contracts import STEP, build_inputs, iso
from src.forecasting.node_inputs import attach_panel, fields, mapped
from src.forecasting.pipeline import load_bundle_model
from src.forecasting.service import create_server
from src.utils import read_json, resolve_path, sha256_file, write_json


def audit(run, smoke):
    run, smoke = resolve_path(run), resolve_path(smoke)
    output = run/"node_cpu_smoke_service_audit"; output.mkdir(exist_ok=False)
    record = read_json(run/"deploy/bundle.json"); srecord = read_json(smoke/"deploy/bundle.json")
    if not srecord.get("cpu_smoke_only"): raise ValueError("This QA command expects a clearly marked smoke model")
    metadata = read_json(run/"deploy/metadata.json")
    frame = pd.read_parquet(resolve_path(read_json(run/"manifest.json")["data_cache"])/"frame.parquet")
    entry = srecord["selected"]["15min"]
    model = load_bundle_model(smoke/"deploy", entry["state"])
    origin = pd.Timestamp(record["training_cutoff"]).tz_convert("UTC").tz_localize(None)+pd.Timedelta(days=1)
    latency = record["latency_minutes"]; panel = metadata["node_panel"]
    inputs = build_inputs(frame, [origin], 1, entry["context"], model.params["features"], latency, metadata)
    inputs = attach_panel(inputs, panel, latency, model.params["fast_context"])
    expected = float(np.maximum(model.predict(inputs)[0, 0], 0))
    observed = frame.loc[(frame.index>=origin-entry["context"]*STEP)&(frame.index+STEP+pd.Timedelta(latency,unit="min")<=origin)]
    rows = [{"timestamp":iso(t), "available_at":iso(t+STEP+pd.Timedelta(latency,unit="min")),
        "power_kw":float(r.power_kw) if np.isfinite(r.power_kw) else None,
        "features": {f:float(r[f]) if np.isfinite(r[f]) else None for f in model.params["features"]}} for t,r in observed.iterrows()]
    n = inputs.metadata["node_history"]
    minute_times = pd.date_range(origin-pd.Timedelta(latency+model.params["fast_context"],unit="min"), periods=model.params["fast_context"], freq="min")
    native = [{"timestamp":iso(t), "nodes":{node:{f:float(v) if np.isfinite(v) else None for f,v in zip(fields(panel), n["values"][0,i,j])} for j,node in enumerate(panel["nodes"])}} for i,t in enumerate(minute_times)]
    power = mapped(str(resolve_path(panel["cache_root"])/panel["power_file"]))
    power_rows = []
    for j,node in enumerate(panel["nodes"]):
        indices = ((inputs.past_timestamps[0].astype("datetime64[ns]").astype("int64")-panel["start_ns"])//900_000_000_000).astype(int)
        valid = (indices>=0)&(indices<len(power))
        values = np.where(valid, power[np.clip(indices,0,len(power)-1),j], np.nan)
        valid &= np.isfinite(values)&(inputs.past_timestamps[0].astype("datetime64[ns]").astype("int64")+900_000_000_000+latency*60_000_000_000<=origin.value)
        if valid.any():
            k=np.flatnonzero(valid)[-1]
            power_rows.append({"timestamp":iso(inputs.past_timestamps[0,k]), "node_id":node, "power_kw":float(values[k])})
    request = {"schema_version":1,"series_id":"seren_node_cpu_QA","issued_at":iso(origin),"horizons":["15min"],
        "observations":rows,"node_observations":native,"node_power_observations":power_rows}
    body = json.dumps(request,allow_nan=False).encode()
    write_json(output/"request.json", request)
    bundle=output/"deploy"; shutil.copytree(run/"deploy",bundle)
    state_path=bundle/"models/node_cpu_smoke.json"
    shutil.copyfile(smoke/"deploy"/entry["state"],state_path)
    record.update(horizons={"15min":1},selected={"15min":{**entry,"state":"models/node_cpu_smoke.json"}},
        model_version="CPU_SMOKE_INFERENCE_QA_ONLY",cpu_smoke_only=True,purpose="inference_QA_not_model_selection")
    for key in ("fallback","emergency_fallback","change_risk"): record[key]={"15min":record[key]["15min"]}
    record["files"]={str(p.relative_to(bundle)).replace("\\","/"):sha256_file(p) for p in bundle.rglob("*") if p.is_file() and p.name!="bundle.json"}
    write_json(bundle/"bundle.json",record)
    server=create_server(bundle,port=0,database=output/"history.sqlite3")
    thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
    url=f"http://127.0.0.1:{server.server_port}"
    def post(path,payload):
        req=urllib.request.Request(url+path,data=json.dumps(payload,allow_nan=False).encode(),headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=300) as r:return json.load(r)
    try:
        started=time.perf_counter(); result=post("/v1/forecast",request); elapsed=time.perf_counter()-started
        point=result["forecasts"]["15min"]
        if point["model_kind"]!="node_tcn":raise AssertionError("Node request silently fell back")
        difference=abs(point["points"][0]["power_kw"]-expected)
        if difference>1e-4:raise AssertionError(f"Node HTTP differs from replay: {difference}")
        ingested=post("/v1/observations",{**request,"received_at":iso(origin)})
        if ingested["forecast"]["forecasts"]["15min"]["points"]!=point["points"]:raise AssertionError("Node context lost during auto-ingestion")
        fallback=post("/v1/forecast",{k:v for k,v in request.items() if k!="node_observations"})
        if fallback["forecasts"]["15min"]["model_kind"]=="node_tcn":raise AssertionError("Missing node context has no fallback")
        write_json(output/"response.json",result)
        a={"cpu_smoke_only":True,"not_a_formal_accuracy_test":True,"request_bytes":len(body),"native_nodes":len(panel["nodes"]),
            "minute_fields":panel["feature_count"],"HTTP_replay_difference_kw":difference,"request_seconds_cold":elapsed,
            "auto_ingestion_preserves_node_context":True,"missing_node_context_falls_back":True}
        write_json(output/"audit.json",a); print(a)
    finally:server.shutdown();server.server_close();thread.join(timeout=5)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run",required=True);p.add_argument("--smoke",required=True)
    a=p.parse_args();audit(a.run,a.smoke)
