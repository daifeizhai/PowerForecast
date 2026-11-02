"""Independently recompute MAPE and compare real HTTP inference with frozen replay."""
from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.request

import numpy as np
import pandas as pd

from src.forecasting.contracts import iso
from src.forecasting.service import create_server
from src.utils import read_json, resolve_path, write_json


def audit(run):
    root = resolve_path(run); record = read_json(root/"deploy/bundle.json")
    manifest = read_json(root/"manifest.json")
    if manifest["status"] != "completed": raise ValueError("Only audit a completed run")
    output = root/"deployment_audit"
    output.mkdir(exist_ok=False)
    data = pd.read_parquet(root/"predictions.parquet")
    metrics = pd.read_csv(root/"metrics.csv")
    differences = []
    for row in metrics.itertuples():
        group = data[(data.model == row.model)&(data.horizon == row.horizon)]
        valid = group.valid_label.to_numpy(bool) & np.isfinite(group.actual) & np.isfinite(group.predicted) & (np.abs(group.actual)>record["mape_threshold_kw"])
        independent = float(np.mean(np.abs((group.actual.to_numpy()[valid]-group.predicted.to_numpy()[valid])/group.actual.to_numpy()[valid]))*100)
        differences.append(abs(independent-row.MAPE))
    if max(differences) > 1e-10: raise AssertionError("Independent saved-prediction MAPE mismatch")
    origin = pd.Timestamp(data.origin_timestamp.min())
    frame = pd.read_parquet(resolve_path(manifest["data_cache"])/"frame.parquet")
    registry = record["feature_registry"]
    availability = frame.index+pd.Timedelta(minutes=15+record["latency_minutes"])
    history = frame.loc[(availability <= origin)&(frame.index >= origin-pd.Timedelta(days=8))]
    observations = []
    for t, row in history.iterrows():
        observations.append({"timestamp": iso(t), "available_at": iso(t+pd.Timedelta(minutes=15+record["latency_minutes"])),
            "power_kw": float(row.power_kw) if np.isfinite(row.power_kw) else None,
            "features": {name: float(row[name]) if np.isfinite(row[name]) else None for name in registry}})
    request = {"schema_version": 1, "series_id": "seren", "issued_at": iso(origin),
        "horizons": list(record["horizons"]), "observations": observations}
    write_json(output/"request.json", request)
    server = create_server(root/"deploy", port=0, database=output/"history.sqlite3")
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    def post(path, payload):
        req = urllib.request.Request(base+path, data=json.dumps(payload, allow_nan=False).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=300) as response: return json.load(response)
    try:
        with urllib.request.urlopen(base+"/health") as r: health = json.load(r)
        with urllib.request.urlopen(base+"/v1/schema") as r: write_json(output/"schema.json", json.load(r))
        started = time.perf_counter(); result = post("/v1/forecast", request)
        latency = (time.perf_counter()-started)*1000
        errors = []
        for horizon, entry in record["selected"].items():
            expected = data[(data.horizon == horizon)&(data.model == entry["model_id"])&(data.origin_timestamp == origin)].sort_values("lead")
            actual = np.array([p["power_kw"] for p in result["forecasts"][horizon]["points"]])
            errors.append(float(np.max(np.abs(actual-expected.predicted.to_numpy()))))
        if max(errors) > 1e-4: raise AssertionError(f"HTTP/offline prediction mismatch: {errors}")
        # The same payload through persistent ingestion must produce the same forecast.
        stored = post("/v1/observations", {**request, "received_at": iso(origin)})
        for horizon in record["selected"]:
            a = [p["power_kw"] for p in result["forecasts"][horizon]["points"]]
            b = [p["power_kw"] for p in stored["forecast"]["forecasts"][horizon]["points"]]
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-7)
        write_json(output/"response.json", result)
        audit_record = {"independent_MAPE_max_difference": max(differences), "groups": len(metrics),
            "HTTP_replay_max_absolute_difference_kw": max(errors), "all_horizons_request_ms_cold": latency,
            "persistent_ingestion_matches_stateless": True, "health": health}
        write_json(output/"audit.json", audit_record); print(json.dumps(audit_record, indent=2))
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=5)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--run", required=True)
    audit(parser.parse_args().run)
