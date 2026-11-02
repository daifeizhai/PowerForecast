"""JSON/HTTP rolling forecasts and revision-aware SQLite telemetry history."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import RLock

import numpy as np
import pandas as pd

from src.data.contracts import ContractError
from src.forecasting.contracts import STEP, build_inputs, iso, request_history, timestamp
from src.forecasting.pipeline import load_bundle_model, verify_bundle
from src.models.acmetrace_multivariate import last_observed
from src.utils import read_json, resolve_path


def input_schema(registry, node_panel=None):
    schema = {"$schema": "https://json-schema.org/draft/2020-12/schema", "title": "PowerForecastRequestV1",
        "type": "object", "required": ["schema_version", "series_id", "issued_at", "observations"],
        "properties": {"schema_version": {"const": 1}, "series_id": {"type": "string", "minLength": 1},
            "issued_at": {"type": "string", "format": "date-time", "description": "UTC/explicit offset; first predicted interval start"},
            "horizons": {"type": "array", "items": {"enum": ["15min", "4h", "24h", "3d"]}},
            "target": {"type": "object", "properties": {"unit": {"const": "kW"}, "scope": {"type": "string"}}},
            "observations": {"type": "array", "minItems": 1, "maxItems": 10000,
                "items": {"type": "object", "required": ["timestamp", "power_kw"],
                    "properties": {"timestamp": {"type": "string", "format": "date-time"},
                                   "available_at": {"type": "string", "format": "date-time"},
                                   "power_kw": {"type": ["number", "null"], "minimum": 0},
                                   "features": {"type": "object", "description": "Optional runtime telemetry; null means missing",
                                                "properties": {n: {"type": ["number", "null"], "description": str(spec)} for n, spec in registry.items()}},
                                   "feature_available_at": {"type": "object", "additionalProperties": {"type": "string", "format": "date-time"}}}}}},
        "interval_contract": "timestamp labels [timestamp,timestamp+15min); usable after completion and availability",
        "feature_registry": registry}
    if node_panel:
        from src.forecasting.node_inputs import fields
        schema["node_input_contract"] = {"nodes": node_panel["nodes"], "fields": fields(node_panel),
            "minute_interval": 1, "unit": "native source units, unverified; node_power_observations are inferred kW",
            "node_observations": "[{timestamp, available_at?, nodes: {node_id: {metric__channel: value|null}}}]",
            "node_power_observations": "[{timestamp (15min start), available_at?, node_id, power_kw}]"}
        schema["properties"].update(node_observations={"type": "array", "maxItems": 1440}, node_power_observations={"type": "array", "maxItems": 10000})
    return schema


class ForecastRuntime:
    def __init__(self, bundle):
        self.root = resolve_path(bundle); self.record = verify_bundle(self.root)
        self.metadata = read_json(self.root/"metadata.json")
        self.models = {}; self.lock = RLock()

    def model(self, entry):
        if entry["state"] not in self.models:
            self.models[entry["state"]] = load_bundle_model(self.root, entry["state"])
        return self.models[entry["state"]]

    def forecast(self, payload):
        with self.lock:
            return self._forecast(payload)

    def _forecast(self, payload):
        if not isinstance(payload.get("series_id"), str) or not payload["series_id"].strip():
            raise ContractError("series_id must be a nonempty string")
        for name, expected in (("unit", "kW"), ("scope", self.record["target"]["target_scope"])):
            if name in payload.get("target", {}) and payload["target"][name] != expected:
                raise ContractError(f"Request target {name} differs from model target")
        frame, origin, ignored = request_history(payload, self.record["feature_registry"])
        requested = payload.get("horizons", ["15min"])
        if not requested or len(set(requested)) != len(requested) or set(requested)-set(self.record["horizons"]):
            raise ContractError("Unsupported/duplicate forecast horizon")
        warnings = []
        if ignored: warnings.append("Unregistered fields ignored: " + ", ".join(ignored))
        answers, full_foundation = {}, {}
        for horizon in requested:
            h = self.record["horizons"][horizon]
            entry = self.record["selected"][horizon]
            features = list(self.record["feature_registry"])
            inputs = build_inputs(frame, [origin], h, entry["context"], features,
                                  self.record["latency_minutes"], self.metadata)
            trained = self.metadata.get("model_features", features)
            indices = [features.index(n) for n in trained if n in features]
            usable_cov = int(np.isfinite(inputs.past_covariates[..., indices]).sum()) if indices else 0
            needs_nodes = entry["kind"] == "node_tcn"
            has_nodes = bool(payload.get("node_observations"))
            degraded = (usable_cov == 0 and not (needs_nodes and has_nodes)) or (needs_nodes and not has_nodes)
            insufficient = float(inputs.past_power_valid.mean()) < 0.8
            if degraded or insufficient:
                entry = self.record["emergency_fallback"][horizon] if insufficient else self.record["fallback"][horizon]
                inputs = build_inputs(frame, [origin], h, entry["context"], features,
                                      self.record["latency_minutes"], self.metadata)
            stamps = inputs.past_timestamps[0][inputs.past_power_valid[0]]
            age = int((origin.value-pd.Timestamp(stamps[-1]).value)//STEP.value)
            if age > 8: raise ContractError("Last available power is more than two hours stale")
            model = self.model(entry)
            last = float(last_observed(inputs)[0])
            lo, hi = self.record["power_training_range"]
            shifted = last < lo*.5 or last > hi*2
            if shifted and not insufficient:
                entry = self.record["fallback"][horizon]
                inputs = build_inputs(frame, [origin], h, entry["context"], features,
                                      self.record["latency_minutes"], self.metadata)
                model = self.model(entry)
            if model.kind == "node_tcn":
                from src.forecasting.node_inputs import attach_request
                inputs = attach_request(inputs, payload, self.metadata["node_panel"], self.record["latency_minutes"], model.params["fast_context"])
            if model.kind in ("chronos2", "tirex2", "timesfm"):
                from src.forecasting.models import foundation_forecast_identity
                maximum, key = foundation_forecast_identity(model, h, entry["context"])
                if key not in full_foundation:
                    whole = build_inputs(frame, [origin], maximum, entry["context"], features,
                                         self.record["latency_minutes"], self.metadata)
                    full_foundation[key] = model.predict(whole)[0]
                prediction = full_foundation[key][:h]
            else:
                prediction = model.predict(inputs)[0]
            prediction = np.maximum(prediction, 0.0)
            if not np.isfinite(prediction).all(): raise ContractError("Model produced nonfinite power")
            risk = model.risk(inputs)[0] if model.kind == "jump_expert" else None
            risk_entry = self.record.get("change_risk", {}).get(horizon)
            if risk is None and risk_entry:
                risk_inputs = build_inputs(frame, [origin], h, risk_entry["context"], features,
                                           self.record["latency_minutes"], self.metadata)
                risk = self.model(risk_entry).risk(risk_inputs)[0]
            points = []
            q05, q95 = entry["residual_q05"], entry["residual_q95"]
            for lead, value in enumerate(prediction):
                start = origin + lead*STEP
                lower = min(float(value), max(0.0, float(value)+q05))
                upper = max(float(value), float(value)+q95)
                point = {"lead": lead+1, "interval_start": iso(start), "interval_end": iso(start+STEP),
                         "power_kw": float(value), "lower_kw": lower, "upper_kw": upper}
                if risk is not None: point["change_risk_score"] = float(risk[lead])
                points.append(point)
            if shifted: warnings.append("Power level differs substantially from training; cross-domain accuracy unverified")
            if degraded: warnings.append("Runtime telemetry unavailable: explicit historical-power fallback used")
            if needs_nodes and not has_nodes: warnings.append("Minute node telemetry required by primary model is absent: historical-power fallback used")
            if insufficient: warnings.append("Insufficient history coverage: persistence fallback used")
            answers[horizon] = {"model_id": entry["model_id"], "model_kind": entry["kind"], "points": points,
                "data_quality": {"history_valid_fraction": float(inputs.past_power_valid.mean()),
                                 "last_available_power_timestamp": iso(stamps[-1]), "age_slots": age,
                                 "degraded": degraded, "domain_shift_flag": shifted,
                                 "insufficient_for_primary": insufficient},
                "uncertainty_method": "validation_residual_quantiles; empirical, not a guaranteed coverage interval",
                "calibration_points": entry["calibration_n"]}
        return {"schema_version": 1, "series_id": payload["series_id"], "issued_at": iso(origin),
                "frequency": "15min", "model_version": self.record["model_version"],
                "target": self.record["target"], "forecasts": answers, "warnings": sorted(set(warnings))}


class ObservationStore:
    """Append revisions; replay sees only revisions already available at its origin."""
    def __init__(self, database):
        self.path = resolve_path(database); self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as c:
            c.execute("CREATE TABLE IF NOT EXISTS observations (series_id TEXT NOT NULL, stamp TEXT NOT NULL, available TEXT NOT NULL, payload TEXT NOT NULL, digest TEXT NOT NULL, PRIMARY KEY(series_id,stamp,available))")
            c.execute("CREATE INDEX IF NOT EXISTS by_series_time ON observations(series_id, stamp, available)")

    def append(self, payload, registry):
        series = payload.get("series_id")
        if not isinstance(series, str) or not series.strip(): raise ContractError("series_id required")
        if not isinstance(payload.get("observations"), list) or not payload["observations"]: raise ContractError("observations required")
        received = timestamp(payload.get("received_at", pd.Timestamp.now(tz="UTC")), explicit=True, grid=False)
        rows = []
        for observation in payload["observations"]:
            row = dict(observation)
            stamp = timestamp(row["timestamp"], explicit=True)
            available = timestamp(row.get("available_at", max(stamp+STEP, received)), explicit="available_at" in row, grid=False)
            if stamp+STEP > received or available > received:
                raise ContractError("Ingestion may contain only completed observations already received")
            row["available_at"] = iso(available)
            # Validate value ranges/offsets using a strictly later validation origin.
            validation_origin = max(stamp+STEP, available.ceil("15min")) + STEP
            request_history({"issued_at": iso(validation_origin), "observations": [row]}, registry)
            text = json.dumps(row, sort_keys=True, allow_nan=False)
            rows.append((series, iso(stamp), iso(available), text, hashlib.sha256(text.encode()).hexdigest()))
        with sqlite3.connect(self.path) as c:
            for series, stamp, available, text, digest in rows:
                prior = c.execute("SELECT digest FROM observations WHERE series_id=? AND stamp=? AND available=?", (series, stamp, available)).fetchone()
                if prior and prior[0] != digest: raise ContractError("Conflicting revision at the same available_at; use the actual new revision time")
                c.execute("INSERT OR IGNORE INTO observations VALUES(?,?,?,?,?)", (series, stamp, available, text, digest))
        return len(rows)

    def history(self, series, origin, max_slots=2048):
        t = timestamp(origin, explicit=True)
        earliest = t-max_slots*STEP
        with sqlite3.connect(self.path) as c:
            rows = c.execute("SELECT stamp,available,payload FROM observations WHERE series_id=? AND stamp>=? AND stamp<? AND available<=? ORDER BY stamp,available", (series, iso(earliest), iso(t), iso(t))).fetchall()
        latest = {}
        for stamp, _, text in rows: latest[stamp] = json.loads(text)
        return list(latest.values())


def create_server(bundle, host="127.0.0.1", port=8000, database="results/service/history.sqlite3"):
    from src.forecasting.data import validate_output
    runtime = ForecastRuntime(bundle)
    database = validate_output(runtime.record.get("config", {}), database)
    if runtime.root == database or runtime.root in database.parents:
        raise ContractError("Observation database must stay outside the immutable model bundle")
    store = ObservationStore(database)
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, data):
            body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(code); self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        def do_GET(self):
            if self.path == "/health": return self.reply(200, {"status": "ok", "model_version": runtime.record["model_version"]})
            if self.path == "/v1/schema": return self.reply(200, input_schema(runtime.record["feature_registry"], runtime.metadata.get("node_panel")))
            if self.path == "/v1/model": return self.reply(200, {k: runtime.record[k] for k in ("model_version", "selected", "target", "feature_registry", "horizons")})
            return self.reply(404, {"error": "Unknown endpoint"})
        def do_POST(self):
            try:
                size = int(self.headers.get("Content-Length", "0"))
                default_limit = 64*1024*1024 if runtime.metadata.get("node_panel") else 8*1024*1024
                limit = runtime.record.get("config", {}).get("service", {}).get("max_request_bytes", default_limit)
                if not 0 < size <= limit: raise ContractError("Invalid request body size")
                payload = json.loads(self.rfile.read(size))
                if self.path == "/v1/forecast": return self.reply(200, runtime.forecast(payload))
                if self.path == "/v1/observations":
                    accepted = store.append(payload, runtime.record["feature_registry"])
                    result = {"accepted": accepted}
                    if payload.get("predict", True):
                        issued_at = payload.get("issued_at", iso(pd.Timestamp.now(tz="UTC").ceil("15min")))
                        request = {"schema_version": 1, "series_id": payload["series_id"], "issued_at": issued_at,
                                   "horizons": payload.get("horizons", ["15min"]),
                                   "observations": store.history(payload["series_id"], issued_at)}
                        for name in ("node_observations", "node_power_observations"):
                            if name in payload: request[name] = payload[name]
                        result["forecast"] = runtime.forecast(request)
                    return self.reply(200, result)
                if self.path == "/v1/forecast/latest":
                    request = {**payload, "schema_version": 1, "observations": store.history(payload["series_id"], payload["issued_at"])}
                    return self.reply(200, runtime.forecast(request))
                return self.reply(404, {"error": "Unknown endpoint"})
            except (ContractError, ValueError, TypeError, KeyError) as exc:
                return self.reply(400, {"error": type(exc).__name__, "detail": str(exc)})
            except Exception as exc:
                return self.reply(500, {"error": type(exc).__name__, "detail": str(exc)})
    return ThreadingHTTPServer((host, int(port)), Handler)


def serve(bundle, host="127.0.0.1", port=8000, database="results/service/history.sqlite3"):
    server = create_server(bundle, host, port, database)
    print(f"PowerForecast listening at http://{host}:{server.server_port}", flush=True)
    server.serve_forever()
