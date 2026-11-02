"""Portable JSON/HTTP backend. No dataset files are needed after export."""
from __future__ import annotations

import json
import shutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import RLock

import numpy as np
import pandas as pd

from src.data.contracts import ContractError
from src.forecasting.contracts import STEP, iso, timestamp
from src.forecasting.pipeline import load_bundle_model
from src.models.acmetrace_multivariate import last_observed
from src.standardized.data import FEATURES, POWER, inputs_for, normalize_frame, protect_output
from src.standardized.models import apply_policies, field_quality
from src.standardized.pipeline import TYPE, verify_bundle
from src.utils import PROJECT_ROOT, make_run_id, read_json, resolve_path, sha256_file, write_json


def input_schema():
    fields = {POWER: {"type": ["number", "null"], "minimum": 0, "description": "15分钟区间平均总功率，kW"}}
    fields.update({name: {"type": ["number", "null"], "minimum": 0, "maximum": 100} for name in FEATURES})
    fields.update({"timestamp": {"type": "string", "format": "date-time"},
                   "available_at": {"type": "string", "format": "date-time"}})
    fields.update({name + "__available_at": {"type": "string", "format": "date-time"} for name in (POWER, *FEATURES)})
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object",
            "required": ["issued_at", "observations"], "additionalProperties": False,
            "properties": {"schema_version": {"const": 1}, "series_id": {"type": "string", "minLength": 1},
                "issued_at": {"type": "string", "format": "date-time"},
                "horizons": {"type": "array", "minItems": 1, "uniqueItems": True,
                             "items": {"enum": ["15min", "4h", "24h", "3d"]}},
                "observations": {"type": "array", "minItems": 1, "maxItems": 10000,
                    "items": {"type": "object", "required": ["timestamp", POWER], "properties": fields,
                              "additionalProperties": True}}},
            "description": "UTC 15分钟区间起点；原始细粒度数据先通过prepare聚合；未知观测字段忽略。"}


class ForecastRuntime:
    def __init__(self, bundle):
        self.root = resolve_path(bundle)
        self.record = verify_bundle(self.root)
        self.meta = read_json(self.root / "metadata.json")
        self.config = self.record["config"]
        self.models = {}
        self.lock = RLock()

    def model(self, relative):
        if relative not in self.models:
            self.models[relative] = load_bundle_model(self.root, relative)
        return self.models[relative]

    def forecast(self, payload):
        with self.lock:
            return self._forecast(payload)

    def _forecast(self, payload):
        if not isinstance(payload, dict) or payload.get("schema_version", 1) != 1:
            raise ContractError("请求必须是schema_version=1的JSON对象。")
        allowed = {"schema_version", "issued_at", "series_id", "observations", "horizons"}
        if set(payload) - allowed:
            raise ContractError("未知请求参数：" + ", ".join(sorted(set(payload) - allowed)))
        origin = timestamp(payload["issued_at"], explicit=True)
        rows = payload.get("observations")
        if not isinstance(rows, list) or not 1 <= len(rows) <= 10000:
            raise ContractError("observations必须为1至10000行历史观测。")
        if any(not isinstance(row, dict) or "timestamp" not in row or POWER not in row for row in rows):
            raise ContractError("每行必须含timestamp和total_power_kw，缺测功率使用null。")
        if "series_id" in payload and (not isinstance(payload["series_id"], str) or not payload["series_id"].strip()):
            raise ContractError("series_id必须是非空字符串。")
        requested = payload.get("horizons", ["15min"])
        if not isinstance(requested, list) or not requested or any(not isinstance(h, str) for h in requested):
            raise ContractError("horizons必须是非空跨度名称列表。")
        if len(set(requested)) != len(requested) or set(requested) - set(self.config["horizons"]):
            raise ContractError("跨度重复或不在当前模型支持范围内。")
        frame, audit = normalize_frame(pd.DataFrame(rows), {"interval": "15min", "min_coverage": 1,
            "columns": {name: name for name in (POWER, *FEATURES)}},
            latency_minutes=self.config["protocol"].get("latency_minutes", 15))
        if (frame.index >= origin).any():
            raise ContractError("历史观测必须早于issued_at，不能输入未来观测。")
        maximum = self.record["maximum_forecast_points"]
        x = inputs_for(frame, self.meta, [origin], maximum, self.config["context_points"], self.config["protocol"].get("latency_minutes", 15))
        observed = x.past_timestamps[0][x.past_power_valid[0]]
        if origin - pd.Timestamp(observed[-1]) > pd.Timedelta(hours=2):
            raise ContractError("最近可用功率已超过2小时，请补充已完成观测。")
        insufficient = float(x.past_power_valid.mean()) < self.config["protocol"].get("min_history_fraction", .8)
        main_outputs = {}
        if insufficient:
            main = np.repeat(last_observed(x)[:, None], maximum, axis=1)
        else:
            for kind, relative in self.record["main_states"].items():
                value = np.asarray(self.model(relative).predict(x), float)
                if value.shape != (1, maximum) or not np.isfinite(value).all():
                    raise ContractError("主模型返回无效预测。")
                main_outputs[kind] = np.maximum(value, 0)
            main = sum(main_outputs[kind] * weight for kind, weight in self.record["main_weights"].items())
        qualities = field_quality(x, max_age_slots=self.config.get("auxiliary", {}).get("max_age_slots", 4))
        answers = {}
        for name in requested:
            horizon = self.config["horizons"][name]
            auxiliary = {}
            if not insufficient:
                small = inputs_for(frame, self.meta, [origin], horizon, self.config["context_points"], self.config["protocol"].get("latency_minutes", 15))
                for field, relative in self.record["auxiliary_states"][name].items():
                    if qualities[field][0] > 0:
                        value = np.asarray(self.model(relative).predict(small), float)
                        if value.shape != (1, horizon) or not np.isfinite(value).all():
                            raise ContractError("辅助模型返回无效预测。")
                        auxiliary[field] = np.maximum(value, 0)
            prediction, weights = apply_policies(main[:, :horizon], auxiliary, qualities, self.record["policies"][name])
            answers[name] = {"points": [{"lead": i + 1, "interval_start": iso(origin + i * STEP),
                "interval_end": iso(origin + (i + 1) * STEP), POWER: float(value)} for i, value in enumerate(prediction[0])],
                "effective_weights": {field: float(value[0]) for field, value in weights.items()},
                "available_auxiliary_fields": [field for field in FEATURES if field in auxiliary],
                "history_valid_fraction": float(x.past_power_valid.mean()),
                "fallback": "persistence_insufficient_power_history" if insufficient else None}
        return {"schema_version": 1, "series_id": payload.get("series_id", self.meta["domain_id"]),
                "issued_at": iso(origin), "frequency": "15min", "model_version": self.record["model_version"],
                "target": self.record["target"], "forecasts": answers,
                "input_quality": audit}


def create_server(bundle, host="127.0.0.1", port=8000):
    runtime = ForecastRuntime(bundle)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, value):
            body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                return self.reply(200, {"status": "ok", "model_version": runtime.record["model_version"]})
            if self.path == "/v1/schema":
                return self.reply(200, input_schema())
            if self.path == "/v1/model":
                return self.reply(200, {name: runtime.record[name] for name in ("model_version", "target", "input_fields", "main_weights", "policies")})
            return self.reply(404, {"error": "Unknown endpoint"})

        def do_POST(self):
            try:
                if self.path != "/v1/forecast":
                    return self.reply(404, {"error": "Unknown endpoint"})
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 8 * 1024 * 1024:
                    raise ContractError("请求大小必须在8MiB以内。")
                return self.reply(200, runtime.forecast(json.loads(self.rfile.read(size))))
            except (ContractError, ValueError, TypeError, KeyError) as exc:
                return self.reply(400, {"error": type(exc).__name__, "detail": str(exc)})
            except Exception as exc:
                return self.reply(500, {"error": type(exc).__name__, "detail": str(exc)})

    return ThreadingHTTPServer((host, int(port)), Handler)


def export_backend(bundle, output="exports/standard_backend"):
    source = resolve_path(bundle)
    record = verify_bundle(source)
    root = protect_output(output, [source / "bundle.json"]) / make_run_id()
    root.mkdir(parents=True, exist_ok=False)
    shutil.copytree(source, root / "deploy")
    for folder in ("src", "scripts"):
        for path in (PROJECT_ROOT / folder).rglob("*.py"):
            dest = root / path.relative_to(PROJECT_ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
    dependencies = ["numpy>=2,<3", "pandas>=2.2,<3", "pyarrow>=17,<25", "PyYAML>=6,<7", "lightgbm>=4.5,<5"]
    if set(record["main_states"]) & {"chronos2", "tirex2"}:
        dependencies.append("torch>=2.8,<3")
    if "chronos2" in record["main_states"]:
        dependencies += ["chronos-forecasting>=2.3,<2.4", "transformers>=4.57,<5", "accelerate>=1,<2"]
    if "tirex2" in record["main_states"]:
        dependencies.append("tirex-2==0.3.0")
    (root / "requirements-runtime.txt").write_text("\n".join(dependencies) + "\n", encoding="utf-8")
    (root / "START.md").write_text("# 标准预测后端\n\nPython 3.11/3.12，CPU推理。从本目录执行：\n\n"
        "```sh\npython -m pip install -r requirements-runtime.txt\npython -m scripts.standard_power serve --bundle deploy\n```\n\n"
        "GET /v1/schema，POST /v1/forecast。总功率必需，GPU/CPU/内存利用率可省略。\n"
        "不需要原始数据、训练集、测试集或原机器的缓存目录。\n", encoding="utf-8")
    write_json(root / "package.json", {"experiment_type": TYPE, "contains_training_or_test_data": False,
        "files": {str(p.relative_to(root)).replace("\\", "/"): sha256_file(p) for p in root.rglob("*") if p.is_file()}})
    verify_bundle(root / "deploy")
    archive = shutil.make_archive(str(root), "zip", root_dir=root)
    print(f"可独立部署后端：{root}\nZIP：{archive}")
    return root
