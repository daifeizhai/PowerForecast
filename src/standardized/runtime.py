"""Portable JSON/HTTP backend. No dataset files are needed after export."""
from __future__ import annotations

import json
import shutil
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import RLock
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pandas as pd

from src.data.contracts import ContractError
from src.prediction import HORIZONS, PowerForecaster
from src.standardized.bundle import TYPE, verify_bundle
from src.standardized.csv_input import MAX_OBSERVATIONS, analyze_csv, read_csv_history, rolling_replay
from src.standardized.data import FEATURES, POWER, normalize_frame, protect_output, validate_target_metadata
from src.standardized.hybrid import HybridPowerForecaster
from src.standardized.model_bridge import model_input
from src.standardized.time_grid import STEP, iso, timestamp
from src.standardized.waveform_paths import path_ensemble, representative_scenarios
from src.utils import PROJECT_ROOT, make_run_id, read_json, resolve_path, sha256_file, write_json

WEB_ROOT = Path(__file__).resolve().with_name("web")
SEREN_DEMO = PROJECT_ROOT / "data/processed/网页测试/Seren_集群IT_预测演示.csv"
WEB_ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/assets/powerforecast.css": ("powerforecast.css", "text/css; charset=utf-8"),
    "/assets/powerforecast.js": ("powerforecast.js", "text/javascript; charset=utf-8"),
    "/assets/model-package-sample.zip": ("model-package-sample.zip", "application/zip"),
}
MAX_REQUEST_BYTES = 8 * 1024 * 1024
RUNTIME_FILES = (
    "scripts/__init__.py",
    "scripts/standard_power.py",
    "src/__init__.py",
    "src/utils.py",
    "src/data/__init__.py",
    "src/data/contracts.py",
    "src/data/loaders.py",
    "src/standardized/__init__.py",
    "src/standardized/bundle.py",
    "src/standardized/csv_input.py",
    "src/standardized/data.py",
    "src/standardized/hybrid.py",
    "src/standardized/seren_path.py",
    "src/standardized/model_bridge.py",
    "src/standardized/runtime.py",
    "src/standardized/time_grid.py",
    "src/standardized/waveform_paths.py",
)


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
                             "items": {"enum": list(HORIZONS)}},
                "observations": {"type": "array", "minItems": 1, "maxItems": MAX_OBSERVATIONS,
                    "items": {"type": "object", "required": ["timestamp", POWER], "properties": fields,
                              "additionalProperties": True}}},
            "description": "UTC 15分钟区间起点；原始细粒度数据先通过prepare聚合；未知观测字段忽略。"}


class ForecastRuntime:
    def __init__(self, bundle):
        self.root = resolve_path(bundle)
        self.record = verify_bundle(self.root)
        self.meta = read_json(self.root / "metadata.json")
        validate_target_metadata(self.meta["label"])
        self.config = self.record["config"]
        if self.record.get("hybrid"):
            self.predictor = HybridPowerForecaster.load(self.record["hybrid"])
        else:
            self.predictor = PowerForecaster.load(self.root / self.record["method_path"] if self.record["schema_version"] == 2 else self.root)
        self.lock = RLock()

    def close(self):
        self.predictor.close()

    def forecast(self, payload):
        with self.lock:
            return self._forecast(payload)

    def forecast_csv(self, contents, *, include_components=False, rolling=False, live=False, after_observed=None):
        if (live or after_observed is not None) and not rolling:
            raise ContractError("实时更新仅用于滚动预测。")
        if after_observed is not None and not live:
            raise ContractError("观测更新条件仅用于实时预测。")
        now = pd.Timestamp.now(tz="UTC").tz_localize(None) if live else None
        rows, origin, row_count = read_csv_history(
            contents, self.config["context_points"], self.config["protocol"].get("latency_minutes", 15),
            origin=now.ceil("15min") if live else None,
        )
        if not rows:
            raise ContractError("预测窗口内暂无可用历史。实时模式需要持续更新的近期观测。")
        with self.lock:
            result = self._predict_rows(
                rows, origin, list(self.config["horizons"]), "csv_upload", include_history=True,
                include_components=include_components, rolling=rolling, as_of=now,
                after_observed=after_observed,
            )
        result["uploaded_rows"] = row_count
        return result

    def _forecast(self, payload):
        if not isinstance(payload, dict) or payload.get("schema_version", 1) != 1:
            raise ContractError("请求必须是schema_version=1的JSON对象。")
        allowed = {"schema_version", "issued_at", "series_id", "observations", "horizons"}
        if set(payload) - allowed:
            raise ContractError("未知请求参数：" + ", ".join(sorted(set(payload) - allowed)))
        origin = timestamp(payload["issued_at"], explicit=True)
        rows = payload.get("observations")
        if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_OBSERVATIONS:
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
        return self._predict_rows(rows, origin, requested, payload.get("series_id", self.meta["domain_id"]))

    def _predict_rows(self, rows, origin, requested, series_id, *, include_history=False, include_components=False,
                      rolling=False, as_of=None, after_observed=None):
        frame, audit = normalize_frame(pd.DataFrame(rows), {"interval": "15min", "min_coverage": 1,
            "columns": {name: name for name in (POWER, *FEATURES)}},
            latency_minutes=self.config["protocol"].get("latency_minutes", 15))
        if (frame.index >= origin).any():
            raise ContractError("历史观测必须早于issued_at，不能输入未来观测。")
        if as_of is not None:
            for field in (POWER, *FEATURES):
                if field in frame:
                    frame.loc[frame[field + "__available_at"] > as_of, field] = np.nan
            if not frame[POWER].notna().any():
                raise ContractError("实时模式暂无已上报的功率。请等待新观测到达。")
        inputs = model_input(frame, [origin], self.config)
        if rolling:
            observed = frame.index[frame[POWER].notna() & (frame[POWER + "__available_at"] <= origin)]
            if not len(observed) or origin - observed[-1] > 8 * STEP:
                raise ContractError("最近可用功率超过 2 小时。请更新实测数据后再预测。")
            latest = observed[-1]
            if after_observed is not None and latest <= timestamp(after_observed, explicit=True):
                return {"unchanged": True, "latest_observed_at": iso(latest)}
        enough_history = inputs.history_valid_fraction[0] >= self.predictor.config.min_history_fraction
        output = self.predictor.predict(inputs, horizons=requested, diagnostics=include_components and bool(enough_history))
        answers = {}
        for name, forecast in output.forecasts.items():
            answers[name] = {"points": [{"lead": i + 1, "interval_start": iso(start), "interval_end": iso(pd.Timestamp(start) + STEP),
                                         POWER: float(value)} for i, (start, value) in enumerate(zip(forecast.target_timestamps[0], forecast.total_power_kw[0]))],
                "effective_weights": {field: float(value[0]) for field, value in forecast.effective_weights.items()},
                "available_auxiliary_fields": list(forecast.available_fields[0]),
                "history_valid_fraction": float(forecast.history_valid_fraction[0]), "fallback": forecast.fallback[0]}
            if include_components:
                members = self.predictor.config.main_models + ("hdsf_local",)
                if self.record.get("hybrid"):
                    members += ("seren_v3_reference", "shape_wave")
                answers[name]["components"] = {
                    member: forecast.components[member][0].tolist()
                    for member in members if member in forecast.components
                }
        result = {"schema_version": 1, "series_id": series_id,
                "issued_at": iso(origin), "frequency": "15min", "model_version": self.record["model_version"],
                "target": self.record["target"], "forecasts": answers,
                "input_quality": audit}
        if rolling:
            trained_short = self.predictor.config.main_models == ("multiscale_wave",)
            if "15min" in answers and not trained_short:
                short = answers["15min"]
                short["points"][0][POWER] = float(frame.at[latest, POWER])
                short["method"] = "latest_observation"
                short["effective_weights"] = {"latest_observation": 1.0}
                short["available_auxiliary_fields"] = []
                short["fallback"] = None
            if include_components and self.record.get("hybrid") and enough_history:
                for name, answer in answers.items():
                    last_value = float(frame.at[latest, POWER])
                    answer["components"]["persistence"] = [last_value] * len(answer["points"])
                    if name == "15min" and "seren_v3_reference" in answer["components"]:
                        answer["components"]["seren_v3_reference"] = [last_value]
            for answer in answers.values():
                if trained_short or answer["fallback"] or len(answer["points"]) < 4:
                    continue
                point = np.array([row[POWER] for row in answer["points"]])
                wave = path_ensemble(inputs.past_total_power_kw[0], point)
                if wave is not None:
                    samples, _, ages = wave
                    samples = point + .65 * (samples - point)
                    answer["waveform_scenarios"] = representative_scenarios(samples, ages)
            result["rolling"] = {
                "mode": "live" if as_of is not None else "file_replay",
                "as_of": iso(as_of) if as_of is not None else iso(origin),
                "latest_observed_at": iso(latest),
                "history": rolling_replay(frame, inputs.history_timestamps[0]),
            }
        if include_history:
            result["history"] = [
                {"interval_start": iso(moment), POWER: float(value) if np.isfinite(value) else None}
                for moment, value in zip(inputs.history_timestamps[0], inputs.past_total_power_kw[0])
            ]
        return result


class ModelCatalog:
    """List configured local deploy directories and keep one predictor in memory."""

    def __init__(self, bundle, roots, *, expected_default_version=None):
        self.default_path = resolve_path(bundle)
        self.roots = tuple(dict.fromkeys(resolve_path(root) for root in roots))
        self.lock = RLock()
        self.active = None
        if expected_default_version and not (self.default_path / "bundle.json").is_file():
            self.default = {
                "id": "default", "model_version": expected_default_version, "available": False,
                "dataset_id": None, "target": {}, "horizons": list(HORIZONS), "members": [],
            }
        else:
            self.active = ForecastRuntime(self.default_path)
            if expected_default_version and self.active.record["model_version"] != expected_default_version:
                self.active.close()
                raise ContractError(f"默认模型版本不符，应为 {expected_default_version}。")
            self.default = self._summary("default", self.active.record, self.active.meta)

    @staticmethod
    def _summary(key, record, meta):
        models = list(record.get("main_models", ()))
        if record.get("main_fusion") in ("hdsf", "hdsf_equal"):
            models.append("hdsf_local")
        if record.get("hybrid"):
            base_members = record["config"].get("main", {}).get("models", ())
            models = ["seren_v3_reference", *base_members, "hdsf_local", "shape_wave", "persistence"]
        return {
            "id": key, "model_version": record["model_version"],
            "dataset_id": meta.get("dataset_id") or meta.get("domain_id"),
            "target": record["target"], "horizons": list(record["config"]["horizons"]),
            "members": models, "available": True,
        }

    def entries(self):
        paths = {"default": (self.default_path, self.default)}
        seen = {self.default_path}
        for index, root in enumerate(self.roots):
            if not root.is_dir():
                continue
            for child in sorted(root.iterdir()):
                if not child.is_dir() or child.name.startswith("."):
                    continue
                bundle = (child / "deploy").resolve()
                if bundle in seen or root not in bundle.parents or not (bundle / "bundle.json").is_file():
                    continue
                try:
                    manifest = child / "manifest.json"
                    if manifest.is_file() and read_json(manifest).get("status") != "completed":
                        continue
                    record, meta = read_json(bundle / "bundle.json"), read_json(bundle / "metadata.json")
                    if record.get("experiment_type") != TYPE or record.get("schema_version") not in (1, 2):
                        continue
                    key = f"{index}:{child.name}"
                    paths[key] = (bundle, self._summary(key, record, meta))
                    seen.add(bundle)
                except (OSError, ValueError, TypeError, AttributeError, KeyError):
                    continue
        return paths

    @contextmanager
    def use(self, key):
        with self.lock:
            if key == "default" and not self.default["available"]:
                raise ContractError(f"缺少默认冻结模型 {self.default['model_version']}。请安装原模型包后重启，或主动选择已安装的模型。")
            item = (self.default_path, self.default) if key == "default" else self.entries().get(key)
            if item is None:
                raise ContractError("所选模型包不在本机列表中，请刷新模型列表。")
            path, summary = item
            if self.active is None or self.active.root != path:
                candidate = ForecastRuntime(path)
                if self.active is not None:
                    self.active.close()
                self.active = candidate
            yield self.active, summary

    def close(self):
        with self.lock:
            if self.active is not None:
                self.active.close()


def create_server(bundle, host="127.0.0.1", port=8000, *, model_roots=(), expected_default_version=None):
    catalog = ModelCatalog(bundle, model_roots, expected_default_version=expected_default_version)

    class Handler(BaseHTTPRequestHandler):
        def send_body(self, status, body, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def reply(self, status, value):
            body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_body(status, body, "application/json; charset=utf-8")

        def do_GET(self):
            url = urlsplit(self.path)
            asset = WEB_ASSETS.get(url.path)
            if asset:
                filename, content_type = asset
                path = WEB_ROOT / filename
                if path.is_file():
                    return self.send_body(200, path.read_bytes(), content_type)
            if url.path == "/assets/seren-demo.csv" and SEREN_DEMO.is_file():
                return self.send_body(200, SEREN_DEMO.read_bytes(), "text/csv; charset=utf-8")
            if url.path == "/health":
                return self.reply(200, {"status": "ok", "model_version": catalog.default["model_version"],
                                        "default_available": catalog.default["available"]})
            if url.path == "/v1/schema":
                return self.reply(200, input_schema())
            if url.path == "/v1/models":
                return self.reply(200, {"default_id": "default", "seren_demo_available": SEREN_DEMO.is_file(),
                                        "models": [summary for _, summary in catalog.entries().values()]})
            if url.path == "/v1/model":
                key = parse_qs(url.query).get("model", ["default"])[0]
                try:
                    with catalog.use(key) as (runtime, summary):
                        details = {**summary, **{name: runtime.record[name] for name in ("input_fields", "main_weights")}}
                        details["main_fusion"] = runtime.predictor.config.main_fusion
                    return self.reply(200, details)
                except (ContractError, ValueError, OSError, KeyError, TypeError) as exc:
                    return self.reply(400, {"error": type(exc).__name__, "detail": str(exc)})
            return self.reply(404, {"error": "Unknown endpoint"})

        def do_POST(self):
            try:
                url = urlsplit(self.path)
                if url.path not in ("/v1/forecast", "/v1/forecast-csv", "/v1/analyze-csv"):
                    return self.reply(404, {"error": "Unknown endpoint"})
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_REQUEST_BYTES:
                    raise ContractError("请求大小必须在8MiB以内。")
                if url.path != "/v1/forecast":
                    if self.headers.get_content_type() != "text/csv":
                        raise ContractError("请以 text/csv 格式上传文件。")
                    contents = self.rfile.read(size)
                    if url.path == "/v1/analyze-csv":
                        return self.reply(200, analyze_csv(contents))
                    query = parse_qs(url.query)
                    key = query.get("model", ["default"])[0]
                    with catalog.use(key) as (runtime, _):
                        result = runtime.forecast_csv(
                            contents, include_components=query.get("components") == ["1"],
                            rolling=query.get("rolling") == ["1"], live=query.get("live") == ["1"],
                            after_observed=query.get("after_observed", [None])[0],
                        )
                else:
                    payload = json.loads(self.rfile.read(size))
                    with catalog.use("default") as (runtime, _):
                        result = runtime.forecast(payload)
                return self.reply(200, result)
            except (ContractError, ValueError, TypeError, KeyError, FileNotFoundError) as exc:
                return self.reply(400, {"error": type(exc).__name__, "detail": str(exc)})
            except Exception as exc:
                return self.reply(500, {"error": type(exc).__name__, "detail": str(exc)})

    class ForecastServer(ThreadingHTTPServer):
        def server_close(self):
            super().server_close()
            catalog.close()

    return ForecastServer((host, int(port)), Handler)


def export_backend(bundle, output="exports/standard_backend"):
    source = resolve_path(bundle)
    record = verify_bundle(source)
    root = protect_output(output, [source / "bundle.json"]) / make_run_id()
    root.mkdir(parents=True, exist_ok=False)
    shutil.copytree(source, root / "deploy")
    (root / "results" / "model_library").mkdir(parents=True)
    predictor_files = (PROJECT_ROOT / "src/prediction").glob("*.py")
    for source_file in [*(PROJECT_ROOT / name for name in RUNTIME_FILES), *predictor_files]:
        dest = root / source_file.relative_to(PROJECT_ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_file, dest)
    for filename, _ in WEB_ASSETS.values():
        destination = root / WEB_ROOT.relative_to(PROJECT_ROOT) / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(WEB_ROOT / filename, destination)
    model = PowerForecaster.load(source / record['method_path'] if record['schema_version'] == 2 else source)
    dependencies = ['pyarrow>=17,<25', *model.runtime_requirements()]
    model.close()
    (root / "requirements-runtime.txt").write_text("\n".join(dependencies) + "\n", encoding="utf-8")
    (root / "START.md").write_text("# 标准功率预测\n\nPython 3.11/3.12，CPU推理。从本目录执行：\n\n"
        "```sh\npython -m pip install -r requirements-runtime.txt\npython -m scripts.standard_power serve --bundle deploy\n```\n\n"
        "打开 http://127.0.0.1:8000/ 上传 CSV 并下载预测。JSON 接口为 GET /v1/schema 和 POST /v1/forecast。\n"
        "总功率必需，GPU/CPU/内存利用率可省略。\n"
        "此应用包用于网页、HTTP 和 JSON 文件预测。训练和实验命令在源码仓库运行。\n", encoding="utf-8")
    write_json(root / "package.json", {"experiment_type": TYPE, "contains_training_or_test_data": False,
        "files": {str(p.relative_to(root)).replace("\\", "/"): sha256_file(p) for p in root.rglob("*") if p.is_file()}})
    verify_bundle(root / "deploy")
    archive = shutil.make_archive(str(root), "zip", root_dir=root)
    print(f"可独立部署后端：{root}\nZIP：{archive}")
    return root
