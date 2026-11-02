"""Portable NVIDIA training handoff; test labels never enter the exported pack."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.contracts import ContractError
from src.evaluation.artifacts import RunDirectory
from src.forecasting.contracts import STEP, build_inputs, timestamp
from src.forecasting.data import prepare_dataset, select_input_features, validate_output, training_identity
from src.forecasting.models import FoundationModel
from src.forecasting.pipeline import (actual_matrix, plan, predict_frame, save_state,
                                      load_bundle_model, verify_bundle)
from src.forecasting.sequence import SequenceModel
from src.models.acmetrace_multivariate import mape_score
from src.utils import PROJECT_ROOT, config_digest, make_run_id, read_json, resolve_path, sha256_file, write_json


def export_training_package(config, output_root="exports/gpu", *, reuse_package=None):
    reused = None
    if reuse_package:
        source_root = resolve_path(reuse_package)
        reused = verify_package(source_root)
        previous = read_json(source_root/"training_data/config.json")
        for name in ("train_end", "validation_end", "test_end", "latency_minutes"):
            if config["protocol"][name] != previous["protocol"][name]:
                raise ContractError("Reused data requires identical chronological cutoffs and latency")
        for name in ("min_power_coverage", "min_feature_coverage"):
            if config["data"].get(name) != previous["data"].get(name):
                raise ContractError("Reused data quality thresholds differ")
        frame = pd.read_parquet(source_root/"training_data/frame.parquet")
        meta = read_json(source_root/"training_data/metadata.json")
        if "node_panel" in meta:
            panel_root = (source_root/meta["node_panel"]["cache_root"]).resolve()
            if source_root not in panel_root.parents: raise ContractError("Reused node panel escapes source package")
            meta["node_panel"]["cache_root"] = str(panel_root)
        if config.get("foundation_training", {}).get("node_pretrain") and "node_panel" not in meta:
            raise ContractError("Reused package lacks the requested node data")
        identity = None
        output = resolve_path(output_root)
        if output == source_root or source_root in output.parents:
            raise ContractError("Never write a re-export inside the source package")
    else:
        frame, meta, identity, cache = prepare_dataset(config)
    root = validate_output(config, output_root)/make_run_id()
    if root.exists(): raise FileExistsError(root)
    root.mkdir(parents=True)
    for directory in ("src", "scripts", "gpu"):
        source = PROJECT_ROOT/directory
        for path in source.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix in (".py", ".ps1", ".sh", ".txt", ".md"):
                dest = root/path.relative_to(PROJECT_ROOT); dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)
    for name in ("pyproject.toml", "requirements.txt", "README.md", "docs/FOUNDATION_ADAPTATION.md", "configs/experiments/power_foundation_adapt.yaml"):
        (root/name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT_ROOT/name, root/name)
    (root/"training_data").mkdir()
    end = timestamp(config["protocol"]["validation_end"])
    available = frame.index + STEP + pd.Timedelta(config["protocol"]["latency_minutes"], unit="min")
    allowed = frame.loc[available <= end]
    allowed.to_parquet(root/"training_data/frame.parquet")
    safe_meta = {k: meta[k] for k in ("dataset_id", "domain_id", "site_id", "label", "feature_registry")}
    safe_meta["model_features"] = select_input_features(frame, meta, config)[0]
    if "node_panel" in meta:
        panel = dict(meta["node_panel"])
        original = resolve_path(panel["cache_root"])
        expected_panel = read_json(original/"complete.json") if reused is None else None
        for name in [m["file"] for m in panel["metrics"]]+[panel["power_file"]]:
            source = (original/name).resolve()
            if original not in source.parents: raise ContractError("Node input escapes panel directory")
            key = str(source.relative_to(source_root)).replace("\\", "/") if reused else name
            expected = reused["files"].get(key) if reused else expected_panel["files"].get(name)
            if expected is None or sha256_file(source) != expected: raise ContractError("Source node panel checksum mismatch")
        folder = root/"training_data/node_panel"; folder.mkdir()
        minute_stop = int((end.value-config["protocol"]["latency_minutes"]*60_000_000_000-panel["start_ns"])//60_000_000_000)
        for metric in panel["metrics"]:
            arr = np.load(original/metric["file"], mmap_mode="r", allow_pickle=False)
            stop = min(minute_stop, len(arr))
            dest = np.lib.format.open_memmap(folder/metric["file"], mode="w+", dtype="float32", shape=(stop, *arr.shape[1:]))
            for offset in range(0, stop, 1440): dest[offset:offset+1440] = arr[offset:min(offset+1440, stop)]
            dest.flush(); del dest
        source_power = np.load(original/panel["power_file"], mmap_mode="r", allow_pickle=False)
        np.save(folder/panel["power_file"], source_power[:len(allowed)])
        panel.update(cache_root="training_data/node_panel", minute_slots=minute_stop, slots_15min=len(allowed))
        safe_meta["node_panel"] = panel
    write_json(root/"training_data/metadata.json", safe_meta)
    write_json(root/"training_data/config.json", config)
    record = {"schema_version": 1, "contains_test_labels": False,
              "last_included_interval": str(allowed.index[-1]), "validation_label_available_by": iso_or_string(end),
              "training_identity": reused["training_identity"] if reused else training_identity(identity, config["protocol"]),
              "reused_training_package": str(resolve_path(reuse_package)) if reuse_package else None,
              "files": {str(p.relative_to(root)).replace("\\", "/"): sha256_file(p) for p in root.rglob("*") if p.is_file()}}
    write_json(root/"training_package.json", record)
    archive = shutil.make_archive(str(root), "zip", root_dir=root)
    print(f"GPU training folder: {root}\nGPU transfer zip: {archive}", flush=True)
    return root


def iso_or_string(value): return pd.Timestamp(value).isoformat()+"Z"


def verify_package(root):
    root = resolve_path(root); record = read_json(root/"training_package.json")
    if record["contains_test_labels"] is not False: raise ContractError("Training package must exclude test labels")
    for relative, expected in record["files"].items():
        file = (root/relative).resolve()
        if root not in file.parents or sha256_file(file) != expected: raise ContractError("GPU package hash mismatch")
    return record


def train_gpu(package, *, engine="foundation", output="results/gpu_runs", cpu_smoke=False, epochs=None, steps=None, resume_checkpoint=None):
    import torch
    root = resolve_path(package); handoff = verify_package(root)
    if not cpu_smoke and not torch.cuda.is_available():
        raise RuntimeError("This command requires an NVIDIA CUDA GPU. CPU execution is only allowed with explicit --cpu-smoke")
    device = "cpu" if cpu_smoke else "cuda"
    if engine not in ("foundation", "chronos2", "tirex2", "all", "tcn", "node_tcn"):
        raise ContractError("Unsupported GPU training engine")
    config = read_json(root/"training_data/config.json"); meta = read_json(root/"training_data/metadata.json")
    validate_output(config, output, [root/"training_package.json", root/"training_data/frame.parquet"])
    frame = pd.read_parquet(root/"training_data/frame.parquet")
    if "node_panel" in meta:
        panel = meta["node_panel"]
        directory = (root/panel["cache_root"]).resolve()
        if root not in directory.parents: raise ContractError("Node panel escapes the training package")
        cutoff = timestamp(config["protocol"]["validation_end"]).value
        latency_ns = config["protocol"]["latency_minutes"]*60_000_000_000
        for metric in panel["metrics"]:
            file = (directory/metric["file"]).resolve()
            if directory not in file.parents or str(file.relative_to(root)).replace("\\", "/") not in handoff["files"]:
                raise ContractError("Unprotected node minute input")
            arr = np.load(file, mmap_mode="r", allow_pickle=False)
            if panel["start_ns"]+len(arr)*60_000_000_000+latency_ns>cutoff:
                raise ContractError("Node minute data includes unavailable/test observations")
        file = (directory/panel["power_file"]).resolve()
        if directory not in file.parents or str(file.relative_to(root)).replace("\\", "/") not in handoff["files"]:
            raise ContractError("Unprotected node power labels")
        arr = np.load(file, mmap_mode="r", allow_pickle=False)
        if panel["start_ns"]+len(arr)*900_000_000_000+latency_ns>cutoff:
            raise ContractError("Node power package includes unavailable/test labels")
        panel["cache_root"] = str(directory)
    train_end, val_end = timestamp(config["protocol"]["train_end"]), timestamp(config["protocol"]["validation_end"])
    if (frame.index + STEP + pd.Timedelta(config["protocol"]["latency_minutes"], unit="min") > val_end).any():
        raise ContractError("GPU package includes unavailable/test observations")
    run = RunDirectory.create(output); bundle = run.path/"deploy"; bundle.mkdir(); (bundle/"models").mkdir()
    write_json(bundle/"metadata.json", meta)
    run.write_manifest({"experiment_type": "gpu_training", "device": device, "gpu_verified": device == "cuda",
                        "cpu_smoke_only": cpu_smoke, "training_identity": handoff["training_identity"]})
    selected = {}; records = []
    try:
        if engine in ("foundation", "chronos2", "tirex2", "all"):
            from src.forecasting.foundation_training import train_foundations
            if steps is not None:
                config.setdefault("foundation_training", {})["cluster_steps"] = int(steps)
            selected, records = train_foundations(run, bundle, handoff, config, frame, meta,
                engine=engine, cpu_smoke=cpu_smoke, resume=resume_checkpoint)
        features = meta.get("model_features", list(meta["feature_registry"]))
        contexts = [96] if cpu_smoke else config["gpu"]["contexts"]
        horizon_items = {"15min": 1} if cpu_smoke else config["horizons"]
        if engine == "node_tcn" and "node_panel" in meta:
            from src.forecasting.node_sequence import NodeSequenceModel
            from src.forecasting.node_inputs import fields
            slow_features = [name for name in features if not name.startswith("rich_")]
            settings = config.get("node_gpu", {})
            for horizon, h in horizon_items.items():
                val_origins, _ = plan(config, frame, "validation", h, max(contexts))
                y, valid, _ = actual_matrix(frame, val_origins, h)
                for context in contexts:
                    origins, _ = plan(config, frame, "train", h, context)
                    model = NodeSequenceModel(slow_features, fields(meta["node_panel"]), context=context,
                        fast_context=settings.get("fast_context", 60), horizon=h, width=settings.get("width", 8),
                        seed=config["seed"], threshold_kw=config["mape_threshold_kw"], auxiliary_weight=settings.get("auxiliary_weight", .1))
                    model.fit_streaming(frame, meta, config, origins, val_origins, epochs=1 if cpu_smoke else (epochs or settings.get("epochs", 40)),
                        batch_size=settings.get("batch_size", 4), learning_rate=.001, device=device, patience=settings.get("patience", 6))
                    pred, _ = predict_frame(model, config, frame, meta, val_origins, h, context)
                    score = mape_score(y, pred, valid, config["mape_threshold_kw"])["MAPE"]
                    entry = _entry(bundle, model, f"node_tcn_{horizon}_ctx{context}", context, score, y, valid, pred)
                    records.append({"horizon": horizon, **entry})
                    if horizon not in selected or score<selected[horizon]["validation_MAPE"]: selected[horizon]=entry
        elif engine == "node_tcn": raise ContractError("node_tcn requires an exported rich node panel")
        if engine == "tcn":
            for horizon, h in horizon_items.items():
                val_origins, _ = plan(config, frame, "validation", h, max(contexts))
                y, valid, _ = actual_matrix(frame, val_origins, h)
                for context in contexts:
                    train_origins, _ = plan(config, frame, "train", h, context)
                    model = SequenceModel(features, context, h, width=config["gpu"]["width"], seed=config["seed"], threshold_kw=config["mape_threshold_kw"])
                    model.fit_streaming(frame, meta, config, train_origins, val_origins,
                        epochs=1 if cpu_smoke else (epochs or config["gpu"]["epochs"]), batch_size=config["gpu"]["batch_size"],
                        learning_rate=config["gpu"]["learning_rate"], device=device, patience=config["gpu"]["patience"])
                    prediction, _ = predict_frame(model, config, frame, meta, val_origins, h, context)
                    score = mape_score(y, prediction, valid, config["mape_threshold_kw"])["MAPE"]
                    entry = _entry(bundle, model, f"tcn_{horizon}_ctx{context}", context, score, y, valid, prediction)
                    records.append({"horizon": horizon, **entry})
                    if horizon not in selected or score < selected[horizon]["validation_MAPE"]: selected[horizon] = entry
        record = {"schema_version": 1, "model_version": run.run_id, "training_identity": handoff["training_identity"],
                  "selected": selected, "cpu_smoke_only": cpu_smoke, "gpu_verified": device == "cuda",
                  "device": device, "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else None,
                  "training_cutoff": config["protocol"]["train_end"], "selection_cutoff": config["protocol"]["validation_end"],
                  "training_engine": engine, "resume_checkpoint": str(resume_checkpoint) if resume_checkpoint else None,
                  "feature_registry": meta["feature_registry"], "contains_test_labels": False,
                  "files": {str(p.relative_to(bundle)).replace("\\", "/"): sha256_file(p) for p in bundle.rglob("*") if p.is_file()}}
        write_json(bundle/"bundle.json", record)
        pd.DataFrame(records).to_csv(run.path/"validation_models.csv", index=False)
        print(pd.DataFrame(records)[["horizon", "model_id", "validation_MAPE"]].to_string(index=False), flush=True)
        verify_bundle(bundle); run.finalize(status="completed")
        print(f"Return this GPU model folder: {bundle}", flush=True)
        return bundle
    except BaseException as exc:
        run.finalize(status="failed", error=f"{type(exc).__name__}: {exc}"); raise


def _entry(bundle, model, model_id, context, score, y, mask, prediction):
    path = save_state(bundle, model_id, model)
    residual = (y-prediction)[mask]
    return {"model_id": model_id, "kind": model.kind, "state": path, "context": context,
            "validation_MAPE": score, "residual_q05": float(np.quantile(residual, .05)),
            "residual_q95": float(np.quantile(residual, .95)), "calibration_n": len(residual)}


def print_training_results(run):
    root = resolve_path(run)
    record = read_json(root/"manifest.json")
    print(f"GPU training status: {record['status']}; validation MAPE only (no test labels)")
    if record.get("cpu_smoke_only"): print("CPU SMOKE ONLY: these are not formal GPU results")
    table = pd.read_csv(root/"validation_models.csv")
    names = [n for n in ("horizon", "model_id", "variant", "validation_MAPE", "calibration_n") if n in table]
    print(table[names].to_string(index=False))
