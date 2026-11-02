"""Operational training, GPU handoff, JSON forecasts and HTTP service."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.contracts import ContractError
from src.utils import load_config, read_json, resolve_path, write_json

DEFAULT_CONFIG = "configs/experiments/power_engineering.yaml"


def latest_run(root="results/runs", *, require_bundle=False):
    candidates = []
    for file in resolve_path(root).glob("*/manifest.json"):
        m = read_json(file)
        if m.get("experiment_type") == "power_engineering" and m.get("status") == "completed" and (not require_bundle or (file.parent/"deploy/bundle.json").exists()):
            candidates.append(file.parent)
    if not candidates: raise ContractError("No completed engineering run")
    return sorted(candidates)[-1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "run", "rolling", "export-gpu"):
        p = commands.add_parser(name); p.add_argument("--config", default=DEFAULT_CONFIG)
        if name == "run": p.add_argument("--gpu-bundle")
        if name == "export-gpu": p.add_argument("--output", default="exports/gpu")
        if name == "export-gpu": p.add_argument("--reuse-package", help="Reuse a hash-verified training package without the raw disk; cutoffs must match")
    p = commands.add_parser("train-gpu")
    p.add_argument("--package", default="."); p.add_argument("--engine", choices=["foundation", "chronos2", "tirex2", "all", "tcn", "node_tcn"], default="foundation")
    p.add_argument("--output", default="results/gpu_runs"); p.add_argument("--cpu-smoke", action="store_true")
    p.add_argument("--epochs", type=int); p.add_argument("--steps", type=int)
    p.add_argument("--resume-checkpoint", help="A verified foundation stage checkpoint; creates a new run")
    for name in ("forecast", "serve", "schema", "export-service"):
        p = commands.add_parser(name); p.add_argument("--bundle", default="latest")
        if name == "forecast": p.add_argument("--input", required=True); p.add_argument("--output", required=True)
        if name == "export-service": p.add_argument("--output", default="exports/service")
        if name == "serve":
            p.add_argument("--host", default="127.0.0.1"); p.add_argument("--port", type=int, default=8000)
            p.add_argument("--database", default="results/service/history.sqlite3")
    p = commands.add_parser("results"); p.add_argument("--run", default="latest")
    args = parser.parse_args(argv)
    try:
        if args.command in ("run", "prepare", "rolling", "export-gpu"):
            config = load_config(args.config)
            if args.command == "prepare":
                from src.forecasting.data import prepare_dataset
                _, _, _, path = prepare_dataset(config); print(path)
            elif args.command == "run":
                from src.forecasting.pipeline import run_engineering
                run_engineering(config, gpu_bundle=args.gpu_bundle)
            elif args.command == "rolling":
                from src.forecasting.rolling import run_rolling
                run_rolling(config)
            else:
                from src.forecasting.gpu import export_training_package
                export_training_package(config, args.output, reuse_package=args.reuse_package)
        elif args.command == "train-gpu":
            from src.forecasting.gpu import train_gpu
            train_gpu(args.package, engine=args.engine, output=args.output, cpu_smoke=args.cpu_smoke, epochs=args.epochs, steps=args.steps, resume_checkpoint=args.resume_checkpoint)
        elif args.command == "results":
            from src.forecasting.pipeline import print_results
            print_results(latest_run() if args.run == "latest" else resolve_path(args.run))
        else:
            from src.forecasting.service import ForecastRuntime, input_schema, serve
            bundle = latest_run(require_bundle=True)/"deploy" if args.bundle == "latest" else resolve_path(args.bundle)
            if args.command == "export-service":
                from src.forecasting.deployment import export_service
                export_service(bundle, args.output)
            elif args.command == "serve": serve(bundle, args.host, args.port, args.database)
            elif args.command == "schema": print(json.dumps(input_schema(read_json(bundle/"bundle.json")["feature_registry"], read_json(bundle/"metadata.json").get("node_panel")), indent=2, ensure_ascii=False))
            else:
                from src.forecasting.data import validate_output
                output = validate_output(read_json(bundle/"bundle.json").get("config", {}), args.output)
                if output.exists(): raise FileExistsError(f"Refuse to overwrite forecast output: {output}")
                write_json(output, ForecastRuntime(bundle).forecast(read_json(resolve_path(args.input))))
        return 0
    except (ContractError, ValueError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}"); return 1


if __name__ == "__main__": raise SystemExit(main())
