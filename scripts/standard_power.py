"""Fixed-schema backend preparation, training, MAPE, export and JSON/HTTP inference."""
from __future__ import annotations

import argparse
import json

from src.data.contracts import ContractError
from src.utils import load_config, read_json, resolve_path, write_json

DEFAULT_CONFIG = "configs/experiments/standard_power.yaml"


def latest_run(root="results/runs"):
    choices = []
    for file in resolve_path(root).glob("*/manifest.json"):
        meta = read_json(file)
        if meta.get("status") == "completed" and meta.get("experiment_type") == "standard_power":
            choices.append(file.parent)
    if not choices:
        raise ContractError("没有已完成的标准后端run。")
    return sorted(choices)[-1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "run"):
        p = commands.add_parser(name)
        p.add_argument("--config", default=DEFAULT_CONFIG)
    p = commands.add_parser("import-acmetrace")
    p.add_argument("--output", default="data/processed/standard_inputs/seren")
    p.add_argument("--power", default="data/processed/acmetrace_target_power.parquet")
    p.add_argument("--features", default="data/processed/acmetrace_target_features.parquet")
    p.add_argument("--metadata", default="data/processed/acmetrace_target_metadata.json")
    p = commands.add_parser('import-acmetrace-nodes')
    p.add_argument('--output', required=True)
    p.add_argument('--panel', default='data/processed/operational_rich/6270253822576fe8eefa/panel.json')
    p.add_argument('--train-end', required=True)
    p.add_argument('--latency-minutes', type=int, default=15)
    for name in ("forecast", "serve", "export"):
        p = commands.add_parser(name)
        p.add_argument("--bundle", default="latest")
        if name == "forecast":
            p.add_argument("--input", required=True)
            p.add_argument("--output", required=True)
        if name == "serve":
            p.add_argument("--host", default="127.0.0.1")
            p.add_argument("--port", type=int, default=8000)
            p.add_argument("--model-root", action="append", default=[], help="额外的本地模型目录，可重复指定")
            p.add_argument("--expected-default-version", help="固定默认版本；缺包时保留网页入口等待安装")
        if name == "export":
            p.add_argument("--output", default="exports/standard_backend")
    commands.add_parser("schema")
    p = commands.add_parser("results")
    p.add_argument("--run", default="latest")
    args = parser.parse_args(argv)
    try:
        if args.command == 'import-acmetrace-nodes':
            from src.standardized.node_adapter import import_node_pool
            import_node_pool(args.output, args.panel, args.train_end, latency_minutes=args.latency_minutes)
        elif args.command == "import-acmetrace":
            from src.standardized.adapters import import_acmetrace
            import_acmetrace(args.output, power=args.power, features=args.features, metadata=args.metadata)
        elif args.command in ("prepare", "run"):
            from src.standardized.pipeline import run_standard, validate_config
            from src.standardized.data import load_dataset
            config = load_config(args.config)
            validate_config(config)
            if args.command == "run":
                run_standard(config)
            else:
                _, _, _, path = load_dataset(config)
                print(f"标准数据目录：{path}")
        elif args.command == "results":
            from src.standardized.pipeline import print_results
            print_results(latest_run() if args.run == "latest" else args.run)
        elif args.command == "schema":
            from src.standardized.runtime import input_schema
            print(json.dumps(input_schema(), indent=2, ensure_ascii=False))
        else:
            from src.standardized.runtime import ForecastRuntime, create_server, export_backend
            from src.standardized.data import protect_output
            bundle = latest_run() / "deploy" if args.bundle == "latest" else resolve_path(args.bundle)
            if args.command == "serve":
                server = create_server(bundle, args.host, args.port,
                                       model_roots=("results/runs", "results/model_library", *args.model_root),
                                       expected_default_version=args.expected_default_version)
                print(f"标准后端 http://{args.host}:{server.server_address[1]}", flush=True)
                try:
                    server.serve_forever()
                finally:
                    server.server_close()
            elif args.command == "export":
                export_backend(bundle, args.output)
            else:
                dest = protect_output(args.output, [args.input, bundle / "bundle.json"])
                if dest.exists():
                    raise FileExistsError("输出已存在，请指定新文件。")
                if bundle == dest or bundle in dest.parents:
                    raise ContractError("预测输出不能写入冻结模型包。")
                write_json(dest, ForecastRuntime(bundle).forecast(read_json(resolve_path(args.input))))
        return 0
    except (ContractError, ValueError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
