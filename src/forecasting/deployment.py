"""Minimal portable CPU service package: retain only reachable model states."""
from __future__ import annotations

import shutil

from src.forecasting.data import validate_output
from src.forecasting.pipeline import verify_bundle
from src.utils import PROJECT_ROOT, make_run_id, read_json, resolve_path, sha256_file, write_json


def export_service(bundle, output="exports/service"):
    source = resolve_path(bundle); record = verify_bundle(source)
    root = validate_output(record["config"], output, [source/"bundle.json"])/make_run_id()
    root.mkdir(parents=True, exist_ok=False)
    states = {e["state"] for group in ("selected", "fallback", "emergency_fallback", "change_risk")
              for e in record.get(group, {}).values()}
    required = {"metadata.json", *states}; kinds = set()
    for relative in states:
        state = read_json(source/relative); kinds.add(state["kind"])
        if state["kind"] in ("chronos2", "tirex2", "timesfm"):
            prefix = state["checkpoint"].replace("\\", "/").rstrip("/")+"/"
            required.update(p for p in record["files"] if p.startswith(prefix))
    deploy = root/"deploy"
    for relative in sorted(required):
        destination = deploy/relative; destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source/relative, destination)
    record = {**record, "service_package": True,
        "files": {p: sha256_file(deploy/p) for p in sorted(required)}}
    write_json(deploy/"bundle.json", record); verify_bundle(deploy)
    for folder in ("src", "scripts"):
        for file in (PROJECT_ROOT/folder).rglob("*.py"):
            destination = root/file.relative_to(PROJECT_ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(file, destination)
    requirements = ["numpy>=2,<3", "pandas>=2.2,<3", "pyarrow>=17,<25", "PyYAML>=6,<7", "lightgbm>=4.5,<5"]
    if kinds & {"tcn", "node_tcn", "chronos2", "tirex2", "timesfm"}: requirements.append("torch>=2.8,<3")
    if "chronos2" in kinds: requirements += ["chronos-forecasting>=2.3,<2.4", "transformers>=4.57,<5", "accelerate>=1,<2"]
    if "tirex2" in kinds: requirements.append("tirex-2>=0.3,<0.4")
    if "timesfm" in kinds: requirements.append("timesfm>=3,<4")
    (root/"requirements-runtime.txt").write_text("\n".join(requirements)+"\n", encoding="utf-8")
    (root/"START.md").write_text(
        "# CPU service\n\nPython 3.11/3.12 recommended. From this directory:\n\n"
        "```sh\npython -m pip install -r requirements-runtime.txt\n"
        "python -m scripts.power_engineering serve --bundle deploy\n```\n\n"
        "Default http://127.0.0.1:8000; GET /health, /v1/schema, /v1/model.\n"
        "POST /v1/observations stores completed telemetry and forecasts automatically.\n"
        "No original training data or test labels are needed by the service.\n"
        "Target: Seren reporting-server cluster-IT, inferred kW; unit_verified=false.\n", encoding="utf-8")
    write_json(root/"service_package.json", {"schema_version": 1, "model_version": record["model_version"],
        "model_kinds": sorted(kinds), "contains_training_or_test_data": False,
        "files": {str(p.relative_to(root)).replace("\\", "/"): sha256_file(p) for p in root.rglob("*") if p.is_file()}})
    archive = shutil.make_archive(str(root), "zip", root_dir=root)
    print(f"CPU service folder: {root}\nCPU service zip: {archive}", flush=True)
    return root
