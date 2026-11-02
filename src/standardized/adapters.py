"""Explicit dataset importers; the prediction backend never calls these."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.standardized.data import POWER, protect_output
from src.utils import read_json, resolve_path, sha256_file, write_json


def import_acmetrace(output, *, power="data/processed/acmetrace_target_power.parquet",
                     features="data/processed/acmetrace_target_features.parquet",
                     metadata="data/processed/acmetrace_target_metadata.json"):
    power_path, feature_path, meta_path = map(resolve_path, (power, features, metadata))
    directory = protect_output(output, [power_path, feature_path, meta_path])
    directory.mkdir(parents=True, exist_ok=False)
    p = pd.read_parquet(power_path).set_index("timestamp").sort_index()
    result = p[["power_kw"]].rename(columns={"power_kw": POWER})
    valid = p.power_valid & (p.coverage_ratio >= .9)
    result.loc[~valid, POWER] = np.nan
    source_columns = {"gpu_utilization": "gpu_utilization", "node_cpu_utilization": "cpu_utilization",
                      "node_memory_utilization": "memory_utilization"}
    if feature_path.exists():
        f = pd.read_parquet(feature_path)
        f = f.loc[f.feature_name.isin(source_columns)].copy()
        f.loc[~f.observed_mask | (f.coverage_ratio < .5), "feature_value"] = np.nan
        if f.duplicated(["timestamp", "feature_name"]).any():
            raise ValueError("同一时间和字段有多条记录，必须先明确集群汇总方式。")
        wide = f.pivot(index="timestamp", columns="feature_name", values="feature_value").rename(columns=source_columns)
        result = result.join(wide)
    source_meta = read_json(meta_path)
    target = {**source_meta["label"], "name": POWER, "unit": "kW", "source_quantity": "cluster_it",
              "target_scope": "it", "label_origin": "component_sum", "unit_verified": False}
    path = directory / "power.parquet"
    result.reset_index().to_parquet(path, index=False)
    write_json(directory / "metadata.json", {"target": target, "adapter": "acmetrace_prepared_v1",
        "original_sources": {str(p): sha256_file(p) for p in (power_path, feature_path, meta_path) if p.exists()},
        "standard_sha256": sha256_file(path), "raw_data_rescanned": False})
    print(f"标准输入: {path}\n实际功率来源: Seren cluster-IT；对外字段total_power_kw，单位核验状态保留。")
    return directory
