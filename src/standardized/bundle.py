"""Verify the application manifest and the files of a frozen standard bundle."""
from __future__ import annotations

from src.data.contracts import ContractError
from src.utils import read_json, resolve_path, sha256_file

TYPE = "standard_power"


def verify_bundle(path):
    root = resolve_path(path)
    record = read_json(root / "bundle.json")
    if record.get("experiment_type") != TYPE or record.get("schema_version") not in (1, 2):
        raise ContractError("需要标准后端的完整deploy，不能直接使用旧GPU中间包。")
    for relative, expected in record["files"].items():
        file = (root / relative).resolve()
        if root not in file.parents or not file.is_file() or sha256_file(file) != expected:
            raise ContractError(f"模型包文件缺失、越界或哈希不一致：{relative}")
    if record.get("hybrid"):
        for key in ("base", "shape"):
            if key not in record["hybrid"]:
                raise ContractError("hybrid 包必须给出 base 与 shape。")
            verify_bundle(record["hybrid"][key])
        if "metadata.json" not in record["files"]:
            raise ContractError("元数据未受哈希保护。")
        return record
    if record["schema_version"] == 1:
        states = list(record["main_states"].values()) + [
            state for entries in record["auxiliary_states"].values() for state in entries.values()
        ]
        if any(state not in record["files"] for state in states):
            raise ContractError("模型包有未受哈希保护的状态引用。")
    else:
        method_root = (root / record["method_path"]).resolve()
        if root not in method_root.parents or (method_root / "model.json").relative_to(root).as_posix() not in record["files"]:
            raise ContractError("独立模型路径越界或未受哈希保护。")
    if "metadata.json" not in record["files"]:
        raise ContractError("元数据未受哈希保护。")
    return record
