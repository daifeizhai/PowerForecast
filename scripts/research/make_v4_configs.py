"""Generate v4 dev-window configs: 3d level/aux retune + optional 24h aux increase.

v4a: 3d gamma 0.35 (was 0.30), 3d aux alpha 0.25 (was 0.20);
     24h aux alpha 0.20 (was 0.15), 24h level unchanged (window blend w=.40 gamma=.25).
dev windows keep train_stride_points=1 / evaluation_stride_points=4 and no
supplemental_training (the node pool manifest train_end=2023-07-24 would leak into earlier
windows).
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "configs/research"
TEMPLATE = SRC / "dev2_w1.yaml"


def variant(tag: str, alpha_24h: float, gamma_24h: float | None = None,
            gamma_3d: float = 0.35, alpha_3d: float = 0.25,
            output_root: str = "results/research/dev4a_runs") -> list[Path]:
    template = yaml.safe_load(TEMPLATE.read_text(encoding="utf-8"))
    paths = []
    for index in range(1, 6):
        config = copy.deepcopy(template)
        config["output_root"] = output_root
        # window splits: reuse the dev2 files verbatim
        source = yaml.safe_load((SRC / f"dev2_w{index}.yaml").read_text(encoding="utf-8"))
        config["protocol"]["train_end"] = source["protocol"]["train_end"]
        config["protocol"]["validation_end"] = source["protocol"]["validation_end"]
        config["protocol"]["test_end"] = source["protocol"]["test_end"]
        overrides = config["auxiliary"]["selection"]["horizon_overrides"]
        overrides["24h"] = alpha_24h
        overrides["3d"] = alpha_3d
        if gamma_24h is not None:
            config["level_correction"]["horizons"]["24h"]["gamma"] = gamma_24h
        config["level_correction"]["horizons"]["3d"]["gamma"] = gamma_3d
        path = SRC / f"{tag}_w{index}.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
        paths.append(path)
    return paths


def main() -> int:
    variant("dev4a", alpha_24h=0.20, gamma_3d=0.35, alpha_3d=0.25)
    print("wrote", [p.name for p in sorted(SRC.glob("dev4a_w*.yaml"))])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
