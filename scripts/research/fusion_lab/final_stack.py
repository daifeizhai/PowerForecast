"""Final production stack table (Lead decision 17:10).

Primary fusion = equal3 = mean(chronos2, tirex2, hdsf_local) (panel member
`hdsf_equal_weights`).  Auxiliary layer = fixed-alpha blend of all present
`aux_<field>` members (equal field weights), missing fields fall back to the
main prediction element-wise.  24h keeps aux off (level module owns it);
level correction rows are owned by level-lab and are not computed here.

Evaluation uses panel members only (no fitted HDSF weights, no fit-week
labels): per-window dev panels dev_w1..dev_w5 and one-shot august confirm.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel_tools as pt  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/research/fusion_lab"
AUX = ("gpu_utilization", "cpu_utilization", "memory_utilization")
DEV = [f"dev_w{i}" for i in range(1, 6)]
WINDOWS = DEV + ["august"]
HORIZONS = ("15min", "4h", "24h", "3d")

# Lead-approved configuration (17:10): horizon -> alpha (0.0 == aux off)
FINAL_ALPHA = {"15min": 0.25, "4h": 0.25, "24h": 0.0, "3d": 0.1}
ALT_ALPHA = {"15min": (0.1,), "4h": (0.1,), "24h": (), "3d": (0.25,)}


def aux_fields(panel) -> list[str]:
    return [f for f in AUX if f"aux_{f}" in panel.members]


def aux_mean(panel, fields) -> np.ndarray:
    if not fields:
        return np.zeros(panel.predictions.shape[:2], dtype=np.float64)
    stack = np.stack([panel.member(f"aux_{f}") for f in fields])
    return stack.mean(axis=0)


def blend(main: np.ndarray, aux: np.ndarray, alpha: float) -> np.ndarray:
    out = (1.0 - alpha) * main + alpha * aux
    return np.maximum(out, 0.0)


def mape(panel, pred) -> float:
    return float(panel.mape(np.asarray(pred, dtype=np.float64)))


def main() -> None:
    results: dict = {"config": {
        "main_fusion": "hdsf_equal",
        "alpha_by_horizon": FINAL_ALPHA,
        "aux_fields": "all_present_equal",
        "note": "constant alpha, element-wise fallback for missing fields, no validation labels"}}
    for h in HORIZONS:
        rows = []
        for w in WINDOWS:
            try:
                panel = pt.load_panel(w, h)
            except FileNotFoundError:
                continue
            fields = aux_fields(panel)
            eq = panel.member("hdsf_equal_weights")
            try:
                main_eq = panel.member("main_equal_weights")
            except KeyError:
                main_eq = None
            am = aux_mean(panel, fields)
            a = FINAL_ALPHA[h]
            pred = blend(eq, am, a)
            row = {
                "window": w,
                "n_origins": int(len(panel.origins)),
                "aux_fields": fields,
                "alpha": a,
                "equal3": mape(panel, eq),
                "chosen": mape(panel, pred),
                "delta_equal": mape(panel, pred) - mape(panel, eq),
                "main_equal": (mape(panel, main_eq) if main_eq is not None else None),
            }
            if main_eq is not None:
                row["delta_main_equal"] = mape(panel, pred) - mape(panel, main_eq)
            for alt in ALT_ALPHA[h]:
                p2 = blend(eq, am, alt)
                row[f"alt_a{alt}"] = mape(panel, p2)
                row[f"alt_a{alt}_delta"] = row[f"alt_a{alt}"] - row["equal3"]
            rows.append(row)
            print(f"{w:8s} {h:6s} origins={row['n_origins']:4d} "
                  f"equal3={row['equal3']:.4f} chosen(a={a})={row['chosen']:.4f} "
                  f"d={row['delta_equal']:+.4f} fields={fields}")
        if not rows:
            continue
        dev = [r for r in rows if r["window"].startswith("dev_")]
        dev_d = np.asarray([r["delta_equal"] for r in dev])
        entry = {"rows": rows,
                 "dev_mean_delta": float(dev_d.mean()),
                 "dev_worst_delta": float(dev_d.max()),
                 "dev_wins": int((dev_d < 0).sum()),
                 "dev_equal_mean": float(np.mean([r["equal3"] for r in dev]))}
        aug = [r for r in rows if r["window"] == "august"]
        if aug:
            entry["august_delta"] = float(aug[0]["delta_equal"])
            entry["august_equal"] = float(aug[0]["equal3"])
            entry["august_chosen"] = float(aug[0]["chosen"])
        results[h] = entry

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "final_stack.json").write_text(json.dumps(results, indent=1, ensure_ascii=False),
                                          encoding="utf-8")
    lines = ["window,horizon,equal3,chosen,delta_equal,delta_main_equal,alpha,fields"]
    for h in HORIZONS:
        for r in results.get(h, {}).get("rows", []):
            lines.append(",".join(str(x) for x in (
                r["window"], h, f"{r['equal3']:.4f}", f"{r['chosen']:.4f}",
                f"{r['delta_equal']:+.4f}",
                (f"{r['delta_main_equal']:+.4f}" if r.get("delta_main_equal") is not None else ""),
                r["alpha"], "|".join(r["aux_fields"]))))
    (OUT / "final_stack_table.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n== FINAL (Lead 17:10 config): dev mean / worst delta, august delta ==")
    for h in HORIZONS:
        e = results.get(h)
        if not e:
            continue
        s = (f"{h:6s} alpha={FINAL_ALPHA[h]:.2f} dev_mean={e['dev_mean_delta']:+.4f} "
             f"dev_worst={e['dev_worst_delta']:+.4f} wins={e['dev_wins']}/{len(e['rows'])-len([r for r in e['rows'] if r['window']=='august'])}")
        if "august_delta" in e:
            s += f" aug={e['august_chosen']:.4f} (d_equal {e['august_delta']:+.4f})"
        print(s)
    print("wrote", OUT / "final_stack.json")
    print("wrote", OUT / "final_stack_table.csv")


if __name__ == "__main__":
    main()
