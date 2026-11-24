"""Robust aux-alpha protocol: estimate alpha from validation-week data only.

Motivation (lead): production calibrates alpha on a single validation week and
often selects alpha=0, yet fixed alpha=0.25/0.5 blends beat it on the test week.
Instead of one-week MAPE, estimate the validation-week *paired* per-origin MAPE
improvement and pick alpha with a conservative upper confidence bound; and pool
several earlier validation weeks (they tile [train_end-4w, train_end)) to
reduce the estimation variance.

Protocols compared per window x horizon (all causal: only label weeks that end
<= the window's train_end are used):
  prod              production calibration (deploy model.json), reference only
  own_argmin        alpha = argmin validation MAPE on the window's fit week
  own_ucb{k}        alpha by min upper confidence bound (mean + k*se) of the
                    paired per-origin delta, 0 when the bound is not < 0
  multi{N}_ucb{k}   same but pooling the last N fit weeks (incl. current)
  multi{N}_argmin   pooled validation MAPE argmin
  fixed_a{alpha}    constant alpha (cross-window prior, no validation use)
Evaluation: test panel, main = hdsf_equal_weights (3-member equal), aux =
equal-weight mean of all available aux fields (also a gpu-only variant).

Writes results/research/fusion_lab/aux_protocol.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "research"))
from panel_tools import load_panel  # noqa: E402

OUT = ROOT / "results" / "research" / "fusion_lab"
PANEL = ROOT / "results" / "research" / "panel"
AUX = ["gpu_utilization", "cpu_utilization", "memory_utilization"]
BASE = ["chronos2", "tirex2", "hdsf_local"]
DEV = ["dev_w1", "dev_w2", "dev_w3", "dev_w4", "dev_w5"]
ORDER = DEV + ["august"]
HORIZONS = ["15min", "4h", "24h", "3d"]
ALPHAS = np.round(np.arange(0.0, 0.55, 0.05), 2)
KS = (0.0, 0.5, 1.0, 1.645)
N_POOL = (2, 3, 4)
THRESHOLD = 1.0


def load_fit(window: str, horizon: str):
    path = PANEL / window / f"fit_{horizon}.npz"
    if not path.exists():
        return None
    z = np.load(path, allow_pickle=True)
    members = [str(m) for m in z["members"]]
    if any(m not in members for m in BASE):
        return None
    preds = z["predictions"].astype(np.float64)
    idx = {m: i for i, m in enumerate(members)}
    main = np.mean([preds[..., idx[m]] for m in BASE], axis=0)
    present = [f for f in AUX if "aux_" + f in members]
    aux_all = (np.mean([preds[..., idx["aux_" + f]] for f in present], axis=0)
               if present else None)
    aux_gpu = preds[..., idx["aux_gpu_utilization"]] if "gpu_utilization" in present else None
    return {
        "origins": z["origins_ns"].astype(np.int64),
        "actual": z["actual"].astype(np.float64),
        "valid": z["valid"].astype(bool),
        "main": main,
        "aux_all": aux_all,
        "aux_gpu": aux_gpu,
        "origins_count": len(z["origins_ns"]),
    }


def origin_deltas(batch: dict, alpha: float, aux: str = "all"):
    """Paired per-origin MAPE change (alpha blend vs plain main), production mask."""
    auxp = batch["aux_all"] if aux == "all" else batch["aux_gpu"]
    if auxp is None:
        return None
    actual, valid = batch["actual"], batch["valid"]
    keep = valid & (np.abs(actual) > THRESHOLD)
    cnt = keep.sum(axis=1)
    ok = cnt > 0
    if not ok.any():
        return None
    pred = np.maximum(batch["main"] * (1.0 - alpha) + alpha * auxp, 0.0)
    err_main = np.where(keep, np.abs(actual - batch["main"]) / np.abs(actual), 0.0)
    err_aux = np.where(keep, np.abs(actual - pred) / np.abs(actual), 0.0)
    dm = err_main.sum(axis=1) / np.maximum(cnt, 1)
    da = err_aux.sum(axis=1) / np.maximum(cnt, 1)
    return (da - dm)[ok] * 100.0  # percentage points


def stats(deltas: np.ndarray):
    n = len(deltas)
    mean = float(deltas.mean())
    se = float(deltas.std(ddof=1) / np.sqrt(n)) if n > 1 else float("inf")
    return mean, se


def pooled_deltas(batches: list[dict], alpha: float, aux: str):
    parts = []
    for b in batches:
        d = origin_deltas(b, alpha, aux)
        if d is not None and len(d):
            parts.append(d)
    if not parts:
        return None
    return np.concatenate(parts)


def pick_ucb(deltas_by_alpha: dict, k: float) -> tuple[float, float]:
    """alpha minimising the upper confidence bound of the delta; 0 if none < 0."""
    best = (0.0, 0.0)
    best_bound = 0.0
    for alpha, deltas in deltas_by_alpha.items():
        if alpha == 0.0 or deltas is None or len(deltas) < 2:
            continue
        mean, se = stats(deltas)
        bound = mean + k * se
        if bound < best_bound:
            best, best_bound = (float(alpha), float(mean)), bound
    return best


def pick_argmin(deltas_by_alpha: dict) -> tuple[float, float]:
    best = (0.0, 0.0)
    best_mean = 0.0
    for alpha, deltas in deltas_by_alpha.items():
        if alpha == 0.0 or deltas is None or len(deltas) == 0:
            continue
        mean, _ = stats(deltas)
        if mean < best_mean:
            best, best_mean = (float(alpha), float(mean)), mean
    return best


def fit_aux_on_test(panel, main_member: str, alpha: float, aux: str):
    main = np.asarray(panel.member(main_member), dtype=np.float64)
    if alpha <= 0:
        return main
    if aux == "gpu":
        terms = [panel.member("aux_gpu_utilization")] if "aux_gpu_utilization" in panel.members else []
    else:
        terms = [panel.member("aux_" + f) for f in AUX if "aux_" + f in panel.members]
    if not terms:
        return main
    auxp = np.mean([np.asarray(t, dtype=np.float64) for t in terms], axis=0)
    return np.maximum(main * (1.0 - alpha) + alpha * auxp, 0.0)


def main() -> None:
    fits = {(w, h): load_fit(w, h) for w in ORDER for h in HORIZONS}
    available = {w: [h for h in HORIZONS if fits[(w, h)] is not None] for w in ORDER}
    print("fit weeks available:", {w: hs for w, hs in available.items() if hs})

    report = {"windows": {}, "protocols": {}}
    for window in ORDER:
        if not available[window]:
            continue
        results = {}
        for h in available[window]:
            row = {}
            try:
                p = load_panel(window, h)
            except FileNotFoundError:
                continue
            mains = {m: p.member(m) for m in ("hdsf_equal_weights", "hdsf", "main_power")
                     if m in p.members}
            if "hdsf_equal_weights" not in mains:
                continue
            main_test = mains["hdsf_equal_weights"]
            base_test = p.mape(main_test)
            # --- protocol estimates from validation weeks ---
            own = [fits[(window, h)]]
            idx = ORDER.index(window)
            pools = {}
            for n in N_POOL:
                sub = [fits[(ORDER[j], h)] for j in range(idx - n + 1, idx + 1)]
                if any(b is None for b in sub):
                    continue
                pools[n] = sub
            for aux in ("all", "gpu"):
                own_curve = {a: origin_deltas(own[0], a, aux) for a in ALPHAS}
                if own_curve[0.1] is None:
                    continue
                estimates = {}
                estimates["own_argmin"] = pick_argmin(own_curve)
                for k in KS:
                    estimates[f"own_ucb{k}"] = pick_ucb(own_curve, k)
                for n, sub in pools.items():
                    curve = {a: pooled_deltas(sub, a, aux) for a in ALPHAS}
                    estimates[f"multi{n}_argmin"] = pick_argmin(curve)
                    for k in KS:
                        estimates[f"multi{n}_ucb{k}"] = pick_ucb(curve, k)
                # validation MAPE curves (for the report)
                for name, (alpha, val_delta) in estimates.items():
                    pred = fit_aux_on_test(p, "hdsf_equal_weights", alpha, aux)
                    key = f"{name}|{aux}"
                    row[key] = {
                        "alpha": float(alpha),
                        "val_delta": None if val_delta is None else float(val_delta),
                        "test_mape": float(p.mape(pred)),
                        "test_delta": float(p.mape(pred) - base_test),
                    }
            # reference: constant alphas (no validation use) and production policy
            for aux in ("all", "gpu"):
                for a in (0.0, 0.1, 0.25, 0.5):
                    pred = fit_aux_on_test(p, "hdsf_equal_weights", a, aux)
                    row[f"fixed_a{a}|{aux}"] = {
                        "alpha": a, "val_delta": None,
                        "test_mape": float(p.mape(pred)),
                        "test_delta": float(p.mape(pred) - base_test),
                    }
            # production final prediction (aux policy already applied to hdsf main)
            if "standard_power" in p.members:
                sp = p.member("standard_power")
                row["prod_selected|ref"] = {
                    "alpha": None, "val_delta": None,
                    "test_mape": float(p.mape(sp)),
                    "test_delta": float(p.mape(sp) - base_test),
                    "prod_delta_vs_own_main": float(
                        p.mape(sp) - (p.mape(mains["hdsf"]) if "hdsf" in mains else base_test)),
                }
            row["main_test"] = base_test
            row["fit_origins"] = int(fits[(window, h)]["origins_count"])
            results[h] = row
            print(f"{window} {h}: main(equal)={base_test:.4f} fit_origins={row['fit_origins']}")
        if results:
            report["windows"][window] = results

    # aggregate protocols over dev windows (test deltas; alpha choices shown too)
    proto_names: set[str] = set()
    for w, hs in report["windows"].items():
        for h, row in hs.items():
            proto_names |= {k for k in row if "|" in k and k != "prod_selected|ref"}
    summary = {}
    for h in HORIZONS:
        for proto in sorted(proto_names):
            deltas, alphas, ok = [], [], True
            for w in DEV:
                row = report["windows"].get(w, {}).get(h)
                if not row or proto not in row:
                    ok = False
                    break
                deltas.append(row[proto]["test_delta"])
                alphas.append(row[proto]["alpha"])
            if not ok:
                continue
            aug = report["windows"].get("august", {}).get(h, {}).get(proto)
            summary.setdefault(h, {})[proto] = {
                "dev_delta_mean": float(np.mean(deltas)),
                "dev_delta_worst": float(np.max(deltas)),
                "dev_delta_by_window": dict(zip(DEV, deltas)),
                "dev_alpha": dict(zip(DEV, alphas)),
                "august_delta": None if aug is None else aug["test_delta"],
                "august_alpha": None if aug is None else aug["alpha"],
            }
    report["summary"] = summary
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "aux_protocol.json").write_text(json.dumps(report, indent=1,
                                                      ensure_ascii=False), encoding="utf-8")
    # print compact dev comparison
    for h, protos in summary.items():
        print(f"\n== {h} ==")
        for proto in sorted(protos, key=lambda k: protos[k]["dev_delta_mean"]):
            v = protos[proto]
            if not (proto.startswith("multi") or proto.startswith("own")
                    or proto.startswith("fixed")):
                continue
            augd = "n/a" if v["august_delta"] is None else f"{v['august_delta']:+.4f}"
            print(f"  {proto:22s} dev={v['dev_delta_mean']:+7.4f} "
                  f"worst={v['dev_delta_worst']:+7.4f} aug={augd:>8s} "
                  f"alpha={list(v['dev_alpha'].values())}")
    print("wrote", OUT / "aux_protocol.json")


if __name__ == "__main__":
    main()
