"""Aux-layer robust selection study on the equal3 primary fusion (lead request B).

Primary main = equal3 = mean(chronos2, tirex2, hdsf_local) (production decision
2026-11-24: ``hdsf_equal`` replaces fitted HDSF as the main fusion).

Compares, per window x horizon, on the *test* week (dev_w1..dev_w5 = selection,
august = single final confirmation):

  A. production-style in-sample selection: on the window's fit/validation week,
     select (field subset, alpha) by minimizing validation MAPE, with field
     weights proportional to the single-field alpha=0.5 validation gain.
     Then apply to test with damping ``alpha_used = s * alpha_selected``,
     s in {0.5, 0.75, 1.0} (s=1 is the current production behaviour).
  B. fixed alpha priors: equal-weight mean of the available aux fields with
     alpha in {0.1, 0.25, 0.5} (no per-window selection), plus gpu-only fieldset.
  C. conservative validation protocol: alpha chosen from paired per-origin
     deltas pooled over the window's own fit week (own) or the last N fit weeks
     (multi3), using an upper confidence bound (UCB = mean + k*se, k in
     {0.5, 1.0}); alpha selected only if the bound is negative.
  D. reference: production frozen policy applied to fitted-hdsf main
     (``standard_power`` member) and plain equal3 (alpha=0).

All alpha values are capped at 0.5 (production model contract: the main path
must keep >= 0.5 of the weight).  Only causal validation weeks are used for
selection; the test weeks are never fed into any selection step.

Outputs ``results/research/fusion_lab/aux_robust.json``.
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "research"))
sys.path.insert(0, str(ROOT / "scripts" / "research" / "fusion_lab"))
import panel_tools as pt  # noqa: E402
from aux_protocol import fit_aux_on_test  # noqa: E402

OUT = ROOT / "results" / "research" / "fusion_lab"
PANEL = ROOT / "results" / "research" / "panel"
AUX = ["gpu_utilization", "cpu_utilization", "memory_utilization"]
BASE = ["chronos2", "tirex2", "hdsf_local"]
DEV = ["dev_w1", "dev_w2", "dev_w3", "dev_w4", "dev_w5"]
ORDER = DEV + ["august"]
HORIZONS = ["15min", "4h", "24h", "3d"]
ALPHA_GRID = np.round(np.arange(0.0, 0.55, 0.05), 2)
SHRINKS = (0.5, 0.75, 1.0)
FIXED_ALPHAS = (0.1, 0.25, 0.5)
UCB_KS = (0.5, 1.0)
THRESHOLD = 1.0


# --------------------------------------------------------------------------- #
def load_fit(window: str, horizon: str):
    path = PANEL / window / f"fit_{horizon}.npz"
    if not path.exists():
        return None
    z = np.load(path, allow_pickle=True)
    members = [str(m) for m in z["members"]]
    if any(m not in members for m in BASE):
        return None
    idx = {m: i for i, m in enumerate(members)}
    preds = z["predictions"].astype(np.float64)
    out = {
        "origins": z["origins_ns"].astype(np.int64),
        "actual": z["actual"].astype(np.float64),
        "valid": z["valid"].astype(bool),
        "main": np.mean([preds[..., idx[m]] for m in BASE], axis=0),
        "aux": {f: preds[..., idx["aux_" + f]] for f in AUX
                if "aux_" + f in members},
    }
    return out


def batch_mape(batch, pred, mask=None) -> float:
    keep = batch["valid"] & np.isfinite(batch["actual"]) & (np.abs(batch["actual"]) > THRESHOLD)
    if mask is not None:
        keep = keep & mask
    if not keep.any():
        return float("nan")
    return float(100.0 * np.mean(np.abs(batch["actual"][keep] - pred[keep])
                                 / np.abs(batch["actual"][keep])))


def stack_batches(batches: list[dict]) -> dict:
    return {
        "actual": np.concatenate([b["actual"] for b in batches], axis=0),
        "valid": np.concatenate([b["valid"] for b in batches], axis=0),
        "main": np.concatenate([b["main"] for b in batches], axis=0),
        "aux": {f: np.concatenate([b["aux"][f] for b in batches], axis=0)
                for f in batches[0]["aux"]},
    }


def blend_weights(main, aux: dict, fields: tuple[str, ...], weights: np.ndarray,
                  alpha: float) -> np.ndarray:
    if alpha <= 0.0 or not fields:
        return np.array(main, copy=True)
    auxp = np.zeros_like(main)
    wsum = 0.0
    for f, w in zip(fields, weights):
        a = aux[f]
        finite = np.isfinite(a)
        auxp = auxp + np.where(finite, w * a, 0.0)
        wsum = wsum + np.where(finite, w, 0.0) * np.ones_like(main)
    # where no aux is finite fall back to main
    has = np.zeros(main.shape, bool)
    for f in fields:
        has |= np.isfinite(aux[f])
    mixed = np.where(has, main * (1.0 - alpha) + alpha * np.divide(
        auxp, np.maximum(wsum, 1e-12), out=np.zeros_like(main), where=wsum > 0), main)
    return np.maximum(mixed, 0.0)


def field_gains(batch) -> dict:
    gains = {}
    for f in batch["aux"]:
        aux = {f: batch["aux"][f]}
        pred = blend_weights(batch["main"], aux, (f,), np.array([1.0]), 0.5)
        gains[f] = batch_mape(batch, batch["main"]) - batch_mape(batch, pred)
    return gains


def prod_select(batch) -> dict:
    """Production-style in-sample selection: field subset + alpha by val MAPE."""
    fields = list(batch["aux"].keys())
    gains = field_gains(batch)
    base = batch_mape(batch, batch["main"])
    best = {"fields": (), "alpha": 0.0, "val_mape": base,
            "field_weights": {}, "gains": gains}
    for r in range(1, len(fields) + 1):
        for subset in combinations(fields, r):
            g = np.array([max(0.0, gains[f]) for f in subset], dtype=float)
            if g.sum() <= 1e-12:
                continue
            w = g / g.sum()
            for a in ALPHA_GRID:
                if a <= 0:
                    continue
                pred = blend_weights(batch["main"], batch["aux"], subset, w, a)
                m = batch_mape(batch, pred)
                if m < best["val_mape"] - 1e-9:
                    best = {"fields": subset, "alpha": float(a), "val_mape": float(m),
                            "field_weights": {f: float(x) for f, x in zip(subset, w)},
                            "gains": gains}
    return best


def origin_deltas_batch(batch, fields: tuple[str, ...], weights: np.ndarray,
                        alpha: float) -> np.ndarray | None:
    actual, valid = batch["actual"], batch["valid"]
    keep = valid & np.isfinite(actual) & (np.abs(actual) > THRESHOLD)
    cnt = keep.sum(axis=1)
    ok = cnt > 0
    if not ok.any():
        return None
    pred = blend_weights(batch["main"], batch["aux"], fields, weights, alpha)
    err0 = np.where(keep, np.abs(actual - batch["main"]) / np.abs(actual), 0.0)
    err1 = np.where(keep, np.abs(actual - pred) / np.abs(actual), 0.0)
    return ((err1.sum(axis=1) - err0.sum(axis=1)) / np.maximum(cnt, 1))[ok] * 100.0


def pick_ucb(batches: list[dict], fields: tuple[str, ...], k: float) -> tuple[float, float]:
    if not fields:
        return 0.0, 0.0
    w = np.ones(len(fields)) / len(fields)
    best = (0.0, 0.0)
    best_bound = 0.0
    for a in ALPHA_GRID:
        if a <= 0:
            continue
        parts = [origin_deltas_batch(b, fields, w, a) for b in batches]
        parts = [p for p in parts if p is not None and len(p)]
        if not parts:
            continue
        d = np.concatenate(parts)
        if len(d) < 2:
            continue
        mean = float(d.mean())
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        bound = mean + k * se
        if bound < best_bound:
            best, best_bound = (float(a), mean), bound
    return best


def test_eval(panel, fields, weights, alpha):
    main = panel.member("hdsf_equal_weights")
    if alpha <= 0 or not fields:
        return main
    aux = {f: panel.member("aux_" + f) for f in fields if "aux_" + f in panel.members}
    if not aux:
        return main
    fsum = np.zeros_like(main)
    wsum = np.zeros_like(main)
    has = np.zeros(main.shape, bool)
    for f in fields:
        if f not in aux:
            continue
        a = aux[f]
        finite = np.isfinite(a)
        has |= finite
        w = weights[fields.index(f)] if isinstance(weights, np.ndarray) else 1.0
        fsum = fsum + np.where(finite, w * a, 0.0)
        wsum = wsum + np.where(finite, w, 0.0)
    mixed = np.where(has,
                     main * (1.0 - alpha) + alpha * np.divide(
                         fsum, np.maximum(wsum, 1e-12), out=np.zeros_like(main), where=wsum > 0),
                     main)
    return np.maximum(mixed, 0.0)


def fmean(fields, panel) -> tuple[tuple[str, ...], np.ndarray]:
    present = tuple(f for f in fields if "aux_" + f in panel.members)
    return present, np.ones(len(present)) / max(len(present), 1)


# --------------------------------------------------------------------------- #
def main() -> None:
    fits = {(w, h): load_fit(w, h) for w in ORDER for h in HORIZONS}
    avail = {w: [h for h in HORIZONS if fits[(w, h)] is not None] for w in ORDER}
    print("fit weeks available:", {w: hs for w, hs in avail.items() if hs}, flush=True)
    report = {"windows": {}, "summary": {}}
    for window in ORDER:
        hs = avail[window]
        if not hs:
            continue
        rows = {}
        for h in hs:
            try:
                panel = pt.load_panel(window, h)
            except FileNotFoundError:
                continue
            fit = fits[(window, h)]
            base_test = panel.mape(panel.member("hdsf_equal_weights"))
            row = {"base_equal3_test": float(base_test),
                   "fit_origins": int(len(fit["origins"]))}
            # ---- A: production-style in-sample selection -------------------
            sel = prod_select(fit)
            row["A_prod_select"] = {"fields": list(sel["fields"]),
                                    "alpha_selected": sel["alpha"],
                                    "val_mape": float(sel["val_mape"]),
                                    "field_gains": {k: float(v) for k, v in sel["gains"].items()}}
            fields, w = fmean(sel["fields"], panel)
            w = np.array([sel["field_weights"].get(f, 0.0) for f in fields])
            if w.sum() > 0:
                w = w / w.sum()
            for s in SHRINKS:
                pred = test_eval(panel, fields, w, s * sel["alpha"])
                m = float(panel.mape(pred))
                row[f"A_prod|s{s}"] = {"test_mape": m, "test_delta": m - base_test,
                                       "alpha_used": s * sel["alpha"]}
            # ---- B: fixed alpha priors -------------------------------------
            for fs_name in ("all", "gpu"):
                fields_fs = tuple(f for f in AUX if fs_name == "all" or f == "gpu_utilization")
                fields_fs, wfs = fmean(fields_fs, panel)
                for a in FIXED_ALPHAS:
                    pred = test_eval(panel, fields_fs, wfs, a)
                    m = float(panel.mape(pred))
                    row[f"B_fixed|{fs_name}|a{a:g}"] = {
                        "test_mape": m, "test_delta": m - base_test, "alpha_used": a}
            # ---- C: UCB protocol (own week + pooled last 3 fit weeks) -------
            idx = ORDER.index(window)
            for label, batches in (("own", [fit]),
                                   ("multi3", [fits[(ORDER[j], h)] for j in range(idx - 2, idx + 1)
                                               if fits[(ORDER[j], h)] is not None])):
                if label == "multi3" and len(batches) < 2:
                    continue
                fit_fields = tuple(f for f in AUX if all(f in b["aux"] for b in batches))
                if not fit_fields:
                    continue
                fields_fs = tuple(f for f in fit_fields if "aux_" + f in panel.members)
                for k in UCB_KS:
                    a, mean_delta = pick_ucb(batches, fit_fields, k)
                    pred = test_eval(panel, fields_fs, np.ones(max(len(fields_fs), 1)) / max(len(fields_fs), 1), a)
                    m = float(panel.mape(pred))
                    row[f"C_ucb|{label}|k{k}"] = {"alpha_used": a,
                                                  "val_ucb_mean_delta": mean_delta,
                                                  "test_mape": m, "test_delta": m - base_test}
            # ---- D: references ----------------------------------------------
            row["D_ref|prod_standard_power"] = {
                "test_mape": float(panel.mape(panel.member("standard_power")))
                if "standard_power" in panel.members else None}
            if row["D_ref|prod_standard_power"]["test_mape"] is not None:
                row["D_ref|prod_standard_power"]["test_delta_vs_equal3"] = \
                    row["D_ref|prod_standard_power"]["test_mape"] - base_test
            rows[h] = row
            print(f"{window} {h}: equal3={base_test:.4f} prod_sel a={sel['alpha']:.2f} "
                  f"fields={sel['fields']}", flush=True)
        report["windows"][window] = rows

    # ---- summary over dev windows -----------------------------------------
    proto_keys = set()
    for w in DEV:
        for h, row in report["windows"].get(w, {}).items():
            proto_keys |= {k for k in row if "|" in k and k != "D_ref|prod_standard_power"}
    summary = {}
    for h in HORIZONS:
        for pk in sorted(proto_keys):
            deltas, alphas, ok = [], [], True
            for w in DEV:
                row = report["windows"].get(w, {}).get(h)
                if not row or pk not in row:
                    ok = False
                    break
                deltas.append(row[pk]["test_delta"])
                alphas.append(row[pk].get("alpha_used", row[pk].get("alpha_selected")))
            if not ok:
                continue
            aug = report["windows"].get("august", {}).get(h, {}).get(pk)
            summary.setdefault(h, {})[pk] = {
                "dev_delta_mean": float(np.mean(deltas)),
                "dev_delta_worst": float(np.max(deltas)),
                "dev_delta_by_window": dict(zip(DEV, deltas)),
                "dev_alpha": dict(zip(DEV, alphas)),
                "august_delta": None if aug is None else aug["test_delta"],
            }
    report["summary"] = summary
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "aux_robust.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("\n== summary (dev mean / worst / august) ==")
    for h, protos in summary.items():
        print(f"-- {h}")
        best = sorted(protos.items(), key=lambda kv: kv[1]["dev_delta_mean"])
        for pk, v in best[:14]:
            aug = "n/a" if v["august_delta"] is None else f"{v['august_delta']:+.4f}"
            print(f"  {pk:28s} dev={v['dev_delta_mean']:+7.4f} worst={v['dev_delta_worst']:+7.4f} "
                  f"aug={aug:>8s} alpha={list(v['dev_alpha'].values())}")
    print("wrote", OUT / "aux_robust.json")


if __name__ == "__main__":
    main()
