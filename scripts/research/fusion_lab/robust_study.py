"""Robust HDSF weight-protocol study on the dev-window fit/test panels.

Primary protocol (identical to production): fit HDSF weights on each window's
validation week ``results/research/panel/<window>/fit_<horizon>.npz`` (stride 4,
the density the dev runs used), then evaluate on the window's test panel.

Candidate protocols (all weight selection is done *on fit data only* via purged
CV, never on the test panel):
  equal            equal weights over the three members (reference)
  prod             production: 48-lead segmented weights + CV-selected
                   foundation-vs-with_local mix
  prod_shrink_pred  production hdsf prediction shrunk towards the equal
                   prediction: (1-l)*hdsf + l*equal, (mix, l) chosen on CV
  prod_shrink_w    48-lead weights shrunk towards equal weights,
                   (mix, l) chosen on CV
  global           single global weight vector over the full horizon
  seg_foundation   production with mix=0 (foundation members only)
  seg_with_local   production with mix=1 (all three members)
  seg24/seg96      different segment lengths, (mix, l) chosen on CV
  multiN           same 48-lead protocol fitted on the pooled last N fit weeks
                   (causal: earlier windows' validation_end <= current
                   train_end), optional prediction shrink
  foundation_equal equal over the two foundation members only
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "research"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from panel_tools import load_panel  # noqa: E402
import hdsf_core as H  # noqa: E402

PANEL = ROOT / "results" / "research" / "panel"
OUT = ROOT / "results" / "research" / "fusion_lab"
HORIZONS = ["15min", "4h", "24h", "3d"]
BASE_MEMBERS = ("chronos2", "tirex2")
LOCAL = "hdsf_local"

WINDOWS = {
    "dev_w1": ROOT / "results/research/dev_runs/20261124T082633Z_4128d9",
    "dev_w2": ROOT / "results/research/dev_runs/20261124T082633Z_a4428b",
    "dev_w3": ROOT / "results/research/dev_runs/20261124T083003Z_6da488",
    "dev_w4": ROOT / "results/research/dev_runs/20261124T083403Z_ec1b1d",
    "dev_w5": ROOT / "results/research/dev_runs/20261124T083413Z_527884",
    "august": ROOT / "results/runs/20261123T082136Z_669de9",
}
ORDER = ["dev_w1", "dev_w2", "dev_w3", "dev_w4", "dev_w5", "august"]
DEV = ORDER[:5]

MIX_GRID = np.linspace(0.0, 1.0, 41)
LAM_GRID = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0])


# ---------------------------------------------------------------- data loading
def load_fit_batch(window: str, horizon: str) -> dict | None:
    path = PANEL / window / f"fit_{horizon}.npz"
    if not path.exists():
        return None
    z = np.load(path)
    members = [str(m) for m in z["members"]]
    idx = {m: i for i, m in enumerate(members)}
    need = list(BASE_MEMBERS) + [LOCAL]
    if any(m not in idx for m in need):
        raise KeyError(f"{window}/{horizon}: fit members {members} missing {need}")
    preds = {m: z["predictions"][:, :, idx[m]].astype(np.float64) for m in need}
    origins = np.asarray(z["origins_ns"]).astype("datetime64[ns]").astype(np.int64)
    return {
        "window": window, "horizon": horizon, "origins": origins,
        "actual": z["actual"].astype(np.float64),
        "valid": z["valid"].astype(bool),
        "preds": preds,
    }


def concat_batches(batches: list[dict]) -> dict:
    return {
        "window": "+".join(b["window"] for b in batches),
        "horizon": batches[0]["horizon"],
        "origins": np.concatenate([b["origins"] for b in batches]),
        "actual": np.concatenate([b["actual"] for b in batches]),
        "valid": np.concatenate([b["valid"] for b in batches]),
        "preds": {m: np.concatenate([b["preds"][m] for b in batches])
                  for m in batches[0]["preds"]},
    }


def batch_matrices(batch: dict):
    base = np.stack([batch["preds"][m] for m in BASE_MEMBERS], axis=-1)
    combined = np.concatenate([base, batch["preds"][LOCAL][..., None]], axis=-1)
    return base, combined


def eval_arrays(window: str, horizon: str):
    p = load_panel(window, horizon)
    base = np.stack([p.member(m) for m in BASE_MEMBERS], axis=-1).astype(np.float64)
    local = p.member(LOCAL).astype(np.float64)
    combined = np.concatenate([base, local[..., None]], axis=-1)
    return p, base, combined


# ------------------------------------------------------------ fitting helpers
def _fold_fits(batch: dict, seg: int, n_folds: int = 5):
    base, combined = batch_matrices(batch)
    actual, valid, origins = batch["actual"], batch["valid"], batch["origins"]
    ff = []
    for training, held in H.purged_folds(origins, base.shape[1], n_folds):
        tm = valid[training]
        if not all(tm[:, s:s + seg].any() for s in range(0, base.shape[1], seg)):
            continue
        fa = H.fit_segments(base[training], actual[training], tm, seg)
        fb = H.fit_segments(combined[training], actual[training], tm, seg)
        ff.append((fa, fb, held))
    return ff


def _cv_predictions(batch, base, combined, folds, seg, lam, kind):
    """kind in {'none','pred','weight'} -> pooled CV arrays for a and b."""
    cv_a = np.zeros(base.shape[:2])
    cv_b = np.zeros(base.shape[:2])
    covered = np.zeros(base.shape[0], dtype=bool)
    actual, valid = batch["actual"], batch["valid"]
    scored = valid & (np.abs(actual) > 1.0)
    n_base, n_all = base.shape[-1], combined.shape[-1]
    eq_a = np.full(n_base, 1.0 / n_base)
    eq_b = np.full(n_all, 1.0 / n_all)
    for fa, fb, held in folds:
        if kind == "weight":
            fa = (1 - lam) * fa + lam * eq_a
            fb = (1 - lam) * fb + lam * eq_b
        pred_a = H.apply_segments(base[held], fa, seg)
        pred_b = H.apply_segments(combined[held], fb, seg)
        if kind == "pred":
            eq = combined[held].mean(axis=-1)
            pred_a = (1 - lam) * pred_a + lam * eq
            pred_b = (1 - lam) * pred_b + lam * eq
        cv_a[held] = pred_a
        cv_b[held] = pred_b
        covered[held] = scored[held].any(axis=1)
    return cv_a, cv_b, covered


def _select_mix_lam(cv_a, cv_b, covered, batch, full_a, full_b,
                    mix_grid=MIX_GRID, mode: str = "tolerance",
                    tol: float = 0.005):
    """Production rule: CV-best + tol tolerance -> min fit-week MAPE.

    mode='cvmin' is the plain CV minimum (candidate): shows the value of the
    production tie-break.
    """
    actual, valid = batch["actual"], batch["valid"]
    scored = valid & (np.abs(actual) > 1.0)
    covered_any = covered & scored.any(axis=1)
    row, col = np.nonzero(scored & covered_any[:, None])
    if not len(row):
        raise ValueError("no covered scored leads")
    y = actual[row, col]
    counts = np.bincount(row, minlength=len(actual))
    fitted_y = actual[scored]
    fitted_a, fitted_b = full_a[scored], full_b[scored]
    rows = []
    for mix in mix_grid:
        pred = (1 - mix) * cv_a[row, col] + mix * cv_b[row, col]
        err = np.abs(y - pred) / np.abs(y)
        origin_error = np.bincount(row, weights=err, minlength=len(actual))
        cv_mape = float(100 * np.mean(origin_error[covered_any] / counts[covered_any]))
        fit_pred = (1 - mix) * fitted_a + mix * fitted_b
        fit_mape = float(100 * np.mean(np.abs(fitted_y - fit_pred) / np.abs(fitted_y)))
        rows.append((float(mix), cv_mape, fit_mape))
    best = min(r[1] for r in rows)
    if mode == "cvmin":
        chosen = min(rows, key=lambda r: r[1])
    else:
        chosen = min((r for r in rows if r[1] <= best + tol), key=lambda r: r[2])
    return chosen[0], chosen[1], rows


def fit_candidate(batch: dict, *, segment_points: int = 48, shrink: str | None = None,
                  fixed_mix: float | None = None, n_folds: int = 5,
                  mode: str = "tolerance", tol: float = 0.005) -> dict:
    """Returns a state dict usable by apply_candidate().

    mode='tolerance' reproduces the production mix rule (CV best within .005
    then min fit-week MAPE); mode='cvmin' is the plain CV minimum.
    """
    base, combined = batch_matrices(batch)
    actual, valid = batch["actual"], batch["valid"]
    seg = segment_points
    weights_a = H.fit_segments(base, actual, valid, seg)
    weights_b = H.fit_segments(combined, actual, valid, seg)
    horizon = base.shape[1]
    global_w = H.fit_segments(combined, actual, valid, horizon)
    full_a = H.apply_segments(base, weights_a, seg)
    full_b = H.apply_segments(combined, weights_b, seg)
    folds = _fold_fits(batch, seg, n_folds)
    state = {
        "segment_points": seg, "weights_a": weights_a, "weights_b": weights_b,
        "global_weights": global_w, "shrink": shrink, "lam": 0.0,
        "mix": 0.5, "cv_mape": None, "mode": mode, "tol": tol,
    }
    if fixed_mix is not None:
        state["mix"] = float(fixed_mix)
        return state
    if shrink is None:
        cv_a, cv_b, covered = _cv_predictions(batch, base, combined, folds, seg,
                                              0.0, "none")
        mix, cv_mape, _ = _select_mix_lam(cv_a, cv_b, covered, batch, full_a,
                                          full_b, mode=mode, tol=tol)
        state.update(mix=mix, cv_mape=cv_mape)
    else:
        best = None
        for lam in LAM_GRID:
            cv_a, cv_b, covered = _cv_predictions(batch, base, combined, folds,
                                                  seg, lam, shrink)
            mix, cv_mape, _ = _select_mix_lam(cv_a, cv_b, covered, batch,
                                              full_a, full_b, mode=mode, tol=tol)
            if best is None or cv_mape < best[2] - 1e-12:
                best = (float(lam), float(mix), float(cv_mape))
        state.update(lam=best[0], mix=best[1], cv_mape=best[2])
    return state


def apply_candidate(state: dict, base_eval, combined_eval) -> dict:
    seg = state["segment_points"]
    a = H.apply_segments(base_eval, np.asarray(state["weights_a"]), seg)
    b = H.apply_segments(combined_eval, np.asarray(state["weights_b"]), seg)
    g = H.apply_segments(combined_eval, np.asarray(state["global_weights"]),
                         base_eval.shape[1])
    eq = combined_eval.mean(axis=-1)
    mix = state["mix"]
    pred = (1 - mix) * a + mix * b
    out = {"hdsf": pred, "a": a, "b": b, "g": g, "equal": eq,
           "foundation_equal": base_eval.mean(axis=-1)}
    shrink = state.get("shrink")
    if shrink == "pred" and state["lam"] > 0:
        out["shrink_pred"] = (1 - state["lam"]) * pred + state["lam"] * eq
    elif shrink == "weight" and state["lam"] > 0:
        n_base, n_all = base_eval.shape[-1], combined_eval.shape[-1]
        wa = (1 - state["lam"]) * np.asarray(state["weights_a"]) + \
            state["lam"] * np.full(n_base, 1.0 / n_base)
        wb = (1 - state["lam"]) * np.asarray(state["weights_b"]) + \
            state["lam"] * np.full(n_all, 1.0 / n_all)
        a2 = H.apply_segments(base_eval, wa, seg)
        b2 = H.apply_segments(combined_eval, wb, seg)
        out["shrink_weight"] = (1 - mix) * a2 + mix * b2
    return out


def main() -> None:
    fit_available = {w: any((PANEL / w / f"fit_{h}.npz").exists() for h in HORIZONS)
                     for w in ORDER}
    print("fit batches available:", fit_available)

    results = {"windows": {}, "calibration_check": {}}
    for window in ORDER:
        if not fit_available[window]:
            continue
        run = WINDOWS[window]
        model_path = run / "deploy/model/model.json"
        frozen = json.loads(model_path.read_text(encoding="utf-8")) if model_path.exists() else {}
        results["windows"][window] = {}
        for h in HORIZONS:
            batch = load_fit_batch(window, h)
            if batch is None:
                continue
            p, base_eval, combined_eval = eval_arrays(window, h)
            row = {"n_fit_origins": int(len(batch["origins"])),
                   "n_test_origins": int(len(p.origins))}
            # --- calibration reproduction check ---
            cal = frozen.get("hdsf_states", {}).get(h, {}).get("calibration")
            if cal is not None:
                try:
                    refit = fit_candidate(batch)
                    row["cal_check"] = {
                        "mix_refit": refit["mix"], "mix_frozen": float(cal["mix"]),
                        "foundation_maxdiff": float(np.max(np.abs(
                            refit["weights_a"] - np.asarray(cal["foundation"])))),
                        "with_local_maxdiff": float(np.max(np.abs(
                            refit["weights_b"] - np.asarray(cal["with_local"])))),
                        "global_maxdiff": float(np.max(np.abs(
                            refit["global_weights"] - np.asarray(cal["global_weights"])))),
                    }
                except Exception as exc:  # noqa: BLE001
                    row["cal_check"] = {"error": repr(exc)}
            # --- frozen-state replay (status quo, no refit) ---
            if cal is not None:
                try:
                    a_f = H.apply_segments(base_eval, np.asarray(cal["foundation"]), 48)
                    b_f = H.apply_segments(combined_eval, np.asarray(cal["with_local"]), 48)
                    mf = float(cal["mix"])
                    row["frozen_hdsf"] = p.mape(np.maximum((1 - mf) * a_f + mf * b_f, 0.0))
                except Exception as exc:  # noqa: BLE001
                    row["frozen_error"] = repr(exc)
            # --- candidates ---
            cands = {}
            cands["prod"] = fit_candidate(batch)
            cands["prod_cvmin"] = fit_candidate(batch, mode="cvmin")
            cands["prod_tol02"] = fit_candidate(batch, tol=0.02)
            cands["prod_tol10"] = fit_candidate(batch, tol=0.10)
            cands["prod_shrink_pred"] = fit_candidate(batch, shrink="pred")
            cands["prod_shrink_weight"] = fit_candidate(batch, shrink="weight")
            cands["seg_foundation"] = fit_candidate(batch, fixed_mix=0.0)
            cands["seg_with_local"] = fit_candidate(batch, fixed_mix=1.0)
            cands["seg24"] = fit_candidate(batch, segment_points=24)
            cands["seg96"] = fit_candidate(batch, segment_points=96)
            cands["global"] = fit_candidate(batch, fixed_mix=1.0)
            # multi-window (causal pooling of earlier fit weeks)
            idx = ORDER.index(window)
            for n in (2, 3, 4):
                sub = [w for w in ORDER[:idx + 1] if fit_available[w]][-n:]
                if len(sub) < n or any(load_fit_batch(w, h) is None for w in sub):
                    continue
                pooled = concat_batches([load_fit_batch(w, h) for w in sub])
                try:
                    cands[f"multi{n}"] = fit_candidate(pooled)
                    cands[f"multi{n}_shrink"] = fit_candidate(pooled, shrink="pred")
                    cands[f"multi{n}_cvmin"] = fit_candidate(pooled, mode="cvmin")
                    cands[f"multi{n}_tol10"] = fit_candidate(pooled, tol=0.10)
                except Exception as exc:  # noqa: BLE001
                    print(f"[warn] multi{n} {window} {h}: {exc!r}")

            names = ["equal", "foundation_equal", "frozen_hdsf", "prod",
                     "prod_cvmin", "prod_tol02", "prod_tol10",
                     "prod_shrink_pred", "prod_shrink_weight", "seg_foundation",
                     "seg_with_local", "seg24", "seg96", "global"] + \
                    [k for k in cands if k.startswith("multi")]
            for name in names:
                if name == "frozen_hdsf":
                    continue
                if name in ("equal", "foundation_equal"):
                    pred = (combined_eval.mean(axis=-1) if name == "equal"
                            else base_eval.mean(axis=-1))
                elif name == "global":
                    st = cands["global"]
                    pred = H.apply_segments(
                        combined_eval, np.asarray(st["global_weights"]),
                        base_eval.shape[1])
                else:
                    st = cands[name]
                    ap = apply_candidate(st, base_eval, combined_eval)
                    if name.endswith("_shrink") and "shrink_pred" in ap:
                        pred = ap["shrink_pred"]
                    elif name == "prod_shrink_pred" and "shrink_pred" in ap:
                        pred = ap["shrink_pred"]
                    elif name == "prod_shrink_weight" and "shrink_weight" in ap:
                        pred = ap["shrink_weight"]
                    else:
                        pred = ap["hdsf"]
                row[name] = p.mape(np.maximum(pred, 0.0))
                if name.startswith("prod") or name.startswith("multi") or name in (
                        "seg_foundation", "seg_with_local", "seg24", "seg96"):
                    st = cands[name]
                    row[name + "_mix"] = st["mix"]
                    row[name + "_lam"] = st["lam"]
            results["windows"][window][h] = row
            keys = sorted(k for k in row if isinstance(row[k], float))
            print(f"{window} {h}: " + "  ".join(f"{k}={row[k]:.4f}" for k in keys))

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "robust_study.json").write_text(json.dumps(results, indent=1,
                                                      ensure_ascii=False), encoding="utf-8")
    summarize(results)
    print("wrote", OUT / "robust_study.json")


def summarize(results: dict) -> None:
    known = ["equal", "foundation_equal", "frozen_hdsf", "prod", "prod_cvmin",
             "prod_tol02", "prod_tol10", "prod_shrink_pred", "prod_shrink_weight",
             "seg_foundation", "seg_with_local", "seg24", "seg96", "global"]
    for n in (2, 3, 4):
        known += [f"multi{n}", f"multi{n}_shrink", f"multi{n}_cvmin",
                  f"multi{n}_tol10"]
    print("\n=== dev-window mean MAPE and delta vs equal / vs prod ===")
    for h in HORIZONS:
        rows = [(w, results["windows"][w][h]) for w in DEV
                if w in results["windows"] and h in results["windows"][w]
                and "equal" in results["windows"][w][h]
                and "prod" in results["windows"][w][h]]
        if not rows:
            continue
        eqs_all = np.asarray([r["equal"] for _, r in rows])
        prs_all = np.asarray([r["prod"] for _, r in rows])
        print(f"-- {h} (dev mean equal={eqs_all.mean():.4f}, prod={prs_all.mean():.4f})")
        for c in known:
            vals, eqs, prs = [], [], []
            for i, (_, r) in enumerate(rows):
                v = r.get(c)
                if v is None or not np.isfinite(v):
                    continue
                vals.append(v); eqs.append(eqs_all[i]); prs.append(prs_all[i])
            if len(vals) < 2 and len(rows) > 1:
                continue
            if not vals:
                continue
            vals = np.asarray(vals); eqs = np.asarray(eqs); prs = np.asarray(prs)
            print(f"   {c:22s} mean={vals.mean():7.4f} d_eq={vals.mean()-eqs.mean():+7.4f} "
                  f"d_prod={vals.mean()-prs.mean():+7.4f} worst_d_eq={np.max(vals-eqs):+7.4f} "
                  f"wins={int(np.sum(vals < eqs))}/{len(vals)}")


if __name__ == "__main__":
    main()



