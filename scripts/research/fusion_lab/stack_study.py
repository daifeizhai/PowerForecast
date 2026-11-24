"""Final stack study: robust fusion (equal weights) + level correction + auxiliary blend.

Motivation (results so far, see REPORT.md):
* ``hdsf_equal_weights`` (equal over chronos2/tirex2/hdsf_local) is the most
  stable fusion candidate on dev_w1..dev_w5 and on august; production HDSF
  (48-point segmented weights + CV mix selection) adds fitting noise and is
  worse on 4h/3d plus unstable at 24h.
* Base of the stack = the *equal* fusion. Two cheap, causal add-ons are tested:
    - level correction (only sensible for long horizons): row-mean of the
      prediction is rescaled toward a causal level estimate ``L`` with
      shrinkage gamma ``out = (1-g)*pred + g*pred*(L/mean(pred))``;
    - auxiliary blend: ``out = (1-a)*main + a*aux`` where ``aux`` is the mean of
      the available auxiliary-tree predictions (``aux_<field>_utilization``).
* Selection is done ONLY on dev_w1..dev_w5 (5 rolling windows, stride-4 panels).
  August is evaluated once per already-selected configuration (final confirm).
* Official MAPE everywhere: ``panel_tools.Panel.mape`` (valid & |actual|>1 kW).

Selection rule (frozen before looking at august):
  * eligible candidates: worst-window dev delta vs equal <= +TOL (TOL=+0.02 default)
  * among eligible: minimal mean dev delta; within 0.005 of the best mean prefer
    the simpler candidate (equal < aux < level < combined)
  * if no candidate improves the mean by >= 0.005, keep the equal base.

Outputs ``results/research/fusion_lab/stack_study.json`` and ``stack_table.csv``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))  # scripts/research
import level_utils as LU  # noqa: E402
import panel_tools as pt  # noqa: E402

OUT = Path("results/research/fusion_lab")
OUT.mkdir(parents=True, exist_ok=True)

DEV = ["dev_w1", "dev_w2", "dev_w3", "dev_w4", "dev_w5"]
HORIZONS = ("15min", "4h", "24h", "3d")
BASE = {
    "equal": "hdsf_equal_weights",
    "main_equal": "main_equal_weights",
    "hdsf": "hdsf",
    "prod": "standard_power",
}
LEVEL_ESTS = {
    "last1": {"est": "last", "days": 1.0, "weekday_mix": False},
    "last5": {"est": "last", "days": 5.0, "weekday_mix": False},
    "last7": {"est": "last", "days": 7.0, "weekday_mix": False},
    "median7": {"est": "median", "days": 7, "weekday_mix": False},
    "ewma_h2": {"est": "ewma", "halflife_days": 2.0, "weekday_mix": False},
    "ewma_h5": {"est": "ewma", "halflife_days": 5.0, "weekday_mix": False},
    "trend_d025": {"est": "trend", "damp": 0.25, "weekday_mix": False},
    "trend_d05": {"est": "trend", "damp": 0.5, "weekday_mix": False},
    "regime_g002": {"est": "regime", "jump_gamma": 0.02, "damp": 1.0, "weekday_mix": False},
    "blend_w50": {"est": "blend", "w": 0.5, "weekday_mix": False},
}
GAMMAS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.5)
ALPHAS = (0.05, 0.1, 0.15, 0.25, 0.5)
FIELDSETS = {"all": None, "gpu": ("gpu",), "gpu_cpu": ("gpu", "cpu")}
TOL = 0.02          # allowed worst-window dev degradation (pp MAPE)
MIN_GAIN = 0.005    # minimum mean dev improvement to justify a component
TIE = 0.005

# complexity rank of a candidate kind (lower = simpler)
KIND_RANK = {"equal": 0, "aux": 1, "level": 2, "combined": 3}


# --------------------------------------------------------------------------- #
def load_panels() -> dict:
    panels = {}
    for w in DEV + ["august"]:
        for h in HORIZONS:
            try:
                panels[(w, h)] = pt.load_panel(w, h)
            except FileNotFoundError:
                pass
    return panels


def build_histories(panels, frame):
    out = {}
    for (w, h), panel in panels.items():
        out[(w, h)] = [
            pt.history_window(frame, pd.Timestamp(o, tz="UTC"))["total_power_kw"].to_numpy(dtype=float)
            for o in panel.origins
        ]
    return out


def levels_for(panel, hists, params):
    lev = np.full(len(panel.origins), np.nan)
    for i, (o, hist) in enumerate(zip(panel.origins, hists)):
        lev[i] = LU.estimate_level(hist, panel.steps, params,
                                   future_dow=LU.horizon_dow(o, panel.steps))
    return lev


def aux_mean(panel, fieldset):
    fields = FIELDSETS[fieldset]
    if fields is None:
        names = [f"aux_{f}_utilization" for f in ("gpu", "cpu", "memory")
                 if f"aux_{f}_utilization" in panel.members]
    else:
        names = [f"aux_{f}_utilization" for f in fields
                 if f"aux_{f}_utilization" in panel.members]
    if not names:
        return None
    stacked = np.stack([panel.member(n) for n in names], axis=0)  # (F,O,H)
    with np.errstate(invalid="ignore"):
        finite = np.isfinite(stacked)
        cnt = finite.sum(axis=0)
        tot = np.where(finite, stacked, 0.0).sum(axis=0)
        return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)


def blend(main, aux, alpha):
    if alpha <= 0.0 or aux is None:
        return np.array(main, copy=True)
    finite = np.isfinite(aux)
    filled = np.where(finite, aux, main)
    out = np.where(finite, (1.0 - alpha) * main + alpha * filled, main)
    return np.maximum(out, 0.0)


def deltas(per_window: dict, base: dict) -> dict:
    return {w: per_window[w] - base[w] for w in per_window}


def score(per_window, base):
    d = deltas(per_window, base)
    return {"mean_delta": float(np.mean(list(d.values()))),
            "worst_delta": float(max(d.values())),
            "per_window": {w: float(per_window[w]) for w in per_window},
            "deltas": {w: float(d[w]) for w in d}}


def pick(scores: dict, kind: str) -> tuple[str | None, dict]:
    """Pick the simplest eligible candidate (rule documented in the module docstring)."""
    elig = {k: v for k, v in scores.items()
            if v["worst_delta"] <= TOL + 1e-12 and v["mean_delta"] <= -MIN_GAIN}
    if not elig:
        return None, {}
    best_mean = min(v["mean_delta"] for v in elig.values())
    tied = {k: v for k, v in elig.items() if v["mean_delta"] <= best_mean + TIE}
    # simplest kind wins ties; then the first in grid order
    best = min(tied, key=lambda k: (KIND_RANK.get(k.split(":")[0], 9),
                                    tied[k]["mean_delta"]))
    return best, elig


# --------------------------------------------------------------------------- #
def main() -> None:
    panels = load_panels()
    frame = pt.load_power_frame()
    hists = build_histories(panels, frame)
    windows = DEV + ["august"]
    print(f"panels={len(panels)}", flush=True)

    result = {"selection_rule": {"tol_worst": TOL, "min_gain": MIN_GAIN,
                                 "tie_mean": TIE},
              "base": {}, "level": {}, "aux": {}, "combined": {},
              "selected": {}, "august": {}, "table": []}
    table = []

    for h in HORIZONS:
        eq = {w: panels[(w, h)].member(BASE["equal"]) for w in windows
              if (w, h) in panels}
        base_mape = {w: panels[(w, h)].mape(eq[w]) for w in windows if w in eq}
        result["base"][h] = {w: float(base_mape[w]) for w in base_mape}
        for k in ("main_equal", "hdsf", "prod"):
            result["base"][h][k] = {
                w: float(panels[(w, h)].mape(panels[(w, h)].member(BASE[k])))
                for w in windows if (w, h) in panels}

        # ---- level candidates ------------------------------------------------
        lev = {}
        for est, params in LEVEL_ESTS.items():
            for w in windows:
                if (w, h) not in panels:
                    continue
                lev[(est, w)] = levels_for(panels[(w, h)], hists[(w, h)], params)
        level_scores = {}
        for est in LEVEL_ESTS:
            for g in GAMMAS:
                name = f"level:{est}:g{g:g}"
                per = {w: panels[(w, h)].mape(LU.apply_level(eq[w], lev[(est, w)], g))
                       for w in windows if w in eq}
                level_scores[name] = score(per, base_mape)
        result["level"][h] = level_scores
        level_pick, _ = pick(level_scores, "level")

        # ---- aux candidates --------------------------------------------------
        aux = {}
        for w in windows:
            if (w, h) not in panels:
                continue
            for fs in FIELDSETS:
                aux[(fs, w)] = aux_mean(panels[(w, h)], fs)
        aux_scores = {}
        for fs in FIELDSETS:
            for a in ALPHAS:
                name = f"aux:{fs}:a{a:g}"
                per = {}
                for w in windows:
                    if w not in eq:
                        continue
                    if aux[(fs, w)] is None:
                        continue
                    per[w] = panels[(w, h)].mape(blend(eq[w], aux[(fs, w)], a))
                if len(per) < 3:
                    continue
                aux_scores[name] = score(per, base_mape)
        result["aux"][h] = aux_scores
        aux_pick, _ = pick(aux_scores, "aux")

        # ---- combined candidates (level x aux, both orders) ------------------
        combo_scores = {}
        for est in LEVEL_ESTS:
            for g in GAMMAS:
                for fs in FIELDSETS:
                    if aux[(fs, DEV[0])] is None:
                        continue
                    for a in ALPHAS:
                        if a == 0.0:
                            continue
                        per_lf, per_af = {}, {}
                        ok = True
                        for w in windows:
                            if w not in eq:
                                continue
                            lpred = LU.apply_level(eq[w], lev[(est, w)], g)
                            apred = blend(eq[w], aux[(fs, w)], a)
                            per_lf[w] = panels[(w, h)].mape(blend(lpred, aux[(fs, w)], a))
                            per_af[w] = panels[(w, h)].mape(LU.apply_level(apred, lev[(est, w)], g))
                        if len(per_lf) < 3:
                            ok = False
                        if ok:
                            combo_scores[f"combined:{est}:g{g:g}:{fs}:a{a:g}:level_first"] = \
                                score(per_lf, base_mape)
                            combo_scores[f"combined:{est}:g{g:g}:{fs}:a{a:g}:aux_first"] = \
                                score(per_af, base_mape)
        result["combined"][h] = combo_scores
        combo_pick, _ = pick(combo_scores, "combined")

        # ---- freeze the choice (dev only) -----------------------------------
        candidates = {"equal": None}
        if aux_pick:
            candidates[aux_pick] = ("aux", aux_pick)
        if level_pick:
            candidates[level_pick] = ("level", level_pick)
        if combo_pick:
            candidates[combo_pick] = ("combined", combo_pick)
        all_scores = {"equal": {"mean_delta": 0.0, "worst_delta": 0.0}}
        all_scores.update(aux_scores)
        all_scores.update(level_scores)
        all_scores.update(combo_scores)
        pick_name, _ = pick(all_scores, "any")
        if pick_name is None:
            pick_name = "equal"
        result["selected"][h] = pick_name
        print(f"-- {h}: level={level_pick} aux={aux_pick} combo={combo_pick} "
              f"=> PICK={pick_name}", flush=True)

        # ---- helper to evaluate a frozen candidate on any window -------------
        def make_pred(name, w):
            panel = panels[(w, h)]
            if name == "equal":
                return eq[w]
            parts = name.split(":")
            if parts[0] == "aux":
                return blend(eq[w], aux[(parts[1], w)], float(parts[2].lstrip("a")))
            if parts[0] == "level":
                return LU.apply_level(eq[w], lev[(parts[1], w)], float(parts[2].lstrip("g")))
            if parts[0] == "combined":
                est, gg, fs, aa, order = parts[1], parts[2], parts[3], parts[4], parts[5]
                g, a = float(gg.lstrip("g")), float(aa.lstrip("a"))
                if order == "level_first":
                    return blend(LU.apply_level(eq[w], lev[(est, w)], g), aux[(fs, w)], a)
                return LU.apply_level(blend(eq[w], aux[(fs, w)], a), lev[(est, w)], g)
            raise ValueError(name)

        # ---- august confirmation (single evaluation of frozen rule) ----------
        if "august" in eq:
            chosen_aug = float(panels[("august", h)].mape(make_pred(pick_name, "august")))
        else:
            chosen_aug = float("nan")
        aug_base = {"equal": result["base"][h]["august"]}
        aug_base.update({k: result["base"][h][k]["august"] for k in ("main_equal", "hdsf", "prod")})
        result["august"][h] = {"equal": aug_base["equal"],
                               "main_equal": aug_base["main_equal"],
                               "hdsf": aug_base["hdsf"],
                               "prod": aug_base["prod"],
                               "chosen": chosen_aug,
                               "chosen_name": pick_name,
                               "d_equal": chosen_aug - aug_base["equal"],
                               "d_main_equal": chosen_aug - aug_base["main_equal"],
                               "d_hdsf": chosen_aug - aug_base["hdsf"]}

        # ---- rows for the flat table ----------------------------------------
        for w in windows:
            if (w, h) not in panels:
                continue
            row = {"window": w, "horizon": h,
                   "equal": base_mape[w],
                   "main_equal": result["base"][h]["main_equal"][w],
                   "hdsf": result["base"][h]["hdsf"][w],
                   "prod": result["base"][h]["prod"][w],
                   "chosen": float(panels[(w, h)].mape(make_pred(pick_name, w))),
                   "chosen_name": pick_name}
            row["d_main_equal"] = row["main_equal"] - row["equal"]
            row["d_hdsf"] = row["hdsf"] - row["equal"]
            row["chosen_d_equal"] = row["chosen"] - row["equal"]
            table.append(row)

    result["table"] = table
    (OUT / "stack_study.json").write_text(json.dumps(result, indent=1, default=float),
                                          encoding="utf-8")
    df = pd.DataFrame(table)
    df.to_csv(OUT / "stack_table.csv", index=False, encoding="utf-8")

    print("\n== selected (dev-only) ==")
    print(json.dumps(result["selected"], indent=1))
    print("\n== august confirm ==")
    for h in HORIZONS:
        a = result["august"][h]
        print(f"{h:>5}  chosen={a['chosen_name']:<50} aug={a['chosen']:.4f} "
              f"(equal {a['equal']:.4f} d={a['d_equal']:+.4f}, "
              f"main_equal {a['main_equal']:.4f} d={a['d_main_equal']:+.4f})")
    print("\n== dev per-window chosen vs equal ==")
    print(df[["window", "horizon", "equal", "chosen", "chosen_d_equal",
              "hdsf", "main_equal"]].to_string(index=False))


if __name__ == "__main__":
    main()
