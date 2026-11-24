"""Mine stage3c_daylevel_dev.json: per-config/gamma dev tables + selection.

Improvement = base - corrected (pp, positive good). Selection criteria per Lead:
(a) conservative: worst window >= -0.05pp
(b) aggressive: best mean improvement (report worst)
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parents[2] / "results" / "research" / "level_lab"
D = json.load(open(RES / "stage3c_daylevel_dev.json", encoding="utf-8"))

WINDOWS = list(D["windows"].keys())
CONFIGS = D["configs"]
GAMMAS = [str(g) for g in D["gammas"]]
BASES = ["main_equal", "equal3"]
HORIZONS = ["24h", "3d"]


def base_of(w, h, base):
    return D["windows"][w]["horizons"][h]["base"][base]


def cell(w, h, base, cfg, g):
    try:
        return D["windows"][w]["horizons"][h]["corrected"][cfg][base][g]
    except KeyError:
        return None


def table(h, base):
    rows = []
    for cfg in CONFIGS:
        for g in GAMMAS:
            vals = [cell(w, h, base, cfg, g) for w in WINDOWS]
            if any(v is None for v in vals):
                continue
            imps = [base_of(w, h, base) - v for w, v in zip(WINDOWS, vals)]
            rows.append((cfg, g, sum(imps) / len(imps), min(imps), imps, vals))
    rows.sort(key=lambda r: -r[2])
    return rows


out = {}
for h in HORIZONS:
    for base in BASES:
        print(f"\n=== {base} {h} (dev strict base: "
              + " ".join(f"{w}={base_of(w,h,base):.3f}" for w in WINDOWS) + ")")
        rows = table(h, base)
        print(f"{'config':14s} {'g':5s} {'mean':>7s} {'worst':>7s}  per-window improvement")
        for cfg, g, mean, worst, imps, vals in rows[:8]:
            s = " ".join(f"{w.replace('dev_w','w')}={i:+.3f}" for w, i in zip(WINDOWS, imps))
            print(f"{cfg:14s} {g:5s} {mean:+7.3f} {worst:+7.3f}  {s}")
        # conservative candidates
        cons = [r for r in rows if r[3] >= -0.05][:5]
        print("  conservative (worst>=-0.05):")
        for cfg, g, mean, worst, imps, vals in cons:
            s = " ".join(f"{w.replace('dev_w','w')}={i:+.3f}" for w, i in zip(WINDOWS, imps))
            print(f"  {cfg:14s} {g:5s} {mean:+7.3f} {worst:+7.3f}  {s}")
        out[f"{base}|{h}"] = [
            {"config": cfg, "gamma": float(g), "mean_imp": round(mean, 4),
             "worst_imp": round(worst, 4),
             "corr": {w: round(v, 4) for w, v in zip(WINDOWS, vals)},
             "imp": {w: round(i, 4) for w, i in zip(WINDOWS, imps)}}
            for cfg, g, mean, worst, imps, vals in rows
        ]

# Also check gamma=0 sanity: corrected should equal base exactly under gamma 0 (not in grid)
json.dump(out, open(RES / "stage3c_selection.json", "w", encoding="utf-8"), indent=1)
print("\nwrote stage3c_selection.json")
