"""Mine stage3d_daylevel_dev.json: per-config/gamma dev tables + rule selection."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = json.load(open(HERE.parents[2] / "results/research/level_lab/stage3d_daylevel_dev.json",
                   encoding="utf-8"))
WINDOWS = list(D["windows"].keys())
GAMMAS = [str(g) for g in D["gammas"]]
BASES = ["main_equal", "equal3"]
HS = ["24h", "3d"]


def rows_for(h, base, kind):
    rows = []
    for cfg, per_base in D["windows"][WINDOWS[0]]["horizons"][h][kind].items():
        for g in GAMMAS:
            corr = [D["windows"][w]["horizons"][h][kind][cfg][base][g]
                    if base in D["windows"][w]["horizons"][h][kind][cfg] else None
                    for w in WINDOWS]
            if any(c is None for c in corr):
                continue
            basev = [D["windows"][w]["horizons"][h]["base"][base] for w in WINDOWS]
            imps = [b - c for b, c in zip(basev, corr)]
            rows.append((cfg, g, sum(imps) / len(imps), min(imps), imps))
    rows.sort(key=lambda r: -r[2])
    return rows


for h in HS:
    for base in BASES:
        print(f"\n===== {base} {h} =====")
        for kind, title in (("day", "day-piece"), ("window", "window-level")):
            print(f"-- {title} --")
            for cfg, g, mean, worst, imps in rows_for(h, base, kind)[:6]:
                s = " ".join(f"{w.replace('dev_w','w')}={i:+.3f}" for w, i in zip(WINDOWS, imps))
                print(f"   {cfg:16s} g={g:4s} mean={mean:+.3f} worst={worst:+.3f}  {s}")
            cons = [r for r in rows_for(h, base, kind) if r[3] >= -0.05][:4]
            for cfg, g, mean, worst, imps in cons:
                s = " ".join(f"{w.replace('dev_w','w')}={i:+.3f}" for w, i in zip(WINDOWS, imps))
                print(f"  *CONS* {cfg:16s} g={g:4s} mean={mean:+.3f} worst={worst:+.3f}  {s}")
            print()
