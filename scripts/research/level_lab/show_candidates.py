import json

D = json.load(open("results/research/level_lab/stage3d_daylevel_dev.json", encoding="utf-8"))
W = list(D["windows"].keys())


def show(h, kind, cfg, gs):
    for base in ("main_equal", "equal3"):
        bs = [D["windows"][w]["horizons"][h]["base"][base] for w in W]
        for g in gs:
            vals = [D["windows"][w]["horizons"][h][kind][cfg][base][g] for w in W]
            imps = [b - v for b, v in zip(bs, vals)]
            s = " ".join(f"{w.replace('dev_w','w')}={i:+.3f}" for w, i in zip(W, imps))
            print(f"{h} {kind:6s} {cfg:14s} g={g:4s} {base:10s} "
                  f"mean={sum(imps)/len(imps):+.3f} worst={min(imps):+.3f} | {s}")


show("24h", "day", "lw_regime_g10", ["0.1", "0.15", "0.2", "0.25"])
show("24h", "window", "blend_w50", ["0.1", "0.15", "0.2"])
show("24h", "window", "blend_w75", ["0.1", "0.15", "0.2"])
show("24h", "window", "regime_g002", ["0.15", "0.2"])
show("3d", "day", "lw_regime_g10", ["0.1", "0.15", "0.2", "0.25"])
show("3d", "day", "lw_add_d10", ["0.15", "0.2", "0.25"])
show("3d", "window", "regime_g005", ["0.15", "0.2"])
