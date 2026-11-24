import json
from pathlib import Path

d = json.loads(Path("results/research/fusion_lab/aux_on_equal.json").read_text(encoding="utf-8"))
DEV = ["dev_w1", "dev_w2", "dev_w3", "dev_w4", "dev_w5"]
for key, s in d["summary"].items():
    h, main = key.split("|")
    b = s["dev_stable_best"]
    if not b:
        continue
    v = s["rules"][b]
    print(f"{h:5s} main={main:6s} best={b:18s} dev={v['dev_delta_mean']:+7.4f} "
          f"worst={v['dev_delta_worst']:+7.4f} aug={v['august_delta']:+7.4f}")
    print("        by window: " + " ".join(
        f"{w.replace('dev_w', 'w')}={v['dev_delta_by_window'][w]:+.3f}" for w in DEV))
    # also show a couple of runner-ups
    tops = sorted(s["rules"].items(), key=lambda kv: kv[1]["dev_delta_mean"])[:3]
    for r, rv in tops:
        print(f"        cand {r:18s} dev={rv['dev_delta_mean']:+7.4f} "
              f"worst={rv['dev_delta_worst']:+7.4f} aug={rv['august_delta']:+7.4f}")
