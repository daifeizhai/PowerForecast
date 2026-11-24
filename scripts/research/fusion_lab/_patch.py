from pathlib import Path
p = Path("scripts/research/fusion_lab/aux_robust.py")
s = p.read_text(encoding="utf-8")
old = '''                fields_fs, _ = fmean(AUX, panel)
                for k in UCB_KS:
                    a, mean_delta = pick_ucb(batches, fields_fs, k)
                    pred = test_eval(panel, fields_fs, np.ones(len(fields_fs)) / len(fields_fs), a)'''
new = '''                fit_fields = tuple(f for f in AUX if all(f in b["aux"] for b in batches))
                if not fit_fields:
                    continue
                fields_fs = tuple(f for f in fit_fields if "aux_" + f in panel.members)
                for k in UCB_KS:
                    a, mean_delta = pick_ucb(batches, fit_fields, k)
                    pred = test_eval(panel, fields_fs, np.ones(max(len(fields_fs), 1)) / max(len(fields_fs), 1), a)'''
assert old in s
s = s.replace(old, new)
p.write_text(s, encoding="utf-8"); print("patched")
