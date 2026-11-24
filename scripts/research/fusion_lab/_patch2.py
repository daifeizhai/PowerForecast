from pathlib import Path
p = Path("scripts/research/fusion_lab/robust_study.py")
s = p.read_text(encoding="utf-8")
old = '''        eqs = np.asarray([r["equal"] for _, r in rows])
        eq = eqs.mean()
        prs = np.asarray([r["prod"] for _, r in rows])
        pr = prs.mean()
        print(f"-- {h} (dev mean equal={eq:.4f}, prod={pr:.4f})")
        for c in known:
            vals = [r.get(c) for _, r in rows]
            if any(v is None or not np.isfinite(v) for v in vals):
                continue
            vals = np.asarray(vals)
            print(f"   {c:22s} mean={vals.mean():7.4f} d_eq={vals.mean()-eq:+7.4f} "
                  f"d_prod={vals.mean()-pr:+7.4f} worst_d_eq={np.max(vals-eqs):+7.4f} "
                  f"wins={int(np.sum(vals < eqs))}/{len(vals)}")'''
new = '''        eqs_all = np.asarray([r["equal"] for _, r in rows])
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
                  f"wins={int(np.sum(vals < eqs))}/{len(vals)}")'''
assert old in s
p.write_text(s.replace(old, new), encoding="utf-8"); print("patched")
