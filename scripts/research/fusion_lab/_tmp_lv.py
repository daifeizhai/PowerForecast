import json
d=json.load(open('results/research/level_lab/explore_stage1.json',encoding='utf-8'))
print('regime_diag', json.dumps(d['regime_diag'],ensure_ascii=False)[:800])
for w,hs in d['windows'].items():
    print('==',w)
    for h,row in hs.items():
        print(' ',h, json.dumps(row,ensure_ascii=False)[:300])
