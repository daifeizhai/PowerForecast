import json
from pathlib import Path
d=json.load(open('results/research/fusion_lab/stack_study.json',encoding='utf-8'))
for h in ('15min','4h','24h','3d'):
    print('==',h)
    for kind in ('level','aux'):
        rows=d['windows'][h][kind]
        items=[(k,v['mean_delta'],v['worst_delta']) for k,v in rows.items() if k!='equal']
        items.sort(key=lambda x:x[1])
        print(' ',kind,'best mean:',[(k,round(a,4),round(b,4)) for k,a,b in items[:6]])
        if kind=='level':
            # also best by worst
            items2=sorted(items,key=lambda x:x[2])
            print('         best worst:',[(k,round(a,4),round(b,4)) for k,a,b in items2[:6]])
        else:
            items2=sorted(items,key=lambda x:x[2])
            print('         best worst:',[(k,round(a,4),round(b,4)) for k,a,b in items2[:8]])
