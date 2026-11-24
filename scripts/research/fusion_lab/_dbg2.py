import json
d=json.load(open('results/research/fusion_lab/stack_study.json',encoding='utf-8'))
def show(h,kind,names):
    rows=d['windows'][h][kind]
    print('==',h,kind)
    hdr='config'.ljust(26)+''.join(w.ljust(9) for w in ('w1','w2','w3','w4','w5'))
    print(hdr)
    for n in names:
        r=rows[n]
        print(n.ljust(26)+''.join(f"{r['deltas'][w]:+9.4f}" for w in ('dev_w1','dev_w2','dev_w3','dev_w4','dev_w5')))
show('24h','level',['L:last7:g0.25','L:trend_d05:g0.25','L:median7:g0.25','L:blend_w50:g0.25','L:regime_g002:g0.25'])
show('3d','level',['L:last7:g0.25','L:trend_d05:g0.25','L:median7:g0.25','L:blend_w50:g0.25','L:regime_g002:g0.25'])
show('24h','aux',['A:all:a0.1','A:gpu_cpu:a0.1','A:all:a0.25','A:gpu_cpu:a0.25','A:all:a0.5'])
show('3d','aux',['A:all:a0.1','A:gpu_cpu:a0.1','A:all:a0.25','A:gpu_cpu:a0.25','A:all:a0.5'])
show('15min','aux',['A:all:a0.1','A:all:a0.25','A:gpu_cpu:a0.1'])
show('4h','aux',['A:all:a0.1','A:all:a0.25','A:all:a0.5'])
