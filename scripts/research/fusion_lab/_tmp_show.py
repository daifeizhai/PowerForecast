import json
d=json.load(open('results/research/fusion_lab/aux_protocol.json',encoding='utf-8'))
for h,row in d['windows']['dev_w1'].items():
    print('==',h,'main',round(row['main_test'],4))
    for k in ['own_argmin|all','own_ucb1.0|all','own_ucb1.645|all','fixed_a0.25|all','fixed_a0.5|all','prod_selected|ref']:
        v=row.get(k)
        if v:
            print('  %-22s alpha=%s test=%.4f d=%+.4f' % (k, v['alpha'], v['test_mape'], v['test_delta']))
