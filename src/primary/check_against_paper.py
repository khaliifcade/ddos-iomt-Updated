"""Compare a rerun (results/primary_rerun) with the values printed in the paper.  python src/primary/check_against_paper.py"""
import json, sys
import pandas as pd
D = sys.argv[1] if len(sys.argv) > 1 else 'results/primary_rerun'
rd = lambda f, **k: pd.read_csv(f'{D}/{f}', **k)
rows = []
m = rd('TABLE_model_performance_primary.csv').set_index('Model')
for k, f1, mcc in [('ANN (MLP 128-64)', .8392, .4275), ('Random Forest', .7948, .4190), ('LightGBM', .7849, .4129), ('Decision Tree', .7734, .4067),
                   ('XGBoost', .7527, .3802), ('Logistic Regression', .7676, .2482), ('SGD-Logistic (incremental)', .7589, .2377)]:
    rows += [('Table 6', k + ' F1', f1, m.F1[k]), ('Table 6', k + ' MCC', mcc, m.MCC[k])]
i = rd('TABLE_IAT_sensitivity.csv').set_index('Model').F1_with_IAT
for k, v in [('Decision Tree', .9998), ('Random Forest', .9965), ('LightGBM', .9995), ('Logistic Regression', .7675)]:
    rows.append(('Table 5', k + ' F1 with IAT', v, i[k]))
b = json.load(open(f'{D}/res_task_benign.json')); rows += [('Section 4.10', 'benign flagged as attack (count)', 1873, b['FP']), ('Section 4.10', 'F1', .9987, b['F1'])]
s = json.load(open(f'{D}/res_streaming.json')); rows += [('Table 12', 'frozen mean error', .3221, s['static_mean_err']), ('Table 12', 'adaptive mean error', .0855, s['adapt_mean_err'])]
n = rd('TABLE_novel_vector.csv').set_index('held_out_vector').zero_shot_detection_rate
for k, v in dict(ICMP=.0002, SYN=.0025, TCP=.0005, UDP=.0002, MQTT_Connect_Flood=.0088, MQTT_Publish_Flood=.0018).items(): rows.append(('Table 14', k, v, n[k]))
w = rd('results_wustl.csv').set_index('Model').F1; rows.append(('Table 17', 'LightGBM F1', .7498, w['LightGBM']))
t = pd.DataFrame(rows, columns=['where', 'quantity', 'paper', 'rerun']); t['difference'] = t.rerun - t.paper
print(t.round(4).to_string(index=False))
big = t[(t.difference.abs() > 0.005) & ~t.quantity.str.contains('count')]
print(f'\n{len(big)} of {len(t)} values differ by more than 0.005.' + (' Look at these before publishing:\n' + big.round(4).to_string(index=False) if len(big) else ''))
