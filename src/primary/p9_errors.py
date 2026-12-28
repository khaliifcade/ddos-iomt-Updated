import numpy as np, pandas as pd, json
te = np.load('test_data.npz', allow_pickle=True)
yte, fte, lte = te['y'], te['f'], te['l']
KEYS = {'LR':'Logistic Regression','DT':'Decision Tree','RF':'Random Forest',
        'XGB':'XGBoost','LGBM':'LightGBM','ANN':'ANN (MLP 128-64)','SGD':'SGD-Logistic (incremental)'}

# ---- consolidated results table ----
rows=[]
for k,n in KEYS.items():
    rows.append(json.load(open(f'res_primary_{k}.json'))['test'])
R=pd.DataFrame(rows).sort_values('F1',ascending=False)
R.to_csv('TABLE_model_performance_primary.csv',index=False)
print('===== TABLE: MODEL PERFORMANCE — DDoS vs non-DDoS, 41 features, full official test set (n=1,614,182) =====')
print(R[['Model','Accuracy','Balanced_Accuracy','Precision','Recall_DetectionRate','F1','ROC_AUC','PR_AUC','MCC','Specificity','FPR','FNR']].to_string(index=False,float_format=lambda v:f'{v:.4f}'))
print('\n===== TABLE: CONFUSION MATRICES =====')
print(R[['Model','TN','FP','FN','TP','Train_s','Predict_s']].to_string(index=False))

# ---- validation table ----
rv=pd.DataFrame([json.load(open(f'res_primary_{k}.json'))['val'] for k in KEYS])
rv.to_csv('TABLE_model_performance_val.csv',index=False)
print('\n===== TABLE: VALIDATION-SET PERFORMANCE (n=180,616) =====')
print(rv[['Model','Precision','Recall_DetectionRate','F1','PR_AUC','MCC','FPR']].to_string(index=False,float_format=lambda v:f'{v:.4f}'))

# ---- sensitivity ----
rs=pd.DataFrame([json.load(open(f'res_with_IAT_{k}.json'))['test'] for k in ['LR','DT','RF','LGBM']])
cmp=pd.DataFrame({'Model':rs.Model,
    'F1_with_IAT':rs.F1.values,'F1_without_IAT':[R.set_index('Model').loc[m,'F1'] for m in rs.Model],
    'PRAUC_with_IAT':rs.PR_AUC.values,'PRAUC_without_IAT':[R.set_index('Model').loc[m,'PR_AUC'] for m in rs.Model],
    'MCC_with_IAT':rs.MCC.values,'MCC_without_IAT':[R.set_index('Model').loc[m,'MCC'] for m in rs.Model]})
cmp.to_csv('TABLE_IAT_sensitivity.csv',index=False)
print('\n===== TABLE: IAT ARTIFACT SENSITIVITY ANALYSIS =====')
print(cmp.to_string(index=False,float_format=lambda v:f'{v:.4f}'))

# ---- per-family error decomposition ----
print('\n===== FALSE-POSITIVE DECOMPOSITION BY TRUE ATTACK FAMILY =====')
out={}
for k in ['RF','LGBM','DT','ANN']:
    s=np.load(f'stest_primary_{k}.npy'); p=(s>=.5).astype(int)
    d=pd.DataFrame({'fam':fte,'y':yte,'p':p})
    neg=d[d.y==0]
    g=neg.groupby('fam').agg(n=('p','size'), FP=('p','sum'))
    g['FP_rate']=g.FP/g.n
    g['share_of_all_FP']=100*g.FP/g.FP.sum()
    out[k]=g
    print(f'\n--- {KEYS[k]} (total FP = {int(g.FP.sum()):,}) ---')
    print(g.to_string(float_format=lambda v:f'{v:,.4f}'))
out['RF'].to_csv('TABLE_fp_by_family_RF.csv')
out['LGBM'].to_csv('TABLE_fp_by_family_LGBM.csv')

# ---- per DDoS-vector recall (false negatives) ----
print('\n===== DDoS DETECTION RATE BY ATTACK VECTOR =====')
vec=pd.Series(lte).str.replace('TCP_IP-DDoS-','',regex=False).str.replace('MQTT-DDoS-','MQTT_',regex=False).str.replace(r'\d+$','',regex=True).values
for k in ['RF','LGBM','ANN']:
    s=np.load(f'stest_primary_{k}.npy'); p=(s>=.5).astype(int)
    m=yte==1
    g=pd.DataFrame({'v':vec[m],'p':p[m]}).groupby('v').agg(n=('p','size'),TP=('p','sum'))
    g['recall']=g.TP/g.n
    print(f'\n--- {KEYS[k]} ---'); print(g.to_string(float_format=lambda v:f'{v:,.4f}'))
    if k=='RF': g.to_csv('TABLE_recall_by_vector_RF.csv')

# ---- operational view: benign-only false alarm rate ----
print('\n===== OPERATIONAL BENIGN FALSE-ALARM RATE (benign traffic only, n=%d) ====='%int((fte=='Benign').sum()))
b=fte=='Benign'
rows=[]
for k,n in KEYS.items():
    s=np.load(f'stest_primary_{k}.npy'); p=(s>=.5).astype(int)
    rows.append(dict(Model=n, Benign_n=int(b.sum()), Benign_FP=int(p[b].sum()),
                     Benign_FPR=p[b].mean(),
                     DoS_misclassified_as_DDoS=int(p[fte=='DoS'].sum()),
                     DoS_n=int((fte=='DoS').sum()),
                     DoS_confusion_rate=p[fte=='DoS'].mean()))
bo=pd.DataFrame(rows).sort_values('Benign_FPR')
bo.to_csv('TABLE_benign_false_alarm.csv',index=False)
print(bo.to_string(index=False,float_format=lambda v:f'{v:.4f}'))
