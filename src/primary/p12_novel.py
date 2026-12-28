import numpy as np, pandas as pd, gc
import lightgbm as lgb
SEED=42
tr=np.load('train_data.npz',allow_pickle=True); te=np.load('test_data.npz',allow_pickle=True)
ALL=list(tr['feats']); keep=[i for i,c in enumerate(ALL) if c!='IAT']
Xtr=np.ascontiguousarray(tr['X'][:,keep]); ytr=tr['y'].copy(); ltr=tr['l'].copy(); del tr; gc.collect()
Xte=np.ascontiguousarray(te['X'][:,keep]); yte=te['y'].copy(); lte=te['l'].copy(); del te; gc.collect()

def vec(a): return pd.Series(a).str.replace('TCP_IP-DDoS-','',regex=False)\
    .str.replace('MQTT-DDoS-','MQTT_',regex=False).str.replace(r'\d+$','',regex=True).values
vtr, vte = vec(ltr), vec(lte)
VEC=['ICMP','SYN','TCP','UDP','MQTT_Connect_Flood','MQTT_Publish_Flood']
rows=[]
for v in VEC:
    hold=(ytr==1)&(vtr==v)                       # remove this DDoS vector from TRAINING entirely
    m=lgb.LGBMClassifier(n_estimators=250,num_leaves=64,learning_rate=0.1,subsample=0.8,
        subsample_freq=1,colsample_bytree=0.8,n_jobs=1,random_state=SEED,verbose=-1,
        force_col_wise=True,scale_pos_weight=(ytr[~hold]==0).sum()/(ytr[~hold]==1).sum())
    m.fit(Xtr[~hold],ytr[~hold])
    tm=(yte==1)&(vte==v)                          # evaluate ONLY on the unseen vector
    p=np.empty(int(tm.sum()),np.int64); Xs=Xte[tm]
    for i in range(0,len(Xs),100000): p[i:i+100000]=m.predict(Xs[i:i+100000])
    zero_shot=p.mean()
    rows.append(dict(held_out_vector=v, train_removed=int(hold.sum()), test_n=int(tm.sum()),
                     zero_shot_detection_rate=float(zero_shot)))
    print(f'  {v:20s} removed {int(hold.sum()):>7,} train rows | unseen-vector detection rate '
          f'{zero_shot:.4f} on {int(tm.sum()):,} test records',flush=True)
    del m,Xs,p; gc.collect()
N=pd.DataFrame(rows)
N.to_csv('TABLE_novel_vector.csv',index=False)
print('\n===== TABLE: NOVEL (ZERO-SHOT) DDoS VECTOR GENERALISATION — LightGBM =====')
print(N.to_string(index=False,float_format=lambda v:f'{v:.4f}'))
