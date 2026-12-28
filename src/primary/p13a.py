import numpy as np, pandas as pd, gc, pickle, shap
import lightgbm as lgb
SEED=42
tr=np.load('train_data.npz',allow_pickle=True)
ALL=list(tr['feats']); keep=[i for i,c in enumerate(ALL) if c!='IAT']; NAMES=[ALL[i] for i in keep]
Xtr=np.ascontiguousarray(tr['X'][:,keep]); ytr=tr['y'].copy(); del tr; gc.collect()
m=lgb.LGBMClassifier(n_estimators=400,num_leaves=64,learning_rate=0.1,subsample=0.8,
 subsample_freq=1,colsample_bytree=0.8,n_jobs=1,random_state=SEED,verbose=-1,
 force_col_wise=True,scale_pos_weight=(ytr==0).sum()/(ytr==1).sum()).fit(Xtr,ytr)
pickle.dump({'m':m,'names':NAMES,'keep':keep},open('lgbm_explain.pkl','wb'))
g=pd.Series(m.booster_.feature_importance('gain'),index=NAMES); g=100*g/g.sum()
pd.DataFrame({'LGBM_gain_pct':g,'LGBM_split_count':pd.Series(m.booster_.feature_importance('split'),index=NAMES)}).to_csv('imp_gain.csv')
del Xtr,ytr; gc.collect()
te=np.load('test_data.npz',allow_pickle=True)
rng=np.random.default_rng(SEED); idx=np.sort(rng.choice(te['X'].shape[0],20000,replace=False))
Xs=np.ascontiguousarray(te['X'][idx][:,keep]); ys=te['y'][idx]; del te; gc.collect()
np.save('shap_X.npy',Xs); np.save('shap_y.npy',ys)
sv=shap.TreeExplainer(m).shap_values(Xs)
if isinstance(sv,list): sv=sv[1]
np.save('shap_vals.npy',sv.astype(np.float32))
print('SHAP done',sv.shape)
