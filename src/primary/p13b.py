import numpy as np, pandas as pd, pickle, gc
from sklearn.inspection import permutation_importance
D=pickle.load(open('lgbm_explain.pkl','rb')); m=D['m']; NAMES=D['names']
Xs=np.load('shap_X.npy'); ys=np.load('shap_y.npy'); sv=np.load('shap_vals.npy')
pi=permutation_importance(m,Xs,ys,n_repeats=5,random_state=42,n_jobs=1,scoring='f1')
gain=pd.read_csv('imp_gain.csv',index_col=0)
T=gain.copy()
T['mean_abs_SHAP']=pd.Series(np.abs(sv).mean(0),index=NAMES)
T['permutation_F1_drop']=pd.Series(pi.importances_mean,index=NAMES)
T['permutation_SD']=pd.Series(pi.importances_std,index=NAMES)
T['rank_gain']=T.LGBM_gain_pct.rank(ascending=False).astype(int)
T['rank_shap']=T.mean_abs_SHAP.rank(ascending=False).astype(int)
T['rank_perm']=T.permutation_F1_drop.rank(ascending=False).astype(int)
T=T.sort_values('mean_abs_SHAP',ascending=False); T.to_csv('TABLE_feature_importance.csv')
print('===== TABLE: FEATURE IMPORTANCE — LightGBM, DDoS vs non-DDoS (41 features) =====')
print(T.head(20).to_string(float_format=lambda v:f'{v:.4f}'))
print('\nSpearman rank agreement: gain-SHAP %.3f | SHAP-permutation %.3f | gain-permutation %.3f'%(
 T.rank_gain.corr(T.rank_shap,method='spearman'),T.rank_shap.corr(T.rank_perm,method='spearman'),
 T.rank_gain.corr(T.rank_perm,method='spearman')))
top=T.head(10).index.tolist()
d=pd.DataFrame(Xs,columns=NAMES); d['y']=ys
dirn=d.groupby('y')[top].median().T; dirn.columns=['median_nonDDoS','median_DDoS']
dirn['mean_signed_SHAP']=[sv[:,NAMES.index(c)].mean() for c in top]
dirn.to_csv('TABLE_top_feature_direction.csv')
print('\n===== TOP-10 FEATURE DIRECTIONALITY (test subsample n=20,000) =====')
print(dirn.to_string(float_format=lambda v:f'{v:,.4f}'))
