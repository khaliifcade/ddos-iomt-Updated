import numpy as np, pandas as pd, gc, time
from sklearn.metrics import (accuracy_score,f1_score,confusion_matrix,matthews_corrcoef,
    balanced_accuracy_score,classification_report)
import lightgbm as lgb
SEED=42
tr=np.load('train_data.npz',allow_pickle=True)
ALL=list(tr['feats']); keep=[i for i,c in enumerate(ALL) if c!='IAT']; NAMES=[ALL[i] for i in keep]
Xtr=np.ascontiguousarray(tr['X'][:,keep]); ftr=tr['f'].copy(); del tr; gc.collect()
cls=['Benign','DDoS','DoS','MQTT-Malformed','Recon','Spoofing']; c2i={c:i for i,c in enumerate(cls)}
ym=np.array([c2i[x] for x in ftr])
mm=lgb.LGBMClassifier(n_estimators=200,num_leaves=48,learning_rate=0.15,subsample=0.8,
    subsample_freq=1,colsample_bytree=0.8,n_jobs=1,random_state=SEED,verbose=-1,
    force_col_wise=True,class_weight='balanced')
t0=time.time(); mm.fit(Xtr,ym); ftm=time.time()-t0
imp=pd.Series(mm.feature_importances_,index=NAMES).sort_values(ascending=False); imp.to_csv('imp_multiclass.csv')
del Xtr,ym,ftr; gc.collect()
te=np.load('test_data.npz',allow_pickle=True)
Xte=np.ascontiguousarray(te['X'][:,keep]); fte=te['f'].copy(); del te; gc.collect()
ymt=np.array([c2i[x] for x in fte])
pm=np.empty(len(Xte),np.int64)
for i in range(0,len(Xte),100000): pm[i:i+100000]=mm.predict(Xte[i:i+100000])
del Xte; gc.collect()
print(f'===== TASK C: 6-CLASS ATTACK-FAMILY CLASSIFICATION (LightGBM, fit {ftm:.1f}s) =====')
print('Accuracy %.4f | Balanced accuracy %.4f | Macro-F1 %.4f | Weighted-F1 %.4f | MCC %.4f'%(
 accuracy_score(ymt,pm),balanced_accuracy_score(ymt,pm),f1_score(ymt,pm,average='macro'),
 f1_score(ymt,pm,average='weighted'),matthews_corrcoef(ymt,pm)))
print('\n'+classification_report(ymt,pm,target_names=cls,digits=4,zero_division=0))
cm=pd.DataFrame(confusion_matrix(ymt,pm),index=cls,columns=cls); cm.to_csv('TABLE_confusion_multiclass.csv')
print('CONFUSION MATRIX (rows=true, cols=predicted)\n',cm.to_string())
pd.DataFrame(classification_report(ymt,pm,target_names=cls,output_dict=True,zero_division=0)).T.to_csv('TABLE_multiclass_report.csv')
