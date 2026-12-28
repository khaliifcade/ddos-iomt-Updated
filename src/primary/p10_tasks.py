# Task B only. The original file also held a first version of Task C (six-class) that ran out of
# memory and was replaced by p10c.py; that unused part has been removed here.
# One line is new: the scores are saved, so other alert thresholds can be examined later.
import numpy as np, pandas as pd, json, gc, time
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,
    average_precision_score,confusion_matrix,matthews_corrcoef,balanced_accuracy_score)
import lightgbm as lgb
SEED=42
tr=np.load('train_data.npz',allow_pickle=True); te=np.load('test_data.npz',allow_pickle=True)
ALL=list(tr['feats']); keep=[i for i,c in enumerate(ALL) if c!='IAT']; NAMES=[ALL[i] for i in keep]
Xtr=np.ascontiguousarray(tr['X'][:,keep]); ftr=tr['f']
Xte=np.ascontiguousarray(te['X'][:,keep]); fte=te['f']
del tr,te; gc.collect()

# ================= TASK B: BENIGN vs ATTACK =================
yb=(ftr!='Benign').astype(int); ybt=(fte!='Benign').astype(int)
m=lgb.LGBMClassifier(n_estimators=400,num_leaves=64,learning_rate=0.1,subsample=0.8,
    subsample_freq=1,colsample_bytree=0.8,n_jobs=1,random_state=SEED,verbose=-1,
    force_col_wise=True,scale_pos_weight=(yb==0).sum()/(yb==1).sum())
t0=time.time(); m.fit(Xtr,yb); ft=time.time()-t0
s=np.empty(len(Xte),np.float32)
for i in range(0,len(Xte),200000): s[i:i+200000]=m.predict_proba(Xte[i:i+200000])[:,1]
np.save('stest_benign_vs_attack_LGBM.npy',s)      # added
p=(s>=.5).astype(int); tn,fp,fn,tp=confusion_matrix(ybt,p).ravel()
rb=dict(Task='Benign vs Attack',Model='LightGBM',Accuracy=accuracy_score(ybt,p),
  Balanced_Accuracy=balanced_accuracy_score(ybt,p),Precision=precision_score(ybt,p),
  Recall=recall_score(ybt,p),F1=f1_score(ybt,p),ROC_AUC=roc_auc_score(ybt,s),
  PR_AUC=average_precision_score(ybt,s),MCC=matthews_corrcoef(ybt,p),
  Specificity=tn/(tn+fp),FPR=fp/(fp+tn),FNR=fn/(fn+tp),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp),
  Train_s=round(ft,1))
print('===== TASK B: BENIGN vs ATTACK (LightGBM, 41 features, full test set) =====')
print(pd.Series(rb).to_string()); json.dump(rb,open('res_task_benign.json','w'),indent=1)
