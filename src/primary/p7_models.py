import numpy as np, pandas as pd, json, time, pickle, gc, sys
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix,
                             matthews_corrcoef, balanced_accuracy_score)
import lightgbm as lgb, xgboost as xgb

SEED = 42
CONFIG, KEY = sys.argv[1], sys.argv[2]
DROP = ['IAT'] if CONFIG == 'primary' else []

tr = np.load('train_data.npz', allow_pickle=True)
ALL = list(tr['feats']); keep = [i for i, c in enumerate(ALL) if c not in DROP]
NAMES = [ALL[i] for i in keep]
X = np.ascontiguousarray(tr['X'][:, keep]); y = tr['y'].copy()
del tr; gc.collect()
Xa, Xv, ya, yv = train_test_split(X, y, test_size=0.20, random_state=SEED, stratify=y)
del X, y; gc.collect()
SPW = float((ya == 0).sum() / (ya == 1).sum())

MODELS = {
 'LR':   ('Logistic Regression', lambda: LogisticRegression(max_iter=400, class_weight='balanced', random_state=SEED), True),
 'DT':   ('Decision Tree', lambda: DecisionTreeClassifier(max_depth=20, min_samples_leaf=20, class_weight='balanced', random_state=SEED), False),
 'RF':   ('Random Forest', lambda: RandomForestClassifier(n_estimators=100, min_samples_leaf=2, max_features='sqrt', n_jobs=1, class_weight='balanced_subsample', random_state=SEED), False),
 'XGB':  ('XGBoost', lambda: xgb.XGBClassifier(n_estimators=400, max_depth=8, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, tree_method='hist', scale_pos_weight=SPW, n_jobs=1, random_state=SEED, eval_metric='aucpr'), False),
 'LGBM': ('LightGBM', lambda: lgb.LGBMClassifier(n_estimators=400, num_leaves=64, learning_rate=0.1, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, scale_pos_weight=SPW, n_jobs=1, random_state=SEED, verbose=-1, force_col_wise=True), False),
 'ANN':  ('ANN (MLP 128-64)', lambda: MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=30, batch_size=2048, early_stopping=True, n_iter_no_change=4, random_state=SEED), True),
 'SGD':  ('SGD-Logistic (incremental)', lambda: SGDClassifier(loss='log_loss', class_weight='balanced', random_state=SEED), True),
}
NAME, ctor, SCALED = MODELS[KEY]

SC = StandardScaler().fit(Xa)                      # fitted on TRAIN FOLD ONLY
pickle.dump({'scaler': SC, 'names': NAMES}, open(f'prep_{CONFIG}.pkl', 'wb'))
if SCALED:
    Xa = SC.transform(Xa).astype(np.float32); Xv = SC.transform(Xv).astype(np.float32)
    gc.collect()

m = ctor()
t0 = time.time(); m.fit(Xa, ya); FT = time.time() - t0
del Xa; gc.collect()
sv = m.predict_proba(Xv)[:, 1].astype(np.float32)
np.save(f'sval_{CONFIG}_{KEY}.npy', sv); np.save(f'yval_{CONFIG}.npy', yv)
del Xv; gc.collect()

te = np.load('test_data.npz', allow_pickle=True)
Xte = np.ascontiguousarray(te['X'][:, keep]); yte = te['y'].copy(); del te; gc.collect()
out = np.empty(len(Xte), np.float32); t0 = time.time()
for i in range(0, len(Xte), 200000):
    B = Xte[i:i+200000]
    out[i:i+200000] = m.predict_proba(SC.transform(B).astype(np.float32) if SCALED else B)[:, 1]
PT = time.time() - t0
del Xte; gc.collect()
np.save(f'stest_{CONFIG}_{KEY}.npy', out)
if CONFIG == 'primary' and KEY in ('RF', 'LGBM', 'DT'):
    pickle.dump(m, open(f'model_{KEY}.pkl', 'wb'))

def ev(yt, p, s):
    tn, fp, fn, tp = confusion_matrix(yt, p, labels=[0, 1]).ravel()
    return dict(Model=NAME, Accuracy=accuracy_score(yt, p),
                Balanced_Accuracy=balanced_accuracy_score(yt, p),
                Precision=precision_score(yt, p, zero_division=0),
                Recall_DetectionRate=recall_score(yt, p, zero_division=0),
                F1=f1_score(yt, p, zero_division=0), ROC_AUC=roc_auc_score(yt, s),
                PR_AUC=average_precision_score(yt, s), MCC=matthews_corrcoef(yt, p),
                Specificity=tn/(tn+fp), FPR=fp/(fp+tn), FNR=fn/(fn+tp),
                TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp),
                Train_s=round(FT, 1), Predict_s=round(PT, 1))

r = ev(yte, (out >= .5).astype(int), out)
rv = ev(yv, (sv >= .5).astype(int), sv)
json.dump({'test': r, 'val': rv}, open(f'res_{CONFIG}_{KEY}.json', 'w'), indent=1)
print(f"{NAME:28s} fit {FT:7.1f}s pred {PT:6.1f}s | F1 {r['F1']:.4f} Rec {r['Recall_DetectionRate']:.4f} "
      f"Prec {r['Precision']:.4f} FPR {r['FPR']:.4f} PR-AUC {r['PR_AUC']:.4f} MCC {r['MCC']:.4f}")
