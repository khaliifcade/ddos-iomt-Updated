import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix,
                             matthews_corrcoef, balanced_accuracy_score)
import lightgbm as lgb

SEED = 42
df = pd.read_csv('data/wustl-ehms-2020_with_attacks_categories.csv')
print('SHAPE', df.shape)
print('\nATTACK CATEGORIES:\n', df['Attack Category'].value_counts().to_string())
print('\nLABEL:\n', df['Label'].value_counts().to_string())
print('\n*** DDoS / DoS records present?',
      df['Attack Category'].str.contains('DoS|DDoS|Flood', case=False).sum(), '***')

print('\nMissing values total:', int(df.isna().sum().sum()))
print('Exact duplicate rows:', int(df.duplicated().sum()),
      f'({100*df.duplicated().mean():.2f}%)')

const = [c for c in df.columns if df[c].nunique() <= 1]
print('Zero-variance / constant columns:', const)

ident = ['SrcAddr', 'DstAddr', 'SrcMac', 'DstMac', 'Sport', 'Dport', 'Dir', 'Packet_num']
print('Identifier-type columns removed to prevent leakage:', ident)

BIO = ['Temp', 'SpO2', 'Pulse_Rate', 'SYS', 'DIA', 'Heart_rate', 'Resp_Rate', 'ST']
drop = set(const) | set(ident) | {'Attack Category', 'Label', 'Flgs'}
feats = [c for c in df.columns if c not in drop]
net = [c for c in feats if c not in BIO]
print(f'\nRetained {len(feats)} features: {len(net)} network-flow + {len(BIO)} biometric')
print(' network:', net)
print(' biometric:', BIO)

X = df[feats].astype('float64').values
y = df['Label'].values
Xa, Xt, ya, yt = train_test_split(X, y, test_size=0.30, random_state=SEED, stratify=y)
sc = StandardScaler().fit(Xa)   # fit on train only
Xa_s, Xt_s = sc.transform(Xa), sc.transform(Xt)
print(f'\nTrain {Xa.shape} (attack {ya.mean():.4f}) | Test {Xt.shape} (attack {yt.mean():.4f})')


def ev(nm, yt, p, s):
    tn, fp, fn, tp = confusion_matrix(yt, p, labels=[0, 1]).ravel()
    return dict(Model=nm, Accuracy=accuracy_score(yt, p),
                Balanced_Accuracy=balanced_accuracy_score(yt, p),
                Precision=precision_score(yt, p, zero_division=0),
                Recall=recall_score(yt, p, zero_division=0),
                F1=f1_score(yt, p, zero_division=0), ROC_AUC=roc_auc_score(yt, s),
                PR_AUC=average_precision_score(yt, s), MCC=matthews_corrcoef(yt, p),
                Specificity=tn/(tn+fp), FPR=fp/(fp+tn), FNR=fn/(fn+tp),
                TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp))


res = []
for nm, m, sca in [
    ('Logistic Regression', LogisticRegression(max_iter=2000, class_weight='balanced',
                                               random_state=SEED), True),
    ('Random Forest', RandomForestClassifier(n_estimators=300, class_weight='balanced_subsample',
                                             random_state=SEED, n_jobs=1), False),
    ('LightGBM', lgb.LGBMClassifier(n_estimators=300, num_leaves=31, random_state=SEED,
                                    n_jobs=1, verbose=-1,
                                    scale_pos_weight=(ya == 0).sum()/(ya == 1).sum()), False)]:
    A, T = (Xa_s, Xt_s) if sca else (Xa, Xt)
    m.fit(A, ya); s = m.predict_proba(T)[:, 1]
    res.append(ev(nm, yt, (s >= .5).astype(int), s))
    if nm == 'Random Forest':
        imp = pd.Series(m.feature_importances_, index=feats).sort_values(ascending=False)

r = pd.DataFrame(res); r.to_csv('results_wustl.csv', index=False)
print('\n===== WUSTL EHMS 2020 — ATTACK vs NORMAL (30% held-out test) =====')
print(r[['Model', 'Accuracy', 'Precision', 'Recall', 'F1', 'ROC_AUC', 'PR_AUC',
         'MCC', 'Specificity', 'FPR', 'FNR']].to_string(index=False,
                                                        float_format=lambda v: f'{v:.4f}'))
print('\nTop-15 Random Forest feature importance (WUSTL):')
print(imp.head(15).to_string(float_format=lambda v: f'{v:.4f}'))
print('\nBiometric-feature share of total importance: '
      f'{100*imp[BIO].sum():.2f}%  |  network-flow share: {100*imp[net].sum():.2f}%')
imp.to_csv('wustl_importance.csv')
