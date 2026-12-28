import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score, balanced_accuracy_score, matthews_corrcoef

tr = np.load('train_data.npz', allow_pickle=True)
te = np.load('test_data.npz', allow_pickle=True)
FE = list(tr['feats']); ytr, yte = tr['y'], te['y']
Xtr, Xte = tr['X'], te['X']

rows = []
for i, c in enumerate(FE):
    dt = DecisionTreeClassifier(max_depth=8, random_state=0,
                               min_samples_leaf=50).fit(Xtr[:, [i]], ytr)
    p = dt.predict(Xte[:, [i]])
    rows.append(dict(feature=c, f1=f1_score(yte, p, zero_division=0),
                     bal_acc=balanced_accuracy_score(yte, p),
                     mcc=matthews_corrcoef(yte, p)))
r = pd.DataFrame(rows).sort_values('mcc', ascending=False)
r.to_csv('single_feature_screen.csv', index=False)
print('SINGLE-FEATURE DDoS DISCRIMINATION ON HELD-OUT TEST SET')
print(r.to_string(index=False, float_format=lambda v: f'{v:.4f}'))

print('\n>>> features with single-feature MCC > 0.90 (suspected capture artifacts):')
print(r[r.mcc > 0.90].feature.tolist())
