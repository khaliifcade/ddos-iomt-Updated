"""Grouped permutation importance (Section 4.13). Run from runs/primary after p4_prepare.py.

results/grouped_permutation.csv was produced on 22 Dec 2026 by this procedure: LightGBM with default
settings (version 4.7.0), groups formed greedily from |Pearson r| >= 0.90 on 200,000 training records,
each group permuted once and jointly. The training and test arrays of that run were cached copies that
were not archived, so this script reads the arrays of p4_prepare.py and its numbers may differ.
"""
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.metrics import f1_score

tr = np.load('train_data.npz', allow_pickle=True); te = np.load('test_data.npz', allow_pickle=True)
keep = [i for i, c in enumerate(tr['feats']) if c != 'IAT']; feats = [str(tr['feats'][i]) for i in keep]
Xtr, ytr, Xte, yte = tr['X'][:, keep], tr['y'], te['X'][:, keep], te['y']
m = lgb.LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1).fit(Xtr, ytr)
base = f1_score(yte, m.predict(Xte)); print(f'baseline F1 {base:.4f}')
rng = np.random.default_rng(42)
idx = rng.choice(len(Xtr), min(200000, len(Xtr)), replace=False)
with np.errstate(all='ignore'):
    corr = np.nan_to_num(np.corrcoef(Xtr[idx].T))
seen, groups = set(), []
for i in range(len(feats)):
    if i in seen: continue
    g = [i] + [j for j in range(i + 1, len(feats)) if j not in seen and abs(corr[i, j]) >= 0.9]
    seen.update(g); groups.append(g)
rows = []
for g in groups:
    X = Xte.copy(); X[:, g] = X[rng.permutation(len(X))][:, g]
    f = f1_score(yte, m.predict(X))
    rows.append(dict(group=', '.join(feats[k] for k in g), size=len(g), F1_permuted=round(f, 4), F1_drop=round(base - f, 4)))
d = pd.DataFrame(rows).sort_values('F1_drop', ascending=False)
d.to_csv('TABLE_grouped_permutation.csv', index=False); print(d.to_string(index=False))
