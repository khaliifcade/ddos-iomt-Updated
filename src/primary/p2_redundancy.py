import pyarrow.parquet as pq
import numpy as np, pandas as pd, json

pf = pq.ParquetFile('data/CIC_IoMT_2024_WiFi_MQTT_train.parquet')
cols = [f.name for f in pf.schema_arrow]
feats = [c for c in cols if c != 'label']

# ---- exact-equality check across full train, streaming ----
cand = None
for rg in range(pf.metadata.num_row_groups):
    X = pf.read_row_group(rg).to_pandas()[feats].astype('float32')
    if cand is None:
        cand = {(a, b) for i, a in enumerate(feats) for b in feats[i+1:]}
    cand = {(a, b) for (a, b) in cand if np.array_equal(X[a].values, X[b].values)}
    del X
print('EXACTLY IDENTICAL FEATURE PAIRS (full train):', sorted(cand))

# ---- constant / near-constant ----
prof = pd.read_csv('prof_cic_train.csv')
const = prof.loc[prof['std'].fillna(0) == 0, 'feature'].tolist()
print('ZERO-VARIANCE FEATURES:', const)
near = prof.loc[(prof['zeros'] / prof['n'] > 0.999) & (~prof.feature.isin(const)), 'feature'].tolist()
print('>99.9% ZERO FEATURES:', near)

json.dump(dict(identical=[list(x) for x in sorted(cand)], constant=const, near_zero=near),
          open('redundancy.json', 'w'), indent=1)
