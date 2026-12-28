import pyarrow.parquet as pq
import numpy as np, pandas as pd, json, hashlib, collections

pd.set_option('display.width', 200)
OUT = {}

def profile(path, tag):
    pf = pq.ParquetFile(path)
    cols = [f.name for f in pf.schema_arrow]
    feats = [c for c in cols if c != 'label']
    n = pf.metadata.num_rows
    stats = {c: dict(n=0, nan=0, inf=0, neg=0, zero=0, s=0.0, s2=0.0,
                     mn=np.inf, mx=-np.inf, nuniq=set()) for c in feats}
    labcount = collections.Counter()
    dup_hashes = collections.Counter()
    rows_seen = 0
    for rg in range(pf.metadata.num_row_groups):
        df = pf.read_row_group(rg).to_pandas()
        labcount.update(df['label'].value_counts().to_dict())
        X = df[feats].astype('float64')
        for c in feats:
            v = X[c].values
            st = stats[c]
            st['n'] += len(v)
            nan = np.isnan(v); st['nan'] += int(nan.sum())
            inf = np.isinf(v); st['inf'] += int(inf.sum())
            g = v[~nan & ~inf]
            st['neg'] += int((g < 0).sum()); st['zero'] += int((g == 0).sum())
            st['s'] += float(g.sum()); st['s2'] += float((g**2).sum())
            if len(g):
                st['mn'] = min(st['mn'], float(g.min())); st['mx'] = max(st['mx'], float(g.max()))
            if len(st['nuniq']) < 60:
                st['nuniq'].update(np.unique(v[:200000]).tolist())
        # duplicate detection: hash of feature row + label
        arr = np.ascontiguousarray(X.fillna(-999999).values.astype('float32'))
        h = pd.util.hash_pandas_object(
            pd.DataFrame(arr).assign(_l=df['label'].values), index=False)
        dup_hashes.update(h.values.tolist())
        rows_seen += len(df)
        del df, X, arr, h
    dups = sum(c - 1 for c in dup_hashes.values() if c > 1)
    rec = []
    for c in feats:
        st = stats[c]
        cnt = st['n'] - st['nan'] - st['inf']
        mean = st['s'] / cnt if cnt else np.nan
        var = st['s2'] / cnt - mean**2 if cnt else np.nan
        rec.append(dict(feature=c, n=st['n'], missing=st['nan'], infinite=st['inf'],
                        negative=st['neg'], zeros=st['zero'], n_unique_approx=len(st['nuniq']),
                        min=st['mn'], max=st['mx'], mean=mean,
                        std=np.sqrt(max(var, 0)) if cnt else np.nan))
    prof = pd.DataFrame(rec)
    prof.to_csv(f'prof_{tag}.csv', index=False)
    lab = pd.Series(labcount).sort_values(ascending=False)
    lab.to_csv(f'labels_{tag}.csv')
    print(f'=== {tag}: rows={rows_seen} feats={len(feats)} exact_duplicate_rows={dups} '
          f'({100*dups/rows_seen:.2f}%) unique_rows={len(dup_hashes)}')
    print(prof.to_string(index=False))
    OUT[tag] = dict(rows=rows_seen, feats=len(feats), dups=int(dups),
                    unique=len(dup_hashes), n_classes=len(lab))
    return prof

profile('data/CIC_IoMT_2024_WiFi_MQTT_train.parquet', 'cic_train')
profile('data/CIC_IoMT_2024_WiFi_MQTT_test.parquet', 'cic_test')
json.dump(OUT, open('prof_summary.json', 'w'), indent=1)
print(json.dumps(OUT, indent=1))
