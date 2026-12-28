import pyarrow.parquet as pq
import numpy as np, pandas as pd, json, gc

RNG = np.random.default_rng(42)
FEATS = json.load(open('features.json'))['features_retained']
SAMPLE_FRAC = 0.20


def fam(l):
    l = l.replace('_train', '').replace('_test', '')
    if 'DDoS' in l: return 'DDoS'
    if 'DoS' in l: return 'DoS'
    if l.startswith('Recon'): return 'Recon'
    if l.startswith('ARP_Spoofing'): return 'Spoofing'
    if l.startswith('MQTT-Malformed'): return 'MQTT-Malformed'
    if l.startswith('Benign'): return 'Benign'
    return 'OTHER'


def pass1(path):
    pf = pq.ParquetFile(path)
    H, L = [], []
    for rg in range(pf.metadata.num_row_groups):
        df = pf.read_row_group(rg).to_pandas()
        X = pd.DataFrame(df[FEATS].astype('float32').values)
        X['_l'] = df['label'].values
        H.append(pd.util.hash_pandas_object(X, index=False).values)
        L.append(df['label'].values)
        del df, X; gc.collect()
    return np.concatenate(H), np.concatenate(L)


def pass2(path, keep):
    pf = pq.ParquetFile(path)
    out, off = [], 0
    for rg in range(pf.metadata.num_row_groups):
        n = pf.metadata.row_group(rg).num_rows
        k = keep[off:off + n]
        if k.any():
            df = pf.read_row_group(rg).to_pandas()
            out.append(df[FEATS].astype('float32').values[k])
            del df; gc.collect()
        off += n
    return np.concatenate(out)


print('--- TRAIN: pass 1 (hashes) ---', flush=True)
h, ltr_all = pass1('data/CIC_IoMT_2024_WiFi_MQTT_train.parquet')
_, first = np.unique(h, return_index=True)
uniq = np.zeros(len(h), bool); uniq[first] = True
print(f'dedup: {len(h)} -> {uniq.sum()}', flush=True)
del h; gc.collect()

sel = np.zeros(len(ltr_all), bool)
for u in np.unique(ltr_all):
    idx = np.flatnonzero((ltr_all == u) & uniq)
    sel[RNG.choice(idx, max(1, int(round(len(idx) * SAMPLE_FRAC))), replace=False)] = True
print(f'stratified {SAMPLE_FRAC:.0%} sample -> {sel.sum()}', flush=True)
del uniq; gc.collect()

print('--- TRAIN: pass 2 (extract) ---', flush=True)
Xtr = pass2('data/CIC_IoMT_2024_WiFi_MQTT_train.parquet', sel)
ltr = np.array([s.replace('_train', '') for s in ltr_all[sel]])
del ltr_all, sel; gc.collect()
ftr = np.array([fam(x) for x in ltr]); ytr = (ftr == 'DDoS').astype(np.int8)
np.savez_compressed('train_data.npz', X=Xtr, y=ytr, f=ftr, l=ltr, feats=np.array(FEATS))
print('TRAIN', Xtr.shape, 'DDoS%', round(100 * ytr.mean(), 2), flush=True)
del Xtr; gc.collect()

print('--- TEST: full, original capture order ---', flush=True)
pf = pq.ParquetFile('data/CIC_IoMT_2024_WiFi_MQTT_test.parquet')
Xs, ls = [], []
for rg in range(pf.metadata.num_row_groups):
    df = pf.read_row_group(rg).to_pandas()
    Xs.append(df[FEATS].astype('float32').values); ls.append(df['label'].values)
    del df; gc.collect()
Xte = np.concatenate(Xs); del Xs; gc.collect()
lte = np.array([s.replace('_test', '') for s in np.concatenate(ls)])
fte = np.array([fam(x) for x in lte]); yte = (fte == 'DDoS').astype(np.int8)
np.savez_compressed('test_data.npz', X=Xte, y=yte, f=fte, l=lte, feats=np.array(FEATS))
print('TEST', Xte.shape, 'DDoS%', round(100 * yte.mean(), 2))
print(pd.Series(ftr).value_counts().to_string())
