import pyarrow.parquet as pq
import numpy as np, pandas as pd, json

DROP = ['Srate', 'LLC', 'Drate']

def fam(l):
    l = l.replace('_train', '').replace('_test', '')
    if 'DDoS' in l: return 'DDoS'
    if 'DoS' in l: return 'DoS'
    if l.startswith('Recon'): return 'Recon'
    if l.startswith('ARP_Spoofing'): return 'Spoofing'
    if l.startswith('MQTT-Malformed'): return 'MQTT-Malformed'
    if l.startswith('Benign'): return 'Benign'
    return 'OTHER'

def hashes(path):
    pf = pq.ParquetFile(path)
    cols = [f.name for f in pf.schema_arrow]
    feats = [c for c in cols if c != 'label' and c not in DROP]
    hs, fams = [], []
    for rg in range(pf.metadata.num_row_groups):
        df = pf.read_row_group(rg).to_pandas()
        X = df[feats].astype('float32')
        hs.append(pd.util.hash_pandas_object(X, index=False).values)
        fams.append(df['label'].map(fam).values)
        del df, X
    return np.concatenate(hs), np.concatenate(fams), feats

htr, ftr, feats = hashes('data/CIC_IoMT_2024_WiFi_MQTT_train.parquet')
hte, fte, _ = hashes('data/CIC_IoMT_2024_WiFi_MQTT_test.parquet')
print('features retained after redundancy removal:', len(feats))

str_ = set(htr.tolist())
ov = np.isin(hte, list(str_))
print(f'TEST rows whose feature-vector also appears in TRAIN: {ov.sum()} / {len(hte)} = {100*ov.mean():.2f}%')
print('overlap rate by test family:')
print(pd.DataFrame({'fam': fte, 'ov': ov}).groupby('fam')['ov'].agg(['size', 'mean']).to_string())

d = pd.DataFrame({'train': pd.Series(ftr).value_counts(), 'test': pd.Series(fte).value_counts()})
d['train_%'] = 100 * d.train / d.train.sum(); d['test_%'] = 100 * d.test / d.test.sum()
print('\nATTACK-FAMILY DISTRIBUTION\n', d.to_string())
d.to_csv('family_dist.csv')

for nm, f in [('train', ftr), ('test', fte)]:
    b = (f == 'DDoS')
    print(f'{nm}: DDoS={b.sum()} ({100*b.mean():.2f}%)  non-DDoS={(~b).sum()} ({100*(~b).mean():.2f}%) '
          f'ratio 1:{(~b).sum()/b.sum():.2f}')
json.dump({'features_retained': feats}, open('features.json', 'w'), indent=1)
