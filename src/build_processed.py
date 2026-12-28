"""Build data/processed/*.parquet, the input of 02_provenance_gate.py, 08_wustl.py and iomt_rerun.py.

Input : data/CIC_IoMT_2024_WiFi_MQTT_{train,test}.parquet   (45 features + label; one label per capture file)
        data/wustl-ehms-2020_with_attacks_categories.csv (or .xlsx)
Both partitions are deduplicated here (features + label), so every result computed from these files
refers to the deduplicated test partition (892,302 records), not to the full one (1,614,182).
MQTT DDoS captures belong to the DDoS family, as in the paper.
"""
import glob, os, re
import pandas as pd

os.makedirs('data/processed', exist_ok=True)


def fam(l):
    if 'DDoS' in l: return 'DDoS'
    if 'DoS' in l: return 'DoS'
    if 'Benign' in l: return 'Benign'
    if 'Recon' in l: return 'Recon'
    if 'Spoof' in l: return 'Spoofing'
    return 'MQTT' if ('MQTT' in l or 'Malformed' in l) else 'Other'


def proto(l):
    m = re.search(r'D?DoS[-_ ]*(ICMP|SYN|TCP|UDP)', l, re.I)
    return m.group(1).upper() if m else 'NA'


for split in ('train', 'test'):
    df = pd.read_parquet(f'data/CIC_IoMT_2024_WiFi_MQTT_{split}.parquet').rename(columns={'label': 'label_fine'})
    df['label_fine'] = df['label_fine'].astype(str)
    names = df['label_fine'].unique()
    df['label_family'] = df['label_fine'].map({l: fam(l) for l in names})
    df['label_binary'] = (df['label_family'] != 'Benign').astype('int8')
    df['protocol_partition'] = df['label_fine'].map({l: proto(l) if fam(l) in ('DDoS', 'DoS') else 'NA' for l in names})
    num = df.select_dtypes('number').columns
    df[num] = df[num].astype('float32')
    df = df.drop_duplicates().reset_index(drop=True)
    df.to_parquet(f'data/processed/ciciomt_{split}.parquet', index=False)
    print(split, df.shape, dict(df['label_family'].value_counts()))

f = sorted(glob.glob('data/wustl*.csv') + glob.glob('data/wustl*.xlsx'))[0]
w = pd.read_excel(f) if f.endswith('xlsx') else pd.read_csv(f)
w.columns = [c.strip() for c in w.columns]
w = w.drop(columns=[c for c in ('SrcAddr', 'DstAddr', 'SrcMac', 'DstMac', 'Sport', 'Dport') if c in w])
w.to_parquet('data/processed/wustl.parquet', index=False)
print('wustl', w.shape)
