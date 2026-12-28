"""Write supplementary/S1_WUSTL_feature_manifest.csv. Run from the repository root."""
import glob
import pandas as pd
f = sorted(glob.glob('data/wustl*.csv') + glob.glob('data/wustl*.xlsx'))[0]
df = pd.read_excel(f) if f.endswith('xlsx') else pd.read_csv(f)
df.columns = [c.strip() for c in df.columns]
bio = ['Temp', 'SpO2', 'Pulse_Rate', 'SYS', 'DIA', 'Heart_rate', 'Resp_Rate', 'ST']
ident = ['SrcAddr', 'DstAddr', 'SrcMac', 'DstMac', 'Sport', 'Dport', 'Flgs', 'Packet_num']
const = [c for c in df.columns if df[c].nunique() <= 1]
def role(c):
    if c in ('Attack Category', 'Label'): return 'target'
    r = [n for n, l in (('constant', const), ('identifier', ident)) if c in l]
    return 'excluded: ' + ' + '.join(r) if r else 'retained: ' + ('biometric' if c in bio else 'network')
out = pd.DataFrame({'feature': df.columns, 'role': [role(c) for c in df.columns]})
out.to_csv('supplementary/S1_WUSTL_feature_manifest.csv', index=False)
print(out.role.value_counts().to_string())
