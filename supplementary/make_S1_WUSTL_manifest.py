# Run on your Docker where the WUSTL CSV lives. Produces supplementary/S1_WUSTL_feature_manifest.csv
import pandas as pd, glob
f=(glob.glob('/work/*wustl*')+glob.glob('/work/*ehms*'))[0]
df=pd.read_csv(f)
bio={'Temp','SpO2','Pulse_Rate','SYS','DIA','Heart_rate','Resp_Rate','ST'}
targets={'Attack Category','Label'}
const={c for c in df.columns if df[c].nunique()<=1}
ident={c for c in df.columns if any(k in c.lower() for k in ('addr','mac','sport','dport','packet_num'))}
rows=[]
for c in df.columns:
    if c in targets: role='target'
    elif c in bio: role='retained: biometric'
    elif c in const and c in ident: role='excluded: constant+identifier'
    elif c in const: role='excluded: constant'
    elif c in ident: role='excluded: identifier'
    else: role='retained: network'
    rows.append({'feature':c,'role':role})
pd.DataFrame(rows).to_csv('S1_WUSTL_feature_manifest.csv',index=False)
print('constant:',len(const),'identifier:',len(ident),'retained network:',sum(1 for r in rows if r['role']=='retained: network'))
print('saved S1_WUSTL_feature_manifest.csv')
