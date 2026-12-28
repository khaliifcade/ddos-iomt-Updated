import numpy as np, pandas as pd, json
from scipy import stats
from sklearn.feature_selection import mutual_info_classif

d = np.load('train_data.npz', allow_pickle=True)
X, y, f, l, FE = d['X'], d['y'], d['f'], d['l'], list(d['feats'])
df = pd.DataFrame(X, columns=FE)
print('EDA matrix:', df.shape)

# ---------- 1. correlation ----------
C = df.corr(method='spearman')
C.to_csv('corr_spearman.csv')
hi = [(a, b, C.loc[a, b]) for i, a in enumerate(FE) for b in FE[i+1:]
      if abs(C.loc[a, b]) >= 0.90]
print('\n|rho| >= 0.90 FEATURE PAIRS:')
for a, b, r in sorted(hi, key=lambda t: -abs(t[2])):
    print(f'  {a:18s} {b:18s} {r:+.4f}')

# ---------- 2. DDoS vs non-DDoS group differences ----------
rows = []
a, b = df[y == 1], df[y == 0]
for c in FE:
    va, vb = a[c].values.astype('float64'), b[c].values.astype('float64')
    sp = np.sqrt(((len(va)-1)*va.var(ddof=1) + (len(vb)-1)*vb.var(ddof=1)) / (len(va)+len(vb)-2))
    dcoh = (va.mean() - vb.mean()) / sp if sp > 0 else 0.0
    # Cliff's delta via rank-biserial from Mann-Whitney (subsampled for tractability)
    ra = np.random.default_rng(0).choice(va, min(40000, len(va)), replace=False)
    rb = np.random.default_rng(1).choice(vb, min(40000, len(vb)), replace=False)
    u, p = stats.mannwhitneyu(ra, rb, alternative='two-sided')
    cliff = 2*u/(len(ra)*len(rb)) - 1
    rows.append(dict(feature=c, mean_DDoS=va.mean(), mean_nonDDoS=vb.mean(),
                     median_DDoS=np.median(va), median_nonDDoS=np.median(vb),
                     std_DDoS=va.std(), std_nonDDoS=vb.std(),
                     cohens_d=dcoh, cliffs_delta=cliff, mw_p=p))
g = pd.DataFrame(rows)

# ---------- 3. mutual information ----------
idx = np.random.default_rng(7).choice(len(X), 150000, replace=False)
mi = mutual_info_classif(X[idx], y[idx], discrete_features=False, random_state=0, n_neighbors=3)
g['mutual_info'] = mi
g['abs_cliff'] = g.cliffs_delta.abs()
g = g.sort_values('mutual_info', ascending=False)
g.to_csv('ddos_group_diff.csv', index=False)
print('\nTOP 20 FEATURES BY MUTUAL INFORMATION WITH DDoS LABEL')
print(g.head(20)[['feature', 'mean_DDoS', 'mean_nonDDoS', 'median_DDoS',
                  'median_nonDDoS', 'cohens_d', 'cliffs_delta',
                  'mutual_info']].to_string(index=False, float_format=lambda v: f'{v:,.4f}'))

# ---------- 4. outliers (IQR rule) on continuous features ----------
cont = [c for c in FE if df[c].nunique() > 20]
o = []
for c in cont:
    q1, q3 = np.percentile(df[c], [25, 75]); iqr = q3 - q1
    lo, hi_ = q1 - 1.5*iqr, q3 + 1.5*iqr
    m = (df[c] < lo) | (df[c] > hi_)
    o.append(dict(feature=c, pct_outlier=100*m.mean(),
                  pct_outlier_DDoS=100*m[y == 1].mean(),
                  pct_outlier_nonDDoS=100*m[y == 0].mean()))
od = pd.DataFrame(o).sort_values('pct_outlier', ascending=False)
od.to_csv('outliers.csv', index=False)
print('\nOUTLIER RATES (IQR rule), top 12\n',
      od.head(12).to_string(index=False, float_format=lambda v: f'{v:.2f}'))

# ---------- 5. per-family protocol signature ----------
sig = df.assign(fam=f).groupby('fam')[
    ['TCP', 'UDP', 'ICMP', 'ARP', 'syn_flag_number', 'rst_flag_number',
     'ack_flag_number', 'psh_flag_number', 'Rate', 'Header_Length',
     'Tot size', 'IAT', 'Magnitue', 'Variance', 'Number']].mean()
sig.to_csv('family_signature.csv')
print('\nMEAN FEATURE VALUES BY ATTACK FAMILY\n',
      sig.to_string(float_format=lambda v: f'{v:,.3f}'))

# ---------- 6. per DDoS attack-vector signature ----------
ddm = f == 'DDoS'
vec = pd.Series(l[ddm]).str.replace('TCP_IP-DDoS-', '', regex=False)\
                       .str.replace('MQTT-DDoS-', 'MQTT_', regex=False)\
                       .str.replace(r'\d+$', '', regex=True)
vs = df[ddm].assign(v=vec.values).groupby('v')[
    ['TCP', 'UDP', 'ICMP', 'syn_flag_number', 'rst_flag_number', 'ack_flag_number',
     'Rate', 'Header_Length', 'Tot size', 'IAT', 'Magnitue']].mean()
vs['n'] = vec.value_counts()
vs.to_csv('ddos_vector_signature.csv')
print('\nDDoS ATTACK-VECTOR SIGNATURES\n', vs.to_string(float_format=lambda v: f'{v:,.3f}'))
