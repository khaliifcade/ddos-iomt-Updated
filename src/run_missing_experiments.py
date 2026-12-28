#!/usr/bin/env python3
"""Experiments of review round 2 (Tables 7c, 7e, 11b and 17c).

  python src/run_missing_experiments.py alert   --train TRAIN --test TEST
  python src/run_missing_experiments.py compare --train ... --test ...
  python src/run_missing_experiments.py overlap --train ... --test ...
  python src/run_missing_experiments.py screen  --train ...
  python src/run_missing_experiments.py wustl   --wustl wustl-ehms-2020_with_attacks_categories.csv

--train/--test are either the merged parquet files (data/CIC_IoMT_2024_WiFi_MQTT_train.parquet and
..._test.parquet) or folders holding the official per-capture CSV files (class name in the file name).
Results are written as CSV to --out (default results_round2/).

alert    Rev. 2 comment 5: attack-vs-benign operating point. The threshold is chosen on the last 20% of
         each TRAINING file, then applied once to the official test files.
compare  Rev. 2 comment 1: a correlation-filter + importance/SHAP-intersection selector IN THE STYLE OF ref. [77],
         on the target, partition and training sample of Table 6. Ref. [77] does not list its
         selected features, so this is an approximation and must be described as such.
overlap  Rev. 1 comment 6: scores with and without test vectors that also occur in training (41 features).
screen   Rev. 1 comment 1: single-feature screen on training files only, grouped by file.
         The test files have been inspected before, so this does not make them an untouched set.
wustl    Rev. 2 comment 5: 21 network / 8 physiology / 29 combined features, contiguous record blocks as groups.
"""
import argparse, os, re
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.metrics import f1_score, matthews_corrcoef, average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier

DROP = ['Drate', 'Srate', 'LLC']
SEEDS = [42, 0, 1, 2, 3]
BIO = ['Temp', 'SpO2', 'Pulse_Rate', 'SYS', 'DIA', 'Heart_rate', 'Resp_Rate', 'ST']
WUSTL_DROP = ['Dir', 'Flgs', 'SrcAddr', 'DstAddr', 'Sport', 'Dport', 'SrcMac', 'DstMac', 'SrcGap', 'DstGap',
              'DIntPktAct', 'dMinPktSz', 'Trans', 'Packet_num']


def family(name):
    for key, fam in (('DDoS', 'DDoS'), ('DoS', 'DoS'), ('Benign', 'Benign'), ('Recon', 'Recon'),
                     ('Spoof', 'Spoofing'), ('Malformed', 'Malformed')):
        if key.lower() in name.lower():
            return fam
    raise ValueError('unknown class in file name: ' + name)


def load(folder):
    parts = []
    if folder.endswith('.parquet'):                            # merged parquet, one label per capture file
        df = pd.read_parquet(folder)
        lab = df.pop('label').astype(str)
        df = df.drop(columns=[c for c in DROP if c in df]).astype(np.float32)
        feats = list(df.columns)
        df['file'] = lab.values
        df['family'] = lab.map({l: family(l) for l in lab.unique()}).values
        g = df.groupby('file', sort=False)
        df['pos'] = (g.cumcount() / g['file'].transform('size')).values
        return df, feats
    for f in sorted(os.listdir(folder)):
        if f.endswith('.csv'):
            d = pd.read_csv(os.path.join(folder, f)).rename(columns=str.strip)
            d = d.drop(columns=[c for c in DROP if c in d]).astype(np.float32)
            d['file'] = re.sub(r'(\.pcap)?\.csv$', '', f)
            d['family'] = family(f)
            d['pos'] = np.arange(len(d)) / max(len(d), 1)      # relative position within the capture file
            parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    return df, [c for c in df if c not in ('file', 'family', 'pos')]


def sample(df, feats, seed, frac):
    d = df.drop_duplicates(subset=feats + ['family'])
    return d.groupby('file').sample(frac=frac, random_state=seed)


def fit(X, y, seed):
    w = (y == 0).sum() / max((y == 1).sum(), 1)
    return lgb.LGBMClassifier(n_estimators=300, num_leaves=63, scale_pos_weight=w, random_state=seed,
                              verbose=-1).fit(X, y)


def scores(y, p, thr=0.5):
    h = p >= thr
    return dict(F1=f1_score(y, h), MCC=matthews_corrcoef(y, h), PR_AUC=average_precision_score(y, p),
                recall=h[y == 1].mean(), FPR=h[y == 0].mean())


def alert(a):
    tr, feats = load(a.train); te, _ = load(a.test)
    feats = [f for f in feats if f != 'IAT']
    rows, blocks = [], []
    yte = (te.family != 'Benign').values.astype(int)
    for seed in SEEDS:
        fitp = sample(tr[tr.pos < 0.8], feats, seed, a.frac); cal = tr[tr.pos >= 0.8]
        m = fit(fitp[feats], (fitp.family != 'Benign').astype(int), seed)
        pc = m.predict_proba(cal.loc[cal.family == 'Benign', feats])[:, 1]
        p = m.predict_proba(te[feats])[:, 1]
        ops = [('default 0.5', 0.5)] + [(f'benign FPR {t:g} on training tail', np.nextafter(np.quantile(pc, 1 - t, method='higher'), 2))
                                        for t in (0.05, 0.01, 0.005, 0.001)]
        for name, thr in ops:
            s = scores(yte, p, thr)
            for prev in (0.5, 0.1, 0.01, 0.001):
                den = prev * s['recall'] + (1 - prev) * s['FPR']
                s[f'precision@prev{prev:g}'] = prev * s['recall'] / den if den else np.nan
            rows.append(dict(seed=seed, operating_point=name, threshold=thr, **s))
            for f, g in te[te.family == 'Benign'].assign(h=(p >= thr)[yte == 0]).groupby('file'):
                for b, k in g.groupby((g.pos * 10).astype(int)):
                    blocks.append(dict(seed=seed, operating_point=name, file=f, block=b, n=len(k), FPR=k.h.mean()))
    save(a, rows, 'alert_operating_points.csv'); save(a, blocks, 'alert_benign_fpr_by_block.csv')


def compare(a):
    tr, feats = load(a.train); te, _ = load(a.test)
    y = (te.family == 'DDoS').values.astype(int); rows = []
    for seed in SEEDS:
        d = sample(tr, feats, seed, a.frac); yd = (d.family == 'DDoS').astype(int)
        for iat in (True, False):
            cols = [f for f in feats if iat or f != 'IAT']
            c = d[cols].corr().abs().fillna(0).values; keep = []
            for i in range(len(cols)):                         # Pearson filter, |r| > 0.9
                if all(c[i, j] <= 0.9 for j in keep): keep.append(i)
            k = [cols[i] for i in keep]; m = fit(d[k], yd, seed)
            sh = d[k].sample(min(20000, len(d)), random_state=seed)
            shap = np.abs(m.booster_.predict(sh, pred_contrib=True)[:, :-1]).mean(0)
            gain = m.booster_.feature_importance('gain')
            n = min(13, len(k)); top = lambda v, q: set(np.array(k)[np.argsort(-v)[:q]])
            q = n                                              # widen both lists until at least 13 features agree
            while len(top(shap, q) & top(gain, q)) < n: q += 1
            sel = sorted(top(shap, q) & top(gain, q))
            for name, use in ((f'hybrid selector ({len(sel)})', sel), (f'all features ({len(cols)})', cols)):
                p = fit(d[use], yd, seed).predict_proba(te[use])[:, 1]
                rows.append(dict(seed=seed, IAT=iat, features=name, selected=' '.join(use), **scores(y, p)))
    save(a, rows, 'comparator_same_task.csv')


def overlap(a):
    tr, feats = load(a.train); te, _ = load(a.test)
    feats = [f for f in feats if f != 'IAT']
    H = lambda d: pd.util.hash_pandas_object(d[feats], index=False).values
    seen = np.isin(H(te), H(tr)); y = (te.family == 'DDoS').values.astype(int); rows = []
    for seed in SEEDS:
        d = sample(tr, feats, seed, a.frac)
        p = fit(d[feats], (d.family == 'DDoS').astype(int), seed).predict_proba(te[feats])[:, 1]
        for n, k in (('all', np.ones(len(te), bool)), ('not in training', ~seen), ('also in training', seen)):
            if len(np.unique(y[k])) == 2:
                rows.append(dict(seed=seed, test_records=n, n=int(k.sum()), **scores(y[k], p[k])))
    save(a, rows, 'overlap_excluded.csv')


def screen(a):
    tr, feats = load(a.train); d = sample(tr, feats, 42, a.frac)
    y = (d.family == 'DDoS').values.astype(int); rows = []
    cv = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(d, y, d.file))
    for f in feats:
        X = d[[f]].values
        s = [matthews_corrcoef(y[te], DecisionTreeClassifier(max_depth=8, min_samples_leaf=50, random_state=42)
                               .fit(X[t], y[t]).predict(X[te])) for t, te in cv]
        rows.append(dict(feature=f, MCC_mean=np.mean(s), MCC_sd=np.std(s, ddof=1)))
    save(a, sorted(rows, key=lambda r: -r['MCC_mean']), 'screen_training_files_only.csv')


def wustl(a):
    df = pd.read_csv(a.wustl).rename(columns=str.strip)
    net = [c for c in df if c not in BIO + WUSTL_DROP + ['Label', 'Attack Category']]
    y = df['Label'].values.astype(int); rows = []
    for nb in (20, 50, 100):                                   # group = contiguous block of records in released order
        g = np.arange(len(df)) * nb // len(df)
        for i, (t, e) in enumerate(StratifiedGroupKFold(5).split(df, y, g)):
            if len(np.unique(y[e])) < 2: continue
            for name, c in (('network', net), ('physiology', BIO), ('combined', net + BIO)):
                h = lgb.LGBMClassifier(n_estimators=300, random_state=42, verbose=-1).fit(df[c].iloc[t], y[t]).predict(df[c].iloc[e])
                rows.append(dict(blocks=nb, fold=i, model=name, n_features=len(c), F1_attack=f1_score(y[e], h),
                                 F1_macro=f1_score(y[e], h, average='macro'), MCC=matthews_corrcoef(y[e], h)))
    save(a, rows, 'wustl_modality_blocks.csv')


def save(a, rows, name):
    d = pd.DataFrame(rows); os.makedirs(a.out, exist_ok=True)
    d.to_csv(os.path.join(a.out, name), index=False); print('\n' + name); print(d.head(12).round(4).to_string())


if __name__ == '__main__':
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q.add_argument('cmd', choices=['alert', 'compare', 'overlap', 'screen', 'wustl'])
    q.add_argument('--train'); q.add_argument('--test'); q.add_argument('--wustl')
    q.add_argument('--out', default='results_round2'); q.add_argument('--frac', type=float, default=0.2)
    a = q.parse_args(); globals()[a.cmd](a)
