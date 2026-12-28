#!/usr/bin/env python3
"""
Corrected experiments for the IoMT DDoS manuscript (CIC IoMT 2024, WiFi-MQTT).

Sub-commands
  perf     Multi-seed model comparison (DDoS vs rest) with capture-level cluster-bootstrap CIs,
           benign-FP rule-of-three bound, and metrics on the deduplicated test partition.
  lovo     Leave-one-vector-out in three variants: naive, paired (DDoS+matched DoS withheld),
           and attack-vs-benign (DDoS+matched DoS withheld, target = any attack).
  preq     Prequential (test-then-train) evaluation with a persistence baseline, random block
           orderings, label delays, static/adaptive SGD and static/adaptive LightGBM, plus ADWIN.
  synth    Write a small synthetic dataset with the real label vocabulary (smoke test only).

Input
  --train / --test : a Parquet or CSV file with feature columns plus a label column (--label-col,
                     default "label"), OR a directory of the official per-capture CSV files, in which
                     case the label is taken from the file name (e.g. "TCP_IP-DDoS-UDP3_train.pcap.csv").
  Labels have trailing digits and _train/_test suffixes stripped, so "TCP_IP-DDoS-UDP3_train" -> "TCP_IP-DDoS-UDP".
  NOTE: the capture label is also used as the capture-session id for the cluster bootstrap. If your
  data keeps the per-file capture id (e.g. "UDP3"), pass --session-col to use it instead.

  Files written by src/build_processed.py are recognised by their label_family column. There, one
  capture file = one label_fine value, and that value is the resampling unit of the bootstrap.

Outputs (CSV) are written to --out (default ./rerun_out); README.md maps them to the tables.

Requires: numpy, pandas, scikit-learn, lightgbm, pyarrow; river (optional, for ADWIN).
"""
import argparse, os, re, sys, time, json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (f1_score, matthews_corrcoef, average_precision_score, roc_auc_score,
                             precision_score, recall_score, balanced_accuracy_score)

DROP = ['Drate', 'Srate', 'LLC', 'IAT']          # degenerate / redundant / artefactual (Sections IV-A, IV-F)
SEEDS_DEFAULT = [42, 0, 1, 2, 3]


# ------------------------------------------------------------------ data loading
def clean_label(s):
    s = os.path.basename(str(s))
    s = re.sub(r'\.pcap\.csv$|\.csv$|\.parquet$', '', s)
    s = re.sub(r'_(train|test)$', '', s)
    s = re.sub(r'\d+$', '', s)
    return s


def family(lbl):
    if 'DDoS' in lbl: return 'DDoS'
    if 'DoS' in lbl: return 'DoS'
    if 'Benign' in lbl: return 'Benign'
    if 'Recon' in lbl: return 'Recon'
    if 'Spoof' in lbl: return 'Spoofing'
    if 'Malformed' in lbl: return 'MQTT-Malformed'
    return 'Other'


def vector(lbl):
    """Flooding vector shared by a DDoS label and its matched DoS label, e.g. 'UDP', 'Connect_Flood'."""
    m = re.search(r'D?DoS-(.+)$', lbl)
    return m.group(1) if m else None


def load(path, label_col, session_col=None):
    if os.path.isdir(path):
        parts = []
        for f in sorted(os.listdir(path)):
            if f.endswith('.csv') or f.endswith('.parquet'):
                fp = os.path.join(path, f)
                d = pd.read_parquet(fp) if f.endswith('.parquet') else pd.read_csv(fp)
                d['session'] = re.sub(r'\.pcap\.csv$|\.csv$|\.parquet$', '', f)
                d[label_col] = f
                parts.append(d)
        df = pd.concat(parts, ignore_index=True)
    else:
        df = pd.read_parquet(path) if path.endswith('.parquet') else pd.read_csv(path)
    # processed parquet written by src/build_processed.py
    if 'label_family' in df.columns:
        df['label'] = df['label_fine'].astype(str)
        df['session'] = df['label_fine'].astype(str)
        df['family'] = df['label_family'].astype(str)
        df['vector'] = df['protocol_partition'].where(df['protocol_partition'] != 'NA')
        feats = [c for c in df.columns
                 if c not in (label_col, 'label', 'session', 'family', 'vector',
                              'label_fine', 'label_family', 'label_binary', 'protocol_partition')
                 and pd.api.types.is_numeric_dtype(df[c]) and c not in DROP]
        df[feats] = df[feats].astype(np.float32)
        return df, feats
    df['label'] = df[label_col].map(clean_label)
    if session_col and session_col in df:
        df['session'] = df[session_col].astype(str)
    elif 'session' not in df:
        df['session'] = df['label']
    df['family'] = df['label'].map(family)
    df['vector'] = df['label'].map(vector)
    feats = [c for c in df.columns if c not in (label_col, 'label', 'session', 'family', 'vector', session_col)
             and c not in DROP and pd.api.types.is_numeric_dtype(df[c])]
    df[feats] = df[feats].astype(np.float32)
    return df, feats


def prep_train(train, feats, seed, frac):
    """Dedup train, stratified frac-sample by capture label, 80/20 fit/val split (Section III-E)."""
    tr = train.drop_duplicates(subset=feats + ['label'])
    if frac < 1:
        tr = tr.groupby('label').sample(frac=frac, random_state=seed)
    return tr.reset_index(drop=True)


# ------------------------------------------------------------------ models
def make_model(name, seed, pos_weight):
    """Settings that produced results/perf_by_seed.csv (Tables 6b and 7b). They differ from the
    settings of Table 6, which are in make_model_table6() below (use --settings table6)."""
    import lightgbm as lgb
    if name == 'LightGBM':
        return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.1, num_leaves=63,
                                  scale_pos_weight=pos_weight, random_state=seed, verbose=-1, n_jobs=-1), False
    if name == 'RandomForest':
        return RandomForestClassifier(n_estimators=100, class_weight='balanced', n_jobs=-1,
                                      random_state=seed), False
    if name == 'DecisionTree':
        return DecisionTreeClassifier(class_weight='balanced', random_state=seed), False
    if name == 'LogReg':
        return LogisticRegression(class_weight='balanced', max_iter=1000), True
    if name == 'MLP':
        return MLPClassifier(hidden_layer_sizes=(128, 64), early_stopping=True, max_iter=50,
                             random_state=seed), True
    raise ValueError(name)


def make_model_table6(name, seed, pos_weight):
    """Settings of the single-run models in Tables 5-9 (src/primary/p7_models.py)."""
    import lightgbm as lgb
    if name == 'LightGBM':
        return lgb.LGBMClassifier(n_estimators=400, num_leaves=64, learning_rate=0.1, subsample=0.8,
                                  subsample_freq=1, colsample_bytree=0.8, scale_pos_weight=pos_weight,
                                  random_state=seed, verbose=-1, force_col_wise=True, n_jobs=-1), False
    if name == 'RandomForest':
        return RandomForestClassifier(n_estimators=100, min_samples_leaf=2, max_features='sqrt',
                                      class_weight='balanced_subsample', n_jobs=-1, random_state=seed), False
    if name == 'DecisionTree':
        return DecisionTreeClassifier(max_depth=20, min_samples_leaf=20, class_weight='balanced',
                                      random_state=seed), False
    if name == 'LogReg':
        return LogisticRegression(class_weight='balanced', max_iter=400, random_state=seed), True
    if name == 'MLP':
        return MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=30, batch_size=2048,
                             early_stopping=True, n_iter_no_change=4, random_state=seed), True
    raise ValueError(name)


def proba(model, X):
    return model.predict_proba(X)[:, 1]


# ------------------------------------------------------------------ metrics
def metrics(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    out = dict(F1=f1_score(y, yhat, zero_division=0), MCC=matthews_corrcoef(y, yhat),
               Precision=precision_score(y, yhat, zero_division=0), Recall=recall_score(y, yhat, zero_division=0),
               BalAcc=balanced_accuracy_score(y, yhat))
    if len(np.unique(y)) == 2:
        out['PR_AUC'] = average_precision_score(y, p)
        out['ROC_AUC'] = roc_auc_score(y, p)
    return out


def cluster_bootstrap(y, p, groups, B=1000, seed=0, keys=('F1', 'MCC', 'PR_AUC')):
    """95% percentile CI resampling whole capture sessions with replacement."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in ug}
    res = {k: [] for k in keys}
    for _ in range(B):
        pick = rng.choice(ug, size=len(ug), replace=True)
        ii = np.concatenate([idx_by[g] for g in pick])
        if len(np.unique(y[ii])) < 2:
            continue
        m = metrics(y[ii], p[ii])
        for k in keys:
            res[k].append(m.get(k, np.nan))
    return {k: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)) if v else (np.nan, np.nan)
            for k, v in res.items()}


def rule_of_three(k, n):
    """Upper 95% bound on a rate: exact Clopper-Pearson; equals ~3/n when k == 0."""
    from scipy.stats import beta
    return float(beta.ppf(0.95, k + 1, n - k)) if k < n else 1.0


# ------------------------------------------------------------------ perf
def cmd_perf(a):
    train, feats = load(a.train, a.label_col, a.session_col)
    test, _ = load(a.test, a.label_col, a.session_col)
    test_dd = test.drop_duplicates(subset=feats + ['label'])
    yte = (test.family == 'DDoS').astype(int).values
    yte_dd = (test_dd.family == 'DDoS').astype(int).values
    rows = []
    for seed in a.seeds:
        tr = prep_train(train, feats, seed, a.frac)
        y = (tr.family == 'DDoS').astype(int).values
        Xf, Xv, yf, yv = train_test_split(tr[feats].values, y, test_size=0.2, stratify=y, random_state=seed)
        pw = (yf == 0).sum() / max((yf == 1).sum(), 1)
        sc = StandardScaler().fit(Xf)
        for name in a.models:
            t0 = time.time()
            m, needs_scale = (make_model_table6 if a.settings == 'table6' else make_model)(name, seed, pw)
            m.fit(sc.transform(Xf) if needs_scale else Xf, yf)
            T = lambda X: sc.transform(X) if needs_scale else X
            p = proba(m, T(test[feats].values))
            p_dd = proba(m, T(test_dd[feats].values))
            r = dict(seed=seed, model=name, fit_s=round(time.time() - t0, 1), **metrics(yte, p))
            r.update({k + '_dedup': v for k, v in metrics(yte_dd, p_dd).items()})
            fam = test.family.values
            pred = p >= 0.5
            nb = int((fam == 'Benign').sum()); kb = int((pred & (fam == 'Benign')).sum())
            r.update(benign_n=nb, benign_FP=kb, benign_FPR=kb / max(nb, 1),
                     benign_FPR_upper95=rule_of_three(kb, nb),
                     DoS_to_DDoS=float((pred & (fam == 'DoS')).sum() / max((fam == 'DoS').sum(), 1)))
            for v in sorted(test.loc[test.family == 'DDoS', 'vector'].dropna().unique()):
                mask = (test.family.values == 'DDoS') & (test.vector.values == v)
                r['recall_' + v] = float(pred[mask].mean())
            if seed == a.seeds[0]:
                ci = cluster_bootstrap(yte, p, test.session.values, B=a.boot, seed=seed)
                for k, (lo, hi) in ci.items():
                    r[k + '_CI95'] = '[%.4f, %.4f]' % (lo, hi)
            rows.append(r)
            print(name, seed, {k: round(r[k], 4) for k in ('F1', 'MCC', 'PR_AUC') if k in r}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, 'perf_by_seed.csv'), index=False)
    num = df.select_dtypes('number').drop(columns=['seed'])
    summ = num.groupby(df.model).agg(['mean', 'std'])
    summ.columns = ['%s_%s' % c for c in summ.columns]
    summ.to_csv(os.path.join(a.out, 'perf_summary.csv'))
    print('wrote perf_by_seed.csv, perf_summary.csv')


# ------------------------------------------------------------------ lovo
def cmd_lovo(a):
    import lightgbm as lgb
    train, feats = load(a.train, a.label_col, a.session_col)
    test, _ = load(a.test, a.label_col, a.session_col)
    vectors = sorted(train.loc[train.family == 'DDoS', 'vector'].dropna().unique())
    rows = []
    for seed in a.seeds:
        base = prep_train(train, feats, seed, a.frac)
        for v in vectors:
            is_ddos_v = lambda d: (d.family == 'DDoS') & (d.vector == v)
            is_dos_v = lambda d: (d.family == 'DoS') & (d.vector == v)
            te_ddos = test[is_ddos_v(test)]; te_dos = test[is_dos_v(test)]
            for variant in ('naive', 'paired', 'attack_vs_benign'):
                if variant == 'naive':
                    tr = base[~is_ddos_v(base)]
                    y = (tr.family == 'DDoS').astype(int)
                elif variant == 'paired':
                    tr = base[~is_ddos_v(base) & ~is_dos_v(base)]
                    y = (tr.family == 'DDoS').astype(int)
                else:
                    tr = base[~is_ddos_v(base) & ~is_dos_v(base)]
                    y = (tr.family != 'Benign').astype(int)
                pw = (y == 0).sum() / max((y == 1).sum(), 1)
                m = lgb.LGBMClassifier(n_estimators=300, num_leaves=63, scale_pos_weight=pw,
                                       random_state=seed, verbose=-1)
                m.fit(tr[feats].values, y.values)
                r = dict(seed=seed, vector=v, variant=variant,
                         train_removed=int(len(base) - len(tr)),
                         n_test_DDoS_v=len(te_ddos), n_test_DoS_v=len(te_dos))
                if len(te_ddos):
                    r['withheld_DDoS_flagged'] = float((proba(m, te_ddos[feats].values) >= 0.5).mean())
                if len(te_dos):
                    r['withheld_DoS_flagged'] = float((proba(m, te_dos[feats].values) >= 0.5).mean())
                ben = test[test.family == 'Benign']
                k = int((proba(m, ben[feats].values) >= 0.5).sum())
                r.update(benign_FP=k, benign_FPR=k / max(len(ben), 1))
                rows.append(r)
                print(seed, v, variant, {k2: round(r[k2], 4) for k2 in r if 'flagged' in k2}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, 'lovo_by_seed.csv'), index=False)
    cols = [c for c in ('withheld_DDoS_flagged', 'withheld_DoS_flagged', 'benign_FPR') if c in df]
    df.groupby(['variant', 'vector'])[cols].agg(['mean', 'std']).to_csv(os.path.join(a.out, 'lovo_results.csv'))
    print('wrote lovo_by_seed.csv, lovo_results.csv')
    print('Interpretation: naive/paired -> withheld_DDoS_flagged = DDoS recall on unseen vector;'
          ' attack_vs_benign -> withheld_*_flagged = fraction of unseen flood flagged as an attack.')


# ------------------------------------------------------------------ prequential
def windows_for(test, order, W, rng):
    if order == 'released':
        idx = np.arange(len(test))
    else:
        blocks = [np.flatnonzero(test.session.values == s) for s in pd.unique(test.session.values)]
        rng.shuffle(blocks)
        idx = np.concatenate(blocks)
    # block-boundary positions (window index) for ADWIN attribution
    sess = test.session.values[idx]
    bound = np.flatnonzero(sess[1:] != sess[:-1]) + 1
    wins = [idx[i:i + W] for i in range(0, len(idx), W)]
    bwin = set((bound // W).tolist())
    return wins, bwin


def win_metrics(y, yhat):
    err = float((y != yhat).mean())
    ba = balanced_accuracy_score(y, yhat) if len(np.unique(y)) == 2 else 1 - err
    return err, ba


def cmd_preq(a):
    import lightgbm as lgb
    try:
        from river.drift import ADWIN
    except ImportError:
        ADWIN = None
    train, feats = load(a.train, a.label_col, a.session_col)
    test, _ = load(a.test, a.label_col, a.session_col)
    yte = (test.family == 'DDoS').astype(int).values
    Xte = test[feats].values
    seed = a.seeds[0]
    tr = prep_train(train, feats, seed, a.frac)
    ytr = (tr.family == 'DDoS').astype(int).values
    Xtr = tr[feats].values
    sc = StandardScaler().fit(Xtr)
    pw = (ytr == 0).sum() / max((ytr == 1).sum(), 1)
    rng = np.random.default_rng(seed)
    orders = ['released'] + ['perm%02d' % i for i in range(a.perms)]
    rows, wrows = [], []
    for order in orders:
        wins, bwin = windows_for(test, order, a.window, rng)
        for d in a.delays:
            # fresh learners for each (order, delay)
            sgd_s = SGDClassifier(loss='log_loss', class_weight=None, random_state=seed)
            sgd_s.partial_fit(sc.transform(Xtr), ytr, classes=[0, 1])
            sgd_a = SGDClassifier(loss='log_loss', random_state=seed)
            sgd_a.partial_fit(sc.transform(Xtr), ytr, classes=[0, 1])
            lgb_s = lgb.LGBMClassifier(n_estimators=200, num_leaves=63, scale_pos_weight=pw,
                                       random_state=seed, verbose=-1).fit(Xtr, ytr)
            lgb_booster = lgb_s.booster_
            strategies = ['persistence', 'SGD_static', 'SGD_adaptive', 'LGBM_static', 'LGBM_adaptive']
            errs = {s: [] for s in strategies}; bas = {s: [] for s in strategies}
            adw = {s: (ADWIN() if ADWIN else None) for s in ('SGD_adaptive', 'LGBM_adaptive')}
            alarms = {s: [] for s in adw}
            for t, w in enumerate(wins):
                Xw, yw = Xte[w], yte[w]
                lab_t = t - 1 - d                      # most recent window whose labels are known
                preds = {}
                if lab_t >= 0:
                    maj = int(round(yte[wins[lab_t]].mean()))
                    preds['persistence'] = np.full(len(w), maj)
                else:
                    preds['persistence'] = np.full(len(w), int(round(ytr.mean())))
                preds['SGD_static'] = sgd_s.predict(sc.transform(Xw))
                preds['SGD_adaptive'] = sgd_a.predict(sc.transform(Xw))
                preds['LGBM_static'] = (lgb_s.predict_proba(Xw)[:, 1] >= 0.5).astype(int)
                preds['LGBM_adaptive'] = (lgb_booster.predict(Xw) >= 0.5).astype(int)
                for s in strategies:
                    e, ba = win_metrics(yw, preds[s])
                    errs[s].append(e); bas[s].append(ba)
                    if s in adw and adw[s] is not None:
                        adw[s].update(e)
                        if adw[s].drift_detected:
                            alarms[s].append(t)
                    wrows.append(dict(order=order, delay=d, window=t, strategy=s, error=e, bal_acc=ba,
                                      ddos_frac=float(yw.mean()), block_boundary=t in bwin))
                # labels of window t-d become available now -> update adaptive learners
                up = t - d
                if up >= 0:
                    Xu, yu = Xte[wins[up]], yte[wins[up]]
                    sgd_a.partial_fit(sc.transform(Xu), yu)
                    lgb_booster = lgb.train(dict(objective='binary', num_leaves=63, verbose=-1, seed=seed),
                                            lgb.Dataset(Xu, yu), num_boost_round=a.trees_per_update,
                                            init_model=lgb_booster, keep_training_booster=True)
            for s in strategies:
                r = dict(order=order, delay=d, strategy=s, mean_error=np.mean(errs[s]),
                         mean_bal_acc=np.mean(bas[s]), n_windows=len(wins))
                if s in alarms:
                    r['adwin_alarms'] = len(alarms[s])
                    r['alarms_at_block_boundary'] = sum(1 for t in alarms[s]
                                                        if any(abs(t - b) <= 1 for b in bwin))
                rows.append(r)
            print(order, 'delay', d, {s: round(np.mean(errs[s]), 4) for s in strategies}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, 'prequential_runs.csv'), index=False)
    pd.DataFrame(wrows).to_csv(os.path.join(a.out, 'prequential_windows.csv'), index=False)
    df['order_type'] = np.where(df.order == 'released', 'released', 'random_perm')
    summ = df.groupby(['order_type', 'delay', 'strategy'])[['mean_error', 'mean_bal_acc']].agg(['mean', 'std'])
    summ.columns = ['%s_%s' % c for c in summ.columns]
    summ = summ.reset_index()
    # relative error reduction vs static and vs persistence
    piv = summ.pivot_table(index=['order_type', 'delay'], columns='strategy', values='mean_error_mean')
    for ad, st in (('SGD_adaptive', 'SGD_static'), ('LGBM_adaptive', 'LGBM_static')):
        piv[ad + '_vs_static_%'] = 100 * (1 - piv[ad] / piv[st])
        piv[ad + '_vs_persistence_%'] = 100 * (1 - piv[ad] / piv['persistence'])
    summ.to_csv(os.path.join(a.out, 'prequential_summary.csv'), index=False)
    piv.to_csv(os.path.join(a.out, 'prequential_relative.csv'))
    print(piv.round(4).to_string())
    print('wrote prequential_runs.csv, prequential_windows.csv, prequential_summary.csv, prequential_relative.csv')


# ------------------------------------------------------------------ synthetic smoke-test data
def cmd_synth(a):
    rng = np.random.default_rng(0)
    labels = ['Benign', 'ARP_Spoofing', 'MQTT-Malformed_Data', 'Recon-Port_Scan']
    for v in ['ICMP', 'SYN', 'TCP', 'UDP']:
        labels += ['TCP_IP-DDoS-' + v, 'TCP_IP-DoS-' + v]
    for v in ['Connect_Flood', 'Publish_Flood']:
        labels += ['MQTT-DDoS-' + v, 'MQTT-DoS-' + v]
    cols = ['Header_Length', 'Protocol Type', 'Duration', 'Rate', 'Srate', 'Drate', 'syn_count', 'rst_count',
            'Tot size', 'IAT', 'Number', 'LLC', 'Variance']
    for split, n in (('train', 3000), ('test', 1500)):
        parts = []
        for i, l in enumerate(labels):
            k = n // 4 if 'DDoS' in l else n // 8
            X = rng.normal(i % 5, 1.0, size=(k, len(cols)))
            if 'DDoS' in l: X[:, 3] += 2
            d = pd.DataFrame(X, columns=cols); d['label'] = l + '_' + split
            parts.append(d)
        pd.concat(parts).to_parquet(os.path.join(a.out, 'synth_%s.parquet' % split))
    print('wrote synthetic data to', a.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['perf', 'lovo', 'preq', 'synth'])
    ap.add_argument('--train'); ap.add_argument('--test')
    ap.add_argument('--label-col', default='label'); ap.add_argument('--session-col', default=None)
    ap.add_argument('--out', default='rerun_out')
    ap.add_argument('--seeds', type=int, nargs='+', default=SEEDS_DEFAULT)
    ap.add_argument('--frac', type=float, default=0.2, help='training subsample fraction (paper: 0.2)')
    ap.add_argument('--models', nargs='+', default=['LightGBM', 'RandomForest', 'DecisionTree', 'LogReg', 'MLP'])
    ap.add_argument('--settings', choices=['table6b', 'table6'], default='table6b',
                    help='perf only: model settings of Table 6b (default) or of Table 6')
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--window', type=int, default=25000)
    ap.add_argument('--perms', type=int, default=5)
    ap.add_argument('--delays', type=int, nargs='+', default=[0, 1, 5, 10])
    ap.add_argument('--trees-per-update', type=int, default=10)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {'perf': cmd_perf, 'lovo': cmd_lovo, 'preq': cmd_preq, 'synth': cmd_synth}[a.cmd](a)


if __name__ == '__main__':
    main()
