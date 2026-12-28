import numpy as np, pandas as pd, gc, json
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, matthews_corrcoef
from river.drift import ADWIN

SEED=42; W=25000
tr=np.load('train_data.npz',allow_pickle=True); te=np.load('test_data.npz',allow_pickle=True)
ALL=list(tr['feats']); keep=[i for i,c in enumerate(ALL) if c!='IAT']
Xtr=np.ascontiguousarray(tr['X'][:,keep]); ytr=tr['y'].copy(); del tr; gc.collect()
Xte=np.ascontiguousarray(te['X'][:,keep]); yte=te['y'].copy(); lte=te['l'].copy(); del te; gc.collect()
SC=StandardScaler().fit(Xtr)                       # train-only fit
Xtr_s=SC.transform(Xtr).astype(np.float32); del Xtr; gc.collect()

# ---------- frozen and adaptive strategies over the capture-ordered test stream ----------
w0=float(len(ytr)/(2*(ytr==0).sum())); w1=float(len(ytr)/(2*(ytr==1).sum())); CW={0:w0,1:w1}
static=SGDClassifier(loss='log_loss',class_weight=CW,random_state=SEED).fit(Xtr_s,ytr)
adapt =SGDClassifier(loss='log_loss',class_weight=CW,random_state=SEED).fit(Xtr_s,ytr)
del Xtr_s; gc.collect()
CLS=np.array([0,1])

rows=[]; ad=ADWIN(delta=0.002); drifts=[]
n=len(Xte)
for i in range(0,n,W):
    B=SC.transform(Xte[i:i+W]).astype(np.float32); yb=yte[i:i+W]
    ps=static.predict(B); pa=adapt.predict(B)          # PREQUENTIAL: predict before learning
    for e in (pa!=yb).astype(int):
        ad.update(e)
        if ad.drift_detected: drifts.append(i)
    adapt.partial_fit(B,yb,classes=CLS)                # then adapt
    lab=pd.Series(lte[i:i+W]).mode()
    rows.append(dict(window=i//W, start=i, n=len(yb), dominant_capture=lab.iloc[0] if len(lab) else '',
        ddos_frac=float(yb.mean()),
        static_F1=f1_score(yb,ps,zero_division=0), adapt_F1=f1_score(yb,pa,zero_division=0),
        static_MCC=matthews_corrcoef(yb,ps) if len(set(yb))>1 else np.nan,
        adapt_MCC=matthews_corrcoef(yb,pa) if len(set(yb))>1 else np.nan,
        static_err=float((ps!=yb).mean()), adapt_err=float((pa!=yb).mean())))
    del B
S=pd.DataFrame(rows); S.to_csv('TABLE_streaming_windows.csv',index=False)
u=sorted(set(drifts))
print(f'===== CAPTURE-SEQUENTIAL PREQUENTIAL EVALUATION ({len(S)} windows of {W:,} records) =====')
print('Static (frozen)      : mean window F1 %.4f  mean error %.4f'%(S.static_F1.mean(),S.static_err.mean()))
print('Incremental (adaptive): mean window F1 %.4f  mean error %.4f'%(S.adapt_F1.mean(),S.adapt_err.mean()))
print('Relative error reduction from adaptation: %.2f%%'%(100*(S.static_err.mean()-S.adapt_err.mean())/S.static_err.mean()))
print(f'ADWIN drift alarms: {len(u)} distinct stream positions')
print('First 15 alarm positions (record index):', u[:15])
print('\nWindow F1 spread — evidence of non-stationarity:')
print(' static  min %.4f  q25 %.4f  median %.4f  q75 %.4f  max %.4f  std %.4f'%(
 S.static_F1.min(),S.static_F1.quantile(.25),S.static_F1.median(),S.static_F1.quantile(.75),S.static_F1.max(),S.static_F1.std()))
print(' adapt   min %.4f  q25 %.4f  median %.4f  q75 %.4f  max %.4f  std %.4f'%(
 S.adapt_F1.min(),S.adapt_F1.quantile(.25),S.adapt_F1.median(),S.adapt_F1.quantile(.75),S.adapt_F1.max(),S.adapt_F1.std()))
print('\nPer-capture-block mean window error (static vs adaptive), worst 12 for static:')
g=S.groupby('dominant_capture')[['static_err','adapt_err','static_F1','adapt_F1']].mean().sort_values('static_err',ascending=False)
g.to_csv('TABLE_stream_by_capture.csv'); print(g.head(12).to_string(float_format=lambda v:f'{v:.4f}'))
json.dump(dict(n_windows=len(S),window=W,drift_alarms=len(u),
  static_mean_F1=float(S.static_F1.mean()),adapt_mean_F1=float(S.adapt_F1.mean()),
  static_mean_err=float(S.static_err.mean()),adapt_mean_err=float(S.adapt_err.mean())),
  open('res_streaming.json','w'),indent=1)
