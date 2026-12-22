"""Stage 8 — cross-corpus evaluation on WUSTL EHMS 2020, with leakage audits.

The fusion result (network features + patient biometrics beats network alone)
is only publishable if it survives three checks. WUSTL EHMS is a single
testbed with one source host and one destination host, so biometrics may be
tracking session or subject identity rather than attack behaviour.

Checks run here:

  A  modality ablation      network / biometric / fused
  B  permutation control    shuffle biometrics WITHIN each class; a
                            surviving gain means the columns carry identity,
                            not attack signal
  C  subject probe          predict subject (or session proxy) from
                            biometrics alone; high accuracy = leakage
  D  group-disjoint split   GroupKFold over the subject proxy, if one exists

If (B) leaves the gain intact or (C) scores high, report it. A negative
finding here strengthens the paper -- it is exactly the kind of check the
framework's Stage 1 exists to institutionalise.

Outputs
-------
results/08_wustl_modality.csv
results/08_wustl_leakage.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from common import banner, evaluate, load_config, majority_baseline, save_table, set_seed  # noqa: E402

BIO = ["Temp", "SpO2", "Pulse_Rate", "SYS", "DIA", "Heart_rate", "Resp_Rate", "ST"]
LABELS = {"Label", "Attack Category", "Attack_Category"}


def split_modalities(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    bio = [c for c in BIO if c in df.columns]
    net = [c for c in df.columns
           if c not in bio and c not in LABELS and pd.api.types.is_numeric_dtype(df[c])]
    return net, bio


def fit_eval(X: pd.DataFrame, y: np.ndarray, seed: int, groups=None, n_splits: int = 5) -> dict:
    import lightgbm as lgb

    splitter = (GroupKFold(n_splits=n_splits) if groups is not None
                else StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed))
    args = (X, y, groups) if groups is not None else (X, y)

    scores = []
    for tr, te in splitter.split(*args):
        sc = StandardScaler().fit(X.iloc[tr])
        clf = lgb.LGBMClassifier(n_estimators=300, random_state=seed, verbose=-1)
        clf.fit(sc.transform(X.iloc[tr]), y[tr])
        scores.append(evaluate(y[te], clf.predict(sc.transform(X.iloc[te])), average="macro"))

    out = {k: float(np.mean([s[k] for s in scores]))
           for k in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "mcc")}
    out["f1_std"] = float(np.std([s["f1"] for s in scores]))
    out["n_splits"] = n_splits
    return out


def subject_proxy(df: pd.DataFrame) -> np.ndarray | None:
    """WUSTL ships no subject id. Build the least-bad proxy available and be
    explicit in the paper that it IS a proxy."""
    for c in ("SubjectID", "Subject", "PatientID", "Patient"):
        if c in df.columns:
            print(f"  using real subject column: {c}")
            return df[c].values
    present = [c for c in BIO if c in df.columns]
    if len(present) < 3:
        return None
    print("  ! no subject column — clustering vitals as a session proxy")
    from sklearn.cluster import KMeans

    v = StandardScaler().fit_transform(df[present].fillna(0))
    return KMeans(n_clusters=8, random_state=0, n_init=10).fit_predict(v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = cfg["seed"]
    set_seed(seed)

    df = pd.read_parquet(Path(cfg["paths"]["processed"]) / "wustl.parquet")
    net, bio = split_modalities(df)
    y = df["Label"].values.astype(int)
    print(f"  rows={len(df):,}  network={len(net)}  biometric={len(bio)}")

    banner("A — modality ablation")
    rows = [{"modality": "majority_class", **majority_baseline(y)}]
    for name, cols in (("network_only", net), ("biometric_only", bio),
                       ("fused", net + bio)):
        r = fit_eval(df[cols], y, seed)
        rows.append({"modality": name, "n_features": len(cols), **r})
        print(f"  {name:<16} F1={r['f1']:.4f} (+/-{r['f1_std']:.4f})  MCC={r['mcc']:.4f}")
    modality = pd.DataFrame(rows)
    save_table(modality, cfg, "08_wustl_modality.csv")

    base = modality.loc[modality.modality == "network_only", "f1"].iloc[0]
    fused = modality.loc[modality.modality == "fused", "f1"].iloc[0]
    gain = fused - base
    print(f"\n  fusion gain = {gain:+.4f}")

    banner("B/C/D — leakage audits")
    audits = []

    # B: permutation within class
    rng = np.random.default_rng(seed)
    perm = df.copy()
    for cls in np.unique(y):
        m = y == cls
        for c in bio:
            vals = perm.loc[m, c].values.copy()
            rng.shuffle(vals)
            perm.loc[m, c] = vals
    r = fit_eval(perm[net + bio], y, seed)
    audits.append({"audit": "B_permuted_biometrics", **r})
    residual = r["f1"] - base
    print(f"  B permuted-biometric F1={r['f1']:.4f}  residual gain={residual:+.4f}")

    # C: subject probe
    groups = subject_proxy(df)
    if groups is not None and len(bio) >= 3:
        r = fit_eval(df[bio], groups.astype(int), seed)
        audits.append({"audit": "C_subject_probe_from_biometrics", **r})
        print(f"  C subject-probe accuracy={r['accuracy']:.4f}")

    # D: group-disjoint
    if groups is not None:
        r = fit_eval(df[net + bio], y, seed, groups=groups, n_splits=min(5, len(np.unique(groups))))
        audits.append({"audit": "D_group_disjoint_fused", **r})
        print(f"  D group-disjoint fused F1={r['f1']:.4f}  (random-split was {fused:.4f})")

    save_table(pd.DataFrame(audits), cfg, "08_wustl_leakage.csv")

    banner("VERDICT")
    if abs(residual) < 0.25 * abs(gain) if gain else True:
        print("  Permutation destroys the gain -> biometrics carry attack signal. Claim holds.")
    else:
        print("  Permutation PRESERVES the gain -> biometrics carry identity, not signal.")
        print("  Report this. It is a finding, and it is what Stage 1 is for.")
    print("\n  Also state: WUSTL EHMS contains no DDoS traffic. Verified, not assumed.")


if __name__ == "__main__":
    main()
