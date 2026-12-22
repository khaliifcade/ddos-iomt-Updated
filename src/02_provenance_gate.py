"""Stage 1 of BICTP-IoMT — the provenance audit gate.

This is a *component of the framework*, not a critique of it. Before any
detector is fitted, the gate screens every feature for capture-provenance
dependence and excludes the ones that fail. Two criteria, both required:

  C1  Partition Transfer Score (PTS)
      A feature's discriminative power should survive a change of protocol
      family. PTS = cross-partition MCC / in-partition MCC. A feature that
      is genuinely mechanism-related transfers; one that encodes recording
      conditions transfers *too well* on a task it should not solve.

  C2  Dominance ratio
      If one feature's single-feature MCC exceeds the runner-up by more than
      `dominance_ratio`, on a task no single scalar should solve, that is a
      leakage signature rather than a discovery.

A feature is gated out when it clears `min_single_feature_mcc` on the
cardinality (DDoS-vs-DoS) task AND its dominance ratio exceeds the threshold.
The gate is then validated by ablation: retrain with and without.

Outputs
-------
results/02_gate_singlefeature_cardinality.csv
results/02_gate_singlefeature_detect.csv
results/02_gate_decision.json
results/02_ablation.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, matthews_corrcoef
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).parent))
from common import banner, evaluate, load_config, save_json, save_table, set_seed  # noqa: E402

META = {"label_fine", "label_family", "label_binary", "protocol_partition"}


def feature_columns(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if c not in META]
    return [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]


# --------------------------------------------------------------------------
# single-feature probes
# --------------------------------------------------------------------------

def single_feature_mcc(
    tr_x: np.ndarray, tr_y: np.ndarray, te_x: np.ndarray, te_y: np.ndarray, seed: int
) -> float:
    """A depth-3 stump. Deliberately weak: we are measuring how much signal
    lives in ONE feature, not how good a model can be."""
    if np.unique(tr_y).size < 2 or np.unique(te_y).size < 2:
        return float("nan")
    clf = DecisionTreeClassifier(max_depth=3, random_state=seed)
    clf.fit(tr_x.reshape(-1, 1), tr_y)
    return matthews_corrcoef(te_y, clf.predict(te_x.reshape(-1, 1)))


def probe_all_features(
    train: pd.DataFrame, test: pd.DataFrame, feats: list[str], y_col: str, seed: int
) -> pd.DataFrame:
    rows = []
    ytr, yte = train[y_col].values, test[y_col].values
    for f in feats:
        xtr = np.nan_to_num(train[f].values.astype(np.float64))
        xte = np.nan_to_num(test[f].values.astype(np.float64))
        rows.append({"feature": f, "mcc": single_feature_mcc(xtr, ytr, xte, yte, seed)})
    return pd.DataFrame(rows).sort_values("mcc", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------
# the gate
# --------------------------------------------------------------------------

def cardinality_frame(df: pd.DataFrame) -> pd.DataFrame:
    """DDoS vs DoS only — the task whose apparent solution we are screening."""
    sub = df[df["label_family"].isin(["DDoS", "DoS"])].copy()
    sub["y_card"] = (sub["label_family"] == "DDoS").astype(int)
    return sub


def run_gate(train: pd.DataFrame, test: pd.DataFrame, cfg: dict) -> dict:
    seed = cfg["seed"]
    g = cfg["gate"]
    feats = feature_columns(train)

    tr_c, te_c = cardinality_frame(train), cardinality_frame(test)

    # ---- in-partition (random split of the union) -------------------------
    banner("C1a — single-feature MCC, in-partition (random split)")
    pool = pd.concat([tr_c, te_c], ignore_index=True)
    rng = np.random.default_rng(seed)
    mask = rng.random(len(pool)) < 0.7
    in_part = probe_all_features(pool[mask], pool[~mask], feats, "y_card", seed)
    print(in_part.head(8).to_string(index=False))

    # ---- cross-partition (protocol-disjoint) ------------------------------
    banner("C1b — single-feature MCC, protocol-disjoint transfer")
    parts = [p for p in g["partitions"] if p in set(pool["protocol_partition"])]
    per_part = {}
    for held in parts:
        tr = pool[pool["protocol_partition"] != held]
        te = pool[pool["protocol_partition"] == held]
        if te.empty or tr.empty:
            continue
        per_part[held] = probe_all_features(tr, te, feats, "y_card", seed)
        print(f"  held-out {held}: top = {per_part[held].iloc[0].feature} "
              f"({per_part[held].iloc[0].mcc:.4f})")

    cross = (
        pd.concat([d.assign(held_out=k) for k, d in per_part.items()])
        .groupby("feature")["mcc"]
        .agg(["mean", "std", "count"])
        .rename(columns={"mean": "cross_mcc", "std": "cross_std", "count": "n_partitions"})
        .reset_index()
    )

    table = (
        in_part.rename(columns={"mcc": "in_mcc"})
        .merge(cross, on="feature")
        .sort_values("cross_mcc", ascending=False)
        .reset_index(drop=True)
    )
    table["pts"] = table["cross_mcc"] / table["in_mcc"].replace(0, np.nan)

    # ---- C2 dominance -----------------------------------------------------
    top, second = table.iloc[0], table.iloc[1]
    dominance = float(top.cross_mcc / max(second.cross_mcc, 1e-9))

    gated = []
    if top.cross_mcc >= g["min_single_feature_mcc"] and dominance >= g["dominance_ratio"]:
        gated.append(top.feature)

    decision = {
        "criterion_min_single_feature_mcc": g["min_single_feature_mcc"],
        "criterion_dominance_ratio": g["dominance_ratio"],
        "top_feature": top.feature,
        "top_cross_mcc": float(top.cross_mcc),
        "top_cross_std": float(top.cross_std) if not np.isnan(top.cross_std) else None,
        "second_feature": second.feature,
        "second_cross_mcc": float(second.cross_mcc),
        "dominance_ratio_measured": dominance,
        "gated_features": gated,
        "n_partitions": parts,
    }
    banner("gate decision")
    for k, v in decision.items():
        print(f"  {k}: {v}")
    return {"table": table, "decision": decision, "per_partition": per_part}


# --------------------------------------------------------------------------
# ablation — does gating actually change the conclusion?
# --------------------------------------------------------------------------

def ablation(train: pd.DataFrame, test: pd.DataFrame, gated: list[str], cfg: dict) -> pd.DataFrame:
    import lightgbm as lgb

    seed = cfg["seed"]
    feats = feature_columns(train)
    tr_c, te_c = cardinality_frame(train), cardinality_frame(test)
    pool = pd.concat([tr_c, te_c], ignore_index=True)
    rows = []

    for config, cols in (("IAT retained", feats),
                         ("gated", [c for c in feats if c not in gated])):
        # random split
        rng = np.random.default_rng(seed)
        m = rng.random(len(pool)) < 0.7
        clf = lgb.LGBMClassifier(n_estimators=200, random_state=seed, verbose=-1)
        clf.fit(pool.loc[m, cols], pool.loc[m, "y_card"])
        r = evaluate(pool.loc[~m, "y_card"], clf.predict(pool.loc[~m, cols]), average="binary")
        rows.append({"config": config, "protocol": "random_split", "n_test": int((~m).sum()), **r})

        # protocol-disjoint
        for held in cfg["gate"]["partitions"]:
            tr = pool[pool["protocol_partition"] != held]
            te = pool[pool["protocol_partition"] == held]
            if te.empty or tr["y_card"].nunique() < 2 or te["y_card"].nunique() < 2:
                continue
            clf = lgb.LGBMClassifier(n_estimators=200, random_state=seed, verbose=-1)
            clf.fit(tr[cols], tr["y_card"])
            r = evaluate(te["y_card"], clf.predict(te[cols]), average="binary")
            rows.append({"config": config, "protocol": held, "n_test": len(te), **r})

    df = pd.DataFrame(rows)
    banner("ablation — DDoS vs DoS")
    print(df[["config", "protocol", "n_test", "f1", "mcc"]].to_string(index=False))
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    proc = Path(cfg["paths"]["processed"])
    train = pd.read_parquet(proc / "ciciomt_train.parquet")
    test = pd.read_parquet(proc / "ciciomt_test.parquet")

    res = run_gate(train, test, cfg)
    save_table(res["table"], cfg, "02_gate_singlefeature_cardinality.csv")
    save_json(res["decision"], cfg, "02_gate_decision.json")

    # the same probe on benign-vs-attack, to show the gate is task-specific
    banner("control — same probe on benign vs attack")
    feats = feature_columns(train)
    det = probe_all_features(train, test, feats, "label_binary", cfg["seed"])
    save_table(det, cfg, "02_gate_singlefeature_detect.csv")
    print(det.head(8).to_string(index=False))

    abl = ablation(train, test, res["decision"]["gated_features"], cfg)
    save_table(abl, cfg, "02_ablation.csv")
    banner("done — send results/02_*.csv and 02_gate_decision.json back")


if __name__ == "__main__":
    main()
