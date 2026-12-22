"""Stage 5 of BICTP-IoMT — continuous threat prediction, honestly baselined.

The prediction claim ("anticipates the threat state k flows ahead") is only
meaningful relative to what trivial predictors achieve. Flow labels in
capture-ordered network data are heavily autocorrelated, so a persistence
predictor -- "the next state equals the current state" -- is very strong.

This script reports, for every horizon k:

    persistence     y_hat(t+k) = y(t)
    majority        the majority class of the preceding window
    markov1         order-1 transition matrix fitted on train
    gru             the BICTP temporal head

...plus the label autocorrelation function, which explains *why* the
baselines are strong and belongs in the paper as a figure.

CAVEAT that must appear in the Methods section
----------------------------------------------
CIC IoMT 2024 carries no timestamp, flow id, or sequence number. The
"sequence" used here is within-capture row order, which is a surrogate for
temporal order, not temporal order itself. State this. A reviewer who finds
it unstated will treat every prediction number as unsound.

Outputs
-------
results/05_temporal.csv
results/05_label_acf.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from common import banner, evaluate, load_config, save_table, set_seed  # noqa: E402

META = {"label_fine", "label_family", "label_binary", "protocol_partition", "y_card"}


# --------------------------------------------------------------------------
# baselines
# --------------------------------------------------------------------------

def persistence(y: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    return y[:-k], y[k:]          # (prediction, truth)


def majority_window(y: np.ndarray, k: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    preds, truth = [], []
    for t in range(w, len(y) - k):
        window = y[t - w:t]
        vals, counts = np.unique(window, return_counts=True)
        preds.append(vals[counts.argmax()])
        truth.append(y[t + k])
    return np.array(preds), np.array(truth)


def markov1(y_tr: np.ndarray, y_te: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    classes = np.unique(np.concatenate([y_tr, y_te]))
    idx = {c: i for i, c in enumerate(classes)}
    n = len(classes)
    T = np.ones((n, n))                       # Laplace smoothing
    for a, b in zip(y_tr[:-1], y_tr[1:]):
        T[idx[a], idx[b]] += 1
    T /= T.sum(1, keepdims=True)
    Tk = np.linalg.matrix_power(T, k)
    preds = np.array([classes[Tk[idx[c]].argmax()] for c in y_te[:-k]])
    return preds, y_te[k:]


def label_acf(y: np.ndarray, max_lag: int = 50) -> pd.DataFrame:
    """Agreement rate at each lag. Plainer than a Pearson ACF for labels."""
    return pd.DataFrame([
        {"lag": lag, "agreement": float((y[:-lag] == y[lag:]).mean())}
        for lag in range(1, max_lag + 1)
    ])


# --------------------------------------------------------------------------
# GRU head
# --------------------------------------------------------------------------

class TemporalHead(nn.Module):
    def __init__(self, d_in: int, hidden: int, n_class: int):
        super().__init__()
        self.gru = nn.GRU(d_in, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, n_class)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])


def make_windows(X: np.ndarray, y: np.ndarray, w: int, k: int):
    n = len(X) - w - k
    if n <= 0:
        raise ValueError("sequence shorter than window + horizon")
    Xs = np.stack([X[i:i + w] for i in range(n)])
    ys = y[w + k - 1: w + k - 1 + n]
    return torch.tensor(Xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.long)


def train_gru(Xtr, ytr, Xte, yte, cfg, n_class, device):
    m = TemporalHead(Xtr.shape[2], cfg["temporal"]["gru_hidden"], n_class).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=cfg["model"]["lr"])
    lossf = nn.CrossEntropyLoss()
    bs = cfg["model"]["batch_size"]

    for _ in range(12):
        m.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            lossf(m(Xtr[b].to(device)), ytr[b].to(device)).backward()
            opt.step()

    m.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xte), bs):
            preds.append(m(Xte[i:i + bs].to(device)).argmax(1).cpu())
    return torch.cat(preds).numpy()


# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--target", default="label_family",
                    choices=["label_binary", "label_family"])
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    proc = Path(cfg["paths"]["processed"])
    df = pd.read_parquet(proc / "ciciomt_train.parquet")

    import json
    gp = Path(cfg["paths"]["results"]) / "02_gate_decision.json"
    gated = json.loads(gp.read_text())["gated_features"] if gp.exists() else []
    feats = [c for c in df.columns
             if c not in META and c not in gated and pd.api.types.is_numeric_dtype(df[c])]

    codes, classes = pd.factorize(df[args.target])
    y = codes.astype(int)
    mu, sd = df[feats].mean(), df[feats].std().replace(0, 1)
    X = ((df[feats] - mu) / sd).fillna(0).values.astype(np.float32)

    cut = int(0.8 * len(y))
    w = cfg["temporal"]["window"]

    banner("label autocorrelation (why the baselines are strong)")
    acf = label_acf(y, 50)
    save_table(acf, cfg, "05_label_acf.csv")
    print(acf.head(10).to_string(index=False))

    rows = []
    for k in cfg["temporal"]["horizons"]:
        banner(f"horizon k = {k}")

        p, t = persistence(y[cut:], k)
        rows.append({"horizon": k, "method": "persistence", **evaluate(t, p)})

        p, t = majority_window(y[cut:], k, w)
        rows.append({"horizon": k, "method": "majority_window", **evaluate(t, p)})

        p, t = markov1(y[:cut], y[cut:], k)
        rows.append({"horizon": k, "method": "markov1", **evaluate(t, p)})

        Xtr, ytr = make_windows(X[:cut], y[:cut], w, k)
        Xte, yte = make_windows(X[cut:], y[cut:], w, k)
        pred = train_gru(Xtr, ytr, Xte, yte, cfg, len(classes), device)
        rows.append({"horizon": k, "method": "bictp_gru",
                     **evaluate(yte.numpy(), pred)})

        for r in rows[-4:]:
            print(f"  {r['method']:<16} F1={r['f1']:.4f}  MCC={r['mcc']:.4f}")

    out = pd.DataFrame(rows)
    save_table(out, cfg, "05_temporal.csv")

    banner("VERDICT")
    piv = out.pivot(index="horizon", columns="method", values="f1")
    print(piv.to_string())
    gru_wins = (piv["bictp_gru"] > piv["persistence"]).sum()
    print(f"\n  GRU beats persistence at {gru_wins}/{len(piv)} horizons.")
    if gru_wins < len(piv):
        print("  -> The prediction claim must be softened. Do not headline it.")


if __name__ == "__main__":
    main()
