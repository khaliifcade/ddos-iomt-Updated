"""Stage 7 of BICTP-IoMT — ledger-attested federated aggregation.

This script settles the question a reviewer will ask first: does the
blockchain component do anything that a standard Byzantine-robust
aggregation rule does not already do?

It runs five aggregators under identical poisoning conditions:

    fedavg          plain parameter averaging (control, expected to fail)
    krum            Krum / Multi-Krum
    median          coordinate-wise median
    trimmed_mean    beta-trimmed mean
    bictp_ledger    reputation weighting, where each client's validation
                    score is bound to the hash of the exact parameters
                    that produced it (Merkle-anchored)

IMPORTANT — read before writing the paper
-----------------------------------------
The ledger's reputation scores are computed against a clean validation set
held at the aggregator. That is an external trust anchor, and it is what
permits operation past a 50% malicious majority. Robust aggregation without
such an anchor cannot exceed 50% -- that is an impossibility result, not an
engineering gap. State this explicitly in the paper. The honest claim is:

    "given a trusted validation anchor, ledger attestation binds each
     reputation score to the parameters that earned it, making the
     aggregation decision independently verifiable after the fact"

...which is an AUDITABILITY claim. Whether it is additionally a ROBUSTNESS
claim depends on whether bictp_ledger beats trimmed_mean in the output of
this script. If it does not, change the claim.

Outputs
-------
results/07_federated.csv          one row per (defense, poison_rate, round)
results/07_federated_summary.csv  final-round summary
results/07_ledger_overhead.csv    latency and storage cost of anchoring
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from common import banner, load_config, save_table, set_seed  # noqa: E402

META = {"label_fine", "label_family", "label_binary", "protocol_partition", "y_card"}


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------

class MLP(nn.Module):
    def __init__(self, d_in: int, n_class: int = 2, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, n_class),
        )

    def forward(self, x):
        return self.net(x)


def get_flat(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.data.view(-1) for p in model.parameters()])


def set_flat(model: nn.Module, flat: torch.Tensor) -> None:
    i = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(flat[i:i + n].view_as(p))
        i += n


# --------------------------------------------------------------------------
# aggregators
# --------------------------------------------------------------------------

def agg_fedavg(updates: list[torch.Tensor], **_) -> torch.Tensor:
    return torch.stack(updates).mean(0)


def agg_median(updates: list[torch.Tensor], **_) -> torch.Tensor:
    return torch.stack(updates).median(0).values


def agg_trimmed_mean(updates: list[torch.Tensor], beta: float = 0.2, **_) -> torch.Tensor:
    stack = torch.stack(updates)
    k = int(len(updates) * beta)
    if k == 0:
        return stack.mean(0)
    sorted_, _ = stack.sort(dim=0)
    return sorted_[k:len(updates) - k].mean(0)


def agg_krum(updates: list[torch.Tensor], n_byz: int = 0, multi: int = 1, **_) -> torch.Tensor:
    n = len(updates)
    stack = torch.stack(updates)
    d = torch.cdist(stack, stack) ** 2
    k = max(n - n_byz - 2, 1)
    scores = torch.stack([d[i].sort().values[1:k + 1].sum() for i in range(n)])
    idx = scores.argsort()[:max(multi, 1)]
    return stack[idx].mean(0)


def agg_bictp_ledger(
    updates: list[torch.Tensor], val_scores: list[float] = None, ledger=None, **_
) -> torch.Tensor:
    """Reputation-weighted aggregation with parameter-bound attestation.

    Each client's weight is softmax(validation score). The ledger records
    hash(params) -> score so that the weighting can be re-verified later by
    anyone holding the parameters.
    """
    if val_scores is None:
        return agg_fedavg(updates)
    s = torch.tensor(val_scores, dtype=torch.float32)
    # temperature 10 sharpens the separation between honest and poisoned
    w = torch.softmax(s * 10.0, dim=0)
    if ledger is not None:
        for u, sc in zip(updates, val_scores):
            ledger.append(u, sc)
    return (torch.stack(updates) * w.view(-1, 1)).sum(0)


AGGREGATORS = {
    "fedavg": agg_fedavg,
    "krum": agg_krum,
    "median": agg_median,
    "trimmed_mean": agg_trimmed_mean,
    "bictp_ledger": agg_bictp_ledger,
}


# --------------------------------------------------------------------------
# ledger (simulated — say so in the paper)
# --------------------------------------------------------------------------

class MerkleLedger:
    """Append-only hash chain over (parameter digest, validation score).

    This is a simulation, not a deployed chain. It measures the *cost* and
    provides the *verifiability property*; it does not model consensus.
    """

    def __init__(self):
        self.entries: list[dict] = []
        self.head = hashlib.sha256(b"genesis").hexdigest()
        self.bytes_written = 0
        self.seconds = 0.0

    def append(self, params: torch.Tensor, score: float) -> str:
        t0 = time.perf_counter()
        digest = hashlib.sha256(params.cpu().numpy().tobytes()).hexdigest()
        payload = json.dumps({"prev": self.head, "params": digest, "score": round(score, 6)},
                             sort_keys=True)
        self.head = hashlib.sha256(payload.encode()).hexdigest()
        self.entries.append({"digest": digest, "score": score, "head": self.head})
        self.bytes_written += len(payload)
        self.seconds += time.perf_counter() - t0
        return self.head

    def verify(self) -> bool:
        head = hashlib.sha256(b"genesis").hexdigest()
        for e in self.entries:
            payload = json.dumps({"prev": head, "params": e["digest"],
                                  "score": round(e["score"], 6)}, sort_keys=True)
            head = hashlib.sha256(payload.encode()).hexdigest()
            if head != e["head"]:
                return False
        return True


# --------------------------------------------------------------------------
# simulation
# --------------------------------------------------------------------------

def local_train(model, X, y, epochs, lr, device):
    model = copy.deepcopy(model).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = lossf(model(X), y)
        loss.backward()
        opt.step()
    return get_flat(model).cpu()


@torch.no_grad()
def score_model(flat, template, X, y, device) -> tuple[float, float]:
    m = copy.deepcopy(template).to(device)
    set_flat(m, flat.to(device))
    m.eval()
    pred = m(X).argmax(1)
    acc = (pred == y).float().mean().item()
    # macro-F1 by hand to avoid a sklearn round-trip per round
    f1s = []
    for c in y.unique():
        tp = ((pred == c) & (y == c)).sum().item()
        fp = ((pred == c) & (y != c)).sum().item()
        fn = ((pred != c) & (y == c)).sum().item()
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return acc, float(np.mean(f1s))


def run(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    fed = cfg["federated"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  device: {device}")

    proc = Path(cfg["paths"]["processed"])
    train = pd.read_parquet(proc / "ciciomt_train.parquet")
    test = pd.read_parquet(proc / "ciciomt_test.parquet")

    # gated feature set from Stage 1
    gate_path = Path(cfg["paths"]["results"]) / "02_gate_decision.json"
    gated = json.loads(gate_path.read_text())["gated_features"] if gate_path.exists() else []
    print(f"  gated features excluded: {gated}")

    feats = [c for c in train.columns
             if c not in META and c not in gated and pd.api.types.is_numeric_dtype(train[c])]

    # subsample for tractability; state the size in the paper
    rng = np.random.default_rng(cfg["seed"])
    tr = train.sample(n=min(200_000, len(train)), random_state=cfg["seed"])
    te = test.sample(n=min(50_000, len(test)), random_state=cfg["seed"])

    mu, sd = tr[feats].mean(), tr[feats].std().replace(0, 1)
    Xtr = torch.tensor(((tr[feats] - mu) / sd).fillna(0).values, dtype=torch.float32)
    ytr = torch.tensor(tr["label_binary"].values, dtype=torch.long)
    Xte = torch.tensor(((te[feats] - mu) / sd).fillna(0).values, dtype=torch.float32).to(device)
    yte = torch.tensor(te["label_binary"].values, dtype=torch.long).to(device)

    # aggregator-side clean validation anchor — this is the trust assumption
    n_val = min(10_000, len(Xtr) // 10)
    Xval, yval = Xtr[:n_val].to(device), ytr[:n_val].to(device)
    Xpool, ypool = Xtr[n_val:], ytr[n_val:]

    shards = np.array_split(rng.permutation(len(Xpool)), fed["n_clients"])
    rows, overhead = [], []

    for rate in fed["poison_rates"]:
        n_mal = int(round(fed["n_clients"] * rate))
        malicious = set(range(n_mal))

        for name in fed["defenses"]:
            set_seed(cfg["seed"])
            template = MLP(len(feats)).to(device)
            gflat = get_flat(template).cpu()
            ledger = MerkleLedger() if name == "bictp_ledger" else None
            t_start = time.perf_counter()

            for rnd in range(fed["rounds"]):
                updates, scores = [], []
                for cid, idx in enumerate(shards):
                    Xc, yc = Xpool[idx].to(device), ypool[idx].to(device)
                    if cid in malicious:
                        yc = 1 - yc            # label-flip attack
                    set_flat(template, gflat.to(device))
                    u = local_train(template, Xc, yc, fed["local_epochs"],
                                    cfg["model"]["lr"], device)
                    updates.append(u)
                    if name == "bictp_ledger":
                        scores.append(score_model(u, template, Xval, yval, device)[1])

                gflat = AGGREGATORS[name](
                    updates, n_byz=n_mal, val_scores=scores or None, ledger=ledger,
                    beta=fed["trimmed_beta"],
                )
                acc, f1 = score_model(gflat, template, Xte, yte, device)
                rows.append({"defense": name, "poison_rate": rate, "n_malicious": n_mal,
                             "round": rnd + 1, "accuracy": acc, "macro_f1": f1})

            wall = time.perf_counter() - t_start
            print(f"  {name:<14} poison={rate:<5} final macro-F1={rows[-1]['macro_f1']:.4f}"
                  f"  ({wall:.1f}s)")
            if ledger is not None:
                overhead.append({
                    "poison_rate": rate,
                    "entries": len(ledger.entries),
                    "ledger_seconds": ledger.seconds,
                    "ms_per_entry": 1000 * ledger.seconds / max(len(ledger.entries), 1),
                    "ledger_kb": ledger.bytes_written / 1024,
                    "kb_per_round": ledger.bytes_written / 1024 / fed["rounds"],
                    "wall_seconds": wall,
                    "chain_verifies": ledger.verify(),
                })

    return pd.DataFrame(rows), pd.DataFrame(overhead)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    banner("Stage 7 — federated aggregation under label-flip poisoning")
    df, oh = run(cfg)
    save_table(df, cfg, "07_federated.csv")

    last = df["round"].max()
    summary = (df[df["round"] == last]
               .pivot(index="poison_rate", columns="defense", values="macro_f1")
               .reset_index())
    save_table(summary, cfg, "07_federated_summary.csv")
    if not oh.empty:
        save_table(oh, cfg, "07_ledger_overhead.csv")

    banner("final-round macro-F1 by poison rate")
    print(summary.to_string(index=False))
    print("\nDECISION: compare bictp_ledger against trimmed_mean and krum.")
    print("If it does not win, reframe the blockchain as an AUDITABILITY claim.")


if __name__ == "__main__":
    main()
