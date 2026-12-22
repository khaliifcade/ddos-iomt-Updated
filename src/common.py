"""Shared utilities for the BICTP-IoMT pipeline.

Everything here is deliberately dependency-light so that a failure in one
experiment stage cannot cascade into the others.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)

# --------------------------------------------------------------------------
# config / seeding
# --------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path = "configs/default.yaml") -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    # resolve all paths relative to repo root
    for key, value in cfg["paths"].items():
        p = Path(value)
        cfg["paths"][key] = str(p if p.is_absolute() else ROOT / p)
    for key in ("processed", "results", "figures", "checkpoints"):
        Path(cfg["paths"][key]).mkdir(parents=True, exist_ok=True)
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------

def apply_compute_limits(cfg: dict) -> dict:
    """Pin thread counts to the physical core budget.

    On a 4-core CPU with no hyperthreading, letting BLAS and torch each
    spawn their own pool oversubscribes the machine and makes tree fitting
    and matmuls slower rather than faster. Call this once at the top of
    every script, before importing anything that builds a thread pool.
    """
    comp = cfg.get("compute", {})
    n = int(comp.get("n_jobs", os.cpu_count() or 4))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, str(n))
    try:
        import torch

        torch.set_num_threads(int(comp.get("torch_threads", n)))
    except ImportError:
        pass
    return {"n_jobs": n, "device": comp.get("device", "cpu")}


def stratified_subsample(df, label_col: str, n: int, seed: int):
    """Proportional stratified subsample that never drops a class entirely.

    Rare classes are kept in full; the remaining budget is allocated
    proportionally. Report the resulting size in the paper -- a subsample
    is defensible, an unreported one is not.
    """
    if n is None or n >= len(df):
        return df
    counts = df[label_col].value_counts()
    floor = min(500, counts.min())
    keep = {}
    budget = n - floor * len(counts)
    total = counts.sum()
    for cls, c in counts.items():
        extra = int(round(budget * c / total)) if budget > 0 else 0
        keep[cls] = min(c, floor + extra)
    parts = [df[df[label_col] == cls].sample(k, random_state=seed)
             for cls, k in keep.items() if k > 0]
    out = pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    print(f"  subsampled {len(df):,} -> {len(out):,} rows "
          f"({df[label_col].nunique()} classes preserved)")
    return out


def evaluate(y_true, y_pred, average: str = "macro", pos_label: int = 1) -> dict:
    """Standard metric block. `average` is recorded so tables can state it."""
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=average, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=average, zero_division=0),
        "f1": f1_score(y_true, y_pred, average=average, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "averaging": average,
    }
    labels = np.unique(np.concatenate([np.asarray(y_true), np.asarray(y_pred)]))
    if len(labels) == 2:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=labels).ravel()
        out["benign_fpr"] = fp / (fp + tn) if (fp + tn) else 0.0
        out["fnr"] = fn / (fn + tp) if (fn + tp) else 0.0
    return out


def majority_baseline(y_true) -> dict:
    """The number every table needs so a reader can see what 'trivial' scores."""
    y_true = np.asarray(y_true)
    vals, counts = np.unique(y_true, return_counts=True)
    y_pred = np.full_like(y_true, vals[counts.argmax()])
    m = evaluate(y_true, y_pred)
    m["model"] = "majority_class"
    return m


def summarise_repeats(rows: list[dict], keys=("f1", "mcc", "accuracy")) -> dict:
    """mean +/- 95% CI over repeated runs. Report this, not a single seed."""
    out = {}
    for k in keys:
        vals = np.array([r[k] for r in rows if k in r], dtype=float)
        if vals.size == 0:
            continue
        mean = vals.mean()
        # normal-approximation CI; with n_repeats=5 this is indicative, say so
        half = 1.96 * vals.std(ddof=1) / np.sqrt(vals.size) if vals.size > 1 else 0.0
        out[f"{k}_mean"] = mean
        out[f"{k}_ci95"] = half
        out[f"{k}_n"] = int(vals.size)
    return out


# --------------------------------------------------------------------------
# results IO
# --------------------------------------------------------------------------

def save_table(df: pd.DataFrame, cfg: dict, name: str) -> Path:
    path = Path(cfg["paths"]["results"]) / name
    df.to_csv(path, index=False)
    print(f"  [saved] {path}  ({len(df)} rows)")
    return path


def save_json(obj: dict, cfg: dict, name: str) -> Path:
    path = Path(cfg["paths"]["results"]) / name

    def _default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=_default)
    print(f"  [saved] {path}")
    return path


def banner(text: str) -> None:
    print("\n" + "=" * 72)
    print(text)
    print("=" * 72)
