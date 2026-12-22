"""Stage 0 — data preparation and profiling.

Reads the raw CICIoMT2024 WiFi-MQTT CSVs (which ship without a label column),
attaches labels from the filenames, builds the three label granularities the
paper uses, removes duplicates, and writes parquet.

Also profiles WUSTL EHMS 2020 and drops its known leakage columns.

Outputs
-------
data/processed/ciciomt_{train,test}.parquet
data/processed/wustl.parquet
results/01_data_profile.json      <- send this back
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import banner, load_config, save_json, set_seed  # noqa: E402

# --------------------------------------------------------------------------
# label derivation
# --------------------------------------------------------------------------

# maps the 19 fine classes onto the 6 attack families used in the literature
FAMILY = {
    "Benign": "Benign",
    "ARP_Spoofing": "Spoofing",
    "MQTT_DDoS_Connect": "MQTT", "MQTT_DDoS_Publish": "MQTT",
    "MQTT_DoS_Connect": "MQTT", "MQTT_DoS_Publish": "MQTT",
    "MQTT_Malformed": "MQTT",
    "Recon_OS_Scan": "Recon", "Recon_Ping_Sweep": "Recon",
    "Recon_Port_Scan": "Recon", "Recon_Vuln_Scan": "Recon",
    "DDoS_ICMP": "DDoS", "DDoS_SYN": "DDoS", "DDoS_TCP": "DDoS", "DDoS_UDP": "DDoS",
    "DoS_ICMP": "DoS", "DoS_SYN": "DoS", "DoS_TCP": "DoS", "DoS_UDP": "DoS",
}

# protocol partition for the Stage-1 provenance gate
PROTOCOL = {
    "ICMP": ["DDoS_ICMP", "DoS_ICMP"],
    "SYN": ["DDoS_SYN", "DoS_SYN"],
    "TCP": ["DDoS_TCP", "DoS_TCP"],
    "UDP": ["DDoS_UDP", "DoS_UDP"],
}


def label_from_filename(name: str) -> str:
    """CICIoMT2024 encodes the class in the filename, not in the CSV."""
    stem = Path(name).stem
    stem = re.sub(r"(_train|_test)?(\.pcap)?$", "", stem, flags=re.I)
    stem = stem.replace("-", "_").replace(" ", "_")
    # normalise a handful of known spelling variants
    fixes = {
        "MQTT_DDoS_Connect_Flood": "MQTT_DDoS_Connect",
        "MQTT_DDoS_Publish_Flood": "MQTT_DDoS_Publish",
        "MQTT_DoS_Connect_Flood": "MQTT_DoS_Connect",
        "MQTT_DoS_Publish_Flood": "MQTT_DoS_Publish",
        "Recon_VulScan": "Recon_Vuln_Scan",
        "Recon_OSScan": "Recon_OS_Scan",
        "Recon_PingSweep": "Recon_Ping_Sweep",
        "Recon_PortScan": "Recon_Port_Scan",
        "ARP_Spoofing_": "ARP_Spoofing",
        "TCP_IP_DDoS_ICMP": "DDoS_ICMP", "TCP_IP_DDoS_SYN": "DDoS_SYN",
        "TCP_IP_DDoS_TCP": "DDoS_TCP", "TCP_IP_DDoS_UDP": "DDoS_UDP",
        "TCP_IP_DoS_ICMP": "DoS_ICMP", "TCP_IP_DoS_SYN": "DoS_SYN",
        "TCP_IP_DoS_TCP": "DoS_TCP", "TCP_IP_DoS_UDP": "DoS_UDP",
    }
    return fixes.get(stem, stem)


def protocol_of(fine: str) -> str:
    for proto, members in PROTOCOL.items():
        if fine in members:
            return proto
    return "NA"


# --------------------------------------------------------------------------
# CICIoMT2024
# --------------------------------------------------------------------------

def load_split(root: Path, split: str, dtype: str) -> pd.DataFrame:
    d = root / split
    if not d.exists():
        # some mirrors flatten the structure
        files = [p for p in root.rglob("*.csv") if split in p.name.lower()]
    else:
        files = sorted(d.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no CSVs for split={split} under {root}")

    frames = []
    for f in files:
        fine = label_from_filename(f.name)
        df = pd.read_csv(f, low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        df["label_fine"] = fine
        frames.append(df)
        print(f"    {f.name:<44} {len(df):>9,}  -> {fine}")

    out = pd.concat(frames, ignore_index=True)

    unknown = sorted(set(out["label_fine"]) - set(FAMILY))
    if unknown:
        raise ValueError(
            f"unmapped class names {unknown}; add them to FAMILY in 01_data_prep.py"
        )

    out["label_family"] = out["label_fine"].map(FAMILY)
    out["label_binary"] = (out["label_family"] != "Benign").astype("int8")
    out["protocol_partition"] = out["label_fine"].map(protocol_of)

    num = out.select_dtypes(include=[np.number]).columns
    out[num] = out[num].astype(dtype)
    out = out.replace([np.inf, -np.inf], np.nan)
    return out


def profile(df: pd.DataFrame, tag: str) -> dict:
    return {
        "split": tag,
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "duplicates": int(df.duplicated().sum()),
        "missing_cells": int(df.isna().sum().sum()),
        "class_counts_fine": df["label_fine"].value_counts().to_dict(),
        "class_counts_family": df["label_family"].value_counts().to_dict(),
        "binary_counts": df["label_binary"].value_counts().to_dict(),
        "imbalance_ratio": float(
            df["label_fine"].value_counts().max() / df["label_fine"].value_counts().min()
        ),
    }


# --------------------------------------------------------------------------
# WUSTL
# --------------------------------------------------------------------------

BIO = ["Temp", "SpO2", "Pulse_Rate", "SYS", "DIA", "Heart_rate", "Resp_Rate", "ST"]


def prep_wustl(path: Path, drop_cols: list[str]) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    prof = {
        "rows": int(len(df)),
        "columns_raw": int(df.shape[1]),
        "duplicates": int(df.duplicated().sum()),
        "missing_cells": int(df.isna().sum().sum()),
    }
    for c in ("Attack Category", "Label"):
        if c in df.columns:
            prof[f"counts_{c.replace(' ', '_')}"] = df[c].value_counts().to_dict()
    for c in ("SrcAddr", "DstAddr", "SrcMac", "DstMac"):
        if c in df.columns:
            prof[f"n_unique_{c}"] = int(df[c].nunique())

    dropped = [c for c in drop_cols if c in df.columns]
    df = df.drop(columns=dropped)
    prof["dropped_leakage_columns"] = dropped
    prof["columns_after_drop"] = int(df.shape[1])
    prof["biometric_columns_present"] = [c for c in BIO if c in df.columns]

    # zero-inflation in the vitals is the tell for sensor dropout
    present = [c for c in BIO if c in df.columns]
    if present:
        prof["biometric_zero_rate"] = (df[present] == 0).mean().round(4).to_dict()
    return df, prof


# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    out_dir = Path(cfg["paths"]["processed"])
    report: dict = {"seed": cfg["seed"]}

    banner("CICIoMT2024 (WiFi-MQTT)")
    root = Path(cfg["paths"]["ciciomt_raw"])
    for split in ("train", "test"):
        print(f"\n  [{split}]")
        df = load_split(root, split, cfg["data"]["dtype"])
        before = len(df)
        if cfg["data"]["drop_duplicates"]:
            df = df.drop_duplicates().reset_index(drop=True)
        prof = profile(df, split)
        prof["duplicates_removed"] = before - len(df)
        report[f"ciciomt_{split}"] = prof

        path = out_dir / f"ciciomt_{split}.parquet"
        df.to_parquet(path, index=False)
        print(f"\n  rows {before:,} -> {len(df):,} after dedupe")
        print(f"  [saved] {path}")

    banner("WUSTL EHMS 2020")
    wdf, wprof = prep_wustl(Path(cfg["paths"]["wustl_raw"]), cfg["data"]["wustl_drop"])
    report["wustl"] = wprof
    wdf.to_parquet(out_dir / "wustl.parquet", index=False)
    print(f"  rows {wprof['rows']:,}  cols {wprof['columns_raw']} -> {wprof['columns_after_drop']}")
    print(f"  dropped leakage: {wprof['dropped_leakage_columns']}")

    save_json(report, cfg, "01_data_profile.json")
    banner("done — send results/01_data_profile.json back")


if __name__ == "__main__":
    main()
