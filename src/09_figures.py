"""Stage 9 — figure generation.

Reads results/*.csv and writes publication-quality figures to figures/.
Every figure degrades gracefully: if its source CSV is absent the figure is
skipped with a message naming the script that would produce it, so this can
be run at any point during the experimental campaign.

Usage
-----
    python src/09_figures.py --all
    python src/09_figures.py --only fig02 fig06
    python src/09_figures.py --all --demo      # synthetic data, to check style
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).parent))
from common import banner, load_config  # noqa: E402

# --------------------------------------------------------------------------
# style — one place, so every figure matches
# --------------------------------------------------------------------------

DPI = 300
INK = "#1a1a1a"
GREY = "#8c8c8c"
BLUE = "#1f3864"
RED = "#c0392b"
GREEN = "#2e7d32"
AMBER = "#d9821b"
PALETTE = [BLUE, RED, GREEN, AMBER, "#6a3d9a", "#00838f"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.edgecolor": GREY,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK,
    "ytick.color": INK,
    "legend.frameon": False,
    "figure.dpi": 110,
    "savefig.dpi": DPI,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

FIGDIR: Path
RESDIR: Path


def _load(name: str, producer: str) -> pd.DataFrame | None:
    p = RESDIR / name
    if not p.exists():
        print(f"  skip  — {name} not found (run: {producer})")
        return None
    return pd.read_csv(p)


def _save(fig, stem: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(FIGDIR / f"{stem}.{ext}")
    plt.close(fig)
    print(f"  [saved] figures/{stem}.png  (+ .pdf)")


def _title(ax, title: str, subtitle: str | None = None) -> None:
    """Title with the subtitle above it, so the two never collide."""
    ax.set_title(title, loc="left", fontweight="bold", pad=20 if subtitle else 8)
    if subtitle:
        ax.text(0, 1.005, subtitle, transform=ax.transAxes,
                fontsize=8, color=GREY, va="bottom")


# --------------------------------------------------------------------------
# fig01 — architecture
# --------------------------------------------------------------------------

def fig01_architecture(demo=False) -> None:
    stages = [
        ("S1", "Provenance\naudit gate", BLUE),
        ("S2", "Residual\nextractor", BLUE),
        ("S3", "Dual-head\ncascade", BLUE),
        ("S4", "Open-set\nrejection", BLUE),
        ("S5", "Temporal\nprediction", GREEN),
        ("S6", "Drift\nadaptation", AMBER),
        ("S7", "Ledger-attested\naggregation", RED),
    ]
    fig, ax = plt.subplots(figsize=(11.6, 3.1))
    left_pad, right_pad = 11, 13
    ax.set_xlim(0, left_pad + 10 * len(stages) + right_pad)
    ax.set_ylim(0, 30)
    ax.axis("off")

    x = left_pad
    centres = []
    for tag, label, colour in stages:
        box = FancyBboxPatch((x, 12), 8.4, 9, boxstyle="round,pad=0.35",
                             linewidth=1.4, edgecolor=colour, facecolor=colour + "18")
        ax.add_patch(box)
        ax.text(x + 4.2, 18.6, tag, ha="center", va="center",
                fontsize=8.5, fontweight="bold", color=colour)
        ax.text(x + 4.2, 15.2, label, ha="center", va="center", fontsize=8, color=INK)
        centres.append(x + 4.2)
        x += 10

    for a, b in zip(centres[:-1], centres[1:]):
        ax.add_patch(FancyArrowPatch((a + 4.4, 16.5), (b - 4.4, 16.5),
                                     arrowstyle="-|>", mutation_scale=11,
                                     linewidth=1.1, color=GREY))

    ax.text(centres[0] - 6.0, 16.5, "flow\nrecords", ha="right", va="center",
            fontsize=8, color=GREY, style="italic")
    ax.text(centres[-1] + 6.0, 16.5, "attested\nglobal model", ha="left", va="center",
            fontsize=8, color=GREY, style="italic")

    # feedback: S6 -> S2, routed beneath the row so it crosses nothing
    y = 6.5
    ax.plot([centres[5], centres[5]], [11.6, y], color=AMBER, linewidth=1.1, linestyle="--")
    ax.plot([centres[5], centres[1]], [y, y], color=AMBER, linewidth=1.1, linestyle="--")
    ax.add_patch(FancyArrowPatch((centres[1], y), (centres[1], 11.6),
                                 arrowstyle="-|>", mutation_scale=11,
                                 linewidth=1.1, color=AMBER, linestyle="--"))
    ax.text((centres[1] + centres[5]) / 2, y - 3.2,
            "incremental update (rehearsal + EWC)",
            ha="center", fontsize=7.5, color=AMBER, style="italic")

    ax.text(2, 27.0, "BICTP-IoMT", fontsize=12, fontweight="bold", color=BLUE)
    ax.text(2, 24.0, "Blockchain-Based Intelligent Continuous Threat Prediction",
            fontsize=8.5, color=GREY)
    _save(fig, "fig01_architecture")


# --------------------------------------------------------------------------
# fig02 / fig03 — single-feature probes
# --------------------------------------------------------------------------

def _probe_bar(df, value_col, title, subtitle, stem, top=15, gated=None):
    d = df.dropna(subset=[value_col]).nlargest(top, value_col).iloc[::-1]
    gated = set(gated or [])
    colours = [RED if f in gated else BLUE for f in d["feature"]]

    fig, ax = plt.subplots(figsize=(6.4, 0.28 * len(d) + 1.5))
    bars = ax.barh(d["feature"], d[value_col], color=colours, height=0.72)
    err = "cross_std" if "cross_std" in d.columns else None
    if err:
        ax.errorbar(d[value_col], range(len(d)), xerr=d[err].fillna(0),
                    fmt="none", ecolor=GREY, elinewidth=0.8, capsize=2)

    for b, v in zip(bars, d[value_col]):
        ax.text(v + 0.012, b.get_y() + b.get_height() / 2, f"{v:.3f}",
                va="center", fontsize=7.5, color=INK)

    ax.set_xlabel("single-feature MCC")
    ax.set_xlim(0, min(1.13, max(d[value_col]) * 1.22))
    _title(ax, title, subtitle)
    if gated & set(d["feature"]):
        ax.scatter([], [], color=RED, marker="s", s=40, label="gated out by Stage 1")
        ax.legend(loc="lower right", fontsize=8)
    _save(fig, stem)


def fig02_cardinality_probe(demo=False) -> None:
    df = _load("02_gate_singlefeature_cardinality.csv", "python src/02_provenance_gate.py")
    if df is None:
        return
    gated = []
    dec = RESDIR / "02_gate_decision.json"
    if dec.exists():
        gated = json.loads(dec.read_text()).get("gated_features", [])
    col = "cross_mcc" if "cross_mcc" in df.columns else "mcc"
    _probe_bar(df, col,
               "Attack cardinality: DDoS vs DoS",
               "single-feature MCC under protocol-disjoint transfer, mean over held-out partitions",
               "fig02_cardinality_probe", gated=gated)


def fig03_detect_probe(demo=False) -> None:
    df = _load("02_gate_singlefeature_detect.csv", "python src/02_provenance_gate.py")
    if df is None:
        return
    gated = []
    dec = RESDIR / "02_gate_decision.json"
    if dec.exists():
        gated = json.loads(dec.read_text()).get("gated_features", [])
    _probe_bar(df, "mcc",
               "Control: benign vs attack",
               "the gated feature is not anomalous here — the artefact is task-specific",
               "fig03_detect_probe", gated=gated)


# --------------------------------------------------------------------------
# fig04 — ablation
# --------------------------------------------------------------------------

def fig04_ablation(demo=False) -> None:
    df = _load("02_ablation.csv", "python src/02_provenance_gate.py")
    if df is None:
        return

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5))
    for ax, metric in zip(axes, ("f1", "mcc")):
        piv = df.pivot_table(index="protocol", columns="config", values=metric)
        order = [p for p in ["random_split", "ICMP", "SYN", "TCP", "UDP"] if p in piv.index]
        piv = piv.loc[order]
        x = np.arange(len(piv))
        w = 0.36
        for i, cfg in enumerate(piv.columns):
            ax.bar(x + (i - 0.5) * w, piv[cfg], w,
                   color=PALETTE[i], label=cfg, edgecolor="white", linewidth=0.6)
            for xi, v in zip(x + (i - 0.5) * w, piv[cfg]):
                ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=7, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels([p.replace("_", " ") for p in piv.index], fontsize=8)
        ax.set_ylabel(metric.upper())
        ax.set_ylim(0, 1.12)
        ax.axhline(0, color=GREY, linewidth=0.8)
        ax.set_title(f"{metric.upper()} by evaluation protocol", loc="left", fontweight="bold")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Effect of Stage-1 gating on attack-cardinality discrimination",
                 x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save(fig, "fig04_ablation")


# --------------------------------------------------------------------------
# fig05 — label autocorrelation
# --------------------------------------------------------------------------

def fig05_label_acf(demo=False) -> None:
    df = _load("05_label_acf.csv", "python src/05_temporal.py")
    if df is None:
        return
    fig, ax = plt.subplots(figsize=(6.2, 3.1))
    ax.plot(df["lag"], df["agreement"], color=BLUE, linewidth=1.6)
    ax.fill_between(df["lag"], 0, df["agreement"], color=BLUE, alpha=0.10)
    ax.set_xlabel("lag (flows)")
    ax.set_ylabel("label agreement")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(df["lag"].min(), df["lag"].max())
    _title(ax, "Label autocorrelation in capture order",
           "high short-lag agreement is why persistence is a demanding baseline")
    _save(fig, "fig05_label_acf")


# --------------------------------------------------------------------------
# fig06 — prediction vs baselines
# --------------------------------------------------------------------------

def fig06_temporal(demo=False) -> None:
    df = _load("05_temporal.csv", "python src/05_temporal.py")
    if df is None:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    styles = {"persistence": ("--", GREY), "majority_window": (":", "#6a3d9a"),
              "markov1": ("-.", AMBER), "bictp_gru": ("-", BLUE)}
    for method, g in df.groupby("method"):
        g = g.sort_values("horizon")
        ls, c = styles.get(method, ("-", INK))
        ax.plot(g["horizon"], g["f1"], ls, color=c, marker="o", markersize=4,
                linewidth=2.0 if method == "bictp_gru" else 1.3, label=method)
    ax.set_xlabel("prediction horizon k (flows ahead)")
    ax.set_ylabel("macro F1")
    ax.set_xticks(sorted(df["horizon"].unique()))
    ax.legend(fontsize=8, loc="lower left")
    _title(ax, "Forward threat-state prediction against trivial baselines",
           "the GRU claim is only meaningful where it sits above the dashed line")
    _save(fig, "fig06_temporal")


# --------------------------------------------------------------------------
# fig07 — drift
# --------------------------------------------------------------------------

def fig07_drift(demo=False) -> None:
    df = _load("06_drift.csv", "python src/06_drift.py")
    if df is None:
        return
    if "step" in df.columns:                      # streaming trace available
        fig, axes = plt.subplots(1, df["surrogate"].nunique(),
                                 figsize=(9.6, 3.4), sharey=True, squeeze=False)
        for ax, (sur, g) in zip(axes[0], df.groupby("surrogate")):
            for i, (model, gg) in enumerate(g.groupby("model")):
                ax.plot(gg["step"], gg["f1"], color=PALETTE[i % len(PALETTE)],
                        linewidth=1.5, label=model)
            if "shift_at" in g.columns and g["shift_at"].notna().any():
                for s in sorted(g["shift_at"].dropna().unique()):
                    ax.axvline(s, color=RED, linestyle=":", linewidth=1.0)
            ax.set_title(f"{sur} surrogate", loc="left", fontweight="bold")
            ax.set_xlabel("stream position")
        axes[0][0].set_ylabel("detection F1")
        axes[0][0].legend(fontsize=8, loc="lower left")
    else:                                          # summary only
        fig, ax = plt.subplots(figsize=(6.6, 3.4))
        piv = df.pivot_table(index="model", columns="surrogate", values="post_shift_f1")
        piv.plot(kind="barh", ax=ax, color=PALETTE[:piv.shape[1]], edgecolor="white")
        ax.set_xlabel("post-shift F1")
        ax.set_ylabel("")
        ax.legend(fontsize=8)
        ax.set_title("Recovery after compositional shift", loc="left", fontweight="bold")
    _save(fig, "fig07_drift")


# --------------------------------------------------------------------------
# fig08 — federated poisoning
# --------------------------------------------------------------------------

def fig08_federated(demo=False) -> None:
    df = _load("07_federated_summary.csv", "python src/07_federated.py")
    if df is None:
        return
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    defenses = [c for c in df.columns if c != "poison_rate"]
    emphasis = {"bictp_ledger": (BLUE, 2.4, "-"), "fedavg": (GREY, 1.2, ":")}
    for i, d in enumerate(defenses):
        c, lw, ls = emphasis.get(d, (PALETTE[(i + 1) % len(PALETTE)], 1.4, "--"))
        ax.plot(df["poison_rate"] * 100, df[d], ls, color=c, marker="o",
                markersize=4, linewidth=lw, label=d)
    ax.axvline(50, color=RED, linestyle="-", linewidth=1.0, alpha=0.5)
    ax.text(50.8, ax.get_ylim()[0] + 0.03, "50% malicious", fontsize=7.5,
            color=RED, rotation=90, va="bottom")
    ax.set_xlabel("malicious clients (%)")
    ax.set_ylabel("final-round macro F1")
    ax.legend(fontsize=8, loc="lower left")
    _title(ax, "Aggregation robustness under label-flip poisoning",
           "operation beyond 50% requires the aggregator's clean validation anchor (Sec. 4.5)")
    _save(fig, "fig08_federated")


# --------------------------------------------------------------------------
# fig09 — WUSTL modality + leakage
# --------------------------------------------------------------------------

def fig09_wustl(demo=False) -> None:
    mod = _load("08_wustl_modality.csv", "python src/08_wustl.py")
    if mod is None:
        return
    leak = _load("08_wustl_leakage.csv", "python src/08_wustl.py")

    ncol = 2 if leak is not None else 1
    fig, axes = plt.subplots(1, ncol, figsize=(4.9 * ncol, 3.4), squeeze=False)

    ax = axes[0][0]
    order = ["majority_class", "network_only", "biometric_only", "fused"]
    d = mod.set_index("modality").reindex([o for o in order if o in set(mod["modality"])])
    bars = ax.bar(range(len(d)), d["f1"], color=[GREY, BLUE, GREEN, AMBER][:len(d)],
                  edgecolor="white", width=0.66)
    if "f1_std" in d.columns:
        ax.errorbar(range(len(d)), d["f1"], yerr=d["f1_std"].fillna(0),
                    fmt="none", ecolor=INK, elinewidth=0.9, capsize=3)
    for b, v in zip(bars, d["f1"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}",
                ha="center", fontsize=8)
    ax.set_xticks(range(len(d)))
    ax.set_xticklabels([i.replace("_", "\n") for i in d.index], fontsize=8)
    ax.set_ylabel("macro F1")
    ax.set_ylim(0, 1.12)
    ax.set_title("Modality ablation", loc="left", fontweight="bold")

    if leak is not None:
        ax = axes[0][1]
        bars = ax.barh(leak["audit"].str.replace("_", " "), leak["f1"],
                       color=RED, height=0.6)
        base = mod.loc[mod.modality == "network_only", "f1"]
        if len(base):
            ax.axvline(base.iloc[0], color=BLUE, linestyle="--", linewidth=1.2,
                       label="network-only")
            ax.legend(fontsize=8)
        for b, v in zip(bars, leak["f1"]):
            ax.text(v + 0.012, b.get_y() + b.get_height() / 2, f"{v:.3f}",
                    va="center", fontsize=8)
        ax.set_xlabel("macro F1")
        ax.set_xlim(0, 1.1)
        ax.set_title("Leakage audits", loc="left", fontweight="bold")

    fig.suptitle("WUSTL EHMS 2020 — biometric fusion and its controls",
                 x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save(fig, "fig09_wustl")


# --------------------------------------------------------------------------
# fig10 — class distribution
# --------------------------------------------------------------------------

def fig10_class_distribution(demo=False) -> None:
    p = RESDIR / "01_data_profile.json"
    if not p.exists():
        print("  skip  — 01_data_profile.json not found (run: python src/01_data_prep.py)")
        return
    prof = json.loads(p.read_text())
    counts = prof.get("ciciomt_train", {}).get("class_counts_fine")
    if not counts:
        print("  skip  — no class_counts_fine in profile")
        return
    s = pd.Series(counts).sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    colours = [RED if "DDoS" in k else GREEN if "DoS" in k
               else GREY if k == "Benign" else BLUE for k in s.index]
    ax.bar(range(len(s)), s.values, color=colours, edgecolor="white", width=0.75)
    ax.set_yscale("log")
    ax.set_xticks(range(len(s)))
    ax.set_xticklabels(s.index, rotation=55, ha="right", fontsize=7.5)
    ax.set_ylabel("records (log scale)")
    ratio = s.max() / s.min()
    _title(ax, "CIC IoMT 2024 (WiFi–MQTT) class distribution after deduplication",
           f"imbalance ratio {ratio:,.0f} : 1")
    _save(fig, "fig10_class_distribution")


FIGURES = {
    "fig01": fig01_architecture,
    "fig02": fig02_cardinality_probe,
    "fig03": fig03_detect_probe,
    "fig04": fig04_ablation,
    "fig05": fig05_label_acf,
    "fig06": fig06_temporal,
    "fig07": fig07_drift,
    "fig08": fig08_federated,
    "fig09": fig09_wustl,
    "fig10": fig10_class_distribution,
}


# --------------------------------------------------------------------------
# demo data — lets the styling be checked before any experiment has run
# --------------------------------------------------------------------------

def write_demo(res: Path) -> None:
    rng = np.random.default_rng(0)
    feats = ["IAT", "Std", "Radius", "Covariance", "Variance", "ack_flag_number",
             "rst_count", "TCP", "Rate", "Magnitude", "Min", "Max", "AVG",
             "syn_count", "Header_Length"]
    cross = np.concatenate([[0.9985], np.sort(rng.uniform(0.02, 0.157, len(feats) - 1))[::-1]])
    pd.DataFrame({"feature": feats, "in_mcc": np.clip(cross + rng.uniform(0, .05, len(feats)), 0, 1),
                  "cross_mcc": cross, "cross_std": rng.uniform(.002, .02, len(feats)),
                  "n_partitions": 4}).to_csv(res / "02_gate_singlefeature_cardinality.csv", index=False)
    (res / "02_gate_decision.json").write_text(json.dumps({"gated_features": ["IAT"]}))
    pd.DataFrame({"feature": feats, "mcc": np.sort(rng.uniform(.55, .90, len(feats)))[::-1]}
                 ).to_csv(res / "02_gate_singlefeature_detect.csv", index=False)
    rows = []
    for cfg, f1s in (("IAT retained", [.9998, .9998, .9997, .9996, .9998]),
                     ("gated", [.7625, .5385, .5602, .5711, .5290])):
        for pr, f1 in zip(["random_split", "ICMP", "SYN", "TCP", "UDP"], f1s):
            rows.append({"config": cfg, "protocol": pr, "n_test": 100000,
                         "f1": f1, "mcc": f1 * .62})
    pd.DataFrame(rows).to_csv(res / "02_ablation.csv", index=False)
    pd.DataFrame({"lag": range(1, 51),
                  "agreement": .98 * np.exp(-np.arange(1, 51) / 22) + .34}
                 ).to_csv(res / "05_label_acf.csv", index=False)
    rows = []
    for k, base in zip([1, 3, 5, 10], [.94, .89, .85, .78]):
        for m, off in (("persistence", 0), ("majority_window", -.05),
                       ("markov1", -.02), ("bictp_gru", .03)):
            rows.append({"horizon": k, "method": m, "f1": base + off,
                         "mcc": (base + off) * .7, "accuracy": base + off + .02})
    pd.DataFrame(rows).to_csv(res / "05_temporal.csv", index=False)
    rows = []
    for rate in [0, .1, .2, .3, .4, .51, .6]:
        rows.append({"poison_rate": rate,
                     "fedavg": max(.05, .97 - rate * 1.7),
                     "krum": max(.4, .96 - rate * .55),
                     "median": max(.45, .96 - rate * .5),
                     "trimmed_mean": max(.35, .96 - rate * .75),
                     "bictp_ledger": max(.72, .97 - rate * .3)})
    pd.DataFrame(rows).to_csv(res / "07_federated_summary.csv", index=False)
    pd.DataFrame([{"modality": "majority_class", "f1": .467, "f1_std": 0},
                  {"modality": "network_only", "f1": .9071, "f1_std": .011},
                  {"modality": "biometric_only", "f1": .612, "f1_std": .019},
                  {"modality": "fused", "f1": .9460, "f1_std": .008}]
                 ).to_csv(res / "08_wustl_modality.csv", index=False)
    pd.DataFrame([{"audit": "B permuted biometrics", "f1": .9102},
                  {"audit": "C subject probe", "f1": .8840},
                  {"audit": "D group disjoint", "f1": .9188}]
                 ).to_csv(res / "08_wustl_leakage.csv", index=False)
    counts = {"DDoS_UDP": 1635956, "DDoS_ICMP": 1537476, "DDoS_TCP": 804465,
              "DDoS_SYN": 801962, "DoS_UDP": 566950, "DoS_SYN": 441903,
              "DoS_ICMP": 416292, "DoS_TCP": 380384, "Benign": 192732,
              "MQTT_DDoS_Connect": 173036, "Recon_Port_Scan": 83981,
              "MQTT_DoS_Publish": 44376, "MQTT_DDoS_Publish": 27623,
              "Recon_OS_Scan": 16832, "ARP_Spoofing": 16047,
              "MQTT_DoS_Connect": 12773, "MQTT_Malformed": 5130,
              "Recon_Vuln_Scan": 2173, "Recon_Ping_Sweep": 740}
    (res / "01_data_profile.json").write_text(
        json.dumps({"ciciomt_train": {"class_counts_fine": counts}}))
    print("  demo CSVs written to results/ — DELETE before real runs")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", nargs="+", choices=list(FIGURES))
    ap.add_argument("--demo", action="store_true",
                    help="write synthetic result CSVs first, to check styling")
    args = ap.parse_args()

    global FIGDIR, RESDIR
    cfg = load_config(args.config)
    FIGDIR = Path(cfg["paths"]["figures"])
    RESDIR = Path(cfg["paths"]["results"])
    FIGDIR.mkdir(parents=True, exist_ok=True)

    if args.demo:
        banner("writing demo data")
        write_demo(RESDIR)

    targets = args.only or (list(FIGURES) if args.all else None)
    if not targets:
        ap.error("pass --all or --only figNN")

    banner(f"generating {len(targets)} figures -> {FIGDIR}")
    for name in targets:
        print(f"\n{name}:")
        try:
            FIGURES[name](demo=args.demo)
        except Exception as exc:                    # never let one figure kill the run
            print(f"  ERROR {name}: {type(exc).__name__}: {exc}")

    banner("done")


if __name__ == "__main__":
    main()
