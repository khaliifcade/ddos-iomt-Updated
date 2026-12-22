# Adaptive Modelling of DDoS in IoMT — Code & Supplementary

Reproducibility package for:
**"Adaptive Modelling of DDoS in IoMT: Exposing Benchmark Artefacts, Attack Cardinality Limits and Distribution Shift"**
M. K. Ali, N. A. Abdullahi, A. A. Ahmed. *International Journal of Intelligent Engineering and Systems (IJIES)*, Paper ID 20267978.
Corresponding author: Mohamed Khalif Ali — khaliifcade@siu.edu.so

---

## 1. What this repository contains
- `src/` — analysis pipeline (data prep, provenance/benchmark-artefact audit, performance, LOVO, prequential, WUSTL modality, figures).
- `configs/default.yaml` — all settings (seed = 42, drop_duplicates, gate thresholds, WUSTL drop list).
- `results/` — machine-readable result tables (one CSV per table).
- `figures/` — all figures (PNG + PDF).
- `supplementary/` — feature manifests (Table S1 WUSTL, S2 CIC), per-capture confusion totals.
- `requirements.txt` — exact library versions.

> The raw datasets are **not** redistributed here (size + licence). See Section 4 for download links.

## 2. Environment
- Python 3.11
- Install: `pip install -r requirements.txt`

Key versions: numpy 1.26.4, pandas 2.2.2, pyarrow 16.1.0, scikit-learn 1.5.0,
lightgbm 4.3.0, xgboost 2.0.3, river 0.21.0, scipy 1.13.1, statsmodels 0.14.2,
torch 2.3.1, matplotlib 3.8.4.

## 3. How to reproduce
```bash
pip install -r requirements.txt
python src/01_data_prep.py        # builds data/processed/ parquet from raw CSVs
python src/02_provenance_gate.py  # IAT benchmark-artefact audit (Tables 5, 5b, 5c)
python src/perf.py                # multi-seed performance + capture-bootstrap CIs (Tables 6, 6b)
python src/lovo.py                # leave-one-vector-out (Table 14b/15b)
python src/prequential.py         # prequential + controls (Tables 12, 13b)
python src/08_wustl.py            # WUSTL EHMS modality (Table 17b)
python src/09_figures.py --all    # all figures
```
All runs use a fixed seed (**42**); multi-seed runs use seeds 42, 0, 1, 2, 3.

## 4. Data access (download separately)
- **CIC-IoMT 2024 (WiFi-MQTT profile):** Canadian Institute for Cybersecurity — https://www.unb.ca/cic/datasets/iomt-dataset-2024.html
- **WUSTL EHMS 2020:** Washington University in St. Louis — https://www.cse.wustl.edu/~jain/ehms/index.html

Place the files under `data/raw/` then run `src/01_data_prep.py`.

## 5. Script → table/figure map
| Output | Produced by |
|---|---|
| Tables 5, 5b, 5c (IAT audit, gate, frozen mask) | `src/02_provenance_gate.py` |
| Tables 6, 6b (performance, seeds, CIs) | `src/perf.py` |
| Tables 8, 9 (confusion, FP by family) | `src/perf.py` |
| Tables 12, 13b (prequential + controls) | `src/prequential.py` |
| Tables 14b, 15b (LOVO, grouped permutation) | `src/lovo.py` |
| Table 17b (WUSTL modality) | `src/08_wustl.py` |
| Figures 1–10 | `src/09_figures.py` |

## 6. Citation
If you use this code, please cite the paper above.

## 7. Licence
MIT (or your choice) — see `LICENSE`.
