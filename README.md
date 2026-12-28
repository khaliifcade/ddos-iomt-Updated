# Adaptive Modelling of DDoS in IoMT: code and results

Code and result files for "Adaptive Modelling of DDoS in IoMT: Exposing Benchmark Artefacts, Attack Cardinality Limits and Distribution Shift", M. K. Ali, N. A. Abdullahi, A. A. Ahmed, *International Journal of Intelligent Engineering and Systems*, Paper ID 20267978. Contact: khaliifcade@siu.edu.so

## 1. Data (not included)

| Put this file in `data/` | Source |
|---|---|
| `CIC_IoMT_2024_WiFi_MQTT_train.parquet`, `CIC_IoMT_2024_WiFi_MQTT_test.parquet` | CIC IoMT 2024, WiFi-MQTT profile, https://www.unb.ca/cic/datasets/iomt-dataset-2024.html. The per-capture feature tables merged into one file per official partition: 45 features plus `label`, one label per capture file (51 training, 21 test). |
| `wustl-ehms-2020_with_attacks_categories.csv` | WUSTL EHMS 2020, https://www.cse.wustl.edu/~jain/ehms/index.html |

## 2. Environment

```bash
docker build -t ddos-iomt .
docker run -it --rm -v "$PWD":/work ddos-iomt
```

Python 3.11 with the versions in `requirements.txt`. No GPU is needed.

## 3. Two sets of runs

**A. Single runs, seed 42: tables without a letter suffix (Tables 1–17)**, scored on the full official test partition (1,614,182 records).

```bash
bash src/primary/run_all.sh                    # writes results/primary_rerun/
python src/primary/check_against_paper.py      # compares with the printed values
```

The paper prints the original runs, whose library versions were not recorded. `results/primary_rerun/` holds a full repeat in this environment: 27 of 29 headline values agree within 0.001 (`check.txt`). The exception is the multilayer perceptron (F1 0.8311 instead of 0.8392, MCC 0.4103 instead of 0.4275).

**B. Controls: tables with a letter suffix**, scored on the deduplicated test partition (892,302 records) unless noted.

```bash
python src/build_processed.py
python src/02_provenance_gate.py
python src/08_wustl.py
P="--train data/processed/ciciomt_train.parquet --test data/processed/ciciomt_test.parquet --out rerun_out"
python src/iomt_rerun.py perf $P               # seeds 42 0 1 2 3
python src/iomt_rerun.py lovo $P
python src/iomt_rerun.py preq $P               # released order and 5 random block orders
```

`02_provenance_gate.py` and `08_wustl.py` overwrite the published files in `results/`.

## 4. Which script produced which table

| Paper | Script | Result file |
|---|---|---|
| Tables 1–4 | `src/primary/p1`–`p5` | `prof_*.csv`, `family_dist.csv`, `family_signature.csv`, `ddos_vector_signature.csv` |
| Fig. 3 values | `src/primary/p6_shortcut.py` | `single_feature_screen.csv` |
| Tables 5–8 | `p7_models.py`, `p9_errors.py` | `TABLE_IAT_sensitivity.csv`, `TABLE_model_performance_primary.csv`, `TABLE_model_performance_val.csv` |
| Tables 9, 10 | `p9_errors.py` | `TABLE_benign_false_alarm.csv`, `TABLE_recall_by_vector_RF.csv` (LightGBM and ANN in the log) |
| Section 4.10, Table 11 | `p10_tasks.py`, `p10c.py` | `res_task_benign.json`, `TABLE_multiclass_report.csv` |
| Tables 12, 13 | `p11_stream.py` | `res_streaming.json`, `TABLE_streaming_windows.csv`, `TABLE_stream_by_capture.csv` |
| Table 14 | `p12_novel.py` | `TABLE_novel_vector.csv` |
| Tables 15, 16 | `p13a.py`, `p13b.py` | `TABLE_feature_importance.csv`, `TABLE_top_feature_direction.csv` |
| Table 17 | `p8_wustl.py` | `results_wustl.csv`, `wustl_importance.csv` |
| Tables 5b, 5c | `src/02_provenance_gate.py` | `results/02_gate_singlefeature_cardinality.csv`, `results/02_ablation.csv` |
| Tables 6b, 7b | `src/iomt_rerun.py perf` | `results/perf_by_seed.csv`, `results/perf_summary.csv` |
| Tables 13b, 13c | `src/iomt_rerun.py preq` | `results/prequential_*.csv` |
| Table 14b | `src/iomt_rerun.py lovo` | `results/lovo_by_seed.csv`, `results/lovo_results.csv` |
| Section 4.13, grouped permutation | `src/grouped_permutation.py` | `results/grouped_permutation.csv` (see the note in the script) |
| Table 7c | `src/run_missing_experiments.py overlap` | `results/round2/overlap_excluded.csv` |
| Table 7e | `src/run_missing_experiments.py compare` | `results/round2/comparator_same_task.csv` |
| Table 11b | `src/run_missing_experiments.py alert` | `results/round2/alert_operating_points.csv`, `alert_benign_fpr_by_block.csv` |
| Table 17c | `src/run_missing_experiments.py wustl` | `results/round2/wustl_modality_blocks.csv` |
| Table 17b | `src/08_wustl.py` | `results/08_wustl_modality.csv`, `results/08_wustl_leakage.csv` |

The plotting code of the paper's Figures 1–8 is not included; the images are `figures/Figure1_*` to `figures/Figure8_*`.

## 5. Model settings

Tables 5–9 use the settings in `src/primary/p7_models.py`. Tables 6b and 7b use different settings, in `make_model()` of `src/iomt_rerun.py`:

| Model | Tables 5–9 | Tables 6b, 7b |
|---|---|---|
| LightGBM | 400 trees, 64 leaves, rate 0.1, row and column subsampling 0.8 | 300 trees, 63 leaves, rate 0.1 |
| Random forest | 100 trees, min. 2 per leaf, balanced per bootstrap | 100 trees, min. 1 per leaf, balanced |
| Decision tree | depth 20, min. 20 per leaf | unlimited depth |
| Logistic regression | up to 400 iterations | up to 1,000 iterations |
| MLP (128, 64) | batch 2,048, up to 30 epochs, patience 4 | default batch, up to 50 epochs, patience 10 |

`python src/iomt_rerun.py perf $P --settings table6 --out rerun_out_table6` repeats Table 6b with the settings of Table 6.

## 6. Experiments added in review round 2

```bash
D="--train data/CIC_IoMT_2024_WiFi_MQTT_train.parquet --test data/CIC_IoMT_2024_WiFi_MQTT_test.parquet --out results/round2"
python src/run_missing_experiments.py overlap $D
python src/run_missing_experiments.py compare $D
python src/run_missing_experiments.py alert $D
python src/run_missing_experiments.py wustl --wustl data/wustl-ehms-2020_with_attacks_categories.csv --out results/round2
```

`screen` (a feature screen on training files only) is available in the same script but was not run for the paper.

## 7. Files not used for the paper

`src/00_verify_env.py`, `src/01_data_prep.py`, `src/05_temporal.py`, `src/07_federated.py`, `src/09_figures.py`, `scripts/`, and `figures/fig01`–`fig10` belong to a wider framework. `01_data_prep.py` assigns MQTT floods to a separate family, so its output does not reproduce the tables above.

## 8. Licence

MIT, see `LICENSE`.
