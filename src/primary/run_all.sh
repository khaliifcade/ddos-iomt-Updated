#!/bin/bash
# Tables 1-17 of the paper (single run, seed 42). Start from the repository root:  bash src/primary/run_all.sh
# Needs data/CIC_IoMT_2024_WiFi_MQTT_{train,test}.parquet and data/wustl-ehms-2020_with_attacks_categories.csv
set -euo pipefail
export PYTHONWARNINGS=ignore
ROOT=$(cd "$(dirname "$0")/../.." && pwd); S=$ROOT/src/primary
mkdir -p "$ROOT/runs/primary"; cd "$ROOT/runs/primary"; ln -sfn "$ROOT/data" data
step(){ echo; echo "[$(date +%H:%M:%S)] $*"; python -u "$S/$1" "${@:2}" 2>&1 | tee "log_$(basename "$1" .py)${3:+_$2_$3}.txt"; }
step p1_profile_cic.py; step p2_redundancy.py; step p3_overlap.py; step p4_prepare.py
step p5_eda.py; step p6_shortcut.py
for k in LR DT RF XGB LGBM ANN SGD; do step p7_models.py primary $k; done
for k in LR DT RF LGBM; do step p7_models.py with_IAT $k; done
step p9_errors.py; step p10_tasks.py; step p10c.py; step p11_stream.py; step p12_novel.py
step p13a.py; step p13b.py; step p8_wustl.py
mkdir -p "$ROOT/results/primary_rerun"; cp TABLE_*.csv res_*.json single_feature_screen.csv results_wustl.csv wustl_importance.csv family_dist.csv "$ROOT/results/primary_rerun/"
echo; echo "Finished. Tables are in results/primary_rerun/"
