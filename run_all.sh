#!/usr/bin/env bash
# Usage: bash run_all.sh [DATA_ROOT]   (default: Taimma/dataTaimma)
# Creates/uses conda env "taimma_p4", prepares NetFlow v2 data, runs all experiments,
# writes results/tables.md. Safe to re-run: finished runs are skipped.
set -euo pipefail
DEFAULT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)/dataTaimma"
if [ $# -gt 0 ] && [ -d "$1" ]; then DATA_ROOT="$1"; shift; else DATA_ROOT="$DEFAULT_ROOT"; fi
echo "DATA_ROOT=$DATA_ROOT"
cd "$(dirname "$0")"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda env list | grep -q "^taimma_p4 " || conda env create -f environment.yml
conda activate taimma_p4
python -c "import torch,xgboost;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),'xgb',xgboost.__version__)"
mkdir -p logs
python prepare_data.py --data_root "$DATA_ROOT" --out_dir cache 2>&1 | tee -a logs/prepare.log
python lodo.py --cache cache --out results 2>&1 | tee -a logs/lodo.log
python make_tables.py --cache cache --out results 2>&1 | tee logs/tables.log
echo "DONE -> results/tables.md"
