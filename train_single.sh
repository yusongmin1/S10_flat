#!/usr/bin/env bash
# Two-stage PPO transfer. Outputs never replace the original four/two-wheel task.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python_bin="${PYTHON_BIN:-.venv/bin/python}"
out="${1:-logs/single_retrain/$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$out"
"$python_bin" -u -m spin_rl.train --stage single_warmup --resume spin_output/S10_PPO.pt \
    --out "$out" --iters 200 --min-std .045 | tee "$out/warmup.log"
"$python_bin" -u -m spin_rl.train --stage single --resume "$out/model_1500.pt" \
    --out "$out" --iters 500 --min-std .04 | tee "$out/single.log"
"$python_bin" -m spin_rl.single "$out"/model_{1550,1600,1650,1700,1750,1800,1850,1900,1950,2000}.pt \
    --output "$out/evaluation.csv"
