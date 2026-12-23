#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python_bin="${PYTHON_BIN:-.venv/bin/python}"
out="${1:-logs/spin_retrain/$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$out"
run_stage() {
    local stage="$1"
    shift
    "$python_bin" -u -m spin_rl.train --out "$out" --stage "$stage" "$@" | tee "$out/$stage.log"
}
run_stage balance --iters 250
run_stage spin --resume "$out/model_250.pt" --iters 350
run_stage refine --resume "$out/model_600.pt" --min-std .05 --iters 300
run_stage soft --resume "$out/model_900.pt" --min-std .055 --iters 400
"$python_bin" -m spin_rl.compare "$out"/model_{950,1000,1050,1100,1150,1200,1250,1300}.pt --output "$out/scores.csv"
