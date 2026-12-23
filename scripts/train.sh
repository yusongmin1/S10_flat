#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 MPLCONFIGDIR="$PWD/.cache/mpl" MJLAB_WARP_QUIET=1
task=Mjlab-Velocity-Flat-DeepRobotics-S10
if [[ ${1:-} == --task ]]; then
    mode=$2
    shift 2
    case "$mode" in
        flat) ;;
        double) task=Mjlab-Spin-Flat-DeepRobotics-S10 ;;
        single) task=Mjlab-SingleSpin-Flat-DeepRobotics-S10 ;;
        *) echo "usage: scripts/train.sh --task flat|double|single" >&2; exit 2 ;;
    esac
fi
exec .venv/bin/python -u -m mjlab.scripts.train "$task" "$@"
