#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 MPLCONFIGDIR="$PWD/.cache/mpl" MJLAB_WARP_QUIET=1
task=Mjlab-Velocity-Flat-WTW-DeepRobotics-S10
if [[ ${1:-} == --task ]]; then
    mode=$2
    shift 2
    case "$mode" in
        wtw) ;;
        stand) task=Mjlab-Stand-HIM-DeepRobotics-S10 ;;
        m20s) task=Mjlab-Velocity-Flat-WTW-DeepRobotics-M20S ;;
        go2w) task=Mjlab-Velocity-Flat-WTW-Unitree-Go2W ;;
        climb) task=Mjlab-Climb-DeepRobotics-M20 ;;
        flare) task=Mjlab-Flare-Flat-DeepRobotics-S10 ;;
        spin-double|spin-single|spin-flare)
            skill=${mode#spin-}
            task="Mjlab-Spin${skill^}Switch-Flat-DeepRobotics-S10" ;;
        double) task=Mjlab-Spin-Flat-DeepRobotics-S10 ;;
        single) task=Mjlab-SingleSpin-Flat-DeepRobotics-S10 ;;
        *) echo "usage: scripts/train.sh --task wtw|stand|go2w|m20s|climb|spin-double|spin-single|spin-flare|double|single|flare" >&2; exit 2 ;;
    esac
fi
exec .venv/bin/python -u -m mjlab.scripts.train "$task" "$@"
