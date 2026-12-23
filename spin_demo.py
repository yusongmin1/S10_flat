"""S10 PPO simulation and video. No prerecorded state or torque input."""

import argparse
from pathlib import Path

import numpy as np
import torch

from spin_rl.eval import load, rollout
from spin_rl.sim import Batch

OUTPUT = Path(__file__).resolve().parent / "spin_output"
DEFAULT = OUTPUT / "S10_PPO.pt"


def measurements(r):
    yaw, pitch, roll, wz = r["angle"].T
    moving = abs(wz) > 1.0
    contact = r["normal"] > 1.0
    four = contact.all(1) & moving
    level = abs(r["target"][:, 0]) < 0.01
    fy = abs(r["lateral"][four])
    separation = r["sep"][four]
    # Euclidean wheel-centre distances at every physics step are computed by mesh_check.
    return {
        "duration_s": r["t"][-1],
        "turns": np.unwrap(yaw)[-1] / (2 * np.pi),
        "min_pitch_deg": np.rad2deg(pitch.min()),
        "max_pitch_deg": np.rad2deg(pitch.max()),
        "max_roll_deg": np.rad2deg(abs(roll).max()),
        "max_horizontal_drift_m": np.linalg.norm(r["pos"][:, :2], axis=1).max(),
        "final_horizontal_speed_m_s": np.linalg.norm(r["vel"][-1]),
        "final_yaw_rate_rad_s": wz[-1],
        "non_wheel_or_self_contact_steps": r["hit"].sum(),
        "four_support_fraction_when_level": contact[level].all(1).mean(),
        "four_support_moving_steps": four.sum(),
        "min_fore_aft_spacing_mm": 1000 * separation.min() if four.any() else np.nan,
        "median_fore_aft_spacing_mm": 1000 * np.median(separation)
        if four.any()
        else np.nan,
        "mean_abs_lateral_force_N": fy.mean() if four.any() else np.nan,
        "max_abs_lateral_force_N": fy.max() if four.any() else np.nan,
        "max_abs_lateral_force_all_phases_N": abs(r["lateral"]).max(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT)
    parser.add_argument("--speed", type=float, default=4.2)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--tail-first", action="store_true")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    policy = load(args.checkpoint)
    env = Batch(1, threads=1)
    try:
        result = rollout(
            env,
            policy,
            (-1 if args.reverse else 1) * args.speed,
            -1 if args.tail_first else 1,
        )
        for k, value in measurements(result).items():
            print(f"{k}: {value:.5f}", flush=True)
        if len(result["t"]) < 952:
            raise RuntimeError("Early termination. See metrics above.")
        if args.save:
            np.savez_compressed(args.save, **result)
        if args.video:
            from spin_video import render

            render(env.m, result, args.video)
    finally:
        env.close()
