"""Evaluate the S10 flare from rest with measured wheel loads and clearances."""

import argparse
import json
import math
from pathlib import Path
from dataclasses import asdict
import numpy as np
import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.utils.lab_api.math import matrix_from_quat
from mjlab.utils.torch import configure_torch_backends
from evaluate import ROOT
from src.tasks import FLARE_TASK
from src.tasks.spin.mdp import drive, state, gap, drift
from src.tasks.spin.flare import DT, STEPS, PEAKS


def metrics(x, rate):
    ends = np.flatnonzero(x[:, 0])
    end = int(ends[0]) + 1 if len(ends) else STEPS
    x = x[:end]
    scores = []
    peaks = []
    durations = []
    for i, k in enumerate(PEAKS):
        window = x[k - 10 : k + 10]
        if not len(window):
            scores.append(0.0)
            peaks.append(0.0)
            durations.append(0.0)
            continue
        up = [[0, 2], [0, 1], [1, 3], [2, 3]][i % 4]
        if rate < 0:
            up = [j ^ 1 for j in up]
        low = [j for j in range(4) if j not in up]
        f = window[:, 8:20].reshape(-1, 4, 3)
        free = (f[:, up].sum(1) < 1).all(1)
        loaded = (f[:, low].sum(1) > 10).any(1)
        height = window[:, 20:24][:, up].min(1)
        scores.append(round(float((free & loaded & (height > 0.10)).sum() / 20), 2))
        around = x[k - 18 : k + 18]
        h = around[:, 20:24][:, up].min(1)
        f = around[:, 8:20].reshape(-1, 4, 3)
        valid = (
            (f[:, up].sum(1) < 1).all(1) & (f[:, low].sum(1) > 10).any(1) & (h > 0.04)
        )
        edges = np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2)
        durations.append(
            round(float(max((b - a for a, b in edges), default=0) * DT), 3)
        )
        peaks.append(round(float(h.max()), 3))
    moving = x[90:450, 3] * np.sign(rate)
    turns = x[:, 3].sum() * DT / (2 * math.pi)
    return dict(
        speed=rate,
        steps=end,
        turns=round(float(turns), 3),
        support=scores,
        pair_clearance_m=peaks,
        pair_air_s=durations,
        drift=round(float(x[:, 5].max()), 3),
        gap_mm=round(float(x[:, 4].min() * 1000), 1),
        min_rate=round(float(moving.min()), 3) if len(moving) else 0.0,
        end_speed=round(float(x[-1, 6]), 3),
        end_rate=round(float(x[-1, 3]), 3),
        landed=bool((x[-8:, 8:20].reshape(-1, 4, 3).mean(2) > 2).all()),
        pitch_deg=np.rad2deg([float(x[:, 1].min()), float(x[:, 1].max())])
        .round(1)
        .tolist(),
        roll_deg=np.rad2deg([float(x[:, 2].min()), float(x[:, 2].max())])
        .round(1)
        .tolist(),
    )


@torch.no_grad()
def evaluate(device, path, speeds, save=None, extended=False):
    configure_torch_backends()
    cfg = load_env_cfg(FLARE_TASK, play=True)
    if extended:
        cfg.actions["spin"].profile = "extended"
    cfg.scene.num_envs = len(speeds)
    cfg.auto_reset = False
    agent = load_rl_cfg(FLARE_TASK)
    base = ManagerBasedRlEnv(cfg, device=device)
    env = RslRlVecEnvWrapper(base, clip_actions=agent.clip_actions)
    try:
        runner = MjlabOnPolicyRunner(env, asdict(agent), device=device)
        path = path or ROOT / "flare_output" / "flare.pt"
        print("Checkpoint", path)
        runner.load(str(path), map_location=device)
        policy = runner.get_inference_policy(device=device)
        a = drive(base)
        a.speed.copy_(torch.tensor(speeds, device=device))
        a.update_reference()
        obs = env.get_observations()
        data = base.scene["robot"].data
        rows = []
        # Keep the terminal physical state for the last sample.
        alive = torch.ones(len(speeds), device=device, dtype=torch.bool)
        for i in range(STEPS):
            obs, reward, done, extras = env.step(policy(obs))
            p, r, w, *_ = state(base)
            forces = base.scene["ground"].data.force_history[:, :, :, 2].abs()
            axis = matrix_from_quat(data.body_link_quat_w[:, a.centers])[
                :, :, 2, 1
            ].abs()
            clearance = (
                data.body_link_pos_w[:, a.centers, 2]
                - 0.081 * (1 - axis.square()).clamp_min(0).sqrt()
                - 0.0185 * axis
            )
            speed = data.root_link_lin_vel_w[:, :2].norm(dim=1)
            rows.append(
                torch.cat(
                    (
                        torch.stack(
                            (done, p, r, w, gap(base), drift(base), speed, reward), 1
                        ),
                        forces.flatten(1),
                        clearance,
                        base.sim.data.qpos.clone(),
                    ),
                    1,
                )
            )
            alive &= ~done.bool()
            if not alive.any():
                break
            if i < STEPS - 1 and done.any():
                env.unwrapped.reset(env_ids=done.nonzero().flatten())
                obs = env.get_observations()
        records = torch.stack(rows).cpu().numpy()
        if not np.isfinite(records).all():
            raise ValueError("Non-finite rollout")
        if save:
            np.savez_compressed(save, records=records, rates=speeds)
        return [metrics(x, v) for x, v in zip(records.transpose(1, 0, 2), speeds)]
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--extended", action="store_true", help="Experimental wider sweep"
    )
    parser.add_argument("--rates", nargs="+", type=float)
    parser.add_argument("--scan", action="store_true")
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--save", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rates = (
        [s * i / 100 for i in range(400, 651, 5) for s in (1, -1)]
        if args.scan
        else [load_env_cfg(FLARE_TASK, play=True).commands["spin_rate"].speed]
    )
    rows = evaluate(
        args.device, args.checkpoint, args.rates or rates, args.save, args.extended
    )
    if args.output:
        args.output.write_text(json.dumps(rows, indent=2))
    for row in rows:
        print(json.dumps(row))
        if (
            not args.scan
            and not args.rates
            and not (
                row["steps"] == STEPS
                and row["landed"]
                and row["gap_mm"] >= 185
                and row["min_rate"] > 0
                and row["turns"] > 3.5
                and min(row["pair_air_s"]) >= 0.06
                and min(row["pair_clearance_m"]) > 0.08
                and row["end_speed"] < 0.1
                and abs(row["end_rate"]) < 0.15
            )
        ):
            raise RuntimeError(
                "The policy did not complete all six transfers and stop."
            )
