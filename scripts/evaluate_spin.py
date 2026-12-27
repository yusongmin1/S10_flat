"""Evaluate both registered S10 spins in parallel forward/reverse Warp worlds."""

import argparse
import json
from pathlib import Path
from dataclasses import asdict
import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from evaluate import latest
from src.tasks import SPIN_TASKS
from src.tasks.spin.mdp import drive, state, gap, drift, lateral


@torch.no_grad()
def evaluate(name, device, checkpoint=None, scan=False):
    task = SPIN_TASKS[name]
    cfg = load_env_cfg(task, play=True)
    speeds = (
        [i / 100 for i in range(350, 541, 2)]
        if scan
        else [cfg.commands["spin_rate"].speed]
    )
    rates = [v * d for v in speeds for d in (1, -1)]
    cfg.scene.num_envs = len(rates)
    agent = load_rl_cfg(task)
    base = ManagerBasedRlEnv(cfg, device=device)
    env = RslRlVecEnvWrapper(base, clip_actions=agent.clip_actions)
    try:
        runner = MjlabOnPolicyRunner(env, asdict(agent), device=device)
        path = checkpoint or latest(agent.experiment_name)
        print("Checkpoint", path)
        runner.load(str(path), map_location=device)
        policy = runner.get_inference_policy(device=device)
        a = drive(base)
        a.speed.copy_(torch.tensor(rates, device=device))
        a.update_reference()
        obs = env.get_observations()
        records = []
        for i in range(952):
            obs, reward, done, _ = env.step(policy(obs))
            p, roll, w, *_ = state(base)
            forces = base.scene["ground"].data.force_history[:, :, :, 2].abs()
            records.append(
                torch.cat(
                    (
                        torch.stack(
                            (
                                done,
                                p,
                                w * a.side,
                                gap(base),
                                drift(base),
                                reward,
                                lateral(base).sum(1),
                                (a.p < 0.01) & (a.rate.abs() > 2),
                            ),
                            1,
                        ),
                        forces.flatten(1),
                    ),
                    1,
                )
            )
        data = torch.stack(records).cpu()
        assert torch.isfinite(data).all()
        results = []
        for speed, r in zip(rates, data.transpose(0, 1)):
            end = int(torch.where(r[:, 0] > 0)[0][0]) + 1 if r[:, 0].any() else 952
            good = []
            for start, legs in [(220, [2]), (577, [0])]:
                if name == "double":
                    legs.append(legs[0] + 1)
                free = [j for j in range(4) if j not in legs]
                hold = r[start : start + 101]
                f = hold[:, 8:].reshape(-1, 4, 3)
                valid = (
                    (f[:, legs] > 10).all(1)
                    & (f[:, free].sum(1) < 1)
                    & (hold[:, 1:2] > 1.22)
                )
                good.append(round(float(valid.float().mean()), 3))
            metrics = dict(
                task=name,
                rate=speed,
                steps=end,
                rear=good[0],
                front=good[1],
                min_gap_m=float(r[:end, 3].min()),
                max_drift_m=float(r[:end, 4].max()),
                turns=float(r[:end, 2].sum() * 0.012 / 6.283185),
                quad_lateral_n=round(float(r[:end, 6][r[:end, 7] > 0].mean()), 1),
                lateral_n=round(float(r[:end, 6].mean()), 1),
            )
            print(json.dumps(metrics))
            results.append(metrics)
        return results
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=SPIN_TASKS, nargs="?")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--scan", action="store_true")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.checkpoint and not args.task:
        p.error("Specify one task for --checkpoint")
    rows = []
    for key in [args.task] if args.task else SPIN_TASKS:
        rows.extend(evaluate(key, args.device, args.checkpoint, args.scan))
    if args.output:
        args.output.write_text(json.dumps(rows, indent=2))
    if not args.scan:
        for row in rows:
            limit = 0.99 if row["task"] == "single" else 0.85
            if (
                row["steps"] != 952
                or min(row["rear"], row["front"]) < limit
                or row["turns"] * row["rate"] <= 0
                or abs(row["turns"]) < 4
                or row["min_gap_m"] < 0.185
            ):
                raise RuntimeError(f"Spin failed: {row}")
