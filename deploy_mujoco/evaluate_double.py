"""Measure S10 spin-double geometry and drift in CPU MuJoCo."""

import argparse

import numpy as np
import torch

from deploy_mujoco_switch import SwitchDeploy
from src.tasks.spin.switch_rewards import upright_hint


def evaluate(sim, mode, rate, entry, duration, verbose):
    sim.reset(0.0)
    a = sim.controller
    ref = upright_hint(torch.ones(1) * 1.45, torch.zeros(1))[0].numpy()
    knees = np.array([sim.m.body(f"{leg}_knee").id for leg in ("fl", "fr", "hl", "hr")])
    hips = np.array([sim.m.body(f"{leg}_hipy").id for leg in ("fl", "fr", "hl", "hr")])
    rows = []
    for command, seconds in [("stand", 0.8), ("four", entry), (mode, duration)]:
        a.set(command, rate)
        origin = sim.d.qpos[:2].copy()
        for step in range(round(seconds / sim.control_dt)):
            failure = sim.control_step()
            if failure:
                print(mode, rate, command, step, failure)
                return
            if command != mode:
                continue
            p, r, w, *_ = sim.state()
            q = a.mirror(sim.d.qpos[sim.leg_q]).reshape(4, 3)
            q[:, 0] *= a.left
            load = a.order(a.loads)
            supported = load[:2].sum() < 1 and load[2:].min() > 10 and p > 1.22
            wheel = a.order(sim.d.xpos[sim.wheel_bodies])
            knee = a.order(sim.d.xpos[knees])
            hip = a.order(sim.d.xpos[hips])
            rows.append(
                np.r_[
                    sim.d.qpos[:2],
                    wheel[2:, :2].mean(0),
                    p,
                    w * a.side,
                    sim.d.qpos[2],
                    knee[2:, 2].min(),
                    np.abs(q - ref).mean(1).reshape(2, 2).mean(1),
                    supported,
                    a.order(a.wheel_target)[2:].mean(),
                    hip[2:, 2].min(),
                    q.flatten(),
                ]
            )
    rows = np.array(rows)
    steady = rows[round(1.5 / sim.control_dt) :]
    p, w, h, k, upper, lower, ok, common = steady.mean(0)[4:12]
    radius = np.linalg.norm(steady[:, :2] - origin, axis=1).max()
    swing = np.linalg.norm(steady[:, :2] - steady[:, :2].mean(0), axis=1).max()
    pivot = np.linalg.norm(steady[:, 2:4] - origin, axis=1).max()
    drift = np.linalg.norm(steady[:, :2], axis=1).max()
    print(
        f"{mode} {rate:+.1f} yaw={w:+.2f} pitch={p:.2f} height={h:.3f} hip={steady[:, 12].mean():.3f} knee={k:.3f} upper={upper:.3f} lower={lower:.3f} support={ok:.0%} origin={drift:.3f} entry={radius:.3f} swing={swing:.3f} pivot={pivot:.3f} common={common:.2f}"
    )
    if verbose:
        print(
            "q", steady[:, 13:].mean(0).reshape(4, 3).round(2), "ref", ref[::2].round(2)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy")
    parser.add_argument("--speed", type=float, default=4.0)
    parser.add_argument("--entry", type=float, default=2.0)
    parser.add_argument("--duration", type=float, default=6.0)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.duration < 2 or args.entry < 0 or not 0 < args.speed <= 5:
        parser.error("use duration >= 2, entry >= 0 and speed in (0,5]")
    sim = SwitchDeploy("spin-double", args.policy)
    for mode in ("double", "double_front"):
        for rate in (args.speed, -args.speed):
            evaluate(sim, mode, rate, args.entry, args.duration, args.verbose)
