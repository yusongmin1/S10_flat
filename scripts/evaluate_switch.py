"""Exercise a single S10 policy through live commands without resetting between modes."""

import argparse
import math
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from evaluate import latest
from src.tasks import SWITCH_TASKS
from src.tasks.spin.mdp import drive, gap, lateral, state
from src.tasks.spin.switch import loads, wheel_positions
from src.tasks.spin.switch_rewards import double_measurements


@torch.inference_mode()
def evaluate(task, checkpoint, device, speed, hold):
    skill = task.removeprefix("spin-")
    task_id = SWITCH_TASKS[task]
    cfg = load_env_cfg(task_id, play=True)
    cfg.scene.num_envs = 2 if skill == "flare" else 4
    agent = load_rl_cfg(task_id)
    base = ManagerBasedRlEnv(cfg, device=device)
    env = RslRlVecEnvWrapper(base, clip_actions=agent.clip_actions)
    try:
        runner = MjlabOnPolicyRunner(env, asdict(agent), device=device)
        path = checkpoint or latest(agent.experiment_name)
        print("Checkpoint", path)
        runner.load(str(path), load_cfg={"actor": True}, map_location=device)
        policy = runner.get_inference_policy(device=device)
        a = drive(base)
        cmd = base.command_manager.get_term("mode")
        rates = torch.tensor([speed, -speed] * (base.num_envs // 2), device=device)
        print(
            f"{skill} +/- (front +/- if available). Last half of each hold. "
            "Rows after a reset are invalid for the uninterrupted sequence."
        )
        valid = torch.ones(base.num_envs, device=device, dtype=torch.bool)
        for mode, seconds in [
            ("stand", 0.8),
            ("four", hold),
            (skill, 3.0),
            ("four", 1.2),
            ("stand", 1.5),
            (skill, 2.5),
            ("stand", 1.5),
        ]:
            cmd.set(mode, rates)
            if mode in ("single", "double"):
                cmd.set(mode + "_front", rates[2:], slice(2, None))
            request = cmd.command.clone()
            base.observation_manager.compute(update_history=True)
            obs = env.get_observations()
            records = []
            for _ in range(round(seconds / base.step_dt)):
                obs, reward, done, _ = env.step(policy(obs))
                valid &= ~done.bool()
                p, r, w, *_ = state(base)
                force = loads(base)
                span = wheel_positions(base)[:, :, 0].abs().amax(1)
                error = (
                    (
                        base.scene["robot"].data.joint_pos[:, a.legs]
                        - a.neutral.flatten(1)
                    )
                    .abs()
                    .amax(1)
                )
                support = force.amin(1) > 3
                extra = ()
                if skill == "double":
                    data = base.scene["robot"].data
                    offset = data.root_link_pos_w[:, :2] - base.scene.env_origins[:, :2]
                    extra = (offset.norm(dim=1),)
                if mode == "double":
                    support = (force[:, 2:].amin(1) > 10) & (force[:, :2].sum(1) < 1)
                    height, hip, upper, lower, _ = double_measurements(base)
                    extra += (height, hip, upper, lower, p > 1.22)
                    ok = (
                        (p > 1.22)
                        & support
                        & ((height - 0.517).abs() < 0.06)
                        & (hip > 0.20)
                        & (upper < 0.20)
                        & (lower < 0.25)
                    )
                elif mode == "single":
                    support = (force[:, 2] > 10) & (force[:, [0, 1, 3]].sum(1) < 1)
                    ok = (p > 1.22) & support
                elif mode == "four":
                    ok = (span < 0.05) & support
                elif mode == "stand":
                    ok = (error < 0.05) & (w.abs() < 0.1) & support
                else:
                    ok = (p.abs() > 0.3) | (r.abs() > 0.2)
                records.append(
                    torch.stack(
                        (
                            valid,
                            done,
                            w * a.side,
                            p,
                            r,
                            span,
                            ok,
                            gap(base),
                            lateral(base).sum(1),
                            error,
                            reward,
                            (cmd.command == request).all(1),
                            support,
                            *extra,
                        ),
                        1,
                    )
                )
            data = torch.stack(records).cpu()
            assert torch.isfinite(data).all()
            assert (data[:, :, 11].bool() | ~data[:, :, 0].bool()).all()
            for i, row in enumerate(data.transpose(0, 1)):
                tail = row[len(row) // 2 :]
                if not row[-1, 0]:
                    print(f"{mode:7} {i}  INVALID resets={int(row[:, 1].sum())}")
                    continue
                _, _, w, p, r, span, ok, _, lat, err, *_ = tail.mean(0)
                if mode == "flare":
                    # Bias toward one side is not a complete sweep. Ignore angle
                    # changes near level, where the direction is ill-defined.
                    tilt = row[:, 3:5]
                    angle = torch.atan2(
                        tilt[:, 0], tilt[:, 1] * rates[i].item() / speed
                    )
                    delta = angle.diff()
                    moving = tilt.norm(dim=1) > 0.12
                    swept = torch.atan2(delta.sin(), delta.cos())[
                        moving[1:] & moving[:-1]
                    ].sum()
                    result = f"tilted={ok:.1%} sweep_turns={swept / (2 * math.pi):+.2f}"
                else:
                    # Report time to a sustained pose instead of counting an
                    # incidental contact during the transition as success.
                    count = min(len(row), math.ceil(0.18 / base.step_dt))
                    stable = row[:, 6].unfold(0, count, 1).bool().all(1).nonzero()
                    first = (
                        f"{(int(stable[0, 0]) + 1) * base.step_dt:.3f}s"
                        if len(stable)
                        else "never"
                    )
                    result = (
                        f"contact={tail[:, 12].mean():.1%} pose={ok:.1%} first={first}"
                    )
                if skill == "double":
                    result += f" max_drift={tail[:, 13].max():.3f}m"
                if mode == "double":
                    h, hip, upper, lower, raised = tail[:, 14:].mean(0)
                    result += (
                        f" raised={raised:.1%} h={h:.3f} hip={hip:.3f}"
                        f" upper_err={upper:.3f} lower_err={lower:.3f}"
                    )
                print(
                    f"{mode:7} {i}  yaw={w:+.2f} pitch={p:+.2f} roll={r:+.2f} "
                    f"max_abs_x={span:.3f} {result} min_gap={row[:, 7].min():.3f} "
                    f"lat_sum={lat:.1f}N default_err={err:.3f}"
                )
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=SWITCH_TASKS, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--speed", type=float, default=4.0)
    parser.add_argument(
        "--hold",
        type=float,
        default=2.0,
        help="seconds to hold the first four-wheel request",
    )
    args = parser.parse_args()
    if not (0 < args.speed <= 5 and 0.18 <= args.hold):
        parser.error("use speed in (0,5] and hold >= 0.18")
    evaluate(args.task, args.checkpoint, args.device, args.speed, args.hold)
