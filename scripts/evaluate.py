"""Run fixed commands in parallel and measure steady-state performance."""
import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from src.tasks import M20S_TASK, WTW_TASK, WTW_EXPERIMENT, FLAT_TASKS
from src.tasks.common import rewards
from src.tasks.wtw.m20s import valid_payload

CASES = [(0., 0., 0.), (1., 0., 0.), (-1., 0., 0.),
         (0., .3, 0.), (0., -.3, 0.), (0., 0., .8), (0., 0., -.8),
         (.8, .25, .6), (.8, -.25, -.6), (1.5, .45, 1.2)]


ROOT = Path(__file__).resolve().parents[1]


def latest(experiment=WTW_EXPERIMENT):
    """Newest model_*.pt under logs/rsl_rl/<experiment>."""
    root = ROOT / "logs" / "rsl_rl" / experiment
    checkpoint = max(root.glob("*/model_*.pt"), key=lambda f: f.stat().st_mtime, default=None)
    if checkpoint is None:
        raise FileNotFoundError(f"No checkpoint in {root}. Run scripts/train.sh or pass --checkpoint.")
    return checkpoint


@torch.inference_mode()
def evaluate(checkpoint, device, task=WTW_TASK, payload_kg=None, repeat_current=False):
    cfg = load_env_cfg(task, play=True)
    if task == M20S_TASK:
        if payload_kg is not None:
            cfg.commands["twist"].payload_kg = payload_kg
        print("Payload (kg)", cfg.commands["twist"].payload_kg)
    cfg.scene.num_envs = len(CASES)
    agent = load_rl_cfg(task)
    base = ManagerBasedRlEnv(cfg, device=device)
    env = RslRlVecEnvWrapper(base, clip_actions=agent.clip_actions)
    try:
        if checkpoint:
            print("Checkpoint", checkpoint)
            runner = MjlabOnPolicyRunner(env, asdict(agent), device=device)
            runner.load(str(checkpoint), load_cfg={"actor": True}, map_location=device)
            policy = runner.get_inference_policy(device=device)
        else:
            print("Zero action: default pose with commanded wheel rolling")
            policy = lambda obs: torch.zeros(env.num_envs, 16, device=device)
        cmd = base.command_manager.get_term("twist")
        cmd.buf[:] = torch.tensor(CASES, device=device)
        cmd.time_left.fill_(float("inf"))
        # Fill the initial history with the test command, not the random reset command.
        if task == M20S_TASK:
            base.observation_manager.reset()
        base.observation_manager.compute(update_history=True)
        obs = env.get_observations()
        data = base.scene["robot"].data
        drive = rewards.drive(base)
        logs = []
        failed_at = torch.full((len(CASES),), -1, device=device, dtype=torch.long)
        if repeat_current:
            print("History ablation: repeat the latest frame at every step")
        for i in range(250):
            inputs = obs
            if repeat_current:
                # Never mutate the simulator's observation/history buffers.
                history = obs["actor"]
                inputs = {"actor": history[:, -1:].expand_as(history)}
            obs, reward, done, _ = env.step(policy(inputs))
            if (task != M20S_TASK and done.any()) or not torch.isfinite(reward).all():
                raise RuntimeError(f"Invalid rollout at step {i}, done={done.tolist()}")
            if task == M20S_TASK:
                failed_at.masked_fill_(done.bool() & (failed_at < 0), i + 1)
            if i < 50:
                continue
            angles = data.joint_pos[:, drive.legs] - data.default_joint_pos[:, drive.legs]
            logs.append(torch.cat((
                rewards.velocity(base),
                torch.stack((
                    data.root_link_lin_vel_w[:, 2].abs(),
                    torch.acos((-data.projected_gravity_b[:, 2]).clamp(-1., 1.)).rad2deg(),
                    angles.abs().mean(1).rad2deg(),
                    rewards.contact(base).float().mean(1),
                    rewards.gait(base),
                ), dim=1)), dim=1))
        values = torch.stack(logs)
        # Do not count samples from an auto-reset under a new command.
        values[:, failed_at >= 0] = float("nan")
        print("target (vx vy wz)     mean vx     vy     wz   |vz| tilt° |dq|° contact gait")
        for target, row, step in zip(CASES, values.mean(0).tolist(), failed_at.tolist()):
            if step >= 0:
                print(f"{str(target):21} terminated at {step * base.step_dt:.2f} s")
                continue
            print(f"{str(target):21}", " ".join(f"{v:6.3f}" for v in row))
        return values.cpu()
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=FLAT_TASKS, default="wtw")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--payload-kg", type=float, help="M20S load in kg, any nonnegative value, default 35")
    p.add_argument("--repeat-current", action="store_true",
                   help="M20S diagnostic: replace past observations with the current frame")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--checkpoint", type=Path)
    group.add_argument("--zero-action", action="store_true")
    args = p.parse_args()
    task = FLAT_TASKS[args.task]
    if args.payload_kg is not None and (task != M20S_TASK or not valid_payload(args.payload_kg)):
        p.error("--payload-kg requires --task m20s and a finite, nonnegative load")
    if args.repeat_current and (task != M20S_TASK or args.zero_action):
        p.error("--repeat-current requires a trained --task m20s policy")
    checkpoint = None if args.zero_action else args.checkpoint or latest(load_rl_cfg(task).experiment_name)
    evaluate(checkpoint, args.device, task, args.payload_kg, args.repeat_current)
