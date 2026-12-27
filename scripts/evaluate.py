"""Run fixed commands in parallel and measure steady-state performance."""
import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from src.tasks import WTW_TASK, WTW_EXPERIMENT, FLAT_TASKS
from src.tasks.common import rewards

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
def evaluate(checkpoint, device, task=WTW_TASK):
    cfg = load_env_cfg(task, play=True)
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
        base.observation_manager.compute(update_history=True)
        obs = env.get_observations()
        data = base.scene["robot"].data
        drive = rewards.drive(base)
        logs = []
        for i in range(250):
            obs, reward, done, _ = env.step(policy(obs))
            if done.any() or not torch.isfinite(reward).all():
                raise RuntimeError(f"Invalid rollout at step {i}, done={done.tolist()}")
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
        print("target (vx vy wz)     mean vx     vy     wz   |vz| tilt° |dq|° contact gait")
        for target, row in zip(CASES, values.mean(0).tolist()):
            print(f"{str(target):21}", " ".join(f"{v:6.3f}" for v in row))
        return values.cpu()
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=FLAT_TASKS, default="wtw")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--checkpoint", type=Path)
    group.add_argument("--zero-action", action="store_true")
    args = p.parse_args()
    task = FLAT_TASKS[args.task]
    checkpoint = None if args.zero_action else args.checkpoint or latest(load_rl_cfg(task).experiment_name)
    evaluate(checkpoint, args.device, task)
