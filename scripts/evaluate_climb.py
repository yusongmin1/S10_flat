"""Score one independent M20 crossing per world, split by height and direction."""
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from evaluate import latest
from src.tasks import CLIMB_TASK
from src.tasks.climb.climb_runner import ClimbRunner
from src.tasks.climb.course import LANDED, LEVELS, MAX_HEIGHT, TOP, UP_LAST


@torch.inference_mode()
def evaluate(checkpoint, levels, repeats, device, seed):
    cfg = load_env_cfg(CLIMB_TASK, play=True)
    cfg.seed = seed
    cfg.scene.num_envs = 2 * repeats * len(levels)
    agent = load_rl_cfg(CLIMB_TASK)
    base = ManagerBasedRlEnv(cfg, device=device)
    env = RslRlVecEnvWrapper(base, clip_actions=agent.clip_actions)
    try:
        runner = ClimbRunner(env, asdict(agent), device=device)
        print("Checkpoint", checkpoint)
        runner.load(str(checkpoint), load_cfg={"actor": True}, map_location=device)
        policy = runner.get_inference_policy(device=device)
        c = base.command_manager.get_term("twist")
        c.level.copy_(torch.tensor(levels, device=device).repeat_interleave(2 * repeats))
        obs, _ = env.reset()
        alive = torch.ones_like(c.climb)
        best = torch.zeros_like(c.stage)
        for _ in range(base.max_episode_length):
            obs, _, done, _ = env.step(policy(obs))
            # Auto-reset clears the stage. TOP and LANDED both precede episode end.
            best = torch.where(alive, torch.maximum(best, c.stage), best)
            alive &= ~done.bool()
            if not alive.any():
                break
        print(f"Trials per row: {repeats}   seed: {seed}")
        print("level  height(m)  direction  lead_on  on_top  landed")
        for level, rows in zip(levels, best.cpu().view(len(levels), repeats, 2)):
            for name, row in zip(("forward", "backward"), rows.T):
                rates = [(row >= stage).float().mean() for stage in (UP_LAST, TOP, LANDED)]
                print(f"{level:5d}  {level * MAX_HEIGHT / (LEVELS - 1):9.3f}  {name:9s}"
                      + "".join(f"{v:8.1%}" for v in rates))
    finally:
        env.close()


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--levels", nargs="+", type=int, choices=range(LEVELS), default=[0, 1, 2, 3, 4])
    parser.add_argument("--repeats", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    evaluate(args.checkpoint or latest("m20_climb"), args.levels, args.repeats, args.device, args.seed)
