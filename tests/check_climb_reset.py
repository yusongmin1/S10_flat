"""GPU regression for a single corrupted world immediately after integration."""
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

from src.tasks import CLIMB_TASK


def check_isolation():
    cfg = load_env_cfg(CLIMB_TASK)
    cfg.scene.num_envs = 20
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        env.reset()
        assert env.physics_dt == .005 and env.step_dt == .02
        course = env.command_manager.get_term("twist")
        idx = 7  # A reverse world in the 70% climbing group.
        assert course.reverse[idx]
        course.streak[idx] = 1
        compute = env.termination_manager.compute

        def inject_fault():
            env.sim.data.qvel[idx, 6] = float("nan")
            return compute()

        env.termination_manager.compute = inject_fault
        act = torch.zeros((20, 16), device=env.device)
        obs, reward, terminated, _, _ = env.step(act)
        env.termination_manager.compute = compute
        assert terminated.nonzero().flatten().tolist() == [idx]
        assert course.streak[idx] == 1 and course.ticks[idx] == 0
        assert torch.isfinite(reward).all() and torch.isfinite(env.sim.data.qvel).all()
        assert all(torch.isfinite(group).all() for group in obs.values())
        for _ in range(10):
            obs, reward, _, _, _ = env.step(act)
            assert torch.isfinite(reward).all()
            assert all(torch.isfinite(group).all() for group in obs.values())
        print("5 ms isolation passed: only the injected world reset, valid PPO inputs, streak preserved")
    finally:
        env.close()


if __name__ == "__main__":
    check_isolation()
