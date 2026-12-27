"""Continue M20 PPO, preserving the old policy on its original 53 inputs."""
import os
from pathlib import Path

import torch

from src.tasks.common.runner import GroupedRunner

from .course import EXTRA_OBS

FLAT_DIM = 53


def flat_checkpoint():
    override = os.environ.get("M20_FLAT_CHECKPOINT")
    if override:
        return Path(override).expanduser().resolve(strict=True)
    root = Path(__file__).resolve().parents[3] / "logs/rsl_rl/m20_flat"
    path = max(root.glob("*/model_*.pt"), key=lambda p: p.stat().st_mtime, default=None)
    if path is None:
        raise FileNotFoundError("Set M20_FLAT_CHECKPOINT to a trained M20 flat .pt file.")
    return path


def extend_flat(state):
    """Pad both input projections and the matching Adam moments, leaving the source untouched."""
    shapes = set()
    for key in ("actor_state_dict", "critic_state_dict"):
        net = state[key]
        weight = net["mlp.0.weight"]
        if weight.shape[1] != FLAT_DIM:
            raise ValueError("Expected a 53-input M20 flat checkpoint. Use --agent.resume True for climb.")
        shapes.add(weight.shape)
        net["mlp.0.weight"] = torch.nn.functional.pad(weight, (0, EXTRA_OBS))
        for field in ("_mean", "_var", "_std"):
            name = "obs_normalizer." + field
            net[name] = torch.nn.functional.pad(net[name], (0, EXTRA_OBS),
                                                value=0. if field == "_mean" else 1.)
    for params in state["optimizer_state_dict"]["state"].values():
        for name, moment in params.items():
            if torch.is_tensor(moment) and moment.shape in shapes:
                params[name] = torch.nn.functional.pad(moment, (0, EXTRA_OBS))
    return state


class ClimbRunner(GroupedRunner):
    source = None

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if self.source is None:
            path = flat_checkpoint()
            state = extend_flat(torch.load(path, map_location=self.device, weights_only=False))
            self.alg.load(state, None, strict=True)
            self.current_learning_iteration = state["iter"] + 1
            self.env.unwrapped.common_step_counter = state["infos"]["env_state"]["common_step_counter"]
            self.source = str(path)
            print(f"[M20] Resumed actor, critic, normalizers and Adam from {path}", flush=True)
            del state
        # Never score an artificially shortened first attempt as a curriculum failure.
        super().learn(num_learning_iterations, init_at_random_ep_len=False)

    def save(self, path, infos=None):
        c = self.env.unwrapped.command_manager.get_term("twist")
        progress = {name: getattr(c, name).clone() for name in ("level", "streak", "random_mode")}
        super().save(path, {**(infos or {}), "course": progress, "flat_source": self.source})

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        infos = super().load(path, load_cfg, strict, map_location or self.device)
        self.source = infos.get("flat_source", str(path))
        if load_cfg is None or load_cfg.get("iteration", False):
            self.current_learning_iteration += 1
            c = self.env.unwrapped.command_manager.get_term("twist")
            for name, values in infos.get("course", {}).items():
                target = getattr(c, name)
                if target.shape == values.shape:
                    target.copy_(values)
                else:
                    print("[M20] Changed environment count, restarting curriculum at level 0.")
                    break
            self.env.reset()
        return infos
