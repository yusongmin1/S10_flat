"""Initialize only the frozen ground policy when starting a new run."""

import os
from pathlib import Path
import torch
from src.tasks.common.runner import GroupedRunner


class StandRunner(GroupedRunner):
    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        new = log_dir is not None and not train_cfg.get("resume")
        super().__init__(env, train_cfg, log_dir, device)
        if new:
            self.initialize()

    @staticmethod
    def wtw_checkpoint(root):
        if path := os.getenv("S10_WTW_CHECKPOINT"):
            return Path(path).expanduser().resolve()
        preferred = root / "s10_wtw/2026-12-27_16-09-15/model_9999.pt"
        if preferred.exists():
            return preferred
        candidates = list((root / "s10_wtw").glob("*/model_*.pt"))
        if not candidates:
            raise FileNotFoundError(
                "Train S10 WTW first or set S10_WTW_CHECKPOINT to the .pt file"
            )
        return max(candidates, key=lambda p: p.stat().st_mtime)

    @torch.no_grad()
    def initialize(self):
        root = Path(__file__).resolve().parents[3] / "logs/rsl_rl"

        def weights(rel):
            path = root / rel
            print("Initializing S10 branch", path)
            return torch.load(path, map_location="cpu", weights_only=False)[
                "actor_state_dict"
            ]

        quad = weights(self.wtw_checkpoint(root))
        heads = self.alg.actor.mlp
        heads.mean.copy_(quad["obs_normalizer._mean"])
        heads.std.copy_(quad["obs_normalizer._std"])
        heads.flat.load_state_dict(
            {k[4:]: v for k, v in quad.items() if k.startswith("mlp.")}
        )
