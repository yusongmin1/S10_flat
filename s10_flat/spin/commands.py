"""One signed peak yaw-rate command per spin sequence."""

from dataclasses import dataclass
import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg


@dataclass(kw_only=True)
class SpinRateCfg(CommandTermCfg):
    speed: float
    randomize: bool
    reference_start: bool = False

    def build(self, env):
        return SpinRate(self, env)


class SpinRate(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.buf = torch.full((self.num_envs, 1), float(cfg.speed), device=self.device)

    @property
    def command(self):
        return self.buf

    def _resample_command(self, env_ids):
        if self.cfg.randomize:
            v = torch.rand_like(self.buf[env_ids])
            self.buf[env_ids] = (self.cfg.speed + 0.4 * (v - 0.5)) * torch.where(
                torch.rand_like(v) > 0.5, 1.0, -1.0
            )
        else:
            self.buf[env_ids] = self.cfg.speed
        # mjlab resets commands after actions, so the initial state can only
        # match the reference once the new speed is known.
        if self.cfg.reference_start and hasattr(self._env, "action_manager"):
            self._env.action_manager.get_term("spin").start(env_ids)

    def _update_metrics(self):
        pass

    def _update_command(self, env_ids):
        pass
