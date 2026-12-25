from dataclasses import dataclass

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg


@dataclass(kw_only=True)
class TwistCfg(CommandTermCfg):
    model: str = "S10"
    max_speed: tuple[float, float, float] = (1.5, .45, 1.2)

    def build(self, env):
        return Twist(self, env)


class Twist(CommandTerm):
    """Only the requested vx, vy and yaw rate are exposed to the policy."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.buf = torch.zeros(self.num_envs, 3, device=self.device)
        self.maximum = self.buf.new_tensor(cfg.max_speed)
        self.manual = None

    @property
    def command(self):
        return self.buf

    def _resample_command(self, env_ids):
        # 15% stand, 35% roll, 15% lateral, 15% turn, 20% mixed.
        u, x, y, yaw = torch.rand(4, len(env_ids), device=self.device)

        def signed(r):
            return (2 * r - 1).sign() * (.12 + .88 * (2 * r - 1).abs())

        vx = signed(x) * (((u >= .15) & (u < .5)) | (u >= .8))
        vy = signed(y) * (((u >= .5) & (u < .65)) | (u >= .8))
        wz = signed(yaw) * (u >= .65)
        self.buf[env_ids] = torch.stack((vx, vy, wz), 1) * self.maximum

    def _update_metrics(self):
        pass

    def _update_command(self, env_ids):
        if self.manual is not None:
            index, enabled, sliders = self.manual
            if enabled.value:
                self.buf[index()] = self.buf.new_tensor([s.value for s in sliders])

    def create_gui(self, name, server, get_env_idx, on_change=None, request_action=None):
        with server.gui.add_folder(self.cfg.model):
            enabled = server.gui.add_checkbox("Manual", initial_value=True)
            sliders = [server.gui.add_slider(label, min=-v, max=v, step=.05, initial_value=0.)
                       for label, v in zip(("vx", "vy", "yaw rate"), self.cfg.max_speed)]
            self.manual = get_env_idx, enabled, sliders
