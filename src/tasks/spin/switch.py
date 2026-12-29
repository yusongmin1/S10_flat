"""Shared controller for the three independent S10 spin policies. No trajectory is used by the actor or PD."""

from dataclasses import dataclass

import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import matrix_from_quat

from src.tasks.common.robot import JOINTS, PLATFORMS, RADIUS, WHEELS
from .mdp import drive, state

LEG_SCALE = (.25,.76,.64)
MODES = ("stand", "four", "double", "single", "flare", "double_front", "single_front")


def modes_for(skill):
    if skill not in ("double", "single", "flare"):
        raise ValueError(skill)
    return tuple(m for m in MODES if m in ("stand", "four", skill, skill + "_front"))


@dataclass(kw_only=True)
class ModeCfg(CommandTermCfg):
    skill: str
    randomize: bool = False

    def build(self, env):
        return ModeCommand(self, env)


class ModeCommand(CommandTerm):
    """Columns are stand, four, double, single, flare, world yaw rate and support end."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.buf = torch.zeros(self.num_envs, 7, device=self.device)
        self.buf[:, 0] = self.buf[:, 6] = 1
        self.codes = self.buf.new_tensor([0, 1, 2, 3, 4, 2, 3], dtype=torch.long)
        self.indicators = torch.eye(5, device=self.device)
        self.manual = None
        self.modes = modes_for(cfg.skill)

    @property
    def command(self):
        return self.buf

    def _write(self, ids, modes, rates):
        active = (modes != 0) & (rates.abs() > 1e-4) & rates.isfinite()
        modes = torch.where(active, modes, 0)
        self.buf[ids, :5] = self.indicators[self.codes[modes]]
        self.buf[ids, 5] = torch.where(active, rates.clamp(-5.0, 5.0), 0.0)
        self.buf[ids, 6] = torch.where(modes >= 5, -1.0, 1.0)

    def set(self, mode="stand", rate=0.0, env_ids=slice(None)):
        """Latch a scalar or per-environment signed rad/s command until changed or reset."""
        if mode not in self.modes:
            raise ValueError(
                f"{mode} unavailable in spin-{self.cfg.skill}: {self.modes}"
            )
        index = MODES.index(mode)
        rates = torch.as_tensor(rate, device=self.device, dtype=self.buf.dtype)
        self._write(env_ids, torch.full_like(rates, index, dtype=torch.long), rates)

    def _resample_command(self, env_ids):
        if not self.cfg.randomize:
            self.time_left[env_ids] = float("inf")
            self.set(env_ids=env_ids)
            return
        u, v, end = torch.rand(3, len(env_ids), device=self.device)
        # Independent requests, including direct transitions and reversals.
        # 15% idle, 40% four-wheel base, 45% task-specific skill.
        advanced = torch.full_like(u, MODES.index(self.cfg.skill), dtype=torch.long)
        if self.cfg.skill != "flare":
            advanced += 3 * (end < 0.5)
        modes = torch.where(u < 0.15, 0, torch.where(u < 0.55, 1, advanced))
        self._write(env_ids, modes, (2.5 + 5 * (v - 0.5).abs()) * (v - 0.5).sign())

    def _update_metrics(self):
        pass

    def _update_command(self, env_ids):
        if self.manual is not None:
            index, mode, rate = self.manual
            self.set(mode.value, rate.value, index())

    def create_gui(
        self, name, server, get_env_idx, on_change=None, request_action=None
    ):
        with server.gui.add_folder("S10 spin"):
            mode = server.gui.add_dropdown(
                "Support", options=self.modes, initial_value="stand"
            )
            rate = server.gui.add_slider(
                "Yaw (rad/s)", min=-5.0, max=5.0, step=0.1, initial_value=4.0
            )
            self.manual = get_env_idx, mode, rate


@dataclass(kw_only=True)
class SwitchCfg(ActionTermCfg):
    def build(self, env):
        return SwitchDrive(self, env)


class SwitchDrive(ActionTerm):
    action_dim = 16

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.centered = env.command_manager.get_term("mode").cfg.skill == "double"
        if self.centered:
            self.hips = self._entity.find_bodies(
                [w.replace("_wheel", "_hipy") for w in WHEELS], preserve_order=True
            )[0]
        self.cmd = env.command_manager.get_command("mode")
        self.centers = self._entity.find_bodies(WHEELS, preserve_order=True)[0]
        self.legs = self._entity.find_joints(JOINTS, preserve_order=True)[0]
        self.wheels = self._entity.find_joints(
            [w + "_joint" for w in WHEELS], preserve_order=True
        )[0]
        self.neutral = self._entity.data.default_joint_pos[:, self.legs].reshape(
            -1, 4, 3
        )
        self.raw = torch.zeros(self.num_envs, 16, device=self.device)
        self.leg_target = self.neutral.clone()
        self.wheel_target = torch.zeros_like(self.raw[:, :4])
        self.bias = self.raw.new_tensor(PLATFORMS["S10"].standing_torque).view(1, 4, 3)
        self.scale = self.raw.new_tensor(LEG_SCALE)
        self.limit = self.raw.new_tensor([0.59, 2.49, 2.68])
        self.left = self.raw.new_tensor([1.0, -1.0, 1.0, -1.0])

    @property
    def raw_action(self):
        return self.raw

    @property
    def side(self):
        return self.cmd[:, 6]

    @property
    def rate(self):
        return self.cmd[:, 5] * self.side

    def order(self, x):
        # Mirror front support into rear support. Buffers stay in physical order.
        return torch.where(
            (self.side < 0).view(-1, *([1] * (x.ndim - 1))), x.roll(2, 1), x
        )

    def mirror(self, q):
        q = self.order(q)
        return torch.cat((q[..., :1], q[..., 1:] * self.side[:, None, None]), 2)

    def reset(self, env_ids=None):
        self.raw[env_ids] = 0.0
        self.leg_target[env_ids] = self.neutral[env_ids]
        self.wheel_target[env_ids] = 0.0

    def process_actions(self, actions):
        self.raw.copy_(actions)
        # Symmetric and differential components for each pair of legs.
        a = actions.clamp(-2.5, 2.5).reshape(-1, 2, 2, 4)
        pair, diff = a.unbind(2)
        legs = (
            pair[:, :, None, :3] + 0.55 * diff[:, :, None, :3] * self.left[:2, None]
        ).reshape(-1, 4, 3) * self.scale
        legs[:, :, 0] *= self.left
        # At rest return to the platform's default pose. Keep balance authority
        # while upright, including when a stop is requested on one wheel.
        pitch, roll, *_ = state(self._env)
        active = torch.maximum(
            1 - self.cmd[:, 0], ((pitch.abs() + roll.abs() - 0.12) * 3).clamp(0, 1)
        )
        goal = (self.neutral + self.mirror(legs) * active[:, None, None]).clamp(
            -self.limit, self.limit
        )
        self.leg_target.add_(((goal - self.leg_target) * 0.19).clamp(-0.065, 0.065))
        wheel = (pair[:, :, None, 3] + diff[:, :, None, 3] * self.left[:2]).reshape(
            -1, 4
        )
        # Rolling speed uses measured lateral lever arms, including during transfer.
        arm = wheel_positions(self._env)[:, :, 1]
        if self.centered:
            # A differential command turns the pair. A shared speed translates
            # it. Preserve balance authority during takeoff and landing.
            offset = center_error(self._env)[:, 0]
            upright = ((pitch.abs() - 0.55) / 0.65).clamp(0, 1)
            common = wheel.view(-1, 2, 2).mean(2).repeat_interleave(2, 1)
            correction = (2.4 * offset / RADIUS).clamp(-8, 8)
            wheel = (
                wheel
                - (0.35 + 0.48 * upright[:, None]) * common
                + correction[:, None] / 12
            )
        self.wheel_target.copy_(
            self.cmd[:, 5:6] * arm / RADIUS
            + 12 * self.order(wheel) * self.side[:, None] * active[:, None]
        )

    def apply_actions(self):
        d = self._entity.data
        tau = (
            220 * (self.leg_target.flatten(1) - d.joint_pos[:, self.legs])
            - 4.5 * d.joint_vel[:, self.legs]
            + self.bias.flatten(1)
        )
        self._entity.set_joint_effort_target(tau.clamp(-50, 50), joint_ids=self.legs)
        wheel = 0.5 * (self.wheel_target - d.joint_vel[:, self.wheels])
        self._entity.set_joint_effort_target(
            wheel.clamp(-14, 14), joint_ids=self.wheels
        )


def wheel_positions(env):
    d = env.scene["robot"].data
    xyz = d.body_link_pos_w[:, drive(env).centers] - d.root_link_pos_w[:, None]
    return torch.einsum("nji,nkj->nki", matrix_from_quat(d.root_link_quat_w), xyz)


def center_error(env):
    """Displacement from the fixed episode origin in the mirrored yaw frame."""
    a = drive(env)
    d = env.scene["robot"].data
    dx, dy = (d.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]).unbind(1)
    axis = matrix_from_quat(d.root_link_quat_w)[:, :2, 1]
    left_x, left_y = (axis / axis.norm(dim=1, keepdim=True).clamp_min(1e-6)).unbind(1)
    return torch.stack(
        (a.side * (left_y * dx - left_x * dy), left_x * dx + left_y * dy), 1
    )


def loads(env):
    return drive(env).order(
        env.scene["ground"].data.force_history[..., 2].abs().mean(2)
    )


def observe(env):
    a = drive(env)
    d = env.scene["robot"].data
    p, r, w, x, y, v, u, z = state(env)
    base = torch.stack(
        (
            a.rate * 0.25,
            p,
            r,
            w * 0.25,
            x * 0.3,
            y * 0.3,
            v,
            u,
            z,
            (d.root_link_pos_w[:, 2] - 0.38) * 5,
        ),
        1,
    )
    q = d.joint_pos[:, a.legs].reshape(-1, 4, 3)
    vel = d.joint_vel[:, a.legs].reshape(-1, 4, 3)
    obs = torch.cat(
        (
            a.cmd[:, :5],
            base,
            a.mirror(q - a.neutral).flatten(1),
            0.08 * a.mirror(vel).flatten(1),
            0.05 * a.order(d.joint_vel[:, a.wheels]) * a.side[:, None],
            a.mirror(a.leg_target - a.neutral).flatten(1),
            a.order(d.body_link_pos_w[:, a.centers, 2] - RADIUS) * 3,
            loads(env) / 60,
        ),
        1,
    )
    if a.centered:
        obs = torch.cat((obs, 4 * center_error(env)), 1)
    return obs.clamp(-5, 5)
