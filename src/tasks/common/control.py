"""A diagonal trot reference with residual leg positions and wheel velocities."""
from dataclasses import dataclass
from math import pi

import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

from .robot import JOINTS, PLATFORMS, WHEELS


@dataclass(kw_only=True)
class DriveCfg(ActionTermCfg):
    model: str = "S10"
    frequency: float = 2.5
    clearance: float = .035
    stance: float = .52
    forward_accel: float = 3.
    command_alpha: float = 1.
    support_scale: float = 1.
    damping_feedforward: bool = True

    def build(self, env):
        return Drive(self, env)


class Drive(ActionTerm):
    action_dim = 16

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        robot = self._entity
        self.legs = robot.find_joints(JOINTS, preserve_order=True)[0]
        self.wheels = robot.find_joints([w + "_joint" for w in WHEELS], preserve_order=True)[0]
        self.centers = robot.find_bodies(WHEELS, preserve_order=True)[0]
        self.raw = torch.zeros(self.num_envs, 16, device=self.device)
        self.phase = torch.zeros_like(self.raw[:, :1])
        self.speed = torch.zeros_like(self.raw[:, :3])
        self.lift = torch.zeros_like(self.raw[:, :4])
        self.offset = self.raw.new_tensor([0., .5, .5, 0.])
        self.front = self.raw.new_tensor([1., 1., -1., -1.])
        self.left = self.raw.new_tensor([1., -1., 1., -1.])
        self.scale = self.raw.new_tensor([.095, .16, .20] * 4)
        self.rate = self.raw.new_tensor([cfg.forward_accel, 1.8, 4.]) * env.step_dt
        self.platform = p = PLATFORMS[cfg.model]
        self.bias = self.raw.new_tensor(p.standing_torque) / p.kp
        gravity = self.raw.new_tensor(p.gravity_torque)
        self.support_bias = cfg.support_scale * (self.bias - gravity / p.kp)
        self.neutral = robot.data.default_joint_pos[:, self.legs].clone()
        self.previous = self.neutral.clone()

    @property
    def raw_action(self):
        return self.raw

    def reset(self, env_ids=None):
        self.previous[env_ids] = self.neutral[env_ids]
        for buf in (self.raw, self.phase, self.speed, self.lift):
            buf[env_ids] = 0.

    def process_actions(self, actions):
        self.raw.copy_(actions)
        cmd = self._env.command_manager.get_command("twist")
        self.stepping = (cmd[:, 1:] != 0).any(1, keepdim=True)
        change = cmd - self.speed
        if self.cfg.command_alpha < 1.:
            # Smooth the reference only. Mode selection still uses the raw command.
            change = torch.where(change.abs() < 1e-5, change, self.cfg.command_alpha * change)
        self.speed += change.clamp(-self.rate, self.rate)
        vx, vy, wz = self.speed.split(1, dim=1)
        p = self.platform
        # Both robots' wheel axes are -Y. A negative joint rate drives the robot forward.
        self.roll = -(vx - wz * self.left * p.half_track) / p.radius
        wheel_scale = torch.where(self.stepping, 3., .65)
        self.wheel_target = self.roll + wheel_scale * actions[:, 12:]
        self.phase = ((self.phase + self._env.step_dt * self.cfg.frequency) % 1) * self.stepping
        phase = (self.phase + self.offset) % 1
        swing = ((phase - self.cfg.stance) / (1 - self.cfg.stance)).clamp(0., 1.)
        self.lift = self.cfg.clearance * torch.sin(pi * swing).square() * self.stepping
        # During stance the wheel moves laterally opposite to the local body
        # velocity. A cubic swing returns it with continuous endpoint velocity.
        travel = .5 * self.cfg.stance - phase + swing.square() * (3 - 2 * swing)
        lateral = (vy + wz * p.half_wheelbase * self.front).clamp(-.62, .62)
        dy = travel * lateral / self.cfg.frequency * self.stepping
        reference = self.ik(dy, self.lift)
        # Transfer the static support torque from the swinging pair to the
        # stance pair. Offset PD damping at the nominal trajectory velocity.
        load = torch.cos(2 * pi * (phase - .5 * self.cfg.stance)).clamp(-.75, .75) / .75
        support = (load * self.stepping).repeat_interleave(3, dim=1) * self.support_bias
        damping = 0.
        if self.cfg.damping_feedforward:
            delta = (reference - self.previous).clamp(-.16, .16)
            damping = delta * (p.kd / (p.kp * self._env.step_dt)) * self.stepping
            self.previous.copy_(reference)
        residual = torch.where(self.stepping, .68, .15) * self.scale * actions[:, :12]
        self.leg_target = reference + self.bias + support + damping + residual

    def ik(self, dy, lift):
        # Exact two-link IK after undoing hip abduction, with front and hind
        # knees on opposite branches.
        p = self.platform
        y0 = p.hip_to_wheel_y * self.left
        y = y0 + dy
        h = p.nominal_depth - lift
        depth = (h.square() + y.square() - y0.square()).clamp_min(.001).sqrt()
        hipx = torch.atan2(y0, depth) - torch.atan2(y, h)
        x = p.hip_to_wheel_x * self.front
        reach = (x.square() + depth.square()).sqrt() / (2 * p.link_length)
        knee = 2 * self.front * torch.acos(reach.clamp_max(.999))
        hipy = torch.atan2(x, depth) - .5 * knee
        return torch.stack((hipx, hipy, knee), 2).flatten(1)

    def apply_actions(self):
        bias = self._entity.data.encoder_bias[:, self.legs]
        self._entity.set_joint_position_target(self.leg_target - bias, joint_ids=self.legs)
        self._entity.set_joint_velocity_target(self.wheel_target, joint_ids=self.wheels)
