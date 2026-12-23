"""A diagonal trot reference with residual leg positions and wheel velocities."""
from dataclasses import dataclass
from math import pi

import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

from .robot import JOINTS, KD, KP, RADIUS, WHEELS


@dataclass(kw_only=True)
class DriveCfg(ActionTermCfg):
    frequency: float = 2.5
    clearance: float = .035
    stance: float = .52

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
        self.rate = self.raw.new_tensor([3., 1.8, 4.]) * env.step_dt
        # Static inverse dynamics at the default pose. Account for the off-centre
        # base COM by splitting normal loads between left and right wheels.
        self.bias = self.raw.new_tensor([4.25, -2.40, -4.82, -2.71, -1.83, -3.37,
                                        4.26, 2.41, 4.82, -2.72, 1.83, 3.38]) / KP

        gravity = self.raw.new_tensor([-2.28, .018, 1.30, 2.28, .018, 1.30,
                                       -2.28, -.018, -1.30, 2.28, -.018, -1.30])
        self.support_bias = self.bias - gravity / KP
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
        self.speed += (cmd - self.speed).clamp(-self.rate, self.rate)
        vx, vy, wz = self.speed.split(1, dim=1)
        # S10 wheel axes are -Y. A negative joint rate drives the robot forward.
        self.roll = -(vx - wz * self.left * .181191) / RADIUS
        wheel_scale = torch.where(self.stepping, 3., .65)
        self.wheel_target = self.roll + wheel_scale * actions[:, 12:]
        self.phase = ((self.phase + self._env.step_dt * self.cfg.frequency) % 1) * self.stepping
        phase = (self.phase + self.offset) % 1
        swing = ((phase - self.cfg.stance) / (1 - self.cfg.stance)).clamp(0., 1.)
        self.lift = self.cfg.clearance * torch.sin(pi * swing).square() * self.stepping
        # During stance the wheel moves laterally opposite to the local body
        # velocity. A cubic swing returns it with continuous endpoint velocity.
        travel = .5 * self.cfg.stance - phase + swing.square() * (3 - 2 * swing)
        lateral = (vy + wz * .273564 * self.front).clamp(-.62, .62)
        dy = travel * lateral / self.cfg.frequency * self.stepping
        reference = self.ik(dy, self.lift)
        # Transfer the static support torque from the swinging pair to the
        # stance pair. Offset PD damping at the nominal trajectory velocity.
        load = torch.cos(2 * pi * (phase - .5 * self.cfg.stance)).clamp(-.75, .75) / .75
        support = (load * self.stepping).repeat_interleave(3, dim=1) * self.support_bias
        delta = (reference - self.previous).clamp(-.16, .16)
        damping = delta * (KD / (KP * self._env.step_dt)) * self.stepping
        self.previous.copy_(reference)
        residual = torch.where(self.stepping, .68, .15) * self.scale * actions[:, :12]
        self.leg_target = reference + self.bias + support + damping + residual

    def ik(self, dy, lift):
        # Exact two-link IK after undoing hip abduction, with front and hind
        # knees on opposite branches. Dimensions come from assets/S10.xml.
        y0 = .123791 * self.left
        y = y0 + dy
        h = .30346257 - lift
        depth = (h.square() + y.square() - y0.square()).clamp_min(.001).sqrt()
        hipx = torch.atan2(y0, depth) - torch.atan2(y, h)
        x = .04586388 * self.front
        knee = 2 * self.front * torch.acos(((x.square() + depth.square()).sqrt() / .36).clamp_max(.999))
        hipy = torch.atan2(x, depth) - .5 * knee
        return torch.stack((hipx, hipy, knee), 2).flatten(1)

    def apply_actions(self):
        bias = self._entity.data.encoder_bias[:, self.legs]
        self._entity.set_joint_position_target(self.leg_target - bias, joint_ids=self.legs)
        self._entity.set_joint_velocity_target(self.wheel_target, joint_ids=self.wheels)
