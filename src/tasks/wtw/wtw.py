"""S10 flat walking without a gait reference, shaped by walk-these-ways rewards.

The policy outputs leg joint offsets around the default pose and wheel speed
offsets around the commanded rolling speed. A trot clock only defines the
desired contact schedule and swing height used by the rewards, and is fed to
the policy as sin(2 pi phase) per wheel.
"""
from dataclasses import dataclass
from math import tau

import torch
from mjlab.envs import mdp
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg as Obs
from mjlab.managers.reward_manager import RewardTermCfg as Reward
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.utils.noise import UniformNoiseCfg

from src.tasks import WTW_EXPERIMENT
from src.tasks.common import rewards as r
from src.tasks.common.config import legs, make_env, make_runner
from src.tasks.common.robot import JOINTS, PLATFORMS, WHEEL_GEOMS, WHEELS


@dataclass(kw_only=True)
class GaitDriveCfg(ActionTermCfg):
    model: str = "S10"
    joints: tuple[str, ...] = JOINTS
    wheel_joints: tuple[str, ...] = tuple(w + "_joint" for w in WHEELS)
    wheel_bodies: tuple[str, ...] = WHEELS
    frequency: float = 2.
    clearance: float = .05
    stance: float = .5
    leg_scale: tuple[float, float, float] = (.125, .25, .25)
    wheel_scale: float = 2.
    forward_accel: float = 3.

    def build(self, env):
        return GaitDrive(self, env)


class GaitDrive(ActionTerm):
    action_dim = 16

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        robot = self._entity
        self.legs = robot.find_joints(cfg.joints, preserve_order=True)[0]
        self.wheels = robot.find_joints(cfg.wheel_joints, preserve_order=True)[0]
        self.centers = robot.find_bodies(cfg.wheel_bodies, preserve_order=True)[0]
        self.raw = torch.zeros(self.num_envs, 16, device=self.device)
        self.phase = torch.zeros_like(self.raw[:, :1])
        self.speed = torch.zeros_like(self.raw[:, :3])
        self.feet = torch.zeros_like(self.raw[:, :4])
        self.stepping = torch.zeros_like(self.phase, dtype=torch.bool)
        # FL and HR in phase, FR and HL half a period later.
        self.offset = self.raw.new_tensor([0., .5, .5, 0.])
        self.left = self.raw.new_tensor([1., -1., 1., -1.])
        self.scale = self.raw.new_tensor(cfg.leg_scale * 4)
        self.rate = self.raw.new_tensor([cfg.forward_accel, 1.8, 4.]) * env.step_dt
        self.platform = p = PLATFORMS[cfg.model]
        self.bias = self.raw.new_tensor(p.standing_torque) / p.kp
        self.neutral = robot.data.default_joint_pos[:, self.legs].clone()
        self.roll = torch.zeros_like(self.feet)
        self.wheel_target = torch.zeros_like(self.feet)
        self.leg_target = self.neutral + self.bias
        self._schedule()

    @property
    def raw_action(self):
        return self.raw

    def reset(self, env_ids=None):
        for buf in (self.raw, self.phase, self.speed):
            buf[env_ids] = 0.
        self.stepping[env_ids] = False
        self._schedule()

    def process_actions(self, actions):
        self.raw.copy_(actions)
        cmd = self._env.command_manager.get_command("twist")
        self.stepping = (cmd[:, 1:] != 0).any(1, keepdim=True)
        self.speed += (cmd - self.speed).clamp(-self.rate, self.rate)
        vx, _, wz = self.speed.split(1, dim=1)
        p = self.platform
        # A joint rate of the same sign as the axis drives the robot forward.
        self.roll = p.wheel_axis * (vx - wz * self.left * p.half_track) / p.radius
        self.wheel_target = self.roll + self.cfg.wheel_scale * actions[:, 12:]
        self.leg_target = self.neutral + self.bias + self.scale * actions[:, :12]
        self.phase = ((self.phase + self._env.step_dt * self.cfg.frequency) % 1) * self.stepping
        self._schedule()

    def _schedule(self):
        # Remap each wheel's phase so stance spans [0, .5) and swing [.5, 1),
        # as in walk-these-ways foot_indices.
        phase = (self.phase + self.offset) % 1
        s = self.cfg.stance
        self.feet = torch.where(phase < s, .5 * phase / s, .5 + .5 * (phase - s) / (1 - s))
        self.desired = torch.where(self.stepping, contact_probability(self.feet), 1.)
        swing = 1 - (1 - (2 * self.feet - 1).clamp(0., 1.) * 2).abs()
        self.lift = self.cfg.clearance * swing * self.stepping

    def apply_actions(self):
        bias = self._entity.data.encoder_bias[:, self.legs]
        self._entity.set_joint_position_target(self.leg_target - bias, joint_ids=self.legs)
        self._entity.set_joint_velocity_target(self.wheel_target, joint_ids=self.wheels)


def contact_probability(p, sigma=.07):
    def cdf(x):
        return torch.special.ndtr(x / sigma)
    return cdf(p) * cdf(.5 - p) + cdf(p - 1) * cdf(1.5 - p)


def clock(env):
    a = r.drive(env)
    return (tau * a.feet).sin() * a.stepping


def wheel_contacts(geoms=WHEEL_GEOMS):
    return ContactSensorCfg(
        name="ground", fields=("found", "force"), reduce="netforce", num_slots=1,
        primary=ContactMatch(mode="geom", pattern=geoms, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"))


def swing_force(env, sigma=100.):
    """tracking_contacts_shaped_force: contact force on wheels scheduled to swing."""
    a = r.drive(env)
    f2 = env.scene["ground"].data.force.square().sum(2)
    return ((1 - a.desired) * (1 - torch.exp(-f2 / sigma))).mean(1)


def stance_slip(env, sigma=.25):
    """tracking_contacts_shaped_vel, using the contact point so rolling is free."""
    a = r.drive(env)
    vel = env.scene["robot"].data.body_link_vel_w[:, a.centers]
    vx = vel[:, :, 0] - a.platform.radius * vel[:, :, 4]
    vy = vel[:, :, 1] + a.platform.radius * vel[:, :, 3]
    return (a.desired * (1 - torch.exp(-(vx.square() + vy.square()) / sigma))).mean(1)


def clearance(env):
    """feet_clearance_cmd_linear: wheel bottom height against the swing target."""
    a = r.drive(env)
    z = env.scene["robot"].data.body_link_pos_w[:, a.centers, 2] - a.platform.radius
    return ((1 - a.desired) * (z - a.lift).square()).sum(1)


def stance_air(env):
    """Wheels scheduled to support but off the ground."""
    a = r.drive(env)
    return (a.desired * ~r.contact(env)).mean(1)


def action_jerk(env):
    m = env.action_manager
    return (m.action - 2 * m.prev_action + m.prev_prev_action).square().sum(1)


def observations(actor, play, joints=JOINTS):
    def noise(v):
        return UniformNoiseCfg(n_min=-v, n_max=v) if actor else None
    return ObservationGroupCfg(enable_corruption=actor and not play, terms={
        "command": Obs(func=mdp.generated_commands, params={"command_name": "twist"}),
        "gyro": Obs(func=mdp.base_ang_vel, noise=noise(.2)),
        "gravity": Obs(func=mdp.projected_gravity, noise=noise(.05)),
        "leg_position": Obs(func=mdp.joint_pos_rel, params={"asset_cfg": legs(joints)},
                            noise=noise(.01)),
        "joint_velocity": Obs(func=mdp.joint_vel_rel, scale=.05, noise=noise(.5)),
        "previous_action": Obs(func=mdp.last_action),
        "clock": Obs(func=clock),
    })


def make_wtw(play=False):
    cfg = make_env(play)
    cfg.scene.sensors = (wheel_contacts(),)
    cfg.actions = {"drive": GaitDriveCfg(entity_name="robot", frequency=1.5)}
    cfg.observations = {"actor": observations(True, play), "critic": observations(False, play)}
    rewards = cfg.rewards
    for name in ("contact_pattern", "slip"):
        del rewards[name]
    rewards.update({
        "swing_force": Reward(func=swing_force, weight=-4.),
        "stance_slip": Reward(func=stance_slip, weight=-4.),
        "clearance": Reward(func=clearance, weight=-800.),
        "stance_air": Reward(func=stance_air, weight=-1.),
        "jerk": Reward(func=action_jerk, weight=-.01),
    })
    return cfg


def wtw_runner(experiment=WTW_EXPERIMENT):
    cfg = make_runner(experiment)
    cfg.actor.distribution_cfg["init_std"] = .5
    cfg.actor.distribution_cfg["std_range"] = (.05, .8)
    return cfg
