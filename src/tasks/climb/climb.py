"""Mixed flat / bidirectional M20 platform task."""
from dataclasses import asdict, dataclass

import mujoco
import torch
from mjlab.entity import EntityCfg
from mjlab.envs import mdp
from mjlab.managers.observation_manager import ObservationTermCfg as Obs
from mjlab.managers.reward_manager import RewardTermCfg as Reward
from mjlab.managers.termination_manager import TerminationTermCfg as End
from mjlab.sensor import ContactMatch, ContactSensorCfg

from src.tasks.common import rewards as flat
from src.tasks.common.config import make_env
from src.tasks.common.control import Drive, DriveCfg
from .course import (CourseCfg, UP_FIRST, UP_LAST, TOP, LANDED, LENGTH,
                     HALF_WIDTH, MAX_HEIGHT)
from src.tasks.common.robot import WHEEL_GEOMS


def platform_spec():
    model = mujoco.MjSpec()
    body = model.worldbody.add_body(name="ledge", mocap=True)
    body.add_geom(name="box", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[LENGTH/2, HALF_WIDTH, MAX_HEIGHT/2], rgba=[.32, .47, .61, 1.],
                  contype=0, conaffinity=1, condim=3, friction=[.9, .01, .001])
    return model


def course(env):
    return env.command_manager.get_term("twist")


def yaw_error(env):
    delta = course(env).yaw - env.scene["robot"].data.heading_w
    return torch.atan2(delta.sin(), delta.cos())


def context(env):
    c = course(env)
    return torch.cat((c.flags.float(), c.height[:, None],
                      (c.climb * yaw_error(env))[:, None]), dim=1)


@dataclass(kw_only=True)
class ClimbDriveCfg(DriveCfg):
    def build(self, env):
        return ClimbDrive(self, env)


class ClimbDrive(Drive):
    def process_actions(self, actions):
        super().process_actions(actions)
        c = course(self._env)
        # Flat mode restricts leg motion during pure rolling. Unlock it only
        # during an edge crossing, with a short lift cue for the active pair.
        active = c.active[:, None] & (c.height[:, None] > 0)
        lead = (self.front > 0) ^ c.reverse[:, None]
        first = (c.stage == UP_FIRST)[:, None]
        last = (c.stage == UP_LAST)[:, None]
        pair = (lead & first) | (~lead & last & ~c.rear_paid[:, None])
        t = (c.age.float() * self._env.step_dt / .42).clamp(0., 1.)
        lift = pair * ((2. * c.height).clamp_max(.22) * torch.sin(torch.pi * t).square())[:, None]
        reference = self.ik(torch.zeros_like(lift), lift)
        # Large but bounded residuals allow folding and reaching beyond the edge.
        # Keep the old rolling skill on low lips and scale up the reachable range.
        amplitude = (.30 + 4.75 * (c.height - .04)).clamp(.30, 2.2)
        legs = reference + self.bias + actions[:, :12] * self.scale * amplitude[:, None]
        limits = self._entity.data.soft_joint_pos_limits[:, self.legs]
        self.leg_target = torch.where(active, legs.clamp(limits[..., 0], limits[..., 1]),
                                      self.leg_target)
        self.wheel_target = torch.where(active, self.roll + 5. * actions[:, 12:], self.wheel_target)


def invalid_physics(env):
    # Test the integrated state before auto-reset. NaNs compare false to
    # ordinary fall thresholds and would otherwise reach both networks.
    d = env.sim.data
    return ~((d.qpos.abs() < 1e4).all(1) & (d.qvel.abs() < 300.).all(1))


def failure(env):
    # Termination runs once before rewards. Latch events here so all terms
    # see the same transition, even when that step also ends an episode.
    course(env).update_course()
    # Only an overturned robot fails: every wheel centre above the base.
    d = env.scene["robot"].data
    wheels = d.body_link_pos_w[:, flat.drive(env).centers, 2]
    return (wheels > d.root_link_pos_w[:, 2:3]).all(1)


def complete(env):
    c = course(env)
    return (c.stage == LANDED) & (c.age * env.step_dt >= .5)


def track(env, yaw):
    # Extreme Parkour: normalized, capped velocity projection and yaw reward.
    # The fixed world-space course direction is +X for both body orientations.
    c = course(env)
    if yaw:
        value = torch.exp(-yaw_error(env).abs())
    else:
        speed = c.command[:, 0].abs()
        vx = env.scene["robot"].data.root_link_lin_vel_w[:, 0]
        value = torch.minimum(vx, speed) / (speed + 1e-5)
    return torch.where(c.climb, value, flat.tracking(env, yaw))


def yaw_rate(env):
    return course(env).climb * env.scene["robot"].data.root_link_ang_vel_w[:, 2].square()


def posture(env):
    c = course(env)
    # Relax the deviation cost while crossing, without rewarding prolonged stalls.
    d, a = env.scene["robot"].data, flat.drive(env)
    err = (d.joint_pos[:, a.legs] - d.default_joint_pos[:, a.legs]).square().mean(1)
    return torch.where(c.active, torch.exp(-err / .35**2) * .25, flat.leg_pose(env))


def relaxed(env, term, factor):
    c = course(env)
    return getattr(flat, term)(env) * torch.where(c.active, factor, 1.)


def level(env):
    return mdp.flat_orientation_l2(env) * torch.where(course(env).active, .12, 1.)


def base_height(env):
    c = course(env)
    h = env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return (h - flat.drive(env).platform.height - (c.stage == TOP)*c.height).square() * ~c.active


def contacts(env):
    c = course(env)
    on_deck = env.scene["deck"].data.found > 0
    supported = (on_deck | flat.contact(env)).float().mean(1)
    return torch.where(c.climb, supported * torch.where(c.active, .15, 1.), flat.gait(env))


def lift_progress(env):
    return course(env).progress / env.step_dt


def milestone(env, index):
    # mjlab multiplies all rewards by dt. These bonuses are per transition.
    return course(env).pulses[:, index].float() / env.step_dt


def make_climb(play=False):
    cfg = make_env(play=play, model="M20")
    cfg.scene.num_envs = 2 if play else 2040
    cfg.scene.env_spacing = 7.
    cfg.scene.entities["platform"] = EntityCfg(spec_fn=platform_spec,
        init_state=EntityCfg.InitialStateCfg(pos=(3., 0., -2.)))
    box = ContactMatch(mode="geom", pattern="box", entity="platform")
    cfg.scene.sensors += tuple(
        ContactSensorCfg(name=name, primary=match, secondary=box, fields=("found",),
                         reduce="maxforce", num_slots=1)
        for name, match in (
            ("deck", ContactMatch(mode="geom", pattern=WHEEL_GEOMS, entity="robot")),
            ("hit", ContactMatch(mode="subtree", pattern="base_link", entity="robot"))))
    cfg.commands["twist"] = CourseCfg(
        model="M20", resampling_time_range=(3., 5.), flat_fraction=0. if play else .30,
        start_level=3 if play else 0, curriculum=not play)
    cfg.actions["drive"] = ClimbDriveCfg(**asdict(cfg.actions["drive"]))
    for group in cfg.observations.values():
        group.terms["course"] = Obs(func=context)
    cfg.terminations = {"failure": End(func=failure), "invalid_physics": End(func=invalid_physics),
                        "crossed": End(func=complete, time_out=True),
                        "timeout": End(func=mdp.time_out, time_out=True)}
    for name, func in (("tracking_lin_vel", track), ("tracking_ang_vel", track), ("pose", posture),
                       ("contact_pattern", contacts), ("height", base_height), ("level", level)):
        cfg.rewards[name].func = func
    for name, term, factor in (("quiet_legs", "leg_motion", .03), ("rolling", "wheels", .15),
                               ("vertical", "vertical", .15), ("wobble", "wobble", .3),
                               ("slip", "slip", .25)):
        cfg.rewards[name].func = relaxed
        cfg.rewards[name].params = {"term": term, "factor": factor}
    cfg.rewards["yaw_rate"] = Reward(func=yaw_rate, weight=-.12)
    cfg.rewards["lift_progress"] = Reward(func=lift_progress, weight=1.5)
    for i, (name, bonus) in enumerate((("up_first", 4.), ("up_last", 6.),
                                       ("down_first", 3.), ("down_last", 5.))):
        cfg.rewards[name] = Reward(func=milestone, weight=bonus, params={"index": i})
    return cfg
