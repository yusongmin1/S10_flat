"""Flat WTW with an unobserved rigid payload and a performance-gated mass curriculum."""
from dataclasses import dataclass

import torch
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg, RecomputeLevel, requires_model_fields
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg

from src.tasks.common import rewards
from src.tasks.common.commands import Twist, TwistCfg
from src.tasks.common.runner import GroupedRunner
from .history import FRAMES
from .wtw import GaitDriveCfg, make_wtw, wtw_runner

MAX_KG = 35.  # Training curriculum cap and default play load.
STEP_KG = 2.5


def valid_payload(kg):
    """A fixed test load may exceed the training cap."""
    return 0 <= kg < float("inf")


def m20s_runner(experiment):
    cfg = wtw_runner(experiment)
    cfg.actor.class_name = cfg.critic.class_name = "src.tasks.wtw.history:HistoryModel"
    return cfg


@dataclass(kw_only=True)
class PayloadCfg(TwistCfg):
    # None selects the adaptive curriculum. A number locks a specific test load.
    payload_kg: float | None = None

    def build(self, env):
        if self.payload_kg is not None and not valid_payload(self.payload_kg):
            raise ValueError("payload_kg must be a finite, nonnegative mass")
        return PayloadTwist(self, env)


class PayloadTwist(Twist):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.kg = torch.zeros_like(self.time_left)
        self.cap = self.kg.new_tensor(cfg.payload_kg or 0.)
        self.trials = self.kg.new_zeros(())
        self.passes = self.kg.new_zeros(())
        self.last_rate = self.kg.new_zeros(())
        self.ticks = torch.zeros_like(self.command_counter)
        self.age = torch.zeros_like(self.command_counter)
        self.samples = torch.zeros_like(self.command_counter)
        self.good = torch.zeros_like(self.command_counter)
        self.window = max(128, self.num_envs)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        self.age[env_ids] = 0

    def advance(self, ids, done, failed, horizon):
        # Shortened initial episodes, manual resets and replay loads cannot promote.
        full = self.ticks[ids] >= horizon
        eligible = (self.kg[ids] == self.cap) & done & (self.ticks[ids] > 0) & (full | failed)
        passed = full & ~failed & (self.samples[ids] > 0) & (self.good[ids] >= .7 * self.samples[ids])
        self.trials += eligible.sum()
        self.passes += (eligible & passed).sum()
        ready = self.trials >= self.window
        rate = self.passes / self.trials.clamp_min(1)
        self.last_rate.copy_(torch.where(ready, rate, self.last_rate))
        delta = (rate >= .75).float() - (rate < .40).float()
        self.cap.add_(ready * STEP_KG * delta).clamp_(0., MAX_KG)
        self.trials.masked_fill_(ready, 0.)
        self.passes.masked_fill_(ready, 0.)

    def sample(self, ids):
        if self.cfg.payload_kg is not None:
            self.kg[ids] = self.cfg.payload_kg
        else:
            mode, u = torch.rand(2, len(ids), device=self.device)
            self.kg[ids] = self.cap * torch.where(mode < .1, 0., torch.where(mode < .3, u, 1.))
        for buf in (self.ticks, self.samples, self.good, self.age):
            buf[ids] = 0


def payload_step(env):
    """Accumulate settled tracking quality before command resampling or auto-reset."""
    c = env.command_manager.get_term("twist")
    d = env.scene["robot"].data
    c.ticks += 1
    c.age += 1
    settled = c.age * env.step_dt > .6
    error = rewards.velocity_delta(env)
    ok = ((error[:, :2].norm(dim=1) < .25) & (error[:, 2].abs() < .30)
          & (-d.projected_gravity_b[:, 2] > .98480775)  # tilt < 10 degrees
          & (d.root_link_lin_vel_w[:, 2].abs() < .20)
          & (d.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2] > .43))
    c.samples += settled
    c.good += settled & ok
    return c.kg


def payload_curriculum(env, env_ids):
    c = env.command_manager.get_term("twist")
    term = env.termination_manager
    if c.cfg.payload_kg is None:
        c.advance(env_ids, term.dones[env_ids], term.terminated[env_ids], env.max_episode_length)
    c.sample(env_ids)
    return {"cap_kg": c.cap, "pass_rate": c.last_rate, "trials": c.trials}


@requires_model_fields("body_mass", "body_inertia", recompute=RecomputeLevel.set_const)
def install_payload(env, env_ids):
    """Replace the welded payload at reset, never accumulate mass across episodes."""
    robot = env.scene["robot"]
    c = env.command_manager.get_term("twist")
    if not hasattr(c, "body_id"):
        c.body_id = robot.indexing.body_ids[robot.find_bodies("payload")[0][0]].item()
    kg = c.kg[env_ids]
    model = env.sim.model
    model.body_mass[env_ids, c.body_id] = kg
    inertia = env.sim.get_default_field("body_inertia")[c.body_id]
    model.body_inertia[env_ids, c.body_id] = kg[:, None] * inertia


def lateral_tracking(env):
    # A smaller velocity scale keeps the lateral objective useful even at 0.3 m/s.
    command = env.command_manager.get_command("twist")[:, 1]
    error = rewards.velocity(env)[:, 1] - command
    return (command != 0) * torch.exp(-(error / .22).square())


def invalid_state(env):
    d = env.sim.data
    return ~((d.qpos.abs() < 1e4).all(1) & (d.qvel.abs() < 300.).all(1))


def make_m20s(play=False):
    cfg = make_wtw(play, model="M20S")
    # Standard WTW nominal bias is fixed for the bare robot. No load-dependent drive.
    cfg.actions["drive"] = GaitDriveCfg(entity_name="robot", model="M20S", frequency=2.)
    for group in cfg.observations.values():
        group.history_length = FRAMES
        group.flatten_history_dim = False
    cfg.commands["twist"] = PayloadCfg(model="M20S", resampling_time_range=(3., 5.),
                                       payload_kg=MAX_KG if play else None)
    cfg.rewards["lateral_tracking"] = RewardTermCfg(func=lateral_tracking, weight=1.5)
    cfg.terminations["low"].params["minimum_height"] = .29
    cfg.terminations["invalid_physics"] = TerminationTermCfg(func=invalid_state)
    cfg.metrics["payload_kg"] = MetricsTermCfg(func=payload_step)
    cfg.curriculum["payload"] = CurriculumTermCfg(func=payload_curriculum)
    cfg.events["payload"] = EventTermCfg(func=install_payload, mode="reset")
    return cfg


class PayloadRunner(GroupedRunner):
    """Restore the aggregate promotion window, starting fresh physical episodes."""
    fields = ("cap", "trials", "passes", "last_rate")

    def save(self, path, infos=None):
        c = self.env.unwrapped.command_manager.get_term("twist")
        progress = {key: getattr(c, key).clone() for key in self.fields}
        super().save(path, {**(infos or {}), "payload_course": progress})

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        infos = super().load(path, load_cfg, strict, map_location or self.device)
        c = self.env.unwrapped.command_manager.get_term("twist")
        if (load_cfg is None or load_cfg.get("iteration", False)) and c.cfg.payload_kg is None:
            for key in self.fields:
                getattr(c, key).copy_(infos["payload_course"][key])
            self.current_learning_iteration += 1
            self.env.reset()
        return infos
