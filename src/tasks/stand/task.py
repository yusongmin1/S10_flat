"""No-reference S10 WTW, rear-wheel and front-wheel balancing."""

from dataclasses import dataclass
from math import isfinite, tau
import torch

from mjlab.envs import mdp
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.observation_manager import (
    ObservationGroupCfg as Group,
    ObservationTermCfg as Obs,
)
from mjlab.managers.reward_manager import RewardTermCfg as Reward
from mjlab.managers.termination_manager import TerminationTermCfg as End

from src.tasks.common.robot import PLATFORMS, RADIUS
from src.tasks.spin.switch import SwitchDrive, SwitchCfg, observe, loads
from src.tasks.spin.mdp import drive, state
from src.tasks.spin.switch_rewards import make_switch, unsafe
from src.tasks.spin.switch import wheel_positions
from .him import HISTORY
from src.tasks.common.config import make_runner

MODES = ("quad", "rear", "front")


@dataclass(kw_only=True)
class StandCommandCfg(CommandTermCfg):
    skill: str = "stand"
    play: bool = False
    automatic: bool = False
    yaw_start: float = 0.6
    yaw_max: float = 4.0
    ramp_steps: int = 24000
    stationary: float = 0.35
    spin: float = 0.30

    def build(self, env):
        return StandCommand(self, env)


class StandCommand(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.buf = torch.zeros(self.num_envs, 7, device=self.device)
        self.buf[:, 0] = self.buf[:, 6] = 1.0
        self.request = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.velocity = torch.zeros_like(self.buf[:, :3])
        self.flat = torch.ones_like(self.request, dtype=torch.bool)
        self.manual = None

    @property
    def command(self):
        return self.buf

    @property
    def yaw_limit(self):
        f = (
            1
            if self.cfg.play
            else min(1.0, self._env.common_step_counter / self.cfg.ramp_steps)
        )
        return self.cfg.yaw_start + f * (self.cfg.yaw_max - self.cfg.yaw_start)

    @property
    def ground_speed(self):
        return self.velocity * (self.request == 0)[:, None]

    def _resample_command(self, ids):
        first = self.command_counter[ids] == 0
        self.buf[ids, 6] = torch.where(first, 1.0, self.buf[ids, 6])
        self.flat[ids] = self.flat[ids] | first
        if self.cfg.play and not self.cfg.automatic:
            self.request[ids] = 0
            self.velocity[ids] = 0
            self.time_left[ids] = float("inf")
            return
        u, x, y, w, r = torch.rand(5, len(ids), device=self.device)
        # The first hold is a short quiet quad reset. Then always change modes.
        old = self.request[ids]
        mode = torch.where(first, 0, (old + 1 + (r > 0.5).long()) % 3)
        self.request[ids] = mode
        self.time_left[ids] = torch.where(first, 0.6, self.time_left[ids])
        b = mode != 0
        v = 2 * x - 1
        yaw = 2 * w - 1
        pure = (u >= self.cfg.stationary) & (u < self.cfg.stationary + self.cfg.spin)
        vx = torch.where(
            b,
            0.55 * v * (u >= self.cfg.stationary + self.cfg.spin),
            1.2 * v * ((u > 0.2) & (u < 0.65) | (u > 0.85)),
        )
        vy = 0.35 * (2 * y - 1) * ((u > 0.65) & (u < 0.75) | (u > 0.85)) * (~b)
        wz = torch.where(
            b,
            torch.where(
                pure,
                yaw.sign() * (0.25 + (self.yaw_limit - 0.25) * yaw.abs()),
                yaw * min(1.2, self.yaw_limit) * (u >= 0.8),
            ),
            1.2 * yaw * (u > 0.75),
        )
        self.velocity[ids] = torch.stack((vx, vy, wz), 1) * (~first[:, None])

    @staticmethod
    def limits(mode, vx, vy, yaw):
        if not all(map(isfinite, (vx, vy, yaw))):
            raise ValueError("Velocity commands must be finite")
        if mode == "quad":
            return [
                max(-1.2, min(1.2, vx)),
                max(-0.35, min(0.35, vy)),
                max(-1.2, min(1.2, yaw)),
            ]
        return [max(-0.55, min(0.55, vx)), 0.0, max(-4.0, min(4.0, yaw))]

    def set_command(self, mode, vx=0.0, vy=0.0, wz=0.0, env_ids=None):
        """Match go2_stand's integer mode interface."""
        if mode not in range(len(MODES)):
            raise ValueError("Expected 0 (quad), 1 (rear), or 2 (front)")
        self.set(MODES[mode], vx, vy, wz, slice(None) if env_ids is None else env_ids)

    def set(self, mode, vx=0.0, vy=0.0, yaw=0.0, ids=slice(None)):
        velocity = self.limits(mode, vx, vy, yaw)
        self.request[ids] = MODES.index(mode)
        self.velocity[ids] = self.velocity.new_tensor(velocity)
        self._update_command(None)

    def _update_metrics(self):
        pass

    def _update_command(self, env_ids):
        if self.manual is not None:
            index, mode, x, y, w = self.manual
            i = index()
            self.request[i] = MODES.index(mode.value)
            self.velocity[i] = self.velocity.new_tensor(
                self.limits(mode.value, x.value, y.value, w.value)
            )
        ids = slice(None) if env_ids is None else env_ids
        mode = self.request[ids]
        old = self.buf[ids, 6]
        want = torch.where(mode == 2, -1.0, 1.0)
        d = self._env.scene["robot"].data
        level = (
            (d.projected_gravity_b[ids, 2] < -0.997)
            & (d.root_link_ang_vel_b[ids, :2].norm(dim=1) < 0.45)
            & (loads(self._env)[ids].amin(1) > 2)
        )
        # Brake on all four wheels before lifting, including when switching
        # support end. The handover is state-based, never a timed motion.
        a = drive(self._env)
        stopped = (d.joint_vel[ids][:, a.wheels].abs().amax(1) < 0.4) & (
            d.root_link_ang_vel_b[ids].norm(dim=1) < 0.15
        )
        settled = level & stopped & (d.projected_gravity_b[ids, 2] < -0.9998)
        airborne = (~self.flat[ids]) & (self.buf[ids, 2] > 0.5)
        up = (mode != 0) & (((want == old) & airborne) | (self.flat[ids] & settled))
        self.flat[ids] = (~up) & (level | self.flat[ids])
        self.buf[ids, 6] = torch.where(up, want, old)
        self.buf[ids, 0] = (~up).float()
        self.buf[ids, 2] = up.float()
        self.buf[ids, 5] = self.velocity[ids, 2] * up

    def create_gui(
        self, name, server, get_env_idx, on_change=None, request_action=None
    ):
        if self.cfg.automatic:
            return
        with server.gui.add_folder("S10 HIM"):
            mode = server.gui.add_dropdown(
                "Support", options=MODES, initial_value="quad"
            )
            sliders = [
                server.gui.add_slider(k, min=-v, max=v, step=0.05, initial_value=0.0)
                for k, v in zip(("vx", "vy (quad)", "yaw"), (1.2, 0.35, 4.0))
            ]
            self.manual = get_env_idx, mode, *sliders


@dataclass(kw_only=True)
class DriveCfg(SwitchCfg):
    def build(self, env):
        return StandDrive(self, env)


class StandDrive(SwitchDrive):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.control = env.command_manager.get_term("mode")
        self.speed = torch.zeros_like(self.raw[:, :3])
        self.phase = torch.zeros_like(self.raw[:, :1])
        self.offset = self.raw.new_tensor([0.0, 0.5, 0.5, 0.0])
        self.step_limit = self.raw.new_tensor([3.0, 1.8, 4.0]) * env.step_dt
        self.quad_scale = self.raw.new_tensor([0.125, 0.25, 0.25] * 4)
        self.last = torch.zeros_like(self.raw)
        self.flat = self.control.flat.clone()
        self.filtered_error = torch.zeros_like(self.raw[:, 0])
        self.travel_error = torch.zeros_like(self.filtered_error)
        self.turn_error = torch.zeros_like(self.filtered_error)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        for v in (
            self.speed,
            self.phase,
            self.last,
            self.filtered_error,
            self.travel_error,
            self.turn_error,
        ):
            v[env_ids] = 0.0
        self.flat[env_ids] = True

    def process_actions(self, actions):
        cmd = self.control
        self.flat.copy_(cmd.flat)
        flat = self.flat[:, None]
        # Biped: learned symmetric and differential joint offsets and wheel
        # corrections, with rolling feedforward. No pose or motion samples.
        b = actions.clamp(-2.5, 2.5).clone()
        pitch, _, yaw, *_ = state(self._env)
        quiet = ((pitch.abs() - 1.30) / 0.16).clamp(0, 1)

        # Support-wheel odometry closes the low-frequency drift loop. Average
        # the two signed wheel rates to remove differential (turn) speed.
        wheel = self.order(self._entity.data.joint_vel[:, self.wheels])[:, 2:].mean(1)
        vx = cmd.velocity[:, 0]
        err = (wheel + vx / RADIUS) * self.side * quiet
        up = self.cmd[:, 2]
        self.filtered_error.lerp_(err, 0.08).mul_(up)
        self.travel_error.add_(self._env.step_dt * err).clamp_(-10.0, 10.0).mul_(up)
        trim = self.filtered_error + 1.2 * self.travel_error
        b[:, 11] += quiet * trim / 12
        super().process_actions(b)
        # Bound yaw integral to prevent wind-up while spinning or landing.
        yaw_error = (self.cmd[:, 5] - yaw * self.side) * up
        self.turn_error.add_(self._env.step_dt * quiet * yaw_error).clamp_(
            -0.4, 0.4
        ).mul_(up)
        # Avoid imposing turn rate on the tyres during unloading.
        self.wheel_target -= (
            (
                (1 - quiet) * self.cmd[:, 5]
                - quiet * (0.45 * yaw_error + 1.5 * self.turn_error)
            )[:, None]
            * wheel_positions(self._env)[:, :, 1]
            / RADIUS
        )
        # S10 WTW joint offsets, rolling and diagonal phase.
        self.speed += (cmd.ground_speed - self.speed).clamp(
            -self.step_limit, self.step_limit
        )
        self.speed *= flat
        stepping = (cmd.ground_speed[:, 1:] != 0).any(1, keepdim=True) & flat
        self.phase.copy_((self.phase + 1.5 * self._env.step_dt) % 1 * stepping)
        p = PLATFORMS["S10"]
        a = actions.clamp(-3, 3)
        goal = self.neutral + (a[:, :12] * self.quad_scale).view(-1, 4, 3)
        roll = (
            -(self.speed[:, :1] - self.speed[:, 2:] * self.left * p.half_track) / RADIUS
        )
        self.wheel_target.copy_(
            torch.where(flat, roll + 2 * a[:, 12:], self.wheel_target)
        )
        self.leg_target.copy_(torch.where(flat[:, :, None], goal, self.leg_target))
        self.last.copy_(a * flat)

    def apply_actions(self):
        d = self._entity.data
        flat = self.flat[:, None]
        p = PLATFORMS["S10"]
        kp = torch.where(flat, p.kp, 220.0)
        kd = torch.where(flat, p.kd, 4.5)
        tau = (
            kp * (self.leg_target.flatten(1) - d.joint_pos[:, self.legs])
            - kd * d.joint_vel[:, self.legs]
            + self.bias.flatten(1)
        )
        self._entity.set_joint_effort_target(tau.clamp(-50, 50), joint_ids=self.legs)
        self._entity.set_joint_effort_target(
            (0.5 * (self.wheel_target - d.joint_vel[:, self.wheels])).clamp(-14, 14),
            joint_ids=self.wheels,
        )


def frame(env):
    a = drive(env)
    cmd = a.control
    d = env.scene["robot"].data
    base = observe(env)
    # No ground-truth linear velocity in the actor.
    base[:, 11:14] = 0
    quad = cmd.flat[:, None]
    stepping = (cmd.ground_speed[:, 1:] != 0).any(1, keepdim=True)
    wtw = torch.cat(
        (
            cmd.ground_speed,
            d.root_link_ang_vel_b,
            d.projected_gravity_b,
            d.joint_pos[:, a.legs] - a.neutral.flatten(1),
            0.05 * d.joint_vel,
            a.last,
            (tau * (a.phase + a.offset)).sin() * stepping,
        ),
        1,
    )
    return torch.cat(
        (
            base,
            cmd.velocity[:, :1] * a.side[:, None],
            cmd.velocity[:, 1:2],
            cmd.velocity[:, :1],
            wtw * quad,
            quad.float(),
        ),
        1,
    )


def velocity(env):
    *_, vx, vy, vz = state(env)
    return torch.stack((vx, vy, vz), 1)


def privileged(env):
    return torch.cat((frame(env), velocity(env)), 1)


def score(env):
    a = drive(env)
    cmd = a.control
    d = env.scene["robot"].data
    p, r, w, x, y, v, u, z = state(env)
    force = loads(env)
    free = force[:, :2].sum(1) < 2
    pair = (force[:, 2:] > 4).all(1)
    height = d.root_link_pos_w[:, 2]
    high = a.order(d.body_link_pos_w[:, a.centers, 2])[:, :2].amin(1)
    speed = torch.where(cmd.flat[:, None], cmd.ground_speed, cmd.velocity)
    dv = v - a.side * speed[:, 0]
    dw = w - a.side * speed[:, 2]
    xy = dv.square() + (u - speed[:, 1]).square()
    tracking = (
        5 * torch.exp(-dv.square() / 0.04)
        + 3 * torch.exp(-dw.square() / 0.15)
        - 0.4 * (xy + dw.square()).clamp_max(5)
    )
    hold = (p > 1.22) & pair & free & (height > 0.38)
    progress = (p / 1.48).clamp(0, 1)
    joint_speed = d.joint_vel[:, a.legs].square().mean(1)
    balance = (x * x + y * y).clamp_max(12)
    upright = (
        5 * progress
        + 6 * torch.exp(-12 * (p - 1.5).square())
        + 3 * torch.exp(-60 * (height - 0.49).square())
        + 2 * (high / 0.55).clamp(0, 1)
        + 2 * (force[:, 2:].sum(1) / (1 + force.sum(1)))
        + 3 * (pair & free)
        + hold * (6 + tracking + 2 * torch.exp(-joint_speed * 4))
        - 0.10 * balance
        - 0.12 * joint_speed.clamp_max(12)
        - 6 * r.square()
    )
    quad = (
        5 * torch.exp(-10 * (p * p + r * r))
        + tracking
        + 2 * torch.exp(-60 * (height - 0.384).square())
    )
    landing = (
        5 * torch.exp(-3 * p * p)
        + 3 * (1.0 - p.abs() / 1.6)
        - 0.1 * balance
        - 3 * r.square()
    )
    return torch.where(
        cmd.flat, quad, torch.where(cmd.buf[:, 2] > 0.5, upright, landing)
    )


def make_stand(play=False):
    cfg = make_switch("double", play)
    cfg.scene.num_envs = 1 if play else 2048
    cfg.episode_length_s = 16.0
    cfg.actions = {"spin": DriveCfg(entity_name="robot")}
    cfg.commands = {
        "mode": StandCommandCfg(resampling_time_range=(3.0, 3.0), play=play)
    }
    cfg.observations = {
        "actor": Group(
            terms={"frame": Obs(func=frame)},
            history_length=HISTORY,
            flatten_history_dim=False,
        ),
        "critic": Group(terms={"state": Obs(func=privileged)}),
        "him_velocity": Group(terms={"velocity": Obs(func=velocity)}),
    }
    cfg.rewards = (
        {}
        if play
        else {
            "stand": Reward(func=score, weight=1.0),
            "smooth": Reward(func=mdp.action_rate_l2, weight=-0.025),
            "fall": Reward(func=mdp.is_terminated, weight=-65.0),
        }
    )
    cfg.terminations = {"unsafe": End(func=unsafe)}
    if not play:
        cfg.terminations["timeout"] = End(func=mdp.time_out, time_out=True)
    return cfg


def stand_runner():
    cfg = make_runner("s10_stand_him")
    for model in (cfg.actor, cfg.critic):
        model.hidden_dims = (256, 128, 96)
        model.obs_normalization = False
    cfg.actor.class_name = "src.tasks.stand.him:HIMActor"
    cfg.algorithm.class_name = "src.tasks.stand.him:HIMPPO"
    cfg.actor.distribution_cfg.update(init_std=0.024, std_range=(0.006, 0.04))
    cfg.algorithm.learning_rate = 0.0003
    cfg.algorithm.num_learning_epochs = 3
    cfg.num_steps_per_env = 24
    cfg.max_iterations = 1001
    cfg.save_interval = 50
    return cfg
