"""Continuous Thomas flare on S10. All times are seconds in a single episode."""

import math
from dataclasses import dataclass
import torch
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.utils.lab_api.math import quat_mul
from .control import Spin, SpinCfg, smooth, ik
from .config import make_spin, spin_runner
from .mdp import drive, state, drift, gap, collision, tyre_cost

DT = 0.012
STEPS = 560
BEAT = 0.72
FIRST = 1.44
PEAKS = tuple(round((FIRST + i * BEAT) / DT) for i in range(6))


@dataclass(frozen=True)
class Shape:
    pitch: float
    roll: float
    onset: float
    ramp: float
    crouch: float
    push: float
    sweep: float
    leg_depth: float
    shift: float
    splay: float
    residual: float
    differential: float
    pulse: float = 0.0
    duration: float = 0.2
    reach: float = 0.0
    reach_time: float = 0.15
    spread: float = 0.0


# Distances in metres, angles in radians, time constants in seconds.
SHAPES = {
    "demo": Shape(
        0.44626,
        0.29365,
        0.7181,
        1 - 0.7181,
        0.258 - 0.20012,
        0.09757,
        0.21396,
        0.22081,
        -0.23202,
        0.26727,
        0.31981,
        0.27198,
        0.19317,
        0.21512,
    ),
    "extended": Shape(
        0.46624,
        0.32282,
        0.70537,
        1 - 0.70537,
        0.258 - 0.2008,
        0.104,
        0.21715,
        0.22089,
        -0.23203,
        0.27337,
        0.27506,
        0.28616,
        0.19887,
        0.21525,
        0.18711,
        0.15462,
        0.14104,
    ),
    "initial": Shape(
        0.56, 0.48, 0.62, 0.40, 0.066, 0.092, 0.314, 0.073, -0.145, 0.414, 0.92, 0.211
    ),
}


def reference(t, direction, shape=SHAPES["demo"]):
    """Raised left, front, right, rear, left, front. Reverse mirrors the sides."""
    phase = (t - FIRST) * math.pi / (2 * BEAT)
    active = smooth((t - 0.65) / 0.79) - smooth((t - FIRST - 5 * BEAT) / 0.88)
    yaw = smooth(t / 0.95) - smooth((t - 5.66) / 0.79)
    sx = phase.sin() * active
    sy = phase.cos() * active * direction
    pitch = shape.pitch * sx
    roll = shape.roll * sy
    front = t.new_tensor([1, -1]).repeat_interleave(2)
    left = t.new_tensor([1, -1, 1, -1])
    raised = sx[:, None] * front + sy[:, None] * left
    high = smooth((raised - shape.onset) / shape.ramp)
    # Push off before folding a limb. Bring the loaded pair underneath
    # the centre of mass before reaching out with the unloading pair.
    x = front * (-0.1057 + shape.sweep * high)
    z = (
        0.258 - shape.crouch * active[:, None] + shape.push * raised.clamp(-0.5, 0.9)
    ) * (1 - high) + shape.leg_depth * high
    hip = shape.shift * sy[:, None] * (1 - high) - shape.splay * left * high
    # Extra wheel clearance during transfer, before the next pair descends.
    pulse = torch.exp(
        -(((t[:, None] - t.new_tensor(PEAKS) * DT) / shape.duration) ** 2)
    ).sum(1)
    z = z - shape.pulse * high * pulse[:, None]
    if shape.reach:
        reach = torch.exp(
            -(((t[:, None] - t.new_tensor(PEAKS) * DT) / shape.reach_time) ** 2)
        ).sum(1)
        x = x + shape.reach * front * high * reach[:, None]
        hip = hip - shape.spread * left * high * reach[:, None]
    q = ik(x, z, front, hip).transpose(1, 2)
    # Lowest wheel determines the nominal root height at a reference reset.
    y = left * 0.0574 + left * 0.123791 * hip.cos() - z * hip.sin()
    down = z * hip.cos() + left * 0.123791 * hip.sin()
    depth = (
        -(front * 0.2277 + x) * pitch.sin()[:, None] * roll.cos()[:, None]
        - y * roll.sin()[:, None]
        + down * (pitch.cos() * roll.cos())[:, None]
    )
    height = depth.amax(1) + 0.081
    return pitch, roll, yaw, q, height, high, active


@dataclass(kw_only=True)
class FlareCfg(SpinCfg):
    profile: str = "demo"

    def build(self, env):
        return Flare(self, env)


class Flare(Spin):
    def update_reference(self):
        if not hasattr(self, "tables"):
            self.shape = SHAPES[self.cfg.profile]
            t = torch.arange(STEPS + 32, device=self.device) * DT
            self.tables = [
                torch.cat(pair)
                for pair in zip(
                    reference(t, 1, self.shape), reference(t, -1, self.shape)
                )
            ]

        self.side = torch.ones_like(self.speed)
        self.t = self.tick * DT
        self.index = self.tick + (self.speed < 0).long() * (STEPS + 32)
        (
            self.pitch,
            self.lean,
            self.envelope,
            self.ref,
            self.height,
            self.high,
            self.p,
        ) = [x[self.index] for x in self.tables]

    def start(self, env_ids, rest=0.35):
        if self.cfg.profile == "initial":
            rest = 0.15
        n = len(env_ids)
        tick = torch.randint(STEPS - 15, (n,), device=self.device)
        self.tick[env_ids] = torch.where(
            torch.rand(n, device=self.device) < rest, 0, tick
        )
        self.update_reference()
        p = 0.5 * self.pitch[env_ids]
        r = 0.5 * self.lean[env_ids]
        zero = torch.zeros_like(p)
        quat = quat_mul(
            torch.stack((r.cos(), r.sin(), zero, zero), 1),
            torch.stack((p.cos(), zero, -p.sin(), zero), 1),
        )
        pos = self._env.scene.env_origins[env_ids].clone()
        pos[:, 2] += self.height[env_ids] + 0.004
        vel = torch.stack((zero, zero, zero, zero, zero, self.rate[env_ids]), 1)
        self._entity.write_root_state_to_sim(torch.cat((pos, quat, vel), 1), env_ids)
        legs = self.ref[env_ids].flatten(1)
        self._entity.write_joint_state_to_sim(
            legs, torch.zeros_like(legs), self.legs, env_ids
        )
        self._entity.write_joint_state_to_sim(
            torch.zeros_like(self.high[env_ids]),
            self.rate[env_ids, None] * self.left * 2.23,
            self.wheels,
            env_ids,
        )

    def process_actions(self, actions):
        self.raw.copy_(actions)
        u = (0.75 * actions.clamp(-2.5, 2.5) + 0.25 * self.last) * self.envelope[
            :, None
        ].mul(4).clamp_max(1)
        self.last.copy_(u)
        self.leg_target = (
            self.ref + u[:, :12].reshape(-1, 4, 3) * self.scale * self.shape.residual
        ).flatten(1)
        self.wheel_target = 18 * (
            self.left * self.rate[:, None] * self.shape.differential + u[:, 12:]
        )
        self.tick += 1
        self.update_reference()


def observe(env):
    a = drive(env)
    d = env.scene["robot"].data
    p, r, w, x, y, v, u, z = state(env)
    ahead = a.index + 13
    base = torch.stack(
        (
            a.pitch,
            a.lean,
            a.rate * 0.2,
            a.tables[0][ahead],
            a.tables[1][ahead],
            a.tables[2][ahead] * a.speed * 0.2,
            (p - a.pitch) * 3,
            (r - a.lean) * 3,
            (w - a.rate) * 0.4,
            x * 0.4,
            y * 0.4,
            v,
            u,
            z,
            8 * (d.root_link_pos_w[:, 2] - a.height),
        ),
        1,
    )
    return torch.cat(
        (
            base,
            (d.joint_pos[:, a.legs] - a.ref.flatten(1)) * 5,
            d.joint_vel * 0.06,
            (d.body_link_pos_w[:, a.centers, 2] - 0.081) * 3,
            a.last,
        ),
        1,
    ).clamp(-6, 6)


def tracking(env):
    a = drive(env)
    p, r, w, x, y, v, u, z = state(env)
    tilt = (p - a.pitch).square() + (r - a.lean).square()
    return (
        4 * torch.exp(-7 * tilt)
        - 2 * tilt
        + 3 * torch.exp(-0.38 * (w - a.rate) ** 2)
        - 0.11 * (w - a.rate).abs()
        + 1.3 * torch.exp(-5 * drift(env) ** 2)
        + 0.9 * torch.exp(-3 * (v * v + u * u))
    )


def sweep(env):
    a = drive(env)
    f = env.scene["ground"].data.force_history[:, :, :, 2].abs().mean(2)
    h = env.scene["robot"].data.body_link_pos_w[:, a.centers, 2] - 0.081
    good = ((f > 4) & (a.high < 0.1)).float()
    return (
        0.55 * good + a.high * ((h / 0.44).clamp(0, 1) - 0.8 * (f > 2).float())
    ).sum(1) - 0.00008 * (f - 175).relu().square().sum(1)


def unsafe(env):
    a = drive(env)
    p, r, *_ = state(env)
    return (
        ((p - a.pitch).abs() > 0.83)
        | ((r - a.lean).abs() > 0.79)
        | (gap(env) < 0.185)
        | (drift(env) > 1.25)
        | (env.scene["robot"].data.root_link_pos_w[:, 2] < 0.17)
        | collision(env, "illegal")
        | collision(env, "self")
    )


def end(env):
    return drive(env).tick >= STEPS


def make_flare(play=False):
    cfg = make_spin(False, play)
    cfg.episode_length_s = STEPS * DT
    cfg.actions["spin"] = FlareCfg(entity_name="robot", single=False)
    cfg.commands["spin_rate"].speed = 4.2
    cfg.commands["spin_rate"].randomize = False
    for group in cfg.observations.values():
        group.terms["state"].func = observe
    cfg.terminations["timeout"].func = end
    cfg.terminations["unsafe"].func = unsafe
    cfg.rewards["tracking"] = RewardTermCfg(func=tracking, weight=1.0)
    cfg.rewards["support"] = RewardTermCfg(func=sweep, weight=1.0)
    cfg.rewards["tyres"] = RewardTermCfg(func=tyre_cost, weight=-0.20)
    return cfg


def flare_runner():
    cfg = spin_runner(False)
    cfg.experiment_name = "s10_flare"
    cfg.actor.distribution_cfg.update(init_std=0.18)
    cfg.save_interval = 20
    return cfg
