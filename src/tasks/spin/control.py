"""Vectorized S10 spin references and joint torque control for mjlab."""

from dataclasses import dataclass
import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.utils.lab_api.math import quat_mul
from src.tasks.common.robot import WHEELS, JOINTS

STEPS = 952  # 11.424 s of 12 ms policy steps: head-first spin, then tail-first spin.
SWAP = 448
WHEEL_FEEDFORWARD = 0.155  # differential wheel command per rad/s of yaw rate
WHEEL_Y = 0.181
HIP_Y, HIP_TO_WHEEL_Y = 0.0574, 0.123791
# Quad-spin stance with all wheel axles near the body y axis, so the yaw spin
# rolls almost without side slip. Per body pair (front, rear): wheel distance
# from the base centre along x and adduction (negative splays outwards). The
# front pair splays out to y 0.243 m, the rear pair tucks in to y 0.095 m; 26 mm
# remain between legs and to the ground.
LINE = ((0.02, -0.225), (0.02, 0.35))


def smooth(x):
    x = x.clamp(0, 1)
    return x.square() * (3 - 2 * x)


def schedule(t):
    return smooth((t - 1.45) / 1.16) - smooth((t - 3.85) / 1.16), smooth(
        t / 1.05
    ) - smooth((t - 5.65) / 1.05)


def ik(x, z, sign, ab):
    knee = sign * 2 * torch.acos((torch.hypot(x, z) / 0.36).clamp_max(0.999))
    return torch.stack((ab, torch.atan2(x, z) - 0.5 * knee, knee), 1)


@dataclass(kw_only=True)
class SpinCfg(ActionTermCfg):
    single: bool

    def build(self, env):
        return Spin(self, env)


class Spin(ActionTerm):
    action_dim = 16

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.centers = self._entity.find_bodies(WHEELS, preserve_order=True)[0]
        self.legs = self._entity.find_joints(JOINTS, preserve_order=True)[0]
        self.wheels = self._entity.find_joints(
            [w + "_joint" for w in WHEELS], preserve_order=True
        )[0]
        self.raw = torch.zeros(self.num_envs, 16, device=self.device)
        self.last = torch.zeros_like(self.raw)
        self.tick = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.speed = env.command_manager.get_command("spin_rate")[:, 0]
        self.left = self.raw.new_tensor([1, -1, 1, -1])
        self.scale = self.raw.new_tensor([0.105, 0.145, 0.145])
        self.shift = self.raw.new_tensor([[0.23, 0.17, -0.17], [0, -0.15, 0.13]])
        self.fold = self.raw.new_tensor([-0.09, 1.29, -0.30])
        self.update_reference()

    @property
    def raw_action(self):
        return self.raw

    def reset(self, env_ids=None):
        self.raw[env_ids] = 0
        self.last[env_ids] = 0
        self.tick[env_ids] = 0
        self.update_reference()

    @property
    def rate(self):
        return self.envelope * self.speed * self.side

    def update_reference(self):
        # Independent clocks keep the initial random episode lengths of RSL-RL
        # from jumping into an upright pose at rest.
        back = self.tick >= SWAP
        self.side = torch.where(back, -1.0, 1.0)
        t = self.tick * self._env.step_dt - back.float() * 4.276
        self.t = t
        self.p, self.envelope = schedule(t)
        self.pitch = 1.45 * self.p
        self.height = 0.339 + 0.178 * self.p
        self.transfer = (
            smooth((t - 1.94) / 0.53) - smooth((t - 4.03) / 0.53)
            if self.cfg.single
            else torch.zeros_like(t)
        )
        self.lift = (
            smooth((t - 2.29) / 0.35) - smooth((t - 3.86) / 0.35)
            if self.cfg.single
            else torch.zeros_like(t)
        )
        self.lean = -0.205 * self.transfer
        # Quad spin before the pitch-up and from the end of the pitch-down
        # through the swap, so the stance is continuous when the roles exchange.
        # It starts from the default pose, which is also the deployment idle pose.
        # The narrow stance cannot hold pitch at rest, where the residuals fade
        # out, so it follows the spin envelope.
        self.line = (
            smooth(t / 0.5) * (1 - smooth((t - 1.1) / 0.35))
            + smooth((t - 5.01) / 0.36)
        ) * smooth(self.envelope / 0.7)
        line = self.raw.new_tensor(LINE)
        line = torch.where((self.side > 0)[:, None, None], line, line.flip(0))
        # Splay sideways before moving along x: a direct blend passes the
        # inner tyres through the outer calves.
        ab = smooth(self.line / 0.5)[:, None] * line[:, :, 1]
        depth = (0.258 - HIP_TO_WHEEL_Y * ab.sin()) / ab.cos()
        role = torch.stack(
            (
                smooth((self.line - 0.4) / 0.6)[:, None] * (line[:, :, 0] - 0.122),
                ab,
                depth - 0.258,
            ),
            2,
        )
        self.reach = HIP_Y + HIP_TO_WHEEL_Y * ab.cos() - depth * ab.sin()
        p = self.p
        x = -0.122 + 0.165 * smooth(p / 0.33) - role[:, 1, 0]
        h = self.height - 0.081 + role[:, 1, 2]
        self.height = self.height + 0.006 * self.transfer
        c, s = self.pitch.cos(), self.pitch.sin()
        front = ik(
            -0.1057 + 0.08 * smooth(p / 0.28) + 0.065 * p + role[:, 0, 0],
            0.258 - 0.064 * p + role[:, 0, 2],
            1,
            -0.12 * p + role[:, 0, 1],
        )
        rear = ik(x * c - h * s + 0.2277, x * s + h * c, -1, role[:, 1, 1])
        self.ref = torch.stack((front, front, rear, rear), 1)
        self.ref[:, 2:] += self.transfer[:, None, None] * self.shift
        self.ref[:, 3] += self.lift[:, None] * self.fold
        self.sign = torch.stack(
            (
                self.left.expand_as(self.ref[:, :, 0]),
                self.side[:, None].expand(-1, 4),
                self.side[:, None].expand(-1, 4),
            ),
            2,
        )

    def start(self, env_ids, rest=0.2):
        """Reference state initialization at a random point of the sequence."""
        n = len(env_ids)
        rand = lambda: 2 * torch.rand(n, device=self.device) - 1
        tick = torch.randint(0, STEPS - 12, (n,), device=self.device)
        self.tick[env_ids] = torch.where(torch.rand(n, device=self.device) < rest, 0, tick)
        self.last[env_ids] = 0
        self.update_reference()
        side, rate = self.side[env_ids], self.rate[env_ids]
        half = 0.5 * side * (self.pitch[env_ids] + 0.07 * rand())
        zero = torch.zeros_like(half)
        quat = torch.stack((half.cos(), zero, -half.sin(), zero), 1)
        lean = 0.5 * self.lean[env_ids]
        quat = quat_mul(torch.stack((lean.cos(), lean.sin(), zero, zero), 1), quat)
        pos = self._env.scene.env_origins[env_ids].clone()
        pos[:, 2] += self.height[env_ids] + 0.003
        vel = torch.stack(
            (0.024 * side * rate, zero, zero, zero, 0.2 * rand(), side * rate), 1
        )
        self._entity.write_root_state_to_sim(torch.cat((pos, quat, vel), 1), env_ids)
        legs = self.order(self.ref * self.sign).flatten(1)[env_ids]
        legs = legs + 0.012 * (2 * torch.rand_like(legs) - 1)
        self._entity.write_joint_state_to_sim(
            legs, torch.zeros_like(legs), self.legs, env_ids
        )
        reach = self.reach.repeat_interleave(2, 1)
        spin = self.order(
            (self.side * self.rate)[:, None] * self.left * reach / 0.081
        )[env_ids]
        self._entity.write_joint_state_to_sim(
            self._entity.data.default_joint_pos[env_ids][:, self.wheels],
            spin,
            self.wheels,
            env_ids,
        )

    def order(self, x):
        # Exchanging front and rear is its own inverse.
        return torch.where(
            (self.side < 0).view(-1, *([1] * (x.ndim - 1))), x.roll(2, 1), x
        )

    def process_actions(self, actions):
        self.raw.copy_(actions)
        a = (0.8 * actions.clamp(-2.5, 2.5) + 0.2 * self.last) * (
            self.rate.abs() / 1.6
        ).clamp_max(1)[:, None]
        a = a.reshape(-1, 4, 4)
        a[:, :, :3] *= (0.46 + 0.54 * smooth(self.p / 0.20))[:, None, None]
        self.last.copy_(a.flatten(1))
        self.leg_target = self.order(
            (self.ref + self.scale * a[:, :, :3]) * self.sign
        ).flatten(1)
        wheel = a[:, :, 3]
        diff = wheel[:, 1::2] + WHEEL_FEEDFORWARD * self.rate[:, None] * (
            self.reach / WHEEL_Y
        )
        self.wheel_target = self.order(
            18
            * self.side[:, None]
            * (
                wheel[:, ::2].repeat_interleave(2, 1)
                + self.left * diff.repeat_interleave(2, 1)
            )
        )
        self.tick += 1
        self.last.masked_fill_((self.tick == SWAP)[:, None], 0)
        self.update_reference()

    def apply_actions(self):
        d = self._entity.data
        tau = (
            220 * (self.leg_target - d.joint_pos[:, self.legs])
            - 4.5 * d.joint_vel[:, self.legs]
        )
        self._entity.set_joint_effort_target(tau.clamp(-50, 50), joint_ids=self.legs)
        wheel = 0.5 * (self.wheel_target - d.joint_vel[:, self.wheels])
        self._entity.set_joint_effort_target(
            wheel.clamp(-14, 14), joint_ids=self.wheels
        )
