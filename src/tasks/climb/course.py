"""Per-world M20 ledge course. The route is world +X, even when backing up."""
from dataclasses import dataclass
from math import pi

import torch

from src.tasks.common.commands import Twist, TwistCfg
from src.tasks.common.robot import PLATFORMS

APPROACH, UP_FIRST, UP_LAST, TOP, DOWN_FIRST, DOWN_LAST, LANDED = range(7)
LENGTH = 3.0
HALF_WIDTH = 2.0
RADIUS = PLATFORMS["M20"].radius
LEVELS = 40
MAX_HEIGHT = 1.5
EXTRA_OBS = 6


@dataclass(kw_only=True)
class CourseCfg(TwistCfg):
    flat_fraction: float = .30
    speed_range: tuple[float, float] = (.45, 1.15)
    insertion: float = .10
    start_level: int = 0
    curriculum: bool = True
    reverse_first: bool = False

    def build(self, env):
        return Course(self, env)


def advance_level(level, streak, random_mode, success):
    """A signed run length. Once the top level has been attempted, sample all levels."""
    streak = torch.where(success, streak.clamp_min(0) + 1, streak.clamp_max(0) - 1)
    up, down = streak >= 2, streak <= -3
    random_mode = random_mode | (level == LEVELS - 1)
    level = (level + up.long() - down.long()).clamp(0, LEVELS - 1)
    level = torch.where(random_mode, torch.randint_like(level, LEVELS), level)
    return level, torch.where(up | down | random_mode, 0, streak), random_mode


class Course(Twist):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not 0 <= cfg.start_level < LEVELS:
            raise ValueError("start_level must be in 0..39")
        ids = torch.arange(self.num_envs, device=self.device)
        n_flat = round(self.num_envs * cfg.flat_fraction)
        self.climb = ids >= n_flat
        self.reverse = self.climb & (((ids - n_flat) % 2 == 1) ^ cfg.reverse_first)
        self.yaw = self.reverse.float() * pi
        self.sign = 1. - 2. * self.reverse.float()
        # Gather wheels in travel order: leading left/right, trailing left/right.
        self.order = (torch.arange(4, device=self.device)[None] + self.reverse[:, None]*2) % 4
        self.level = torch.full_like(ids, cfg.start_level)
        self.streak = torch.zeros_like(ids)
        self.random_mode = torch.zeros_like(self.climb)
        self.rear_paid = torch.zeros_like(self.climb)
        self.stage = torch.zeros_like(ids)
        self.age = torch.zeros_like(ids)
        self.stable = torch.zeros_like(ids)
        self.ticks = torch.zeros_like(ids)
        self.edge = torch.zeros_like(self.time_left)
        self.height = torch.zeros_like(self.time_left)
        self.pulses = torch.zeros(self.num_envs, 4, device=self.device, dtype=torch.bool)
        self.peak = torch.zeros_like(self.time_left)
        self.progress = torch.zeros_like(self.time_left)
        self.flag_ids = ids.new_tensor([UP_FIRST, UP_LAST, DOWN_FIRST, DOWN_LAST])
        self._last_step = -1

    @property
    def flags(self):
        return self.stage[:, None] == self.flag_ids

    @property
    def active(self):
        return ((self.stage == UP_FIRST) | (self.stage == UP_LAST) |
                (self.stage == DOWN_FIRST) | (self.stage == DOWN_LAST))

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        # Positive scalar speed only. Resolve into the body frame for the flat policy.
        speed = torch.empty(len(env_ids), device=self.device).uniform_(*self.cfg.speed_range)
        route = torch.zeros_like(self.buf[env_ids])
        route[:, 0] = speed * self.sign[env_ids]
        self.buf[env_ids] = torch.where(self.climb[env_ids, None], route, self.buf[env_ids])

    def create_gui(self, *args, **kwargs):
        # Do not let the inherited free-twist sliders overwrite the route.
        pass

    def reset(self, env_ids):
        ids = env_ids
        # Exclude initialization, manual resets and partial episodes on resume.
        terminations = self._env.termination_manager
        done = terminations.dones[ids] & ~terminations.get_term("invalid_physics")[ids]
        valid = self.climb[ids] & done & (self.ticks[ids] > 0)
        finished = ids[valid]
        success = self.stage[finished] >= TOP
        if self.cfg.curriculum:
            self.level[finished], self.streak[finished], self.random_mode[finished] = advance_level(
                self.level[finished], self.streak[finished], self.random_mode[finished], success)
        metrics = super().reset(ids)
        if len(finished):
            metrics["ascent_success"] = success.float().mean().item()
            metrics["descent_success"] = (self.stage[finished] == LANDED).float().mean().item()
            metrics["level"] = self.level[finished].float().mean().item()
        for buf in (self.stage, self.age, self.stable, self.ticks, self.rear_paid, self.pulses, self.peak, self.progress):
            buf[ids] = 0
        self.height[ids] = self.level[ids] * (MAX_HEIGHT / (LEVELS-1)) * self.climb[ids]
        self.edge[ids] = torch.empty_like(self.height[ids]).uniform_(1.3, 1.8)
        self.place(ids)
        return metrics

    def place(self, ids):
        origin = self._env.scene.env_origins[ids]
        pose = self.buf.new_zeros(len(ids), 7)
        pose[:, :3] = origin
        pose[:, 0] += self.edge[ids] + LENGTH/2
        # Level zero is a flush crossing. Bury the box to avoid coplanar contacts.
        h = self.height[ids]
        pose[:, 2] += torch.where(h > 0, h, -1.) - MAX_HEIGHT/2
        pose[:, 3] = 1.
        self._env.scene["platform"].write_mocap_pose_to_sim(pose, env_ids=ids)
        robot = self._env.scene["robot"]
        root = robot.data.default_root_state[ids, :7].clone()
        root[:, :3] += origin
        root[:, 3] = (~self.reverse[ids]).float()
        root[:, 6] = self.reverse[ids].float()
        robot.data.write_root_pose(root, env_ids=ids)

    def advance(self, x, y, z, deck, ground, hit, upright):
        """One transition per physics-control tick. Wheel tensors are in travel order."""
        old = self.stage
        h = self.height[:, None]
        inside = y.abs() < HALF_WIDTH - .03
        over = inside & (x >= self.cfg.insertion) & (x < LENGTH)
        flat = h == 0
        top_contact = torch.where(flat, ground, deck) & over & (z >= h + RADIUS - .03)
        landed = inside & (x >= LENGTH + self.cfg.insertion) & ground & (z < RADIUS + .035)
        # At zero height use a virtual edge, otherwise require real box contact.
        touch = hit | (flat[:, 0] & (x[:, :2].amax(1) >= 0) & ground[:, :2].any(1))
        enter = self.climb & (old == APPROACH) & touch
        first = (old == UP_FIRST) & (over[:, :2] & (z[:, :2] > h)).all(1)
        # Require both trailing wheels to have actually left the lower floor.
        raised = flat | ((z[:, 2:] > h.clamp_min(RADIUS + .01)) & ~ground[:, 2:])
        last = (old == UP_LAST) & raised.all(1) & (x[:, 2:] >= -.12).all(1)
        last &= top_contact[:, :2].all(1) & ~self.rear_paid
        self.rear_paid |= last
        supported = top_contact.all(1) & upright & self.rear_paid & (old == UP_LAST)
        self.stable = torch.where(supported, self.stable + 1, 0)
        on_top = self.stable >= 5
        depart = (old == TOP) & (x[:, :2].amax(1) >= LENGTH - .13)
        down1 = (old == DOWN_FIRST) & landed[:, :2].all(1)
        down2 = (old == DOWN_LAST) & landed.all(1) & upright
        self.pulses = torch.stack((first, last, down1, down2), dim=1)
        self.stage = old + (enter | first | on_top | depart | down1 | down2).long()
        self.age = torch.where(self.stage != old, 0, self.age + 1)
        self.ticks += 1
        # Pay for new lift / controlled lowering only, never for holding a pose.
        lead = ((old == UP_FIRST) | (old == DOWN_FIRST))[:, None]
        pair_z = torch.where(lead, z[:, :2], z[:, 2:])
        pair_x = torch.where(lead, x[:, :2], x[:, 2:])
        up = (pair_z - RADIUS) / h.clamp_min(.04)
        down = (h + RADIUS - pair_z) / h.clamp_min(.04) * (pair_x > LENGTH)
        reach = torch.where((old < TOP)[:, None], up, down).clamp(0, 1).mean(1)
        peak = torch.maximum(self.peak, reach)
        self.progress = (peak - self.peak) * (self.stage == old) * self.active * (self.height > 0)
        self.peak = torch.where((self.stage == old) & self.active, peak, 0.)

    def update_course(self):
        env = self._env
        if self._last_step == env.common_step_counter:
            return
        self._last_step = env.common_step_counter
        data = env.scene["robot"].data
        drive = env.action_manager.get_term("drive")
        wheels = data.body_link_pos_w[:, drive.centers] - env.scene.env_origins[:, None]
        x, y, z = (v.gather(1, self.order) for v in wheels.unbind(2))
        deck = (env.scene["deck"].data.found > 0).gather(1, self.order)
        ground = (env.scene["ground"].data.found > 0).gather(1, self.order)
        hit = (env.scene["hit"].data.found > 0).any(1) | deck.any(1)
        self.advance(x - self.edge[:, None], y, z, deck, ground, hit,
                     data.projected_gravity_b[:, 2] < -.85)
