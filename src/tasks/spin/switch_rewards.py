"""Geometry and contact rewards for commands of arbitrary duration."""

import math

import torch
from mjlab.envs import mdp
from mjlab.managers.reward_manager import RewardTermCfg as Reward
from mjlab.managers.termination_manager import TerminationTermCfg as End
from src.tasks.common.robot import RADIUS, robot

from .config import make_spin, spin_runner
from .control import HIP_TO_WHEEL_Y, LINE, ik, smooth
from .flare import BEAT, FIRST, SHAPES, reference
from .mdp import collision, drive, gap, state, tyre_cost
from .switch import ModeCfg, SwitchCfg, loads, observe, wheel_positions


def unsafe(env):
    p, r, *_ = state(env)
    return (
        (p.abs() > 1.87)
        | (r.abs() > 0.85)
        | (gap(env) < 0.185)
        | (env.scene["robot"].data.root_link_pos_w[:, 2] < 0.17)
        | collision(env, "illegal")
        | collision(env, "self")
    )


def line_hint(q):
    # Reward lateral separation before asking the tyres to overlap along x.
    line = q.new_tensor(LINE).expand(len(q), -1, -1)
    ab = line[:, :, 1]
    depth = (0.258 - HIP_TO_WHEEL_Y * ab.sin()) / ab.cos()
    target = torch.stack(
        (
            ik(line[:, 0, 0] - 0.2277, depth[:, 0], 1, ab[:, 0]),
            ik(0.2277 - line[:, 1, 0], depth[:, 1], -1, ab[:, 1]),
        ),
        1,
    )
    return target.repeat_interleave(2, 1)


def upright_hint(pitch, single):
    # Match points along the lift by measured inclination. No desired duration.
    t = (pitch / 1.45 + 0.12).clamp(0, 1)
    angle = t * 1.45
    c, s = angle.cos(), angle.sin()
    x = -0.122 + 0.165 * smooth(t / 0.33)
    h = 0.258 + 0.178 * t
    front = ik(
        -0.1057 + 0.08 * smooth(t / 0.28) + 0.065 * t, 0.258 - 0.064 * t, 1, -0.12 * t
    )
    back = ik(x * c - h * s + 0.2277, x * s + h * c, -1, torch.zeros_like(t))
    q = torch.stack((front, front, back, back), 1)
    q[:, 2:] += (single * smooth((pitch - 0.60) / 0.65))[:, None, None] * q.new_tensor(
        [[0.23, 0.17, -0.17], [0, -0.15, 0.13]]
    )
    q[:, 3] += (single * smooth((pitch - 1.0) / 0.35))[:, None] * q.new_tensor(
        [-0.09, 1.29, -0.30]
    )
    return q


def flare_score(p, r, x, y, direction, q, force, z):
    # Find the reference angle from the observed tilt ellipse. The origin
    # selects the first pose. The cross product rewards forward progression.
    shape = SHAPES["demo"]
    sx, sy = p / shape.pitch, direction * r / shape.roll
    angle = torch.atan2(sx, sy).remainder(2 * math.pi)
    sample = FIRST + angle * (2 * BEAT / math.pi)
    _, _, _, ref, _, high, _ = reference(sample, direction)
    forward = -sy * y / shape.pitch - sx * direction * x / shape.roll
    sweep = (high * ((z / 0.32).clamp(0, 1) - (force > 3).float())).sum(1)
    return (
        3 * torch.exp(-3 * (torch.hypot(sx, sy) - 1).square())
        + 2 * forward.clamp(-1.0, 2.0)
        + sweep
        - 2 * (q - ref).abs().mean((1, 2))
    )


def proposal_score(a, hint):
    """Score the leg proposal before PD smoothing to give PPO immediate feedback.

    Convert the geometric hint to symmetric and differential coordinates for
    scoring only. Critic and actor never receive this tensor.
    """
    return proposal_reward(a.raw,a.neutral,a.scale,hint)


def proposal_reward(raw,neutral,scale,hint):
    offset = ((hint - neutral) / scale).reshape(-1, 2, 2, 3)
    left, right = offset.unbind(2)
    desired = torch.stack(((left + right) / 2, (left - right) / 1.1), 2)
    error = raw.reshape(-1, 2, 2, 4)[..., :3] - desired
    return 4.0 - (torch.sqrt(0.04 + error.square()) - 0.2).sum((1, 2, 3))


def centered_spin(env):
    """The four-wheel and upright phases share the same fixed world pivot."""
    a = drive(env)
    d = env.scene["robot"].data
    xy = d.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
    wheels = a.order(d.body_link_pos_w[:, a.centers, :2])
    pivot = wheels[:, 2:].mean(1) - env.scene.env_origins[:, :2]
    pitch, _, _, _, _, vx, vy, _ = state(env)
    balance = a.cmd[:, 2] * smooth((pitch - 0.65) / 0.6)
    drift = xy.norm(dim=1)
    common = a.order(a.wheel_target)[:, 2:].mean(1) * RADIUS
    return (1 - a.cmd[:, 0]) * (
        3 * torch.exp(-22 * drift.square())
        - 3 * drift.clamp_max(1.5)
        - 0.75 * torch.hypot(vx, vy).clamp_max(3)
        + balance * (2 * torch.exp(-28 * pivot.square().sum(1)) - common.abs())
    )


def double_measurements(env):
    """Base and lower hip heights (m), mean joint errors per end (rad)."""
    a = drive(env)
    d = env.scene["robot"].data
    floor = env.scene.env_origins[:, 2]
    height = d.root_link_pos_w[:, 2] - floor
    hip = a.order(d.body_link_pos_w[:, a.hips, 2])[:, 2:].amin(1) - floor
    q = a.mirror(d.joint_pos[:, a.legs].reshape(-1, 4, 3))
    q[:, :, 0] *= a.left
    target = upright_hint(torch.full_like(height, 1.45), torch.zeros_like(height))
    err = (q - target).abs()
    upper = err[:, :2].mean((1, 2))
    lower = err[:, 2:].mean((1, 2))
    return height, hip, upper, lower, target


def double_shape(env):
    """Reward measured posture, separately for each end and the lower hip."""
    a = drive(env)
    pitch = state(env)[0]
    height, hip, upper, lower, target = double_measurements(env)
    raised = smooth((pitch - 0.5) / 0.75)
    return (
        a.cmd[:, 2]
        * raised
        * (
            5 * torch.exp(-18 * upper.square())
            - 5 * upper
            + 4 * torch.exp(-12 * lower.square())
            - 4 * lower
            + 5 * torch.exp(-90 * (height - 0.517).square())
            - 28 * (0.26 - hip).relu()
            + 1.25 * proposal_score(a, target)
            + 12
        )
    )


def posture(env):
    a = drive(env)
    d = env.scene["robot"].data
    idle, four, double, single, flare = a.cmd[:, :5].unbind(1)
    p, r, w, x, y, v, u, _ = state(env)
    force = loads(env)
    z = a.order(d.body_link_pos_w[:, a.centers, 2]) - RADIUS
    q = a.mirror(d.joint_pos[:, a.legs].reshape(-1, 4, 3))
    contact = force > 3
    ground = contact.all(1).float() + (force.amin(1) / 20).clamp_max(1)
    level = torch.exp(-20 * (p.square() + r.square()))
    stand = (
        3 * level + ground + 4 * torch.exp(-6 * (q - a.neutral).square().mean((1, 2)))
    )

    # Signed abduction is mirrored on right legs in the original IK.
    reflected = q.clone()
    reflected[:, :, 0] *= a.left
    xy = wheel_positions(env)
    span = xy[:, :, 0].abs().amax(1)
    stagger = ((xy[:, :2, 1] - xy[:, 2:, 1]).abs().amin(1) / 0.13).clamp_max(1)
    line_pose = line_hint(q)
    line_error = (reflected - line_pose).abs()
    line = (
        ground
        + level
        + 2 * stagger
        + 3 * torch.exp(-16 * span)
        - 18 * span
        - 4 * line_error.mean((1, 2))
        - 4 * line_error[:, :, 0].mean(1)
        + 2 * (span < 0.05) * ground
    )

    # Delay the reward for longitudinal overlap until the tyres are staggered.
    # This condition depends on measured geometry and can reverse at any step.
    narrow = smooth((stagger - 0.35) / 0.55)
    line_goal = torch.lerp(a.neutral, line_pose, narrow[:, None, None])
    line_goal[:, :, 0] = line_pose[:, :, 0]
    proposal = four * proposal_score(a, line_goal)
    skill = env.command_manager.get_term("mode").cfg.skill
    if skill == "flare":
        advanced = flare * flare_score(p, r, x, y, a.rate.sign(), q, force, z)
    else:
        target = upright_hint(p, single)
        raised = (p / 1.43).clamp(0, 1)
        lean = r + 0.205 * single * raised
        upright = (
            7 * raised
            + 4 * torch.exp(-9 * (p - 1.45).square())
            - 2 * (p - 1.45).abs()
            + torch.exp(-26 * lean.square())
            - 3 * (reflected - target).abs().mean((1, 2))
            + (z[:, :2].amin(1) / 0.45).clamp(0, 1) * 2
        )
        if skill == "double":
            pair = contact[:, 2:].all(1) & ~contact[:, :2].any(1)
            advanced = double * (upright + 3 * pair * raised)
        else:
            solo = (force[:, 2] > 45) & (force[:, [0, 1, 3]].sum(1) < 1)
            advanced = single * (
                upright + (5 * solo + 2 * (z[:, 3] / 0.08).clamp(0, 1)) * raised
            )
    return (
        5
        + 0.55 * proposal
        + idle * stand
        + four * line
        + advanced
        + 2 * torch.exp(-0.4 * (w - a.rate).square())
        - 0.24 * (w - a.rate).abs()
        + torch.exp(-4 * (v.square() + u.square()))
        - 0.06 * (x.square() + y.square())
        - 0.00008 * (force - 185).relu().square().sum(1)
    )


def make_switch(skill, play=False):
    cfg = make_spin(False, play)
    cfg.scene.entities["robot"].init_state = robot(play=True).init_state
    cfg.commands = {
        "mode": ModeCfg(
            skill=skill, randomize=not play, resampling_time_range=(0.8, 3.6)
        )
    }
    cfg.actions = {"spin": SwitchCfg(entity_name="robot")}
    for group in cfg.observations.values():
        group.terms["state"].func = observe
    cfg.terminations = {"unsafe": End(func=unsafe)}
    if not play:
        cfg.terminations["timeout"] = End(func=mdp.time_out, time_out=True)
    cfg.rewards = (
        {}
        if play
        else {
            "posture": Reward(func=posture, weight=1.0),
            "tyres": Reward(func=tyre_cost, weight=-0.65),
            "smooth": Reward(func=mdp.action_rate_l2, weight=-0.05),
            "fall": Reward(func=mdp.is_terminated, weight=-40.0),
        }
    )
    if skill == "double" and not play:
        cfg.rewards["center"] = Reward(func=centered_spin, weight=1.0)
        cfg.rewards["double_shape"] = Reward(func=double_shape, weight=1.0)
    return cfg


def switch_runner(skill):
    cfg = spin_runner(False)
    cfg.experiment_name = f"s10_spin_switch_{skill}"
    if skill == "double":
        cfg.algorithm.class_name = "src.tasks.spin.double_ppo:DoublePPO"
    for model in (cfg.actor, cfg.critic):
        model.hidden_dims = (256, 128, 96)
    cfg.actor.distribution_cfg.update(init_std=0.24)
    return cfg
