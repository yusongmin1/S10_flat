import torch
from mjlab.utils.lab_api.math import matrix_from_quat
from .control import STEPS, schedule


def drive(env):
    return env.action_manager.get_term("spin")


def sequence_end(env):
    return drive(env).tick >= STEPS


def state(env):
    a = drive(env)
    d = env.scene["robot"].data
    R = matrix_from_quat(d.root_link_quat_w)
    c, s = R[:, 1, 1], -R[:, 0, 1]
    n = torch.hypot(c, s).clamp_min(1e-7)
    c, s = c / n, s / n
    pitch = a.side * torch.atan2(R[:, 2, 0], R[:, 2, 2])
    roll = R[:, 2, 1].clamp(-1, 1).asin()
    x, y, z = d.root_link_lin_vel_w.unbind(1)
    u, v, w = d.root_link_ang_vel_w.unbind(1)
    return (
        pitch,
        roll,
        a.side * w,
        c * u + s * v,
        a.side * (c * v - s * u),
        a.side * (c * x + s * y),
        c * y - s * x,
        z,
    )


def observe(env):
    a = drive(env)
    d = env.scene["robot"].data
    pitch, roll, wz, wx, wy, vx, vy, vz = state(env)
    p1, r1 = schedule(a.t + 0.16)
    base = torch.stack(
        (
            a.p,
            (p1 - a.p) * 5,
            a.rate * 0.2,
            r1 * a.speed * a.side * 0.2,
            (pitch - a.pitch) * 4,
            (roll - a.lean) * 6,
            (wz - a.rate) * 0.4,
            wx * 0.5,
            wy * 0.5,
            vx,
            vy,
            vz,
            (d.root_link_pos_w[:, 2] - a.height) * 10,
        ),
        1,
    )
    q = a.order(d.joint_pos[:, a.legs].reshape(-1, 4, 3)) * a.sign
    v = a.order(d.joint_vel[:, a.legs].reshape(-1, 4, 3)) * a.sign
    wheels = a.order(d.joint_vel[:, a.wheels]) * a.side[:, None]
    joints = torch.cat((10 * (q - a.ref), 0.15 * v, 0.05 * wheels[:, :, None]), 2)
    z = a.order(d.body_link_pos_w[:, a.centers, 2])
    return torch.cat((base, joints.flatten(1), 4 * (z - 0.081), a.last), 1).clamp(-5, 5)


def gap(env):
    # Same-side tyres may pass closer along x when they are apart laterally.
    d = env.scene["robot"].data
    xyz = d.body_link_pos_w[:, drive(env).centers]
    rel = torch.einsum(
        "nji,nkj->nki", matrix_from_quat(d.root_link_quat_w), xyz[:, :2] - xyz[:, 2:]
    )
    return (rel[..., 0].abs() + 2 * rel[..., 1].abs()).amin(1)


def drift(env):
    return (
        env.scene["robot"].data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
    ).norm(dim=1)


def collision(env, key):
    sensor = env.scene[key].data
    return (sensor.found > 0).any(1) | (sensor.force_history.abs().amax((1, 2, 3)) > 0)


def fail(env):
    a = drive(env)
    p, r, *_ = state(env)
    return (
        ((p - a.pitch).abs() > 0.72)
        | (r.abs() > 0.62)
        | (gap(env) < 0.185)
        | (drift(env) > 1.25)
        | (env.scene["robot"].data.root_link_pos_w[:, 2] < 0.17)
        | collision(env, "illegal")
        | collision(env, "self")
    )


def tracking(env):
    a = drive(env)
    p, r, w, x, y, v, u, _ = state(env)
    return (
        2.2 * torch.exp(-13 * (p - a.pitch) ** 2)
        + 2.5 * torch.exp(-0.32 * (w - a.rate) ** 2)
        - 0.32 * (w - a.rate).abs()
        + 1.4 * torch.exp(-36 * (r - a.lean) ** 2)
        + 1.4 * torch.exp(-5 * v * v - 6 * u * u)
        + 0.8 * torch.exp(-8 * drift(env) ** 2)
        - 0.3 * x * x
    )


def support(env):
    a = drive(env)
    force = a.order(env.scene["ground"].data.force_history.mean(2)[:, :, 2].abs())
    level = a.p < 0.015
    expected = torch.stack(
        (level, level, torch.ones_like(level), level | (a.lift < 0.5)), 1
    )
    score = 0.6 * ((force > 3) == expected).float().sum(1) + level * (
        force.amin(1) / 22
    ).clamp_max(1)
    if a.cfg.single:
        other = force[:, 0] + force[:, 1] + force[:, 3]
        z = (
            a.order(env.scene["robot"].data.body_link_pos_w[:, a.centers, 2])[:, 3]
            - 0.081
        )
        score += a.lift * (
            3 * ((force[:, 2] > 50) & (other < 1))
            + 2 * (z / 0.075).clamp(0, 1)
            - 3 * (other / 30).clamp_max(1)
        )
    return score - 0.0003 * (force - 125).relu().square().sum(1) * (1 - a.lift)


def lateral(env):
    d = env.scene["robot"].data
    axis = matrix_from_quat(d.body_link_quat_w[:, drive(env).centers])[:, :, :2, 1]
    f = env.scene["ground"].data.force_history.mean(2)[:, :, :2]
    return (axis * f).sum(2).abs() / axis.norm(dim=2).clamp_min(0.1)


def tyre_cost(env):
    lat = lateral(env)
    return 80 * (0.223 - gap(env)).relu() + (
        0.0022 * lat + 0.00025 * (lat - 40).relu().square()
    ).sum(1)
