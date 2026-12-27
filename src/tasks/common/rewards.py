import torch


def drive(env):
    return env.action_manager.get_term("drive")


def velocity(env):
    """Planar velocity in the yaw frame, plus world vertical yaw rate."""
    d = env.scene["robot"].data
    a = d.heading_w
    x, y, _ = d.root_link_lin_vel_w.unbind(1)
    return torch.stack((a.cos()*x + a.sin()*y, a.cos()*y - a.sin()*x,
                        d.root_link_ang_vel_w[:, 2]), dim=1)


def tracking(env, yaw):
    error = velocity(env) - env.command_manager.get_command("twist")
    cost = (error[:, 2] / .38).square() if yaw else (error[:, :2] / .30).square().sum(1)
    return torch.exp(-cost)


def leg_pose(env):
    d, a = env.scene["robot"].data, drive(env)
    error = (d.joint_pos[:, a.legs] - d.default_joint_pos[:, a.legs]).square().mean(1)
    return torch.exp(-error / torch.where(a.stepping[:, 0], .35**2, .055**2))


def leg_motion(env):
    a = drive(env)
    v = env.scene["robot"].data.joint_vel[:, a.legs]
    return v.square().mean(1) * torch.where(a.stepping[:, 0], .05, 1.)


def wheels(env):
    a = drive(env)
    v = env.scene["robot"].data.joint_vel[:, a.wheels]
    error = (v - a.roll) * a.platform.radius
    return torch.exp(-(error / .18).square()).mean(1) * (~a.stepping[:, 0])


def contact(env):
    return env.scene["ground"].data.found > 0


def gait(env):
    a = drive(env)
    on = contact(env)
    z = env.scene["robot"].data.body_link_pos_w[:, a.centers, 2] - a.platform.radius
    lifted = (~on) * torch.exp(-((z - a.lift) / .022).square())
    return torch.where(a.lift > .006, lifted, on.float()).mean(1)


def slip(env):
    # Tangential velocity at the bottom of a wheel: v_center + omega x (0,0,-r).
    a = drive(env)
    vel = env.scene["robot"].data.body_link_vel_w[:, a.centers]
    vx = vel[:, :, 0] - a.platform.radius * vel[:, :, 4]
    vy = vel[:, :, 1] + a.platform.radius * vel[:, :, 3]
    return ((vx.square() + vy.square()) * contact(env)).mean(1)


def vertical(env):
    return env.scene["robot"].data.root_link_lin_vel_w[:, 2].square()


def wobble(env):
    return env.scene["robot"].data.root_link_ang_vel_w[:, :2].square().sum(1)


def height(env):
    return (env.scene["robot"].data.root_link_pos_w[:, 2] - drive(env).platform.height).square()
