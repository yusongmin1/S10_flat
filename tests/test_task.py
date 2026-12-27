"""Integration checks against a real mjlab scene. Run with .venv/bin/python tests/test_task.py."""
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

from src.tasks import WTW_TASK
from src.tasks.common import rewards
from src.tasks.common.robot import WHEEL_GEOMS

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
OBS_DIM = 57


def check_observations(env):
    robot = env.scene["robot"].data
    drive = rewards.drive(env)
    cmd = env.command_manager.get_command("twist")

    def observe():
        return env.observation_manager.compute(update_history=True)

    before = observe()
    for group in ("actor", "critic"):
        assert before[group].shape == (env.num_envs, OBS_DIM)
        torch.testing.assert_close(before[group][:, :3], cmd)
        torch.testing.assert_close(before[group][:, 9:21],
                                   (robot.joint_pos - robot.default_joint_pos)[:, drive.legs])
        torch.testing.assert_close(before[group][:, 21:37], robot.joint_vel * .05)
        torch.testing.assert_close(before[group][:, 53:], (6.283185307179586 * drive.feet).sin()
                                   * drive.stepping)

    # Change only the excluded signals. Recompute physics and both observation groups.
    position = robot.joint_pos.clone()
    position[:, drive.wheels] += 1.234
    robot.write_joint_position(position)
    velocity = robot.root_link_vel_w.clone()
    velocity[:, :3] += .8
    robot.write_root_velocity(velocity)
    env.sim.forward()
    assert (robot.root_link_lin_vel_w > .7).all()
    assert (robot.joint_pos[:, drive.wheels] > 1.).all()
    after = observe()
    for group in ("actor", "critic"):
        torch.testing.assert_close(before[group], after[group])


def check_modes(env):
    env.reset()
    cmd = env.command_manager.get_term("twist")
    cmd.time_left.fill_(float("inf"))
    cmd.buf[:] = cmd.buf.new_tensor([
        [0., 0., 0.], [1., 0., 0.], [-1., 0., 0.], [0., .3, 0.],
        [0., 0., -.8], [.8, .25, .6], [0., 1e-6, 0.], [0., 0., 1e-6]])
    drive = rewards.drive(env)
    zero = torch.zeros_like(drive.raw)
    desired, lifts = [], []
    for _ in range(60):
        obs, rew, done, timeout, _ = env.step(zero)
        assert not (done | timeout).any()
        assert torch.isfinite(rew).all() and torch.isfinite(obs["actor"]).all()
        desired.append(drive.desired.clone())
        lifts.append(drive.lift.clone())
    p, z = torch.stack(desired), torch.stack(lifts)
    # Standing and straight rolling: every wheel is scheduled to support, no clock.
    assert (p[:, :3] == 1).all() and not z[:, :3].any()
    assert not obs["actor"][:3, 53:].any()
    # Stepping: diagonal pairs share the schedule, the pairs alternate.
    torch.testing.assert_close(p[:, 3:, 0], p[:, 3:, 3])
    torch.testing.assert_close(p[:, 3:, 1], p[:, 3:, 2])
    assert (z[:, 3:].amax(0) > .045).all() and (z <= drive.cfg.clearance + 1e-6).all()
    assert not ((z[:, 3:, 0] > .001) & (z[:, 3:, 1] > .001)).any()
    torch.testing.assert_close(drive.wheel_target[:3], -cmd.buf[:3, :1].expand(-1, 4) / drive.platform.radius)
    torch.testing.assert_close(rewards.velocity(env)[:3], cmd.buf[:3], atol=.025, rtol=0.)
    assert rewards.contact(env)[:3].all()
    torch.testing.assert_close(drive.leg_target, drive.neutral + drive.bias)
    cmd.buf.zero_()
    for _ in range(20):
        env.step(zero)
    assert not drive.lift.any() and not drive.phase.any() and not drive.wheel_target.any()


def test_terminal_groups():
    from src.tasks.common.runner import group_episode_lines
    lines = ["Episode_Reward/a: 1", "Episode_Reward/z: 2",
             "Episode_Termination/time: 3", "Episode_Metrics/error_vel_xy: 4"]
    text = group_episode_lines("start\n" + "\n".join(reversed(lines)) + "\nend\n")
    assert [line for line in text.splitlines() if "/" in line] == lines
    assert text.startswith("start\n") and text.endswith("end\n")


def test_task():
    cfg = load_env_cfg(WTW_TASK, play=True)
    cfg.scene.num_envs = 8
    env = ManagerBasedRlEnv(cfg, device=DEVICE)
    try:
        env.reset()
        assert "startup" not in env.event_manager.available_modes
        assert "interval" not in env.event_manager.available_modes
        assert all(not a.has_delay for a in env.scene["robot"].actuators)
        armature = env.sim.model.dof_armature[:, env.scene["robot"].indexing.joint_v_adr]
        torch.testing.assert_close(armature, torch.full_like(armature, .002))
        check_observations(env)
        check_modes(env)
        assert env.metrics_manager.active_terms == ["error_vel_xy", "error_vel_yaw"]
        cmd = env.command_manager.get_command("twist")
        delta = rewards.velocity(env) - cmd
        torch.testing.assert_close(rewards.error_vel_xy(env), delta[:, :2].norm(dim=1))
        torch.testing.assert_close(rewards.error_vel_yaw(env), delta[:, 2].abs())
    finally:
        env.close()


def test_training_randomization():
    cfg = load_env_cfg(WTW_TASK)
    cfg.scene.num_envs = 64
    cfg.seed = 42
    assert cfg.events["push"].interval_range_s == (4., 6.)
    assert cfg.observations["actor"].enable_corruption
    assert not cfg.observations["critic"].enable_corruption
    for name, limit in (("gyro", .2), ("gravity", .05), ("leg_position", .01),
                        ("joint_velocity", .5)):
        noise = cfg.observations["actor"].terms[name].noise
        assert (noise.n_min, noise.n_max) == (-limit, limit)

    def varied(values, lo, hi):
        assert values.min() >= lo - 1e-6 and values.max() <= hi + 1e-6
        assert (values.std(dim=0) > 0).all()

    env = ManagerBasedRlEnv(cfg, device=DEVICE)
    try:
        obs, _ = env.reset()
        robot = env.scene["robot"]
        d, idx, m = robot.data, robot.indexing, env.sim.model
        drive = rewards.drive(env)
        default = env.sim.get_default_field
        assert obs["actor"].shape == obs["critic"].shape == (64, OBS_DIM)
        assert not torch.equal(obs["actor"], obs["critic"])
        varied(d.joint_pos - d.default_joint_pos, -.1, .1)
        assert not d.joint_vel.any()
        varied(d.encoder_bias[:, drive.legs], -.01, .01)
        assert not d.encoder_bias[:, drive.wheels].any()
        arm = m.dof_armature[:, idx.joint_v_adr].clone()
        assert arm.shape == (64, 16)
        varied(arm, .001, .003)
        assert (arm.std(dim=1) > 0).all() and not m.dof_armature[:, :6].any()
        print(f"Armature over {arm.numel()} joints: {arm.min():.8f} to {arm.max():.8f}")

        wheels = idx.geom_ids[robot.find_geoms(WHEEL_GEOMS)[0]]
        friction = m.geom_friction[:, wheels, 0]
        varied(friction, .3, 1.2)
        torch.testing.assert_close(friction, friction[:, :1].expand_as(friction))
        assert (m.geom_priority[wheels] > 0).all()
        base = idx.body_ids[robot.find_bodies("base_link")[0]]
        links = idx.body_ids[robot.find_bodies(".*_(hipx|hipy|knee)")[0]]
        varied(m.body_mass[:, base] - default("body_mass")[base], -1., 1.)
        varied(m.body_ipos[:, base] - default("body_ipos")[base], -.03, .03)
        varied(m.body_mass[:, links] / default("body_mass")[links], .9, 1.1)
        for a in robot.actuators:
            assert (a.cfg.delay_min_lag, a.cfg.delay_max_lag) == (0, 3)
            ctrl = a.global_ctrl_ids
            limits = m.actuator_forcerange[:, ctrl]
            torch.testing.assert_close(limits, m.jnt_actfrcrange[:, idx.joint_ids[a.target_ids]])
            strength = limits[:, :, 1] / default("actuator_forcerange")[ctrl, 1]
            varied(strength, .9, 1.1)
            gain = m.actuator_gainprm[:, ctrl, 0]
            bias = m.actuator_biasprm[:, ctrl]
            varied(gain / default("actuator_gainprm")[ctrl, 0] / strength, .9, 1.1)
            varied(bias[:, :, 2] / default("actuator_biasprm")[ctrl, 2] / strength, .9, 1.1)
            torch.testing.assert_close(gain, -bias[:, :, 2 if len(ctrl) == 4 else 1])
        env.reset()
        torch.testing.assert_close(arm, m.dof_armature[:, idx.joint_v_adr])
        env.step(torch.zeros_like(drive.raw))
        torch.testing.assert_close(d.joint_pos_target[:, drive.legs],
                                   drive.leg_target - d.encoder_bias[:, drive.legs])
    finally:
        env.close()


if __name__ == "__main__":
    test_terminal_groups()
    test_task()
    test_training_randomization()
    print("S10 WTW observation, gait schedule and randomization checks passed.")
