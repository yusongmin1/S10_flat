"""Go2W task checks against a real mjlab scene. Run with .venv/bin/python tests/test_go2w.py."""
import torch
from mjlab.actuator import BuiltinVelocityActuator
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

from src.tasks import GO2W_TASK
from src.tasks.common import rewards
from src.tasks.wtw.go2w import HIP_ARMATURE, JOINTS, KNEE_ARMATURE, WHEEL_GEOMS
from src.tasks.common.robot import ARMATURE_RANGE, PLATFORMS

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def varied(values, lo, hi):
    assert values.min() >= lo - 1e-6 and values.max() <= hi + 1e-6
    assert (values.std(dim=0) > 0).all()


def test_play():
    cfg = load_env_cfg(GO2W_TASK, play=True)
    cfg.scene.num_envs = 3
    env = ManagerBasedRlEnv(cfg, device=DEVICE)
    try:
        obs, _ = env.reset()
        assert obs["actor"].shape == (3, 57)
        assert env.sim.mj_model.nu == 16
        robot, drive = env.scene["robot"], rewards.drive(env)
        assert list(robot.joint_names[:4]) == ["FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
                                         "FL_wheel_joint"]
        assert [robot.joint_names[i] for i in drive.legs] == list(JOINTS)
        cmd = env.command_manager.get_term("twist")
        cmd.buf[:] = torch.tensor([[0., 0., 0.], [1., 0., 0.], [-1., 0., 0.]], device=DEVICE)
        cmd.time_left.fill_(float("inf"))
        for _ in range(150):
            _, _, terminated, _, _ = env.step(torch.zeros(3, 16, device=DEVICE))
            assert not terminated.any()
        # Positive joint rate about the +Y wheel axes rolls forward.
        assert (drive.roll[1] > 0).all() and (drive.roll[2] < 0).all()
        vx = rewards.velocity(env)[:, 0]
        assert abs(vx[0]) < .02 and vx[1] > .9 and vx[2] < -.9
        tilt = torch.acos(-robot.data.projected_gravity_b[:, 2]).rad2deg()
        assert (tilt < 4.).all(), tilt
    finally:
        env.close()


def test_training_randomization():
    cfg = load_env_cfg(GO2W_TASK)
    cfg.scene.num_envs = 64
    cfg.seed = 42
    env = ManagerBasedRlEnv(cfg, device=DEVICE)
    try:
        env.reset()
        robot = env.scene["robot"]
        d, idx, m = robot.data, robot.indexing, env.sim.model
        drive = rewards.drive(env)
        default = env.sim.get_default_field
        varied(d.encoder_bias[:, drive.legs], -.01, .01)
        assert not d.encoder_bias[:, drive.wheels].any()
        arm = m.dof_armature[:, idx.joint_v_adr]
        leg_arm = torch.tensor([HIP_ARMATURE, HIP_ARMATURE, KNEE_ARMATURE] * 4, device=DEVICE)
        torch.testing.assert_close(arm[:, drive.legs], leg_arm.expand(64, -1))
        varied(arm[:, drive.wheels], *ARMATURE_RANGE)
        wheels = idx.geom_ids[robot.find_geoms(WHEEL_GEOMS)[0]]
        friction = m.geom_friction[:, wheels, 0]
        varied(friction, .3, 1.2)
        torch.testing.assert_close(friction, friction[:, :1].expand_as(friction))
        base = idx.body_ids[robot.find_bodies("base_link")[0]]
        links = idx.body_ids[robot.find_bodies(".*_(hip|thigh|calf|foot_motor)")[0]]
        assert len(links) == 16
        varied(m.body_mass[:, base] - default("body_mass")[base], -1., 1.)
        varied(m.body_ipos[:, base] - default("body_ipos")[base], -.03, .03)
        varied(m.body_mass[:, links] / default("body_mass")[links], .9, 1.1)
        p = PLATFORMS["Go2W"]
        for a in robot.actuators:
            ctrl = a.global_ctrl_ids
            strength = m.actuator_forcerange[:, ctrl, 1] / default("actuator_forcerange")[ctrl, 1]
            varied(strength, .9, 1.1)
            gain = m.actuator_gainprm[:, ctrl, 0] / strength
            nominal_gain = p.wheel_kv if isinstance(a, BuiltinVelocityActuator) else p.kp
            varied(gain / nominal_gain, .9, 1.1)
    finally:
        env.close()


if __name__ == "__main__":
    test_play()
    test_training_randomization()
    print("Go2W layout, rolling direction and randomization checks passed.")
