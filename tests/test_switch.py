"""Test command latching and the S10 controller independently of policy quality."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from src.tasks import SWITCH_TASKS
from src.tasks.spin.mdp import drive, state
from src.tasks.spin.switch import MODES, observe, wheel_positions, center_error
from src.tasks.spin.switch_rewards import (
    posture,
    centered_spin,
    double_shape,
    double_measurements,
)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


class SwitchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = load_env_cfg(SWITCH_TASKS["spin-single"], play=True)
        cfg.scene.num_envs = 4
        cls.env = ManagerBasedRlEnv(cfg, device=DEVICE)

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def setUp(self):
        self.env.reset()
        self.mode = self.env.command_manager.get_term("mode")
        self.a = drive(self.env)
        self.d = self.env.scene["robot"].data

    def test_stop_and_hold(self):
        self.assertTrue(self.mode.command[:, 0].all())
        self.mode.set("single_front", [0.0, -3.0, 5.5, float("nan")])
        torch.testing.assert_close(
            self.a.rate, self.a.raw.new_tensor([0.0, 3.0, -5.0, 0.0])
        )
        self.assertTrue(self.mode.command[[0, 3], 0].all())
        orig = self.mode.command.clone()
        self.mode.compute(999.0)
        torch.testing.assert_close(self.mode.command, orig)
        self.env.reset(env_ids=torch.tensor([1], device=DEVICE))
        self.assertTrue(self.mode.command[1, 0])
        torch.testing.assert_close(self.mode.command[2], orig[2])
        self.mode.set()
        self.assertTrue(self.mode.command[:, 0].all())
        self.assertFalse(self.a.rate.any())

    def test_no_clock_or_reference(self):
        self.mode.set("four", 4.0)
        self.a.process_actions(torch.ones_like(self.a.raw) * 0.2)
        q = self.d.joint_pos.clone()
        target = self.a.leg_target.clone()
        self.mode.set("single", 4.0)
        self.assertTrue(observe(self.env)[:, 3].all())
        torch.testing.assert_close(self.d.joint_pos, q)
        torch.testing.assert_close(self.a.leg_target, target)
        obs = observe(self.env)
        reward = posture(self.env)
        self.env.episode_length_buf[:] = torch.arange(4, device=DEVICE) * 1000
        self.mode.time_left.fill_(11.0)
        self.mode.command_counter.fill_(97)
        torch.testing.assert_close(observe(self.env), obs)
        torch.testing.assert_close(posture(self.env), reward)
        self.assertNotIn("timeout", self.env.cfg.terminations)
        self.assertEqual(obs.shape, (4, 63))
        with patch(
            "src.tasks.spin.switch_rewards.reference", side_effect=AssertionError
        ):
            self.mode.set("single_front", -3.0)
            self.env.step(torch.zeros_like(self.a.raw))
            self.assertTrue(torch.isfinite(observe(self.env)).all())

    def test_default_and_switch(self):
        actions = torch.ones_like(self.a.raw)
        for _ in range(65):
            _, _, term, timeout, _ = self.env.step(actions)
            self.assertFalse((term | timeout).any())
        torch.testing.assert_close(self.a.leg_target, self.a.neutral)
        self.assertLess(
            (self.d.joint_pos[:, self.a.legs] - self.a.neutral.flatten(1)).abs().max(),
            0.05,
        )
        self.assertLess(state(self.env)[2].abs().max(), 0.05)
        self.mode.set("four", 4.0)
        self.a.process_actions(actions)
        delta = (self.a.leg_target - self.a.neutral).abs().max()
        self.assertGreater(delta, 0.0)
        self.assertLessEqual(delta, 0.06501)
        self.assertTrue(self.a.wheel_target.any())
        self.mode.set("four", 0.0)
        self.a.process_actions(actions)
        self.assertFalse(self.a.wheel_target.any())
        self.assertLess((self.a.leg_target - self.a.neutral).abs().max(), delta)

    def test_cpu_action_parity(self):
        with patch.object(
            sys,
            "path",
            [str(Path(__file__).resolve().parents[1] / "deploy_mujoco"), *sys.path],
        ):
            from deploy_mujoco_switch import SwitchControl

        cpu = SwitchControl(
            self.a.neutral[0].flatten().cpu().numpy().astype(float), "single"
        )
        actions = torch.linspace(-2.0, 2.0, 16, device=DEVICE).expand(4, -1)
        arm = wheel_positions(self.env)[0, :, 1].cpu().numpy()
        for mode in (*self.mode.modes, "stand"):
            self.mode.set(mode, -4.0)
            cpu.set(mode, -4.0)
            self.a.process_actions(actions)
            cpu.process(actions[0].cpu().numpy(), arm, 0.0, 0.0)
            for actual, expected in [
                (self.a.leg_target, cpu.leg_target),
                (self.a.wheel_target, cpu.wheel_target),
            ]:
                torch.testing.assert_close(
                    actual[0].flatten(), actual.new_tensor(expected)
                )

    def test_separate_tasks(self):
        from src.tasks.spin.switch import ModeCommand

        self.assertEqual(
            set(SWITCH_TASKS), {"spin-double", "spin-single", "spin-flare"}
        )
        for name, task in SWITCH_TASKS.items():
            skill = name.removeprefix("spin-")
            self.assertEqual(
                load_rl_cfg(task).experiment_name, "s10_spin_switch_" + skill
            )
            train = load_env_cfg(task).commands["mode"]
            self.assertEqual(train.skill, skill)
            self.assertEqual(
                load_env_cfg(task, play=True).commands["mode"].skill, skill
            )
            cmd = ModeCommand(train, self.env)
            for mode in MODES:
                if mode in ("stand", "four", skill, skill + "_front"):
                    cmd.set(mode, 4.0)
                else:
                    with self.assertRaises(ValueError):
                        cmd.set(mode, 4.0)
            ids = torch.arange(4, device=DEVICE)
            for _ in range(20):
                cmd._resample_command(ids)
                forbidden = set((2, 3, 4)) - {MODES.index(skill)}
                self.assertFalse(cmd.command[:, list(forbidden)].any())

    def test_centered_double(self):
        cfg = load_env_cfg(SWITCH_TASKS["spin-double"], play=True)
        cfg.scene.num_envs = 2
        base = ManagerBasedRlEnv(cfg, device=DEVICE)
        try:
            base.reset()
            cmd = base.command_manager.get_term("mode")
            cmd.set("double", 4.0, 0)
            cmd.set("double_front", -4.0, 1)
            a = drive(base)
            pos = base.scene["robot"].data
            torch.testing.assert_close(center_error(base), a.raw.new_zeros(2, 2))
            before = centered_spin(base)
            # Identical world translations at different terrain origins.
            pose = pos.root_link_pose_w.clone()
            pose[:, :2] += pose.new_tensor([0.1, 0.2])
            base.scene["robot"].write_root_link_pose_to_sim(pose)
            base.sim.forward()
            delta = pose.new_tensor([[0.1, 0.2], [-0.1, 0.2]])
            torch.testing.assert_close(center_error(base), delta)
            self.assertTrue((centered_spin(base) < before).all())
            obs = observe(base)
            self.assertEqual(obs.shape, (2, 65))
            torch.testing.assert_close(obs[:, -2:], 4 * delta)
            self.assertTrue(torch.isfinite(double_shape(base)).all())
            # Inference never uses the posture reward or reference.
            with patch(
                "src.tasks.spin.switch_rewards.upright_hint", side_effect=AssertionError
            ):
                actions = torch.linspace(-1.0, 1.0, 16, device=DEVICE).expand(2, -1)
                a.process_actions(actions)
                with patch.object(
                    sys,
                    "path",
                    [
                        str(Path(__file__).resolve().parents[1] / "deploy_mujoco"),
                        *sys.path,
                    ],
                ):
                    from deploy_mujoco_switch import SwitchControl
                for i, mode in enumerate(("double", "double_front")):
                    cpu = SwitchControl(
                        a.neutral[i].flatten().cpu().numpy().astype(float), "double"
                    )
                    cpu.set(mode, 4.0 if i == 0 else -4.0)
                    cpu.process(
                        actions[i].cpu().numpy(),
                        wheel_positions(base)[i, :, 1].cpu().numpy(),
                        0.0,
                        0.0,
                        float(delta[i, 0]),
                    )
                    torch.testing.assert_close(
                        a.wheel_target[i], actions.new_tensor(cpu.wheel_target)
                    )
                base.step(actions)
            self.assertTrue(
                all(torch.isfinite(m).all() for m in double_measurements(base))
            )
            base.reset(env_ids=torch.tensor([0], device=DEVICE))
            torch.testing.assert_close(center_error(base)[0], delta.new_zeros(2))
        finally:
            base.close()

    def test_training(self):
        cfg = load_env_cfg(SWITCH_TASKS["spin-single"])
        self.assertTrue(cfg.commands["mode"].randomize)
        self.assertIn("timeout", cfg.terminations)
        self.assertEqual(
            load_rl_cfg(SWITCH_TASKS["spin-single"]).experiment_name,
            "s10_spin_switch_single",
        )
        self.mode.cfg.randomize = True
        try:
            self.mode.time_left.zero_()
            for _ in range(5):
                self.mode.compute(10.0)
                self.assertTrue((self.mode.time_left <= 3.6).all())
                self.assertTrue((self.mode.command[:, :5].sum(1) == 1).all())
                self.assertTrue(torch.isfinite(posture(self.env)).all())
        finally:
            self.mode.cfg.randomize = False


if __name__ == "__main__":
    unittest.main()
