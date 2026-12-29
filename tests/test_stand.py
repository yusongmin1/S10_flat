"""Regression checks for the reference-free S10 support and HIM interfaces."""

import unittest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from src.tasks import STAND_TASK
from src.tasks.spin.mdp import drive
from src.tasks.stand.him import HISTORY, HIMEstimator, sinkhorn
from src.tasks.stand.task import frame, score
from src.tasks.stand.runner import StandRunner

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


class StandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = load_env_cfg(STAND_TASK, play=True)
        cfg.scene.num_envs = 16
        cls.env = ManagerBasedRlEnv(cfg, device=DEVICE)

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def setUp(self):
        self.cmd = self.env.command_manager.get_term("mode")
        self.cmd.cfg.automatic = False
        self.cmd.cfg.play = True
        self.obs, _ = self.env.reset()
        self.a = drive(self.env)

    def test_registration(self):
        self.assertEqual(self.obs["actor"].shape, (16, HISTORY, 124))
        self.assertEqual(self.obs["him_velocity"].shape, (16, 3))
        self.assertEqual(load_runner_cls(STAND_TASK), StandRunner)
        self.assertEqual(
            load_rl_cfg(STAND_TASK).algorithm.class_name, "src.tasks.stand.him:HIMPPO"
        )
        self.assertEqual(
            set(load_env_cfg(STAND_TASK).rewards), {"stand", "smooth", "fall"}
        )

    def test_mode_latch_and_partial_reset(self):
        self.cmd.set_command(1, 0.35, 0.3, 0.0)
        self.cmd.set("front", vy=-0.35, yaw=-2.0, ids=slice(8, None))
        self.cmd.compute(100.0)
        self.assertTrue((self.cmd.request[:8] == 1).all())
        self.assertTrue((self.cmd.request[8:] == 2).all())
        self.assertFalse(self.cmd.velocity[:, 1].any())
        self.env.reset(env_ids=torch.tensor([2], device=DEVICE))
        self.assertEqual(int(self.cmd.request[2]), 0)
        self.assertEqual(int(self.cmd.request[8]), 2)
        self.cmd.set("quad", vy=0.2)
        self.assertTrue((self.cmd.velocity[:, 1] == 0.2).all())
        with self.assertRaises(ValueError):
            self.cmd.set_command(3)
        with self.assertRaises(ValueError):
            self.cmd.set("rear", vx=float("nan"))

    def test_stationary_biped_and_landing(self):
        for _ in range(50):
            self.env.step(torch.zeros_like(self.a.raw))
        self.cmd.set("rear")
        self.assertTrue(self.cmd.buf[:, 2].all())
        self.assertFalse(self.cmd.velocity.any())
        self.assertFalse(self.cmd.flat.any())
        # Mid-air exchange must first enter landing under the old support.
        from unittest.mock import patch

        with patch(
            "src.tasks.stand.task.loads",
            return_value=torch.zeros_like(self.a.wheel_target),
        ):
            self.cmd.set("front")
            self.assertFalse(self.cmd.buf[:, 2].any())
            self.assertTrue((self.a.side == 1).all())
            self.assertFalse(self.cmd.flat.any())

    def test_fixed_sampler_and_curriculum(self):
        c = self.cmd
        c.cfg.play = False
        self.env.common_step_counter = 0
        self.env.reset()
        self.assertAlmostEqual(c.yaw_limit, 0.6)
        c.compute(0.59)
        self.assertFalse(c.request.any())
        c.compute(0.011)
        self.assertTrue((c.request != 0).all())
        self.assertTrue((c.velocity[:, 2].abs() <= 0.6).all())
        first = c.request.clone()
        c.compute(2.99)
        torch.testing.assert_close(c.request, first)
        c.compute(0.011)
        self.assertTrue((c.request != first).all())
        self.env.common_step_counter = c.cfg.ramp_steps
        self.assertAlmostEqual(c.yaw_limit, 4.0)
        samples = []
        for _ in range(50):
            c.compute(3.0)
            samples.append(c.velocity[c.request != 0])
        vx, vy, w = torch.cat(samples).T
        self.assertFalse(vy.any())
        self.assertTrue(((vx == 0) & (w == 0)).any())
        self.assertTrue(((vx == 0) & (w.abs() > 2)).any())
        self.assertTrue(((vx != 0) & (w == 0)).any())
        self.assertTrue(((vx != 0) & (w != 0)).any())

    def test_biped_has_no_motion_clock(self):
        self.cmd.set("front", yaw=2.0)
        self.cmd.flat.fill_(False)
        x, r = frame(self.env), score(self.env)
        self.a.phase.uniform_(0, 1)
        self.env.episode_length_buf.add_(500)
        self.cmd.time_left.fill_(0.5)
        torch.testing.assert_close(x, frame(self.env))
        torch.testing.assert_close(r, score(self.env))
        self.assertFalse(x[:, 11:14].any())
        self.assertFalse(x[:, 66:].any())

    def test_him_objective(self):
        net = HIMEstimator(6, 124)
        history = torch.randn(32, 744)
        vel, z = net(history)
        self.assertFalse(z.requires_grad)
        torch.testing.assert_close(z.norm(dim=-1), torch.ones(32))
        losses = net.loss(history, torch.randn(32, 124), torch.randn_like(vel))
        sum(losses).backward()
        for p in net.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())
        torch.testing.assert_close(sinkhorn(torch.rand(64, 32)).sum(1), torch.ones(64))


if __name__ == "__main__":
    unittest.main()
