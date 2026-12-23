"""Run the policy from rest, including both changes of support and braking."""

import unittest

import numpy as np
import torch

from spin_demo import DEFAULT, measurements
from spin_rl.eval import load, rollout
from spin_rl.sim import Batch


class SpinTest(unittest.TestCase):
    def test_policy(self):
        torch.set_num_threads(1)
        actor = load(DEFAULT)
        env = Batch(1, threads=1)
        self.addCleanup(env.close)
        for speed in (4.2, -4.2):
            with self.subTest(speed=speed):
                r = rollout(env, actor, speed)
                metrics = measurements(r)
                self.assertEqual(len(r["physics"]), 2857)
                self.assertFalse(r["hit"].any())
                self.assertTrue(np.isfinite(r["physics"]).all())
                self.assertGreater(metrics["turns"] * np.sign(speed), 4)
                self.assertGreater(metrics["max_pitch_deg"], 75)
                self.assertLess(metrics["min_pitch_deg"], -75)
                self.assertLess(metrics["max_horizontal_drift_m"], 0.75)
                self.assertGreater(metrics["min_fore_aft_spacing_mm"], 180)
                self.assertGreater(r["gap"].min(), 0.19)
                self.assertLess(metrics["final_horizontal_speed_m_s"], 0.04)
                self.assertLess(abs(metrics["final_yaw_rate_rad_s"]), 0.04)
                self.assertTrue((r["normal"][-10:] > 1.0).all())
                for direction in (1, -1):
                    vertical = r["angle"][:, 1] * direction > 1.32
                    self.assertGreater(vertical.sum(), 65)
                    support = [2, 3] if direction > 0 else [0, 1]
                    self.assertGreater(
                        (r["normal"][vertical][:, support] > 1.0).all(1).mean(), 0.8
                    )

    def test_without_network(self):
        torch.set_num_threads(1)
        env = Batch(1, threads=1)
        self.addCleanup(env.close)
        r = rollout(env, lambda x: torch.zeros(1, 16), 4.2)
        self.assertLess(abs(np.unwrap(r["angle"][:, 0])[-1]), 1.0)
        self.assertLess(len(r["pos"]), 952)


if __name__ == "__main__":
    unittest.main()
