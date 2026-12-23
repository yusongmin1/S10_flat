"""Single-wheel support must be continuous at the physics rate in both holds."""

import unittest

import numpy as np
import torch

from single_demo import DEFAULT, SPEED
from spin_rl.sim import Batch
from spin_rl.eval import load, rollout
from spin_rl.single import support_measures


class TestSingle(unittest.TestCase):
    def test_reference_without_policy(self):
        env = Batch(1, threads=1, single=True)
        self.addCleanup(env.close)
        r = rollout(env, lambda x: torch.zeros(1, 16), SPEED)
        self.assertLess(len(r["pos"]), 952)
        self.assertLess(abs(np.unwrap(r["angle"][:, 0])[-1]), 1.0)

    def test_support(self):
        torch.set_num_threads(1)
        env = Batch(1, threads=1, single=True)
        self.addCleanup(env.close)
        actor = load(DEFAULT)
        for speed in (SPEED, -SPEED):
            with self.subTest(speed=speed):
                r = rollout(env, actor, speed)
                self.assertEqual(len(r["physics"]), 2857)
                self.assertFalse(r["hit"].any())
                self.assertTrue(np.isfinite(r["physics"]).all())
                np.testing.assert_allclose(
                    r["normal_4ms"].reshape(-1, 3, 4).mean(1), r["normal"], atol=1e-8
                )
                holds = dict(support_measures(r))
                self.assertEqual(set(holds), {"rear", "front"})
                for phase in holds.values():
                    self.assertEqual(phase["steps"], 305)
                    self.assertEqual(phase["valid_steps"], 305)
                    self.assertGreater(phase["continuous_s"], 1.5)
                    self.assertGreater(phase["free_height_mm"], 100.0)
                    self.assertGreater(phase["min_normal_N"], 100.0)
                    self.assertEqual(phase["other_load_N"], 0.0)
                    self.assertGreater(phase["min_pitch_deg"], 75.0)
                    window = (r["t"] >= phase["start_s"]) & (r["t"] < phase["end_s"])
                    yaw = np.unwrap(r["angle"][window, 0])
                    self.assertGreater((yaw[-1] - yaw[0]) * np.sign(speed), 2 * np.pi)
                self.assertGreater(r["gap"].min(), 0.19)
                self.assertLess(np.linalg.norm(r["vel"][-1]), 0.03)
                self.assertLess(abs(r["angle"][-1, 3]), 0.03)
                self.assertTrue((r["normal"][-10:] > 1.0).all())


if __name__ == "__main__":
    unittest.main()
