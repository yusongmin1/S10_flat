"""Invariants of the six sweep phases and their task registration."""

import unittest
import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from src.tasks import FLARE_TASK, SPIN_TASKS
from src.tasks.spin.flare import DT, STEPS, PEAKS, reference


class FlareTests(unittest.TestCase):
    def test_registration(self):
        cfg = load_env_cfg(FLARE_TASK, play=True)
        self.assertEqual(cfg.decimation * cfg.sim.mujoco.timestep, DT)
        self.assertEqual(cfg.episode_length_s, STEPS * DT)
        self.assertFalse(cfg.commands["spin_rate"].reference_start)
        self.assertTrue(load_env_cfg(FLARE_TASK).commands["spin_rate"].reference_start)
        others = {load_rl_cfg(task).experiment_name for task in SPIN_TASKS.values()}
        self.assertNotIn(load_rl_cfg(FLARE_TASK).experiment_name, others)

    def test_sweep(self):
        t = torch.arange(STEPS + 1) * DT
        for direction in [-1, 1]:
            pitch, roll, rate, q, height, high, active = reference(t, direction)
            self.assertTrue(torch.isfinite(q).all())
            self.assertTrue((q.abs() < torch.tensor([0.6109, 2.5307, 2.7227])).all())
            torch.testing.assert_close(q[0], q[-1])
            self.assertLess(float(q.diff(dim=0).abs().max()), 0.5)
            self.assertTrue((rate[PEAKS[0] : PEAKS[-1] + 1] == 1).all())
            self.assertEqual(float(rate[0] + rate[-1]), 0.0)
            self.assertTrue((height > 0.17).all())
            expected = [[0, 2], [0, 1], [1, 3], [2, 3], [0, 2], [0, 1]]
            for k, legs in zip(PEAKS, expected, strict=True):
                raised = {j ^ (direction < 0) for j in legs}
                self.assertEqual(
                    set((high[k] > 0.9).nonzero().flatten().tolist()), raised
                )
                self.assertGreater(float(active[k]), 0.99)


if __name__ == "__main__":
    unittest.main()
