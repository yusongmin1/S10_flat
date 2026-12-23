"""Compare full rollouts across speed settings, in both directions."""

import argparse
import csv
from pathlib import Path
import torch
import numpy as np
from .sim import Batch
from .eval import load, rollout, stats


def trial(env, policy, speed):
    r = rollout(env, policy, speed)
    g = stats(r)
    level = abs(r["target"][:, 0]) < 0.01
    n = (r["normal"] > 1).sum(1)
    return np.array(
        [
            g[0],
            abs(g[1]),
            g[5],
            g[6],
            g[7],
            g[11],
            (n[level] == 4).mean(),
            abs(r["lateral"]).max(),
            abs(r["angle"][-1, 3]),
            np.linalg.norm(r["vel"][-1]),
        ]
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("scores.csv"))
    a = parser.parse_args()
    env = Batch(1, threads=1)
    with a.output.open("w") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "model",
                "speed",
                "duration",
                "turns",
                "roll",
                "drift",
                "min_distance",
                "mean_fy",
                "four_when_level",
                "max_fy",
                "end_omega",
                "end_v",
            ]
        )
        for path in a.checkpoints:
            policy = load(path)
            for speed in [3.8, 4.0, 4.2, 4.3, 4.4, 4.5, 4.6, 4.8, 5.0]:
                for sign in (1, -1):
                    out.writerow(
                        [
                            path.name,
                            sign * speed,
                            *trial(env, policy, sign * speed).round(5),
                        ]
                    )
            f.flush()
    env.close()
