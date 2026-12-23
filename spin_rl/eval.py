"""Closed-loop rollout in the identical MuJoCo environment used by PPO."""

import argparse
from pathlib import Path
import ctypes as ct
import numpy as np
import torch
from .sim import Batch
from .train import net, ACT


def load(path):
    state = torch.load(path, weights_only=True, map_location="cpu")
    actor = net(ACT)
    actor.load_state_dict(state["actor"])
    return actor.eval()


@torch.no_grad()
def rollout(b, actor, speed=5.2, side=1, both=True, start=0.0, noise=0.0):
    def ptr(a):
        return ct.c_void_p(a.ctypes.data)

    b.lib.begin_eval(
        b.ptr,
        ptr(b.obs),
        ct.c_double(speed),
        side,
        ct.c_double(start),
        ct.c_double(noise),
    )
    rows = []
    trajectory = []
    actions = []
    for i in range(round(((11.42 if both else 7.15) - start) / 0.012)):
        act = actor(torch.from_numpy(b.obs)).numpy()
        row = np.empty(59)
        trace = np.empty((3, 32))
        done = b.lib.evaluate_step(
            b.ptr, ptr(act), ptr(b.obs), ptr(row), int(both and i == 447), ptr(trace)
        )
        trajectory.append(trace)
        actions.append(act[0])
        rows.append(row)
        if done:
            break
    a = np.stack(rows)
    samples = np.vstack(trajectory)
    return dict(
        physics=np.vstack((samples[:, :23], a[-1:, :23])),
        normal_4ms=samples[:, 23:27],
        clearance_4ms=samples[:, 27:31],
        pitch_4ms=samples[:, 31],
        act=np.stack(actions),
        t=np.arange(1, len(a) + 1) * 0.012,
        pos=a[:, :23],
        torque=a[:, 23:39],
        normal=a[:, 39:43],
        lateral=a[:, 43:47],
        angle=a[:, 47:51],
        gap=a[:, 51],
        sep=a[:, 52],
        reward=a[:, 53],
        target=a[:, 54:56],
        hit=a[:, 56],
        vel=a[:, 57:59],
    )


def stats(r):
    yaw, pitch, roll, wz = r["angle"].T
    dist = np.linalg.norm(r["pos"][:, :2], axis=1)
    four = (r["normal"] > 1.0).all(1)
    spin = four & (np.abs(wz) > 1)
    return np.array(
        [
            r["t"][-1],
            np.unwrap(yaw)[-1] / (2 * np.pi),
            pitch.max(),
            pitch.min(),
            wz.mean(),
            abs(roll).max(),
            dist.max(),
            r["gap"].min(),
            r["reward"].mean(),
            r["hit"].max(),
            four.mean(),
            abs(r["lateral"][spin]).mean() if spin.any() else 0.0,
        ]
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--speed", type=float, default=5.2)
    p.add_argument("--save", type=Path)
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args()
    b = Batch(1, threads=1)
    actor = load(a.checkpoint)
    print(
        "dir side: time turns max_pitch min_pitch mean_wz roll drift gap reward hit four Fy"
    )
    for speed in (a.speed, -a.speed):
        for side in (1, -1):
            r = rollout(b, actor, speed, side)
            print(speed, side, np.round(stats(r), 3))
            if speed == a.speed and side == 1:
                if a.save:
                    np.savez_compressed(a.save, **r)
                if a.verbose:
                    for i in range(0, len(r["t"]), 20):
                        print(
                            round(r["t"][i], 2),
                            r["angle"][i, 1:].round(2),
                            r["target"][i].round(2),
                            r["pos"][i, :3].round(2),
                            r["normal"][i].round(),
                        )
    b.close()
