"""Contact-based evaluation of single-leg spins. Each sample covers 4 ms."""

from pathlib import Path
import argparse
import csv
import numpy as np
import torch
from .eval import load, rollout
from .sim import Batch

DT = 0.004
# The reference holds its maximum lift for 2.64..3.86 seconds locally.
# The second lift follows a reset of the command clock at 448 policy steps.
SHIFT = 448 * 0.012 - 1.10
LEGS = ("fl", "fr", "hl", "hr")


def support_measures(r):
    forces = r["normal_4ms"]
    z = r["clearance_4ms"]
    pitch = r["pitch_4ms"]
    times = np.arange(len(pitch)) * DT
    for name, sign, k, start in (("rear", 1, 2, 0.0), ("front", -1, 0, SHIFT)):
        target = (times >= start + 2.64 - 1e-8) & (times < start + 3.86 - 1e-8)
        other_z = np.delete(z, k, axis=1).min(axis=1)
        other_load = np.delete(forces, k, axis=1).sum(axis=1)
        one = (
            (forces[:, k] > 10)
            & (other_load < 1.0)
            & (other_z > 0.02)
            & (sign * pitch > np.radians(70))
        )
        edges = np.where(np.diff(np.r_[False, one, False]))[0].reshape(-1, 2)
        a, b = max(edges, key=lambda pair: pair[1] - pair[0], default=(0, 0))
        idx = np.where(target)[0]
        if not len(idx):
            continue
        yield (
            name,
            dict(
                continuous_s=(b - a) * DT,
                start_s=a * DT,
                end_s=b * DT,
                valid_steps=int(one[target].sum()),
                steps=len(idx),
                min_pitch_deg=np.degrees((sign * pitch[target]).min()),
                free_height_mm=1000 * other_z[target].min(),
                min_normal_N=forces[target, k].min(),
                mean_normal_N=forces[target, k].mean(),
                other_load_N=other_load[target].max(),
            ),
        )


def score(r):
    pitch = r["angle"][:, 1]
    data = dict(
        duration=r["t"][-1],
        turns=np.unwrap(r["angle"][:, 0])[-1] / (2 * np.pi),
        drift=np.linalg.norm(r["pos"][:, :2], axis=1).max(),
        roll=np.degrees(abs(r["angle"][:, 2]).max()),
        min_gap=r["gap"].min(),
        min_pitch=np.degrees(pitch.min()),
        max_pitch=np.degrees(pitch.max()),
        hit=r["hit"].sum(),
        end_v=np.linalg.norm(r["vel"][-1]),
    )
    for name in ("rear", "front"):
        data.update({name + "_s": 0.0, name + "_good": 0, name + "_height": 0.0})
    for name, v in support_measures(r):
        data[name + "_s"] = v["continuous_s"]
        data[name + "_good"] = v["valid_steps"]
        data[name + "_height"] = v["free_height_mm"]
    return data


def compare(paths, output):
    torch.set_num_threads(1)
    b = Batch(1, threads=1, single=True)
    with output.open("w") as stream:
        writer = None
        for path in paths:
            actor = load(path)
            for rate in range(37, 53):
                for direction in (1, -1):
                    speed = direction * rate / 10.0
                    result = score(rollout(b, actor, speed))
                    row = {
                        "model": path.name,
                        "speed": speed,
                        **{k: round(float(v), 5) for k, v in result.items()},
                    }
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
            stream.flush()
    b.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare(args.models, args.output)
