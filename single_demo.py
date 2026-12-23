"""PPO single-leg S10 spin. Forward and reverse are evaluated from rest."""

import argparse
from pathlib import Path
import json
import torch
import numpy as np
from spin_rl.sim import Batch
from spin_rl.eval import load, rollout
from spin_rl.single import support_measures
from spin_demo import measurements

OUTPUT = Path(__file__).resolve().parent / "single_output"
DEFAULT = OUTPUT / "S10_single.pt"
SPEED = 4.9


def evaluate(b, actor, speed):
    r = rollout(b, actor, speed)
    result = measurements(r)
    result["support"] = dict(support_measures(r))
    print(json.dumps(result, indent=2, default=float), flush=True)
    if len(r["pos"]) != 952 or r["hit"].any():
        raise RuntimeError(
            "Rollout terminated before completion or encountered a collision."
        )
    for phase, item in result["support"].items():
        if item["steps"] != 305 or item["valid_steps"] != 305:
            raise RuntimeError(
                f"{phase}: incomplete single-wheel support in the upright hold"
            )
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT)
    p.add_argument("--speed", type=float, default=SPEED)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--video", type=Path)
    p.add_argument("--save", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    actor = load(args.checkpoint)
    b = Batch(1, threads=1, single=True)
    try:
        r = evaluate(b, actor, -args.speed if args.reverse else args.speed)
        if args.save:
            np.savez_compressed(args.save, **r)
        if args.video:
            from spin_video import render

            render(b.m, r, args.video, single=True)
    finally:
        b.close()
