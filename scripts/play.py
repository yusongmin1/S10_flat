"""Launch mjlab with the most recent S10 checkpoint or a selected local file."""

from argparse import ArgumentParser
from pathlib import Path

from mjlab.scripts.play import PlayConfig, run_play
from mjlab.tasks.registry import load_rl_cfg

from evaluate import latest
from s10_flat import TASK, SPIN_TASKS

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--task", choices=["flat", *SPIN_TASKS], default="flat")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--viewer", choices=["viser", "native"], default="viser")
    parser.add_argument("--device")
    args = parser.parse_args()
    task = SPIN_TASKS.get(args.task, TASK)
    checkpoint = args.checkpoint or latest(load_rl_cfg(task).experiment_name)
    print("Checkpoint", checkpoint)
    run_play(
        task,
        PlayConfig(
            checkpoint_file=str(checkpoint.resolve()),
            viewer=args.viewer,
            device=args.device,
        ),
    )
