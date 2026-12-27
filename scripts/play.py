"""Launch mjlab with the most recent task checkpoint or a selected local file."""

import sys
from argparse import ArgumentParser
from pathlib import Path

from mjlab.scripts.play import PlayConfig, run_play
from mjlab.tasks.registry import load_rl_cfg, register_mjlab_task, load_runner_cls
from src.tasks.climb.climb import make_climb

from evaluate import latest
from src.tasks import FLARE_TASK, CLIMB_TASK, FLAT_TASKS, SPIN_TASKS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy_mujoco"))
from export_onnx import ensure_onnx  # noqa: E402

if __name__ == "__main__":
    tasks = {**FLAT_TASKS, **SPIN_TASKS, "climb": CLIMB_TASK, "flare": FLARE_TASK}
    parser = ArgumentParser()
    parser.add_argument("--task", choices=tasks, default="wtw")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--viewer", choices=["viser", "native"], default="viser")
    parser.add_argument("--device")
    parser.add_argument("--level", type=int, choices=range(40), default=3)
    parser.add_argument("--direction", choices=("both", "forward", "backward"), default="both")
    args = parser.parse_args()
    task = tasks[args.task]
    checkpoint = args.checkpoint or (
        Path(__file__).resolve().parents[1] / "flare_output" / "flare.pt"
        if task == FLARE_TASK else latest(load_rl_cfg(task).experiment_name)
    )
    if task == CLIMB_TASK:
        cfg = make_climb(play=True)
        cfg.scene.num_envs = 2 if args.direction == "both" else 1
        cfg.commands["twist"].start_level = args.level
        cfg.commands["twist"].reverse_first = args.direction == "backward"
        task = CLIMB_TASK + "-Preview"
        register_mjlab_task(task, cfg, cfg, load_rl_cfg(CLIMB_TASK), load_runner_cls(CLIMB_TASK))
    print("Checkpoint", checkpoint)
    print("ONNX", ensure_onnx(checkpoint))
    run_play(
        task,
        PlayConfig(
            checkpoint_file=str(checkpoint.resolve()),
            viewer=args.viewer,
            device=args.device,
        ),
    )
