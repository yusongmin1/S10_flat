"""Launch mjlab with the most recent task checkpoint or a selected local file."""

import sys
from argparse import ArgumentParser
from pathlib import Path

from mjlab.scripts.play import PlayConfig, run_play
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, register_mjlab_task, load_runner_cls
from src.tasks.climb.climb import make_climb

from evaluate import latest
from src.tasks import STAND_TASK, M20S_TASK, SWITCH_TASKS, FLARE_TASK, CLIMB_TASK, FLAT_TASKS, SPIN_TASKS
from src.tasks.wtw.m20s import valid_payload

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy_mujoco"))
from export_onnx import ensure_onnx  # noqa: E402

if __name__ == "__main__":
    tasks = {"stand": STAND_TASK, **SWITCH_TASKS, **FLAT_TASKS, **SPIN_TASKS, "climb": CLIMB_TASK, "flare": FLARE_TASK}
    parser = ArgumentParser()
    parser.add_argument("--task", choices=tasks, default="wtw")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--viewer", choices=["viser", "native"], default="viser")
    parser.add_argument("--device")
    parser.add_argument("--level", type=int, choices=range(40), default=3)
    parser.add_argument("--direction", choices=("both", "forward", "backward"), default="both")
    parser.add_argument("--payload-kg", type=float, help="M20S load in kg, any nonnegative value, default 35")
    parser.add_argument("--switch-seconds", type=float, help="Auto-sample a new support and speed periodically for stand")
    args = parser.parse_args()
    if args.switch_seconds is not None:
        import math
        if (args.task != "stand" or not math.isfinite(args.switch_seconds) or args.switch_seconds <= 0):
            parser.error("--switch-seconds requires --task stand and a positive finite duration")
    task = tasks[args.task]
    if args.payload_kg is not None and (task != M20S_TASK or not valid_payload(args.payload_kg)):
        parser.error("--payload-kg requires --task m20s and a finite, nonnegative load")
    checkpoint = args.checkpoint or (
        Path(__file__).resolve().parents[1] / "flare_output" / "flare.pt"
        if task == FLARE_TASK else latest(load_rl_cfg(task).experiment_name)
    )
    if task == STAND_TASK and args.switch_seconds is not None:
        cfg = load_env_cfg(task, play=True)
        cfg.commands["mode"].automatic = True
        cfg.commands["mode"].resampling_time_range = (args.switch_seconds,) * 2
        task = STAND_TASK + "-Preview"
        register_mjlab_task(task, cfg, cfg, load_rl_cfg(STAND_TASK), load_runner_cls(STAND_TASK))
    if task == M20S_TASK and args.payload_kg is not None:
        cfg = load_env_cfg(task, play=True)
        cfg.commands["twist"].payload_kg = args.payload_kg
        task = M20S_TASK + "-Preview"
        register_mjlab_task(task, cfg, cfg, load_rl_cfg(M20S_TASK), load_runner_cls(M20S_TASK))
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
