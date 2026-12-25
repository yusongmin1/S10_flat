"""Export the deterministic RSL-RL actor (optional observation normalizer + ELU MLP) to ONNX."""
import argparse
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = {"wtw": "s10_wtw", "go2w": "go2w_wtw", "climb": "m20_climb", "double": "s10_spin_double", "single": "s10_spin_single", "flare": "s10_flare"}


class Actor(nn.Module):
    def __init__(self, state, eps=1e-2):
        super().__init__()
        keys = sorted({k.split(".")[1] for k in state if k.startswith("mlp.")}, key=int)
        num_obs = state[f"mlp.{keys[0]}.weight"].shape[1]
        self.register_buffer("mean", state.get("obs_normalizer._mean", torch.zeros(1, num_obs)).float())
        self.register_buffer("std", state.get("obs_normalizer._std", torch.ones(1, num_obs) - eps).float())
        self.eps = eps
        layers = []
        for n, i in enumerate(keys):
            w, b = state[f"mlp.{i}.weight"], state[f"mlp.{i}.bias"]
            linear = nn.Linear(w.shape[1], w.shape[0])
            linear.weight.data.copy_(w)
            linear.bias.data.copy_(b)
            layers.append(linear)
            if n < len(keys) - 1:
                layers.append(nn.ELU())
        self.mlp = nn.Sequential(*layers)

    def forward(self, obs):
        return self.mlp((obs - self.mean) / (self.std + self.eps))


def latest_checkpoint(task="wtw"):
    root = ROOT / "logs" / "rsl_rl" / EXPERIMENTS[task]
    files = sorted(root.glob("*/model_*.pt"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise FileNotFoundError(f"No model_*.pt under {root}")
    return files[-1]


def export(checkpoint, output=None):
    checkpoint = Path(checkpoint)
    output = Path(output) if output else checkpoint.with_suffix(".onnx")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"]
    actor = Actor(state).eval()
    dummy = torch.zeros(1, actor.mean.shape[1])
    torch.onnx.export(actor, dummy, str(output), input_names=["obs"], output_names=["actions"],
                      dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
                      opset_version=17, dynamo=False)
    print(f"Exported {checkpoint} -> {output}")
    return output


def ensure_onnx(checkpoint):
    """Return the .onnx next to a .pt checkpoint, exporting it when missing or stale."""
    checkpoint = Path(checkpoint)
    if checkpoint.suffix == ".onnx":
        return checkpoint
    onnx = checkpoint.with_suffix(".onnx")
    if not onnx.exists() or onnx.stat().st_mtime < checkpoint.stat().st_mtime:
        export(checkpoint, onnx)
    return onnx


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=EXPERIMENTS, default="wtw")
    parser.add_argument("--checkpoint", type=Path, help="default: latest model_*.pt of --task")
    parser.add_argument("--output", type=Path, help="default: next to the checkpoint")
    args = parser.parse_args()
    export(args.checkpoint or latest_checkpoint(args.task), args.output)
