"""Export the deterministic RSL-RL actor (observation normalizer + MLP) to ONNX."""
import argparse
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = ROOT / "logs" / "rsl_rl" / "s10_flat"


class Actor(nn.Module):
    def __init__(self, state, eps=1e-2):
        super().__init__()
        self.register_buffer("mean", state["obs_normalizer._mean"].float())
        self.register_buffer("std", state["obs_normalizer._std"].float())
        self.eps = eps
        layers = []
        keys = sorted({k.split(".")[1] for k in state if k.startswith("mlp.")}, key=int)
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


def latest_checkpoint():
    files = sorted(EXPERIMENT_DIR.glob("*/model_*.pt"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise FileNotFoundError(f"No model_*.pt under {EXPERIMENT_DIR}")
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, help="default: latest s10_flat model_*.pt")
    parser.add_argument("--output", type=Path, help="default: next to the checkpoint")
    args = parser.parse_args()
    export(args.checkpoint or latest_checkpoint(), args.output)
