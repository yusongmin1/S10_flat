"""Export the deterministic RSL-RL actor (optional observation normalizer + ELU MLP) to ONNX."""
import argparse
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = {"stand": "s10_stand_him", **{f"spin-{s}": f"s10_spin_switch_{s}" for s in ("double", "single", "flare")}, "wtw": "s10_wtw", "go2w": "go2w_wtw", "m20s": "m20s_wtw_history", "climb": "m20_climb", "double": "s10_spin_double", "single": "s10_spin_single", "flare": "s10_flare"}


class Actor(nn.Module):
    def __init__(self, state, eps=1e-2):
        super().__init__()
        if "mlp.0.encoder.0.weight" in state:
            from src.tasks.wtw.history import HistoryFusion, INPUT
            fusion = HistoryFusion()
            fusion.load_state_dict({k.removeprefix("mlp.0."): v for k, v in state.items()
                                    if k.startswith("mlp.0.")})
            self.mlp = nn.Sequential(fusion, self._head(state, "mlp.1."))
            num_obs = INPUT
        else:
            self.mlp = self._head(state, "mlp.")
            num_obs = self.mlp[0].in_features
        self.register_buffer("mean", state.get("obs_normalizer._mean", torch.zeros(1, num_obs)).float())
        self.register_buffer("std", state.get("obs_normalizer._std", torch.ones(1, num_obs) - eps).float())
        self.eps = eps

    @staticmethod
    def _head(state, prefix):
        keys = sorted({int(k.removeprefix(prefix).split(".")[0]) for k in state if k.startswith(prefix)})
        layers = []
        for n, i in enumerate(keys):
            w, b = state[f"{prefix}{i}.weight"], state[f"{prefix}{i}.bias"]
            linear = nn.Linear(w.shape[1], w.shape[0])
            linear.weight.data.copy_(w)
            linear.bias.data.copy_(b)
            layers.append(linear)
            if n < len(keys) - 1:
                layers.append(nn.ELU())
        return nn.Sequential(*layers)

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
    if "estimator.encoder.0.weight" in state:
        from src.tasks.stand.him import export_onnx
        export_onnx(state, output)
        return output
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
