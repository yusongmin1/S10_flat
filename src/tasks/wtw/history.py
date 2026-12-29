"""Causal proprioceptive adaptation trained end-to-end by PPO, without mass labels."""
import torch
from torch import nn
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP

FRAMES = 15
FRAME = 57
LATENT = 16
INPUT = FRAME * FRAMES


class HistoryFusion(nn.Module):
    """A direct current-state path plus bounded context from recent WTW frames."""
    def __init__(self):
        super().__init__()
        self.encoder = MLP(INPUT, LATENT, (128, 64), "elu", last_activation="tanh")
        self.frame = FRAME

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        return torch.cat((history[..., -self.frame:], self.encoder(history)), dim=-1)


class HistoryModel(MLPModel):
    """mjlab stacks observations as [batch, time, features], oldest first."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Keep fusion inside the exported module as well as the PPO parameter set.
        self.mlp = nn.Sequential(HistoryFusion(), self.mlp)

    def _get_obs_dim(self, obs, obs_groups, obs_set):
        groups = obs_groups[obs_set]
        if len(groups) != 1 or obs[groups[0]].shape[1:] != (FRAMES, FRAME):
            raise ValueError(f"Expected {obs_set} history [batch, {FRAMES}, {FRAME}]")
        return groups, INPUT

    def _get_latent_dim(self):
        return FRAME + LATENT

    def get_latent(self, obs, masks=None, hidden_state=None):
        return self.obs_normalizer(obs[self.obs_groups[0]].flatten(1))

    def update_normalization(self, obs):
        if self.obs_normalization:
            self.obs_normalizer.update(obs[self.obs_groups[0]].flatten(1))
