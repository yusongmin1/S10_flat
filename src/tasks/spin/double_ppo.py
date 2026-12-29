"""PPO with a small policy improvement step for the differentiable pose reward."""

import torch
from rsl_rl.algorithms import PPO

from .control import smooth
from .switch_rewards import proposal_reward, upright_hint
from .switch import LEG_SCALE
from src.tasks.common.robot import PLATFORMS


class DoublePPO(PPO):
    def update(self):
        # Keep a sample of the actual rollout. The actor never takes reference
        # poses as inputs. PPO handles delayed rewards including balance and slip.
        obs = self.storage.observations["actor"][::8].flatten(0,1)
        stats = super().update()
        if not self.is_multi_gpu:
            self.improve_pose(obs)
        return stats

    @torch.no_grad()
    def improve_pose(self, obs):
        # Only optimize the immediate leg proposal reward at high pitch.
        # Leave all four wheel outputs and the feature extractor to PPO.
        mlp = self.actor.mlp
        features = obs
        for layer in list(mlp.children())[:-1]:
            features = layer(features)
        output = mlp[-1](features)
        pitch = obs[:,6]
        weight = obs[:,2] * smooth((pitch-.7)/.55)
        hint = upright_hint(torch.full_like(pitch,1.45), torch.zeros_like(pitch))
        platform = PLATFORMS["S10"]
        h,k = platform.hip_y,platform.knee
        neutral = obs.new_tensor([[0,h,k]]*2+[[0,-h,-k]]*2)
        with torch.enable_grad():
            action = output.detach().requires_grad_()
            reward = proposal_reward(action,neutral,obs.new_tensor(LEG_SCALE),hint)
            grad, = torch.autograd.grad((weight*reward).sum(),action)
        # Fit one bounded action-space gradient step by ridge regression.
        # Rows from idle, four-wheel and transition states have zero desired
        # change, penalizing spillover into those modes.
        x = torch.cat((features,torch.ones_like(pitch[:,None])),1)
        gram = x.T @ x
        gram.diagonal().add_(.001 * len(obs))
        delta = torch.linalg.solve(gram, x.T @ grad)
        step = obs.new_tensor([.011]*8+[.005]*8)
        delta *= step
        # Limit KL from the auxiliary step on the collected batch.
        delta *= (.022 / (x @ delta).abs().amax().clamp_min(.022))
        mlp[-1].weight.add_(delta[:-1].T)
        mlp[-1].bias.add_(delta[-1])
