"""HIMLoco hybrid internal model for rsl_rl 5.x.

Ports ``HIMEstimator`` and the estimator update of ``HIMPPO`` from HIMLoco
(Long et al., "Hybrid Internal Model", ICLR 2024). The actor observation group
holds frame-major history ``(N, history, frame_dim)``, oldest frame first. The
estimator maps the whole history to a velocity estimate and a unit-norm latent.
The policy MLP sees the current frame, the velocity and the latent. PPO
gradients never reach the estimator, which trains on velocity regression plus
a SwAV-style swapped prototype loss against the next frame.
"""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import nn

from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP
from rsl_rl.utils import resolve_optimizer


VELOCITY_GROUP = "him_velocity"


@torch.no_grad()
def sinkhorn(scores, eps=0.05, iters=3):
    q = torch.exp(scores / eps).T
    k, b = q.shape
    q /= q.sum()
    for _ in range(iters):
        q /= q.sum(1, keepdim=True)
        q /= k
        q /= q.sum(0, keepdim=True)
        q /= b
    return (q * b).T


class HIMEstimator(nn.Module):
    def __init__(
        self,
        history,
        frame_dim,
        num_latent=16,
        enc_hidden_dims=(128, 64),
        tar_hidden_dims=(128, 64),
        num_prototype=32,
        temperature=3.0,
        activation="elu",
    ):
        super().__init__()
        self.num_latent, self.temperature = num_latent, temperature
        self.encoder = MLP(
            history * frame_dim, 3 + num_latent, enc_hidden_dims, activation
        )
        self.target = MLP(frame_dim, num_latent, tar_hidden_dims, activation)
        self.proto = nn.Embedding(num_prototype, num_latent)

    def encode(self, history):
        parts = self.encoder(history)
        return parts[..., :3], F.normalize(parts[..., 3:], dim=-1)

    def forward(self, history):
        vel, z = self.encode(history.detach())
        return vel.detach(), z.detach()

    def loss(self, history, next_frame, velocity):
        pred, z_s = self.encode(history)
        z_t = F.normalize(self.target(next_frame), dim=-1)
        with torch.no_grad():
            self.proto.weight.copy_(F.normalize(self.proto.weight, dim=-1))
        score_s, score_t = z_s @ self.proto.weight.T, z_t @ self.proto.weight.T
        q_s, q_t = sinkhorn(score_s), sinkhorn(score_t)
        log_p_s = F.log_softmax(score_s / self.temperature, dim=-1)
        log_p_t = F.log_softmax(score_t / self.temperature, dim=-1)
        swap = -0.5 * (q_s * log_p_t + q_t * log_p_s).mean()
        return F.mse_loss(pred, velocity), swap


BASE = 66
WTW = 57
HISTORY = 6


class Branches(nn.Module):
    """Keep the existing S10 flat policy at ground level. PPO trains the
    mirrored biped policy for lift, balance, driving and landing."""

    def __init__(self, biped):
        super().__init__()
        self.biped = biped
        self.register_buffer(
            "lift",
            torch.tensor(
                [
                    0.6028,
                    -0.1517,
                    -1.2561,
                    -0.7723,
                    1.3889,
                    0.0813,
                    0.9306,
                    1.2404,
                    -1.9811,
                    0.1054,
                    -1.3984,
                    -0.4943,
                    -0.4466,
                    -0.6072,
                ]
            ),
        )
        self.register_buffer(
            "land",
            torch.tensor(
                [
                    -1.084,
                    1.125,
                    0.552,
                    0.121,
                    -0.105,
                    -1.46,
                    3.037,
                    0.241,
                    0.293,
                    0.09,
                    -0.013,
                    -0.467,
                ]
            ),
        )
        self.register_buffer(
            "balance",
            torch.tensor([1.50, 117.0, -14.0, 1.3, 0.024, 0.0, 0.052, 0.171, 0.223]),
        )
        self.register_buffer(
            "amplitude",
            torch.tensor(
                [
                    0.05,
                    0.03,
                    0.03,
                    0.08,
                    0.04,
                    0.03,
                    0.03,
                    0.04,
                    0.05,
                    0.025,
                    0.025,
                    0.2,
                    0.03,
                    0.02,
                    0.02,
                    0.06,
                ]
            ),
        )
        nn.init.zeros_(self.biped[-1].weight)
        nn.init.zeros_(self.biped[-1].bias)
        self.flat = MLP(WTW, 16, (256, 128, 128))
        self.flat.requires_grad_(False)
        self.register_buffer("mean", torch.zeros(1, WTW))
        self.register_buffer("std", torch.ones(1, WTW))

    def prior(self, x):
        # State-feedback policy obtained by population search on simulation
        # returns. All inputs are current measurements, no clock or pose clip.
        p, y = x[:, 6], x[:, 10] / 0.3
        f = p / 1.5
        g = ((p - 1.0) / 0.3).clamp(0, 1)
        a, b = self.lift, self.balance
        wheel = x[:, 41:43].mean(1) * 20.0
        speed = x[:, 63] / 0.081
        correction = b[1] * (p - b[0]) + b[2] * y + b[3] * (wheel + speed) - speed
        roll = (a[11] + a[12] * f + a[13] * y) * (1 - g) * (
            0.65 - 0.48 * ((p.abs() - 0.6) / 0.65).clamp(0, 1)
        ) + g * correction / 12
        z = torch.zeros_like(p)
        lift = torch.stack(
            (
                a[0] + z,
                a[1] + a[6] * f,
                a[2] + a[7] * f,
                z,
                z,
                z,
                z,
                z,
                a[3] + z,
                a[4]
                + a[8] * f
                + a[9] * y * 0.3
                + g * (b[4] + b[6] * y + b[7] * (p - 1.5)),
                a[5] + a[10] * f + g * (b[5] + b[8] * (p - 1.5)),
                roll,
                z,
                z,
                z,
                z,
            ),
            1,
        )
        landing_policy = self.land
        h = f.clamp(0, 1)
        t = x[:, 10]
        land = torch.stack(
            (
                landing_policy[0] * h,
                landing_policy[1] * h + landing_policy[10] * t,
                landing_policy[2] * h + landing_policy[11] * t,
                z,
                z,
                z,
                z,
                z,
                landing_policy[3] * h,
                landing_policy[4] * h + landing_policy[8] * t,
                landing_policy[5] * h + landing_policy[9] * t,
                landing_policy[6] * h + landing_policy[7] * t,
                z,
                z,
                z,
                z,
            ),
            1,
        )
        return torch.where(x[:, 2:3] > 0.5, lift, land)

    def forward(self, x):
        wtw = x[:, BASE : BASE + WTW]
        quad = self.flat((wtw - self.mean) / (self.std + 0.01))
        features = torch.cat((x[:, :BASE], x[:, BASE + WTW + 1 :]), -1)
        return torch.where(
            x[:, BASE + WTW : BASE + WTW + 1] > 0.5,
            quad,
            self.prior(x) + self.amplitude * self.biped(features).tanh(),
        )


class HIMActor(MLPModel):
    """Stochastic actor over ``[o_t, v_hat, z]`` with an embedded HIM estimator."""

    def __init__(self, obs, obs_groups, obs_set, output_dim, num_latent=16, **kwargs):
        self.num_latent = num_latent
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        self.estimator = HIMEstimator(self.history, self.frame_dim, num_latent)
        self.mlp = Branches(self.mlp)

    def _get_obs_dim(self, obs, obs_groups, obs_set):
        groups = obs_groups[obs_set]
        if len(groups) != 1 or obs[groups[0]].dim() != 3:
            raise ValueError(
                f"HIMActor expects one (N, history, dim) group, got {groups}"
            )
        _, self.history, self.frame_dim = obs[groups[0]].shape
        return groups, self.frame_dim

    def _get_latent_dim(self):
        return BASE + 3 + self.num_latent

    def normalized_history(self, obs):
        return self.obs_normalizer(obs[self.obs_groups[0]])

    def get_latent(self, obs, masks=None, hidden_state=None):
        history = self.normalized_history(obs)
        vel, z = self.estimator(history.flatten(1))
        return torch.cat((history[:, -1], vel, z), dim=-1)

    def update_normalization(self, obs):
        if self.obs_normalization:
            self.obs_normalizer.update(obs[self.obs_groups[0]][:, -1])

    def as_jit(self):
        return _HIMExport(self)

    def as_onnx(self, verbose):
        return _HIMExport(self)


class _HIMExport(nn.Module):
    """Deterministic policy on the flattened history ``(B, history * frame_dim)``."""

    is_recurrent = False

    def __init__(self, model):
        super().__init__()
        self.history, self.frame_dim = model.history, model.frame_dim
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.encoder = copy.deepcopy(model.estimator.encoder)
        self.mlp = copy.deepcopy(model.mlp)
        self.deterministic_output = model.distribution.as_deterministic_output_module()

    def forward(self, x):
        frames = x.reshape(-1, self.history, self.frame_dim)
        history = self.obs_normalizer(frames)
        parts = self.encoder(history.flatten(1))
        z = F.normalize(parts[:, 3:], dim=-1)
        latent = torch.cat((history[:, -1], parts[:, :3], z), -1)
        mean = self.mlp(latent)
        return self.deterministic_output(mean)

    @torch.jit.export
    def reset(self):
        pass

    def get_dummy_inputs(self):
        return (torch.zeros(1, self.history * self.frame_dim),)

    @property
    def input_names(self):
        return ["obs"]

    @property
    def output_names(self):
        return ["actions"]


class HIMPPO(PPO):
    def __init__(
        self,
        actor,
        critic,
        storage,
        him_learning_rate=1e-3,
        him_max_grad_norm=10.0,
        optimizer="adam",
        **kwargs,
    ):
        super().__init__(actor, critic, storage, optimizer=optimizer, **kwargs)
        estimator = self.actor.estimator
        own = {id(p) for p in estimator.parameters()}
        # PPO must not step the estimator, even with stale gradients.
        params = [p for p in self.actor.parameters() if id(p) not in own]
        self.optimizer = resolve_optimizer(optimizer)(
            params + list(self.critic.parameters()), lr=self.learning_rate
        )
        self.him_optimizer = torch.optim.Adam(
            estimator.parameters(), lr=him_learning_rate
        )
        self.him_max_grad_norm = him_max_grad_norm
        t, n = storage.num_transitions_per_env, storage.num_envs
        self.next_frame = torch.zeros(t, n, actor.frame_dim, device=self.device)
        self.next_velocity = torch.zeros(t, n, 3, device=self.device)
        self.valid = torch.zeros(t, n, dtype=torch.bool, device=self.device)

    def process_env_step(self, obs, rewards, dones, extras):
        step = self.storage.step
        self.next_frame[step] = obs[self.actor.obs_groups[0]][:, -1]
        self.next_velocity[step] = obs[VELOCITY_GROUP]
        # After a reset the next frame belongs to a new episode.
        self.valid[step] = ~dones.bool()
        super().process_env_step(obs, rewards, dones, extras)

    def update_estimator(self):
        actor, estimator = self.actor, self.actor.estimator
        history = self.storage.observations[actor.obs_groups[0]].flatten(0, 1)
        frames, velocity = (
            self.next_frame.flatten(0, 1),
            self.next_velocity.flatten(0, 1),
        )
        valid = self.valid.flatten().nonzero().squeeze(1)
        size = len(valid) // self.num_mini_batches
        totals = torch.zeros(2, device=self.device)
        if size == 0:
            return {"him_estimation": 0.0, "him_swap": 0.0}
        for _ in range(self.num_learning_epochs):
            order = valid[torch.randperm(len(valid), device=self.device)]
            for i in range(self.num_mini_batches):
                idx = order[i * size : (i + 1) * size]
                with torch.no_grad():
                    h = actor.obs_normalizer(history[idx]).flatten(1)
                    f = actor.obs_normalizer(frames[idx])
                estimation, swap = estimator.loss(h, f, velocity[idx])
                self.him_optimizer.zero_grad()
                (estimation + swap).backward()
                nn.utils.clip_grad_norm_(estimator.parameters(), self.him_max_grad_norm)
                self.him_optimizer.step()
                totals += torch.stack((estimation.detach(), swap.detach()))
        totals /= self.num_learning_epochs * self.num_mini_batches
        return {"him_estimation": totals[0].item(), "him_swap": totals[1].item()}

    def update(self):
        # PPO first: the rollout's old log-probs used this estimator. Updating
        # it before PPO shifts actor inputs, inflates KL and starves the
        # adaptive learning rate. clear() only rewinds the step, data remains.
        ppo = super().update()
        if getattr(self.actor, "freeze_estimator", False):
            return ppo
        return {**ppo, **self.update_estimator()}

    def save(self):
        return {
            **super().save(),
            "him_optimizer_state_dict": self.him_optimizer.state_dict(),
        }

    def load(self, loaded_dict, load_cfg, strict):
        resume = load_cfg is None or load_cfg.get("optimizer", False)
        iteration = super().load(loaded_dict, load_cfg, strict)
        if resume and "him_optimizer_state_dict" in loaded_dict:
            self.him_optimizer.load_state_dict(loaded_dict["him_optimizer_state_dict"])
        return iteration


def export_onnx(state, output):
    """Export a HIM checkpoint actor state to ONNX with input ``obs`` = flat history."""
    from pathlib import Path

    policy = deterministic_policy(state)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        policy,
        policy.get_dummy_inputs(),
        str(output),
        input_names=["obs"],
        output_names=["actions"],
        opset_version=17,
        dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
        dynamo=False,
    )
    return policy


def deterministic_policy(state):
    model = nn.Module()
    model.history, model.frame_dim = HISTORY, BASE + WTW + 1
    model.obs_normalizer = nn.Identity()
    model.estimator = HIMEstimator(HISTORY, model.frame_dim)
    model.mlp = Branches(MLP(BASE + 19, 16, (256, 128, 96)))
    model.load_state_dict(
        {k: v for k, v in state.items() if not k.startswith("distribution.")}
    )
    model.distribution = _Identity()
    return _HIMExport(model).eval()


class _Identity:
    @staticmethod
    def as_deterministic_output_module():
        return nn.Identity()
