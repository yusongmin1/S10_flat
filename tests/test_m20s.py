"""M20S physics, load scheduling and command checks. Run from the project root."""
from types import SimpleNamespace

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

from src.tasks import M20S_TASK
from src.tasks.common import rewards
from src.tasks.common.robot import PLATFORMS, m20s_spec
from src.tasks.wtw.history import FRAME, FRAMES, LATENT, HistoryModel
from src.tasks.wtw.m20s import MAX_KG, STEP_KG
from src.tasks.wtw.wtw import GaitDrive

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def test_dynamics():
    m = m20s_spec().compile()
    assert m.nu == 0 and m.njnt == 17
    assert abs(m.body_mass.sum() - 1 - 34.525856) < 1e-6
    p = PLATFORMS["M20S"]
    assert (p.kp, p.kd, p.leg_limit, p.wheel_limit) == (80., 2., 140., 28.5)
    np.testing.assert_allclose(m.body("payload").inertia, [.0075, .0174, .0195])


def test_policy():
    obs = {"actor": torch.randn(8, FRAMES, FRAME)}
    net = HistoryModel(obs, {"actor": ["actor"]}, "actor", 16, obs_normalization=True)
    net.update_normalization(obs)
    net.eval()
    y = net(obs)
    assert y.shape == (8, 16)
    x = obs["actor"].flatten(1)
    torch.testing.assert_close(net.as_onnx(False)(x), y)
    assert net.mlp[0](net.obs_normalizer(x)).shape == (8, FRAME + LATENT)
    altered = obs["actor"].clone()
    altered[:, :-1] = 0
    assert not torch.allclose(net({"actor": altered}), y)
    y.square().mean().backward()
    assert net.mlp[0].encoder[0].weight.grad.abs().sum() > 0


def test_curriculum():
    cfg = load_env_cfg(M20S_TASK)
    assert cfg.sim.mujoco.timestep == .005 and cfg.decimation == 4
    assert all(a.delay_max_lag == 3 for a in cfg.scene.entities["robot"].articulation.actuators)
    c = cfg.commands["twist"].build(SimpleNamespace(num_envs=1024, device="cpu"))
    ids = torch.arange(c.num_envs)
    done = torch.ones_like(ids, dtype=torch.bool)
    c.ticks[:] = 500
    c.advance(ids, done, ~done, 1000)
    assert c.trials == 0  # abbreviated initialization
    for i in range(16):
        c.kg[:] = c.cap
        c.good[:] = 800
        c.samples[:] = 1000
        c.ticks[:] = 1000
        c.advance(ids, done, ids >= 768, 1000)
        assert c.cap == min(MAX_KG, (i + 1) * STEP_KG)
    c.sample(ids)
    assert (c.kg == 35).any() and (c.kg == 0).any()
    assert ((c.kg > 0) & (c.kg < c.cap)).any()
    c.kg[:] = 0.
    c.ticks[:] = 1000
    c.advance(ids, done, done, 1000)
    assert c.trials == 0 and c.cap == 35  # light replay cannot demote
    c.kg[:] = 35
    c.advance(ids, done, done, 1000)
    assert c.cap == 32.5
    c.kg[:] = c.cap
    c.good[:] = c.samples[:] = 900
    c.advance(ids, done, ids >= 512, 1000)
    assert c.cap == 32.5 and c.last_rate == .5


def test_fixed_payload():
    cfg = load_env_cfg(M20S_TASK, play=True).commands["twist"]
    env = SimpleNamespace(num_envs=2, device="cpu")
    cfg.payload_kg = 50.
    c = cfg.build(env)
    c.sample(torch.arange(2))
    assert (c.kg == 50.).all()
    for kg in (-1., float("inf"), float("nan")):
        cfg.payload_kg = kg
        with np.testing.assert_raises(ValueError):
            cfg.build(env)


def test_reset_promotion():
    cfg = load_env_cfg(M20S_TASK)
    cfg.scene.num_envs = 128
    cfg.seed = 123
    env = ManagerBasedRlEnv(cfg, device=DEVICE)
    try:
        env.reset()
        c = env.command_manager.get_term("twist")
        assert c.cap == 0 and not c.kg.any()
        model = env.sim.model
        base = env.sim.mj_model.body("robot/base_link").id
        original = model.body_mass[:, base].clone()
        # Feed a successful episode history into the actual mjlab auto-reset.
        env.episode_length_buf[:] = env.max_episode_length - 1
        c.ticks[:] = env.max_episode_length - 1
        c.good[:] = c.samples[:] = 800
        _, _, term, timeout, _ = env.step(torch.zeros(128, 16, device=DEVICE))
        assert timeout.all() and not term.any()
        assert c.cap == STEP_KG and (c.kg == STEP_KG).any()
        torch.testing.assert_close(model.body_mass[:, c.body_id], c.kg)
        torch.testing.assert_close(model.body_mass[:, base], original)
        torch.testing.assert_close(model.body_subtreemass[:, base], model.body_mass.sum(1))
        assert not c.ticks.any()
    finally:
        env.close()


def test_loaded_rollout():
    cfg = load_env_cfg(M20S_TASK, play=True)
    cfg.scene.num_envs = 4
    env = ManagerBasedRlEnv(cfg, device=DEVICE)
    try:
        obs, _ = env.reset()
        assert obs["actor"].shape == obs["critic"].shape == (4, FRAMES, FRAME)
        assert env.sim.mj_model.nu == 16
        c = env.command_manager.get_term("twist")
        model = env.sim.model
        body = c.body_id
        assert (model.body_mass[:, body] == 35.).all()
        np.testing.assert_allclose(model.body_mass.sum(1).cpu().numpy(), 69.525856, atol=2e-5)
        moments = model.body_mass.new_tensor([.0075, .0174, .0195]) * 35
        torch.testing.assert_close(model.body_inertia[:, body], moments.expand(4, -1))
        base = env.sim.mj_model.body("robot/base_link").id
        torch.testing.assert_close(model.body_subtreemass[:, base], model.body_mass.sum(1))
        # Partial reset must leave the other worlds untouched.
        c.cfg.payload_kg = 0.
        env.reset(env_ids=torch.tensor([3], device=DEVICE))
        assert model.body_mass[:, body].tolist() == [35., 35., 35., 0.]
        assert model.body_inertia[3, body].count_nonzero() == 0
        torch.testing.assert_close(model.body_subtreemass[:, base], model.body_mass.sum(1))
        # Identical initial measurements, speed commands and actions at 0 and 35 kg
        # must produce identical network inputs and motor targets before motion.
        c.buf[:] = c.buf.new_tensor([.8, .15, .25])
        c.time_left.fill_(float("inf"))
        env.observation_manager.reset()
        obs = env.observation_manager.compute(update_history=True)
        drive = rewards.drive(env)
        assert type(drive) is GaitDrive
        for group in ("actor", "critic"):
            torch.testing.assert_close(obs[group][0], obs[group][3])
            torch.testing.assert_close(obs[group][:, :1].expand_as(obs[group]), obs[group])
        action = torch.linspace(-.3, .3, 16, device=DEVICE).expand(4, -1)
        obs, reward, terminated, _, _ = env.step(action)
        assert not terminated.any() and torch.isfinite(reward).all()
        for target in (drive.leg_target, drive.wheel_target):
            torch.testing.assert_close(target[0], target[3])
        # Earlier slots stay unchanged while the new physical response is observable.
        torch.testing.assert_close(obs["actor"][0, :-1], obs["actor"][3, :-1])
        assert not torch.allclose(obs["actor"][0, -1], obs["actor"][3, -1])
        torch.testing.assert_close(obs["actor"][:, -1, 37:53], action)
        before = obs["actor"][0].clone()
        obs, _ = env.reset(env_ids=torch.tensor([3], device=DEVICE))
        torch.testing.assert_close(before, obs["actor"][0])
        torch.testing.assert_close(obs["actor"][3], obs["actor"][3, -1:].expand(FRAMES, -1))
        assert not obs["actor"][3, :, 37:53].any()
    finally:
        env.close()


if __name__ == "__main__":
    test_dynamics()
    test_policy()
    test_curriculum()
    test_fixed_payload()
    test_reset_promotion()
    test_loaded_rollout()
    print("M20S payload checks passed")
