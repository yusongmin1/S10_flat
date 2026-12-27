"""Deterministic checks for the platform state machine and M20 model migration."""
from math import pi
from types import SimpleNamespace

import torch
from mjlab.tasks.registry import load_env_cfg

from src.tasks import CLIMB_TASK
from src.tasks.climb.climb import invalid_physics, track
from src.tasks.climb.climb_runner import extend_flat
from src.tasks.climb.course import (
    APPROACH, UP_FIRST, UP_LAST, TOP, DOWN_FIRST, DOWN_LAST, LANDED,
    CourseCfg, advance_level,
)


def make_course(n=2, fraction=0.):
    cfg = CourseCfg(resampling_time_range=(3., 5.), flat_fraction=fraction)
    return cfg.build(SimpleNamespace(num_envs=n, device="cpu"))


def test_split():
    cfg = load_env_cfg(CLIMB_TASK)
    assert cfg.sim.mujoco.timestep == .005 and cfg.decimation == 4
    for actuator in cfg.scene.entities["robot"].articulation.actuators:
        assert actuator.delay_max_lag == 3
    c = cfg.commands["twist"].build(SimpleNamespace(num_envs=cfg.scene.num_envs, device="cpu"))
    assert (~c.climb).sum() == 612
    assert (c.climb & ~c.reverse).sum() == c.reverse.sum() == 714
    c._resample_command(torch.arange(c.num_envs))
    assert (c.command[~c.climb, 1:].abs() > 0).any()
    assert not c.command[c.climb, 1:].any()
    speed = (c.command[:, 0] * c.sign)[c.climb]
    assert speed.min() >= .45 and speed.max() <= 1.15
    assert (c.yaw[c.reverse] == pi).all() and not c.yaw[~c.reverse].any()
    assert c.order[612:614].tolist() == [[0, 1, 2, 3], [2, 3, 0, 1]]
    c.buf[:, 0] = c.sign
    data = SimpleNamespace(heading_w=c.yaw.clone(), root_link_lin_vel_w=torch.zeros(c.num_envs, 3),
                           root_link_ang_vel_w=torch.zeros(c.num_envs, 3),
                           root_link_lin_vel_b=torch.zeros(c.num_envs, 3),
                           root_link_ang_vel_b=torch.zeros(c.num_envs, 3))
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)},
                          command_manager=SimpleNamespace(get_term=lambda _: c, get_command=lambda _: c.buf))
    data.root_link_lin_vel_w[612:615, 0] = torch.tensor([2., 1., -.5])
    torch.testing.assert_close(track(env, False)[612:615], torch.tensor([1., 1., -.5]) / 1.00001)
    data.heading_w[613] = -pi
    torch.testing.assert_close(track(env, True)[612:614], torch.ones(2))


def test_invalid_physics():
    data = SimpleNamespace(qpos=torch.zeros(4, 23), qvel=torch.zeros(4, 22))
    data.qpos[1, 2] = float("nan")
    data.qvel[2, 4] = float("inf")
    data.qvel[3, 12] = -400.
    env = SimpleNamespace(sim=SimpleNamespace(data=data))
    assert invalid_physics(env).tolist() == [False, True, True, True]


def test_stages():
    c = make_course()
    c.height.fill_(.3)
    counts = torch.zeros_like(c.pulses, dtype=torch.long)

    def tick(x, z, hit=False, deck=(0, 0, 0, 0), ground=(0, 0, 0, 0), upright=True):
        def pair(v):
            return torch.tensor(v).repeat(2, 1)
        c.advance(pair(x), torch.zeros(2, 4), pair(z), pair(deck).bool(), pair(ground).bool(),
                  torch.full((2,), hit), torch.full((2,), upright))
        counts.add_(c.pulses)
        assert (c.flags.sum(1) <= 1).all()

    start = [-.09, -.09, -.63, -.63]
    tick(start, [.09]*4)
    assert (c.stage == APPROACH).all()
    tick(start, [.09]*4, hit=True)
    assert (c.stage == UP_FIRST).all()
    tick([.11, .09, -.4, -.4], [.39, .39, .09, .09])
    assert c.progress.min() > 0
    tick([.11, .11, -.4, -.4], [.39, .29, .09, .09])
    assert not c.progress.any() and not counts.any()
    tick([.11, .11, -.4, -.4], [.39, .39, .09, .09])
    assert (c.stage == UP_LAST).all()
    tick([.48, .48, -.06, -.06], [.39, .39, .31, .32], deck=[1, 1, 0, 0])
    assert (counts[:, :2] == 1).all() and c.active.all()
    for _ in range(6):
        tick([.8, .8, .26, .26], [.39]*4, deck=[1]*4, upright=False)
    assert (c.stage == UP_LAST).all()
    for _ in range(5):
        tick([.8, .8, .26, .26], [.39]*4, deck=[1]*4)
    assert (c.stage == TOP).all() and not c.active.any()
    tick([2.9, 2.9, 2.36, 2.36], [.39]*4)
    assert (c.stage == DOWN_FIRST).all()
    tick([3.2, 3.2, 2.66, 2.66], [.09, .09, .39, .39], ground=[1, 1, 0, 0])
    assert (c.stage == DOWN_LAST).all()
    for _ in range(10):
        tick([3.8, 3.8, 3.26, 3.26], [.09]*4, ground=[1]*4)
    assert (c.stage == LANDED).all() and not c.active.any()
    assert (counts == 1).all()


def test_curriculum():
    level = torch.tensor([0, 3, 38, 39])
    streak = torch.tensor([-2, -2, 1, 0])
    mode = torch.zeros(4, dtype=torch.bool)
    level, streak, mode = advance_level(level, streak, mode, torch.tensor([False, False, True, False]))
    assert level[:3].tolist() == [0, 2, 39] and not streak.any()
    assert mode.tolist() == [False, False, False, True]
    for i in range(2):
        level, streak, mode = advance_level(level, streak, mode, torch.ones_like(mode))
        assert level[0] == i and mode[2:].all()
        assert level.min() >= 0 and level.max() <= 39
    for i in range(3):
        level, streak, mode = advance_level(level, streak, mode, torch.zeros_like(mode))
        assert level[0] == int(i < 2)


def test_migration():
    state = {}
    for name in ("actor", "critic"):
        net = {"mlp.0.weight": torch.randn(16, 53)}
        for stat in ("_mean", "_var", "_std"):
            net["obs_normalizer." + stat] = torch.rand(1, 53)
        state[name + "_state_dict"] = net
    old = state["actor_state_dict"]["mlp.0.weight"]
    state["optimizer_state_dict"] = {"state": {0: {"exp_avg": old.clone(), "step": torch.tensor(7.)}}}
    extend_flat(state)
    new = state["actor_state_dict"]["mlp.0.weight"]
    assert new.shape == (16, 59) and not new[:, 53:].any()
    assert torch.equal(old, new[:, :53])
    assert torch.equal(state["optimizer_state_dict"]["state"][0]["exp_avg"], new)


if __name__ == "__main__":
    test_split()
    test_invalid_physics()
    test_stages()
    test_curriculum()
    test_migration()
    print("M20 climb checks passed")
