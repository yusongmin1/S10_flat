"""Uninterrupted S10 quad -> biped -> opposite -> quad tests, including a moving entry."""

import argparse
import math
from pathlib import Path
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from src.tasks import STAND_TASK
from src.tasks.stand.him import deterministic_policy
from src.tasks.spin.mdp import drive, state
from src.tasks.spin.switch import loads
from evaluate import latest


def support_ok(a, cmd, mode, p, r, h, load):
    upright = (
        (p > 1.30)
        & (r.abs() < 0.35)
        & (h > 0.38)
        & (load[:, 2:].amin(1) > 4)
        & (load[:, :2].sum(1) < 2)
        & (a.cmd[:, 2] > 0.5)
        & (a.side == 3 - 2 * mode)
    )
    quad = cmd.flat & (p.abs() < 0.25) & (r.abs() < 0.25) & (h > 0.29)
    good = torch.where(mode == 0, quad, upright)
    return good


def automatic(env, pi, interval, cycles=5):
    """Exercise the actual sampler and count consecutive, reset-free switches."""
    obs, _ = env.reset()
    a = drive(env)
    cmd = a.control
    d = env.scene["robot"].data
    alive = torch.ones_like(cmd.flat)
    passed = 0
    steps = round(interval / env.step_dt)
    window = round(1 / env.step_dt)
    lead = round(0.6 / env.step_dt)
    for _ in range(lead):
        obs, _, done, trunc, _ = env.step(pi(obs["actor"].flatten(1)))
        alive &= ~(done | trunc)
    for i in range(cycles):
        hits = torch.zeros_like(cmd.request)
        mode = cmd.request.clone()
        for step in range(steps - 1):
            obs, _, done, trunc, _ = env.step(pi(obs["actor"].flatten(1)))
            alive &= ~(done | trunc)
            if step >= steps - 1 - window:
                p, r, *_ = state(env)
                hits += (
                    support_ok(a, cmd, mode, p, r, d.root_link_pos_w[:, 2], loads(env))
                    & alive
                )
        success = int(((hits >= 0.9 * window) & alive).sum())
        passed += success
        print(
            f"switch {i + 1} valid={int(alive.sum())} passed={success} modes={torch.bincount(mode).cpu().tolist()}"
        )
        obs, _, done, trunc, _ = env.step(pi(obs["actor"].flatten(1)))
        alive &= ~(done | trunc)
    print("total", passed, env.num_envs * cycles)
    return passed == env.num_envs * cycles


@torch.inference_mode()
def evaluate(path, device, interval=3.0, yaw=2.0, full=False, random=False):
    cfg = load_env_cfg(STAND_TASK, play=True)
    speeds = [
        (0.0, 0.0),
        (0.0, yaw),
        (0.0, -yaw),
        (0.35, 0.0),
        (-0.35, 0.0),
        (0.25, 0.55),
    ]
    if full:
        speeds += [(0.0, s) for s in (-4.0, -3.0, -1.0, 1.0, 3.0, 4.0)]
    cases = [
        (end, v, w, moving)
        for moving in (False, True)
        for end in (1, 2)
        for v, w in speeds
    ]
    cfg.scene.num_envs = len(cases)
    if random:
        if interval != 3.0:
            raise ValueError(
                "Random evaluation uses the training interval of three seconds"
            )
        cfg.seed = 125
        cfg.scene.num_envs = 256
        cfg.commands["mode"].automatic = True
    env = ManagerBasedRlEnv(cfg, device=device)
    try:
        checkpoint = path or latest("s10_stand_him")
        print(checkpoint)
        pi = deterministic_policy(
            torch.load(checkpoint, map_location="cpu", weights_only=False)[
                "actor_state_dict"
            ]
        ).to(device)
        if random:
            return automatic(env, pi, interval)
        env.reset()
        cmd = env.command_manager.get_term("mode")
        a = drive(env)
        d = env.scene["robot"].data
        end, v, w, moving = torch.tensor(cases, device=device).T
        zero = torch.zeros_like(v)
        valid = torch.ones_like(v, dtype=torch.bool)
        results = []
        for name, tm, mode, vx, vy, wz in [
            ("entry", 1.2, zero, moving * 0.45, zero, zero),
            ("rise", interval, end, v, zero, w),
            ("swap", interval, 3 - end, v, zero, w),
            ("land", interval, zero, 0.45 * moving, 0.12 * moving, 0.4 * moving),
        ]:
            cmd.request.copy_(mode.long())
            cmd.velocity.copy_(torch.stack((vx, vy, wz), 1))
            cmd._update_command(None)
            obs = env.observation_manager.compute(update_history=True)
            rows = []
            for t in range(round(tm / env.step_dt)):
                action = pi(obs["actor"].flatten(1))
                obs, _, done, timeout, _ = env.step(action)
                valid &= ~(done | timeout)
                p, r, rate, _, _, vel, lat, _ = state(env)
                load = loads(env)
                h = d.root_link_pos_w[:, 2]
                good = support_ok(a, cmd, mode, p, r, h, load)
                rows.append(
                    torch.cat(
                        (
                            torch.stack(
                                (
                                    valid,
                                    good,
                                    p,
                                    h,
                                    vel * a.side,
                                    lat,
                                    rate * a.side,
                                    d.joint_vel[:, a.legs].abs().mean(1),
                                    done,
                                ),
                                1,
                            ),
                            d.joint_pos[:, a.legs],
                            d.root_link_pos_w[:, :2],
                            a.order(d.body_link_pos_w[:, a.centers, :2])[:, 2:].mean(1),
                        ),
                        1,
                    )
                )
            data = torch.stack(rows).cpu()
            assert torch.isfinite(data).all()
            tail = data[-round(1.0 / env.step_dt) :]
            ok = tail[:, :, 1].mean(0)
            alive = data[-1, :, 0].bool()
            error = tail[:, :, 4:7] - torch.stack((vx, vy, wz), 1).cpu()
            joint_range = (tail[:, :, 9:21].amax(0) - tail[:, :, 9:21].amin(0)).mean(1)
            # The torso describes a small circle about the load-bearing axle.
            # Report the axle's excursion separately from torso velocity.
            drift = (tail[:, :, 21:23] - tail[:1, :, 21:23]).norm(dim=2).amax(0)
            axle = (tail[:, :, -2:] - tail[:1, :, -2:]).norm(dim=2).amax(0)
            passed = alive & (ok >= 0.9)
            results.append(passed)
            print(
                f"{name} valid={int(alive.sum())}/{len(cases)} passed={int(passed.sum())} resets={int(data[:, :, 8].sum())}"
            )
            for i, (initial, u, omega, moving_start) in enumerate(cases):
                if not full and moving_start:
                    continue
                h = tail[:, i].mean(0)
                print(
                    f"{name} {int(mode[i])} in={int(moving_start)} vx={float(vx[i]):+.2f} w={float(wz[i]):+.2f} "
                    f"ok={ok[i]:.0%} pitch={h[2]:.2f} z={h[3]:.2f} out=({h[4]:+.2f},{h[5]:+.2f},{h[6]:+.2f}) "
                    f"dq={h[7]:.2f} range={joint_range[i]:.3f} drift={drift[i]:.2f} axle={axle[i]:.3f}"
                    if alive[i]
                    else f"{name} {i} invalid"
                )
            if alive.any():
                print(
                    "MAE",
                    error[:, alive].abs().mean((0, 1)).tolist(),
                    "avg joint speed",
                    float(tail[:, alive, 7].mean()),
                )
            if name in ("rise", "swap"):
                for label, mask in (
                    ("still", (v == 0) & (w == 0)),
                    ("spin", (v == 0) & (w != 0)),
                    ("drive", v != 0),
                ):
                    use = mask.cpu() & passed
                    if use.any():
                        print(
                            f"{name} {label} n={int(use.sum())} mean_range={joint_range[use].mean():.4f} "
                            f"axle={axle[use].mean():.3f} max_axle={axle[use].max():.3f} "
                            f"vx_mae={error[:, use, 0].abs().mean():.3f} yaw_mae={error[:, use, 2].abs().mean():.3f}"
                        )
        complete = torch.stack(results).all(0)
        print("ALL", int(complete.sum()), "/", len(cases))
        return bool(complete.all())
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--interval", type=float, default=3.0)
    p.add_argument("--yaw", type=float, default=2.0)
    p.add_argument("--full", action="store_true")
    p.add_argument(
        "--random",
        action="store_true",
        help="Run the automatic sampler for five changes in each of 256 environments",
    )
    args = p.parse_args()
    if not math.isfinite(args.interval) or args.interval < 1:
        p.error("interval must allow at least the one-second scoring window")
    if not evaluate(
        args.checkpoint, args.device, args.interval, args.yaw, args.full, args.random
    ):
        raise SystemExit(1)
