"""Train S10 spin policies with clipped PPO, GAE and random phase resets."""

import argparse
from pathlib import Path
import time
import torch
from torch import nn
from .sim import ACT, OBS, Batch


def net(out):
    n = nn.Sequential(
        nn.Linear(OBS, 128), nn.ELU(), nn.Linear(128, 96), nn.ELU(), nn.Linear(96, out)
    )
    nn.init.orthogonal_(n[-1].weight, gain=0.05 if out == ACT else 1.0)
    nn.init.zeros_(n[-1].bias)
    return n


def train(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    balance = args.stage == "balance"
    env = Batch(
        args.envs,
        args.seed,
        args.threads,
        balance,
        args.stage in ("soft", "single", "single_warmup"),
        args.stage if args.stage.startswith("single") else False,
    )
    actor, critic = net(ACT), net(1)
    opt = torch.optim.Adam(
        [{"params": actor.parameters()}, {"params": critic.parameters(), "lr": 0.002}],
        lr=0.001,
    )
    start = 0
    args.out.mkdir(exist_ok=True, parents=True)
    if args.resume:
        state = torch.load(args.resume, weights_only=True)
        actor.load_state_dict(state["actor"])
        critic.load_state_dict(state["critic"])
        opt.load_state_dict(state["optim"])
        start = state["iteration"]
    H, N = args.horizon, args.envs
    ob = torch.empty(H, N, OBS)
    act, means = torch.empty(2, H, N, ACT)
    rew, done, val, adv = torch.empty(4, H, N)
    now = time.perf_counter()
    lr = 0.001
    for it in range(start + 1, start + args.iters + 1):
        std = max(
            args.min_std,
            0.28 * (0.998**it) if balance else 0.20 * (0.998 ** (it - 250)),
        )
        if args.stage == "single_warmup":
            std = max(args.min_std, 0.128 * (0.997 ** (it - 1300)))
        if args.stage == "single":
            std = max(args.min_std, 0.083 * (0.997 ** (it - 1500)))
        if balance:
            level = min(1.0, 0.2 + it / 400)
        elif args.stage == "spin":
            level = 1.0 + 2.0 * max(0.0, 1.0 - (it - 250) / 400)
        else:
            level = -1.0
        scale = torch.tensor([1.0, 1.0, 1.0, 0.72] * 4) * std
        with torch.no_grad():
            for t in range(H):
                ob[t].copy_(torch.from_numpy(env.obs))
                means[t] = actor(ob[t])
                act[t] = means[t] + torch.randn(N, ACT) * scale
                _, reward, end = env.step(act[t].numpy(), level=level)
                rew[t].copy_(torch.from_numpy(reward))
                done[t].copy_(torch.from_numpy(end))
            val.copy_(critic(ob).squeeze(-1))
            last = critic(torch.from_numpy(env.obs)).squeeze(-1)
            gae = 0.0
            for t in reversed(range(H)):
                gae = rew[t] - val[t] + 0.987 * (1 - done[t]) * (last + 0.95 * gae)
                adv[t] = gae
                last = val[t]
            returns = (adv + val).flatten()
            advantages = ((adv - adv.mean()) / (adv.std() + 1e-6)).flatten()
            old = means.flatten(0, 1)
            actions = act.flatten(0, 1)
            observations = ob.flatten(0, 1)
            old_log = -0.5 * ((actions - old) / scale).square().sum(1)
        for epoch in range(5):
            for ix in torch.randperm(N * H).chunk(4):
                pred = actor(observations[ix])
                change = (pred - old[ix]) / scale
                kl = 0.5 * change.detach().square().sum(1).mean().item()
                if balance:
                    if kl > 0.035:
                        lr = max(0.000015, lr / 1.4)
                    elif kl < 0.009 and kl > 1e-8:
                        lr = min(0.002, lr * 1.25)
                elif kl > 0.04:
                    lr = max(0.00004, lr / 1.4)
                elif kl < 0.012 and kl > 1e-8:
                    lr = min(0.00055, lr * 1.16)
                opt.param_groups[0]["lr"] = lr
                ratio = (
                    -0.5 * ((actions[ix] - pred) / scale).square().sum(1) - old_log[ix]
                ).exp()
                a = advantages[ix]
                loss = -torch.minimum(a * ratio, a * ratio.clamp(0.8, 1.2)).mean()
                value_loss = (
                    (critic(observations[ix]).flatten() - returns[ix]).square().mean()
                )
                opt.zero_grad(set_to_none=True)
                (loss + value_loss).backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                nn.utils.clip_grad_norm_(critic.parameters(), 2.0)
                opt.step()
        if it % 10 == 0 or it == start + 1:
            elapsed = time.perf_counter() - now
            print(
                f"{it} steps={it * N * H} fps={int((it - start) * N * H / elapsed)} reward={rew.mean():.4f} resets={done.sum():.0f} pitch_err={ob[:, :, 4].abs().mean() / 4:.3f} yaw_err={ob[:, :, 6].abs().mean() / 0.4:.3f} std={std:.3f} lr={lr:.6f} kl={kl:.4f}",
                flush=True,
            )
        if it % 50 == 0 or it == start + args.iters:
            torch.save(
                dict(
                    stage=args.stage,
                    iteration=it,
                    actor=actor.state_dict(),
                    critic=critic.state_dict(),
                    optim=opt.state_dict(),
                ),
                args.out / f"model_{it}.pt",
            )
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage",
        choices=["balance", "spin", "refine", "soft", "single_warmup", "single"],
        default="balance",
    )
    p.add_argument("--iters", type=int, default=250)
    p.add_argument("--envs", type=int, default=192)
    p.add_argument("--horizon", type=int, default=32)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--out", type=Path, default=Path("logs/spin"))
    p.add_argument("--resume", type=Path)
    p.add_argument("--min-std", type=float, default=0.075)
    train(p.parse_args())
