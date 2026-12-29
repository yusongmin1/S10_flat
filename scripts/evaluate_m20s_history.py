"""Matched closed-loop history ablations for one immutable M20S checkpoint."""
import argparse
import csv
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from evaluate import CASES, latest
from src.tasks import M20S_TASK, M20S_EXPERIMENT
from src.tasks.common import rewards
from src.tasks.wtw.history import FRAME
from src.tasks.wtw.m20s import PayloadCfg, PayloadTwist, valid_payload

MODES = ("history", "repeat", "zero")
FIELDS = ("vx", "vy", "wz", "xy_err", "yaw_err", "tilt_deg", "abs_vz", "height")


class MatchedTwist(PayloadTwist):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.block = self.num_envs // len(MODES)
        self.schedule = []
        ids = torch.arange(self.block, device=self.device)
        for _ in range(5):
            super()._resample_command(ids)
            self.buf[:len(CASES)] = self.buf.new_tensor(CASES)
            self.schedule.append(self.buf[:self.block].clone())
        self.schedule = torch.stack(self.schedule)

    def _resample_command(self, env_ids):
        segment = self.command_counter[env_ids].clamp_max(4)
        self.buf[env_ids] = self.schedule[segment, env_ids % self.block]
        self.age[env_ids] = 0


class MatchedCfg(PayloadCfg):
    def build(self, env):
        return MatchedTwist(self, env)


def save_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def evaluate(path, n, seed, kg, device):
    cfg = load_env_cfg(M20S_TASK, play=True)
    agent = load_rl_cfg(M20S_TASK)
    fixed = len(CASES)
    block = fixed + n
    cfg.scene.num_envs = len(MODES) * block
    cfg.seed = seed
    cfg.episode_length_s = 21.  # read 20 s metrics before auto-reset
    cfg.commands["twist"] = MatchedCfg(model="M20S", payload_kg=kg,
                                       resampling_time_range=(3.99, 3.99))
    base = ManagerBasedRlEnv(cfg, device=device)
    env = RslRlVecEnvWrapper(base, clip_actions=agent.clip_actions)
    try:
        runner = MjlabOnPolicyRunner(env, asdict(agent), device=device)
        runner.load(str(path), load_cfg={"actor": True}, map_location=device)
        policy = runner.get_inference_policy(device=device)
        c = base.command_manager.get_term("twist")
        assert (base.sim.model.body_mass[:, c.body_id] == kg).all()
        assert base.step_dt == .02
        robot = base.scene["robot"]
        d = robot.data
        gen = torch.Generator(device=device).manual_seed(seed)
        # Ten nominal commands and n paired trials, in three identical blocks.
        def perturb(bounds):
            scales = c.buf.new_tensor(bounds)
            x = 2 * torch.rand(block, len(bounds), device=device, generator=gen) - 1
            x[:fixed] = 0
            return (x * scales).repeat(len(MODES), 1)

        robot.write_joint_position_to_sim(d.joint_pos + perturb([.10] * 16))
        base.sim.forward()
        base.observation_manager.reset()
        obs = base.observation_manager.compute(update_history=True)["actor"]
        torch.testing.assert_close(obs[:block].repeat(3, 1, 1), obs)
        steps = torch.zeros_like(c.ticks)
        sums = torch.zeros(len(steps), len(FIELDS), device=device)
        counts = torch.zeros_like(steps)
        is_fixed = torch.arange(len(steps), device=device) % block < fixed
        probes = []
        for i in range(1000):
            # Policy inputs are unchanged except for the ablated temporal features.
            raw = obs.clone()
            raw[block:2*block] = obs[block:2*block, -1:].expand(-1, obs.size(1), -1)
            fused = policy.mlp[0](policy.obs_normalizer(raw.flatten(1)))
            fused[2*block:, FRAME:] = 0
            actions = policy.mlp[1](fused)
            if i in (0, 110):
                torch.testing.assert_close(actions[:block], policy({"actor": obs[:block]}))
                torch.testing.assert_close(actions[block:2*block], policy({"actor": raw[block:2*block]}))
            if i % 50 == 25:
                # Same-state action sensitivity, independent of diverging trajectories.
                no_z = fused[:block].clone()
                no_z[:, FRAME:] = 0
                repeated = policy({"actor": obs[:block, -1:].expand(-1, obs.size(1), -1)})
                probes.append(torch.stack([(actions[:block] - a).square().mean(1)
                                           for a in (repeated, policy.mlp[1](no_z))], 1))
            if i % 200 == 150:
                delta = perturb([.5, .5, .2, .52, .52, .78])
                robot.write_root_link_velocity_to_sim(d.root_link_vel_w + delta)
            command = c.buf.clone()
            if i % 200 == 0:
                expected = c.schedule[i // 200].repeat(3, 1)
                assert ((expected == command).all(1) | (steps > 0)).all()
            output, reward, done, _ = env.step(actions)
            obs = output["actor"]
            steps.masked_fill_(done.bool() & (steps == 0), i+1)
            v = rewards.velocity(base)
            err = v - command
            values = torch.cat((v, torch.stack([
                err[:, :2].norm(dim=1), err[:, 2].abs(),
                (-d.projected_gravity_b[:, 2]).clamp(-1., 1.).acos().rad2deg(),
                d.root_link_lin_vel_w[:, 2].abs(), d.root_link_pos_w[:, 2]
                - base.scene.env_origins[:, 2]], 1)), 1)
            valid = (steps == 0) & torch.where(is_fixed, 50 <= i < 250, i % 200 >= 30)
            sums += values * valid[:, None]
            counts += valid
            if i == 249:
                fixed_end = steps.clone()
        assert torch.isfinite(sums).all()
        steps = torch.where(is_fixed, fixed_end, steps)
        success = (steps == 0) & (c.good >= .7 * c.samples)
        assert (c.samples[(steps == 0) & ~is_fixed] == 850).all()
        means = (sums / counts.clamp_min(1)[:, None]).cpu().view(3, block, -1)
        steps, success = (x.cpu().view(3, block) for x in (steps, success))
        quality = (c.good / c.samples.clamp_min(1)).cpu().view(3, block)
        common = (steps == 0).all(0)
        common[:fixed] = False
        rows, summary = [], []
        print("Checkpoint", path, "kg", kg, "seed", seed)
        for j, mode in enumerate(MODES):
            for k in range(block):
                live = steps[j, k] == 0
                rows.append(dict(mode=mode, case=k if k < fixed else k-fixed,
                                 suite="fixed" if k < fixed else "switch",
                                 command=str(CASES[k]) if k < fixed else "",
                                 early_stop_s=round(float(steps[j,k])*.02, 2) if not live else "",
                                 passed=int(success[j,k]) if k >= fixed else "",
                                 good_fraction=float(quality[j,k]) if live and k >= fixed else "",
                                 **dict(zip(FIELDS, means[j,k].tolist() if live else [""]*len(FIELDS)))))
            summary.append(dict(mode=mode, trials=n, survived=int((steps[j,fixed:]==0).sum()),
                                passed=int(success[j,fixed:].sum()), common=int(common.sum()),
                                **dict(zip(FIELDS[3:],means[j,common].mean(0).tolist()[3:]))))
            print(summary[-1])
        for j in (1,2):
            win = success[0,fixed:] & ~success[j,fixed:]
            loss = success[j,fixed:] & ~success[0,fixed:]
            print(MODES[j], "history-only passes", int(win.sum()), "ablation-only passes", int(loss.sum()))
        print("Same-state change in raw action RMS (repeat, zero)",
              torch.stack(probes)[:,common].mean((0,1)).sqrt().tolist())
        out = path.parent / f"ablation_{path.stem}_{kg:g}kg_s{seed}_n{n}"
        out.mkdir(exist_ok=True)
        save_csv(out/"trials.csv", rows)
        save_csv(out/"summary.csv", summary)
        save_csv(out/"commands.csv", [dict(case=i, sequence=str(x))
                                      for i,x in enumerate(c.schedule[:,fixed:].transpose(0,1).tolist())])
        print(out)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--payload-kg", type=float, default=35.)
    p.add_argument("--trials", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    if not valid_payload(args.payload_kg) or args.trials < 1:
        p.error("Use a finite, nonnegative load and a positive number of trials.")
    evaluate(args.checkpoint or latest(M20S_EXPERIMENT), args.trials, args.seed, args.payload_kg, args.device)
