"""Interactive S10 spin commands in CPU MuJoCo with an exported actor."""

import argparse
import time
from queue import SimpleQueue

import mjlab  # noqa: F401  Register the tasks before loading the S10 robot module.
import mujoco
import numpy as np
import yaml

from deploy_mujoco_s10 import resolve_config, setup_camera
from deploy_mujoco_spin import SpinDeploy
from src.tasks.common.robot import PLATFORMS
from src.tasks import SWITCH_TASKS
from src.tasks.spin.switch import MODES, modes_for


class SwitchControl:
    def __init__(self, neutral, skill):
        self.modes = modes_for(skill)
        self.centered = skill == "double"
        self.neutral = neutral
        self.left = np.array([1.0, -1.0, 1.0, -1.0])
        self.reset()

    def reset(self, rate=0.0):
        self.leg_target = self.neutral.copy()
        self.wheel_target = np.zeros(4)
        self.loads = np.zeros(4)
        self.set("stand", rate)

    def set(self, mode, rate):
        if mode not in self.modes:
            raise ValueError(f"Choose one of {self.modes}")
        if not np.isfinite(rate) or abs(rate) <= 1e-4:
            mode = "stand"
        self.mode = mode
        self.side = -1 if mode.endswith("_front") else 1
        self.rate = 0.0 if mode == "stand" else np.clip(rate, -5.0, 5.0)
        self.code = np.eye(5)[MODES.index(mode.removesuffix("_front"))]

    def order(self, x):
        return np.roll(x, 2, axis=0) if self.side < 0 else x

    def mirror(self, x):
        return (self.order(x.reshape(4, 3)) * [1, self.side, self.side]).flatten()

    def process(self, action, arm, pitch, roll, offset=0.0):
        pair, diff = np.clip(action, -2.5, 2.5).reshape(2, 2, 4).transpose(1, 0, 2)
        legs = (
            pair[:, None, :3] + 0.55 * diff[:, None, :3] * self.left[:2, None]
        ).reshape(4, 3) * [0.25, 0.76, 0.64]
        legs[:, 0] *= self.left
        active = max(
            1 - self.code[0], np.clip((abs(pitch) + abs(roll) - 0.12) * 3, 0, 1)
        )
        limit = np.tile([0.59, 2.49, 2.68], 4)
        goal = np.clip(self.neutral + self.mirror(legs) * active, -limit, limit)
        self.leg_target += np.clip(0.19 * (goal - self.leg_target), -0.065, 0.065)
        wheel = (pair[:, None, 3] + diff[:, None, 3] * self.left[:2]).flatten()
        if self.centered:
            upright = np.clip((abs(pitch) - 0.55) / 0.65, 0.0, 1.0)
            common = wheel.reshape(2, 2).mean(1).repeat(2)
            correction = np.clip(2.4 * offset / 0.081, -8.0, 8.0)
            wheel = wheel - (0.35 + 0.48 * upright) * common + correction / 12
        self.wheel_target = (
            self.rate * arm / 0.081 + 12 * self.order(wheel) * self.side * active
        )


class SwitchDeploy(SpinDeploy):
    def __init__(self, task, policy):
        # Reuse only the physical model and camera configuration.
        with open(resolve_config("spin_double.yaml")) as f:
            self.cfg = yaml.safe_load(f)
        self.task = task
        platform = PLATFORMS["S10"]
        self.cfg["init_base_height"] = platform.height + 0.005
        self.cfg["policy_path"] = ""
        self.setup_sim(self.cfg, policy, (63, 65) if task == "spin-double" else 63)
        self.leg_bias = np.array(platform.standing_torque)
        h, k = platform.hip_y, platform.knee
        self.default_angles = np.array([0, h, k] * 2 + [0, -h, -k] * 2)
        self.controller = SwitchControl(self.default_angles, task.removeprefix("spin-"))
        # Old 63-input double models retain their original wheel mixing.
        self.controller.centered = self.policy.get_inputs()[0].shape[1] == 65
        self.reset(0.0)

    def center_error(self):
        axis = self.rotation()[:2, 1]
        lx, ly = axis / max(np.linalg.norm(axis), 1e-6)
        x, y = self.d.qpos[:2]
        return np.array([self.controller.side * (ly * x - lx * y), lx * x + ly * y])

    def observation(self):
        a = self.controller
        p, r, w, x, y, v, u, z = self.state()
        base = [
            a.rate * a.side * 0.25,
            p,
            r,
            w * 0.25,
            x * 0.3,
            y * 0.3,
            v,
            u,
            z,
            (self.d.qpos[2] - 0.38) * 5,
        ]
        obs = np.concatenate(
            (
                a.code,
                base,
                a.mirror(self.d.qpos[self.leg_q] - a.neutral),
                0.08 * a.mirror(self.d.qvel[self.leg_dq]),
                0.05 * a.order(self.d.qvel[self.wheel_dq]) * a.side,
                a.mirror(a.leg_target - a.neutral),
                3 * a.order(self.d.xpos[self.wheel_bodies, 2] - 0.081),
                a.order(a.loads) / 60,
            )
        )
        if a.centered:
            obs = np.concatenate((obs, 4 * self.center_error()))
        return obs.clip(-5, 5).astype(np.float32)[None]

    def control_step(self):
        a = self.controller
        action = self.policy.run(None, {self.input_name: self.observation()})[0][0]
        arm = (self.d.xpos[self.wheel_bodies] - self.d.qpos[:3]) @ self.rotation()[:, 1]
        a.process(
            action,
            arm,
            *self.state()[:2],
            self.center_error()[0] if a.centered else 0.0,
        )
        a.loads.fill(0.0)
        for _ in range(self.decimation):
            self.apply_pd()
            mujoco.mj_step(self.m, self.d)
            a.loads += self.wheel_forces() / self.decimation
            reason = self.collision()
            if reason:
                return reason
        mujoco.mj_forward(self.m, self.d)
        p, r, *_ = self.state()
        if (
            not np.isfinite(self.d.qpos).all()
            or abs(p) > 1.87
            or abs(r) > 0.85
            or self.d.qpos[2] < 0.17
        ):
            return "unsafe posture"
        if self.gap() < 0.185:
            return "wheel separation"

    def interactive(self, speed):
        import mujoco.viewer

        keys = SimpleQueue()
        mode = "stand"
        modes = self.controller.modes
        print(
            ", ".join(f"{i} {name}" for i, name in enumerate(modes)),
            "F reverses direction. [ and ] adjust speed.",
        )
        with mujoco.viewer.launch_passive(
            self.m, self.d, key_callback=keys.put
        ) as viewer:
            setup_camera(viewer, self.cfg, self.base_id)
            while viewer.is_running():
                start = time.monotonic()
                while not keys.empty():
                    key = keys.get()
                    if ord("0") <= key < ord("0") + len(modes):
                        mode = modes[key - ord("0")]
                    elif key == ord("F"):
                        speed = -speed
                    elif key in (ord("["), ord("]")):
                        speed = np.clip(
                            speed + (0.25 if key == ord("]") else -0.25), -5.0, 5.0
                        )
                    self.controller.set(mode, speed)
                    print(mode, speed)
                failure = self.control_step()
                if failure:
                    print("Reset:", failure)
                    self.reset(0.0)
                    mode = "stand"
                viewer.sync()
                time.sleep(max(0.0, self.control_dt - (time.monotonic() - start)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=SWITCH_TASKS, required=True)
    parser.add_argument("--policy")
    parser.add_argument("--speed", type=float, default=4.0)
    parser.add_argument(
        "--headless", choices=MODES, help="hold a single mode without opening a window"
    )
    parser.add_argument("--seconds", type=float, default=3.0)
    args = parser.parse_args()
    if args.headless and args.headless not in modes_for(
        args.task.removeprefix("spin-")
    ):
        parser.error(f"{args.headless} unavailable in {args.task}")
    sim = SwitchDeploy(args.task, args.policy)
    if args.headless is None:
        sim.interactive(args.speed)
    else:
        sim.controller.set(args.headless, args.speed)
        for step in range(round(args.seconds / sim.control_dt)):
            reason = sim.control_step()
            if reason:
                raise SystemExit(f"step {step}: {reason}")
        pitch, roll, w, *_ = sim.state()
        print(
            f"yaw={w * sim.controller.side:.3f} pitch={pitch:.3f} roll={roll:.3f} loads={sim.controller.loads}"
        )
