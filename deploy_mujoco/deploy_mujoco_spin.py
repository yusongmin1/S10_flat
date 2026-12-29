"""S10 double / single-leg Thomas spin MuJoCo Sim2Sim.

Numpy port of ``src/tasks/spin/control.py`` (timed reference and action mixing) and
``src/tasks/spin/mdp.py`` (61-dim observation, termination). Each run starts from rest
and follows the 952-step sequence: head-first spin, swap, tail-first spin, brake.
"""
import argparse
import json
import math
import time

import mujoco
import numpy as np
import onnxruntime as ort
import yaml

from deploy_mujoco_s10 import (MujocoRenderUtils, build_model, joint_index,
                               joystick_test, resolve_config, resolve_policy, setup_camera)

STEPS = 952
SWAP = 448
WHEEL_FEEDFORWARD = .155
WHEEL_Y = .181
HIP_Y, HIP_TO_WHEEL_Y = .0574, .123791
LINE = np.array([[.02, -.225], [.02, .35]])
WHEEL_GEOMS = tuple(f"{leg}_wheel_collision0" for leg in ("fl", "fr", "hl", "hr"))
WHEEL_BODIES = tuple(f"{leg}_wheel" for leg in ("fl", "fr", "hl", "hr"))


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def schedule(t):
    return (smooth((t - 1.45) / 1.16) - smooth((t - 3.85) / 1.16),
            smooth(t / 1.05) - smooth((t - 5.65) / 1.05))


def ik(x, z, sign, ab):
    knee = sign * 2 * math.acos(min(math.hypot(x, z) / .36, .999))
    return np.array([ab, math.atan2(x, z) - .5 * knee, knee])


def default_angles():
    k = math.acos(math.hypot(.1057, .258) / .36)
    h = math.atan2(-.1057, .258) - k
    return np.array([0, h, 2 * k] * 2 + [0, -h, -2 * k] * 2)


class SpinController:
    """Numpy port of ``src.tasks.spin.control.Spin`` for one robot."""

    def __init__(self, single, dt, kp, kd, wheel_kv):
        self.single, self.dt, self.kp, self.kd, self.wheel_kv = single, dt, kp, kd, wheel_kv
        self.left = np.array([1., -1., 1., -1.])
        self.scale = np.array([.105, .145, .145])
        self.shift = np.array([[.23, .17, -.17], [0, -.15, .13]])
        self.fold = np.array([-.09, 1.29, -.30])
        self.reset(0.)

    def reset(self, speed):
        self.speed = speed
        self.tick = 0
        self.last = np.zeros(16)
        self.update_reference()
        self.leg_target = self.order(self.ref * self.sign).reshape(-1)
        self.wheel_target = np.zeros(4)

    @property
    def rate(self):
        return self.envelope * self.speed * self.side

    def order(self, x):
        return np.roll(x, 2, 0) if self.side < 0 else x

    def update_reference(self):
        back = self.tick >= SWAP
        self.side = -1. if back else 1.
        t = self.tick * self.dt - back * 4.276
        self.t = t
        self.p, self.envelope = p, _ = schedule(t)
        self.pitch = 1.45 * p
        height = .339 + .178 * p
        self.transfer = smooth((t - 1.94) / .53) - smooth((t - 4.03) / .53) if self.single else 0.
        self.lift = smooth((t - 2.29) / .35) - smooth((t - 3.86) / .35) if self.single else 0.
        self.lean = -.205 * self.transfer
        line = (smooth(t / .5) * (1 - smooth((t - 1.1) / .35))
                + smooth((t - 5.01) / .36)) * smooth(self.envelope / .7)
        target = LINE if self.side > 0 else LINE[::-1]
        ab = smooth(line / .5) * target[:, 1]
        depth = (.258 - HIP_TO_WHEEL_Y * np.sin(ab)) / np.cos(ab)
        role = np.stack((smooth((line - .4) / .6) * (target[:, 0] - .122), ab, depth - .258), 1)
        self.reach = HIP_Y + HIP_TO_WHEEL_Y * np.cos(ab) - depth * np.sin(ab)
        x = -.122 + .165 * smooth(p / .33) - role[1, 0]
        h = height - .081 + role[1, 2]
        self.height = height + .006 * self.transfer
        c, s = math.cos(self.pitch), math.sin(self.pitch)
        front = ik(-.1057 + .08 * smooth(p / .28) + .065 * p + role[0, 0],
                   .258 - .064 * p + role[0, 2], 1, -.12 * p + role[0, 1])
        rear = ik(x * c - h * s + .2277, x * s + h * c, -1, role[1, 1])
        self.ref = np.stack((front, front, rear, rear))
        self.ref[2:] += self.transfer * self.shift
        self.ref[3] += self.lift * self.fold
        self.sign = np.stack((self.left, np.full(4, self.side), np.full(4, self.side)), 1)

    def process(self, actions):
        a = (.8 * actions + .2 * self.last) * min(abs(self.rate) / 1.6, 1.)
        a = a.reshape(4, 4)
        a[:, :3] *= .46 + .54 * smooth(self.p / .20)
        self.last = a.reshape(-1).copy()
        self.leg_target = self.order((self.ref + self.scale * a[:, :3]) * self.sign).reshape(-1)
        wheel = a[:, 3]
        diff = wheel[1::2] + WHEEL_FEEDFORWARD * self.rate * self.reach / WHEEL_Y
        self.wheel_target = self.order(
            18 * self.side * (np.repeat(wheel[::2], 2) + self.left * np.repeat(diff, 2)))
        self.tick += 1
        if self.tick == SWAP:
            self.last[:] = 0
        self.update_reference()


class SpinInput:
    """Joystick (pygame) and global keyboard (pynput) triggers for start / abort / setup."""

    def __init__(self, cfg, use_joystick, use_keyboard):
        self.speed = float(cfg["speed"])
        self.speed_range = cfg["speed_range"]
        self.speed_step = cfg["speed_step"]
        self.direction = 1 if cfg["direction"] >= 0 else -1
        self.buttons = cfg["joystick_buttons"]
        self.start = self.abort = False
        self.joystick = self.pygame = None
        self._prev = {}
        if use_joystick:
            try:
                import pygame
                self.pygame = pygame
                pygame.init()
                pygame.joystick.init()
                self._connect()
            except ImportError:
                print("pygame not installed, joystick disabled")
        if use_keyboard:
            try:
                from pynput import keyboard
                self._keys = keyboard.Key
                keyboard.Listener(on_press=self._on_key).start()
                print("Keyboard: Enter = start, Home = abort, Left/Right = direction +/-, "
                      "Up/Down = peak speed")
            except ImportError:
                print("pynput not installed, keyboard disabled")
        self._show()

    def _connect(self):
        if self.pygame.joystick.get_count() > 0:
            self.joystick = self.pygame.joystick.Joystick(0)
            self.joystick.init()
            print(f"Joystick: {self.joystick.get_name()}  A = start, B = abort, "
                  "X = flip direction, LB/RB = peak speed")

    def _show(self):
        print(f"Next run: direction {self.direction:+d}, peak speed {self.speed:.2f} rad/s")

    def _speed(self, delta):
        self.speed = float(np.clip(round(self.speed + delta, 3), *self.speed_range))
        self._show()

    def _on_key(self, key):
        k = self._keys
        if key == k.enter:
            self.start = True
        elif key == k.home:
            self.abort = True
        elif key in (k.left, k.right):
            self.direction = 1 if key == k.left else -1
            self._show()
        elif key == k.up:
            self._speed(self.speed_step)
        elif key == k.down:
            self._speed(-self.speed_step)

    def _pressed(self, name):
        index = self.buttons.get(name)
        if index is None or index >= self.joystick.get_numbuttons():
            return False
        now = bool(self.joystick.get_button(index))
        edge = now and not self._prev.get(name, False)
        self._prev[name] = now
        return edge

    def update(self):
        if self.pygame is None:
            return
        for event in self.pygame.event.get():
            if event.type == self.pygame.JOYDEVICEADDED and self.joystick is None:
                self._connect()
            elif event.type == self.pygame.JOYDEVICEREMOVED:
                self.joystick = None
        if self.joystick is None:
            return
        if self._pressed("start"):
            self.start = True
        if self._pressed("abort"):
            self.abort = True
        if self._pressed("flip"):
            self.direction = -self.direction
            self._show()
        if self._pressed("speed_up"):
            self._speed(self.speed_step)
        if self._pressed("speed_down"):
            self._speed(-self.speed_step)


class SpinDeploy:
    def __init__(self, args):
        with open(resolve_config(args.config_file or f"spin_{args.task}.yaml")) as f:
            self.cfg = cfg = yaml.safe_load(f)
        self.single = bool(cfg["single"])
        self.task = "single" if self.single else "double"
        self.default_angles = default_angles()
        self.setup_sim(cfg, args.policy, 61)
        self.controller = SpinController(self.single, self.control_dt, self.kp, self.kd,
                                         self.wheel_kv)
        self.reset(0.)

    def setup_sim(self, cfg, policy, obs_dim):
        self.leg_bias = 0.
        self.dt = cfg["simulation_dt"]
        self.decimation = cfg["control_decimation"]
        self.control_dt = self.dt * self.decimation
        self.kp, self.kd, self.wheel_kv = cfg["leg_kp"], cfg["leg_kd"], cfg["wheel_kv"]
        self.leg_limit, self.wheel_limit = cfg["leg_torque_limit"], cfg["wheel_torque_limit"]

        self.m = build_model(cfg)
        self.d = mujoco.MjData(self.m)
        self.__dict__.update(joint_index(self.m))
        self.base_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.wheel_bodies = np.array([mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, n)
                                      for n in WHEEL_BODIES])
        self.wheel_geoms = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, n)
                            for n in WHEEL_GEOMS]
        self.terrain = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "terrain")
        names = [mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
                 for g in range(self.m.ngeom)]
        self.robot_geoms = {g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] > 0}
        self.illegal_geoms = {g for g in self.robot_geoms
                              if "_collision" in names[g] and g not in self.wheel_geoms}

        policy_path = resolve_policy(policy or cfg.get("policy_path"), self.task)
        print(f"policy: {policy_path}")
        self.policy = ort.InferenceSession(str(policy_path), providers=["CPUExecutionProvider"])
        self.input_name = self.policy.get_inputs()[0].name
        allowed = obs_dim if isinstance(obs_dim, tuple) else (obs_dim,)
        if self.policy.get_inputs()[0].shape[1] not in allowed:
            raise ValueError(f"{self.task} policies take {obs_dim} observations")

        self.render_utils = MujocoRenderUtils(
            self.m, base_body_names=tuple(cfg["base_body_names"]),
            foot_force_arrow_scale=cfg["foot_force_arrow_scale"])

    # ---------------- state ----------------
    def reset(self, rate):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[2] = self.cfg["init_base_height"]
        self.d.qpos[3:7] = [1, 0, 0, 0]
        self.d.qpos[self.leg_q] = self.default_angles
        mujoco.mj_forward(self.m, self.d)
        self.controller.reset(rate)
        self.records = []

    def rotation(self):
        mat = np.zeros(9)
        mujoco.mju_quat2Mat(mat, self.d.qpos[3:7])
        return mat.reshape(3, 3)

    def state(self):
        """Same quantities as ``spin.mdp.state``: pitch, roll and rates in the yaw frame."""
        side = self.controller.side
        R = self.rotation()
        c, s = R[1, 1], -R[0, 1]
        n = max(math.hypot(c, s), 1e-7)
        c, s = c / n, s / n
        pitch = side * math.atan2(R[2, 0], R[2, 2])
        roll = math.asin(np.clip(R[2, 1], -1, 1))
        x, y, z = self.d.qvel[0:3]
        u, v, w = R @ self.d.qvel[3:6]
        return (pitch, roll, side * w, c * u + s * v, side * (c * v - s * u),
                side * (c * x + s * y), c * y - s * x, z)

    def observation(self):
        a = self.controller
        pitch, roll, wz, wx, wy, vx, vy, vz = self.state()
        p1, r1 = schedule(a.t + .16)
        base = [a.p, (p1 - a.p) * 5, a.rate * .2, r1 * a.speed * a.side * .2,
                (pitch - a.pitch) * 4, (roll - a.lean) * 6, (wz - a.rate) * .4,
                wx * .5, wy * .5, vx, vy, vz, (self.d.qpos[2] - a.height) * 10]
        q = a.order(self.d.qpos[self.leg_q].reshape(4, 3)) * a.sign
        v = a.order(self.d.qvel[self.leg_dq].reshape(4, 3)) * a.sign
        wheels = a.order(self.d.qvel[self.wheel_dq]) * a.side
        joints = np.concatenate((10 * (q - a.ref), .15 * v, .05 * wheels[:, None]), 1)
        z = a.order(self.d.xpos[self.wheel_bodies, 2])
        obs = np.concatenate((base, joints.reshape(-1), 4 * (z - .081), a.last))
        return np.clip(obs, -5, 5).astype(np.float32)[None]

    def wheel_forces(self):
        """|net vertical| wheel-ground force per wheel in policy order (fl, fr, hl, hr)."""
        net = np.zeros((4, 3))
        f6 = np.zeros(6)
        for i in range(self.d.ncon):
            con = self.d.contact[i]
            pair = {con.geom1, con.geom2}
            if self.terrain not in pair:
                continue
            for k, g in enumerate(self.wheel_geoms):
                if g in pair:
                    mujoco.mj_contactForce(self.m, self.d, i, f6)
                    net[k] += con.frame.reshape(3, 3).T @ f6[:3]
        return np.abs(net[:, 2])

    def collision(self):
        for i in range(self.d.ncon):
            g1, g2 = self.d.contact[i].geom1, self.d.contact[i].geom2
            if g1 in self.illegal_geoms or g2 in self.illegal_geoms:
                return "illegal contact"
            for a, b in ((g1, g2), (g2, g1)):
                if a in self.wheel_geoms and b in self.robot_geoms:
                    return "wheel hit robot"
        return None

    def gap(self):
        xyz = self.d.xpos[self.wheel_bodies]
        rel = (xyz[:2] - xyz[2:]) @ self.rotation()
        return float((np.abs(rel[:, 0]) + 2 * np.abs(rel[:, 1])).min())

    def failure(self):
        a = self.controller
        pitch, roll, *_ = self.state()
        if not (np.isfinite(self.d.qpos).all() and np.isfinite(self.d.qvel).all()):
            return "NaN/Inf"
        if abs(pitch - a.pitch) > .72:
            return f"pitch error {pitch - a.pitch:+.2f}"
        if abs(roll) > .62:
            return f"roll {roll:+.2f}"
        if self.gap() < .185:
            return f"wheel gap {self.gap():.3f}"
        if np.linalg.norm(self.d.qpos[:2]) > 1.25:
            return "drift > 1.25 m"
        if self.d.qpos[2] < .17:
            return "base too low"
        return self.collision()

    # ---------------- stepping ----------------
    def apply_pd(self):
        c = self.controller
        tau_leg = self.kp * (c.leg_target - self.d.qpos[self.leg_q]) - self.kd * self.d.qvel[self.leg_dq]
        tau_wheel = self.wheel_kv * (c.wheel_target - self.d.qvel[self.wheel_dq])
        self.d.ctrl[self.leg_act] = np.clip(tau_leg + self.leg_bias, -self.leg_limit, self.leg_limit)
        self.d.ctrl[self.wheel_act] = np.clip(tau_wheel, -self.wheel_limit, self.wheel_limit)

    def hold_step(self):
        """Idle: keep the start pose with zero wheel speed, no policy, clock frozen."""
        for _ in range(self.decimation):
            self.apply_pd()
            mujoco.mj_step(self.m, self.d)

    def control_step(self):
        obs = self.observation()
        action = self.policy.run(None, {self.input_name: obs})[0][0]
        clip = self.cfg["clip_actions"]
        self.controller.process(np.clip(action, -clip, clip).astype(np.float64))
        forces = []
        for _ in range(self.decimation):
            self.apply_pd()
            mujoco.mj_step(self.m, self.d)
            forces.append(self.wheel_forces())
        pitch, _, w, *_ = self.state()
        self.records.append((pitch, w * self.controller.side, self.gap(),
                             float(np.linalg.norm(self.d.qpos[:2])), *np.ravel(forces)))
        return self.failure() if self.cfg["auto_reset"] else None

    def metrics(self, rate):
        """Same pass criteria as scripts/evaluate_spin.py."""
        r = np.array(self.records)
        good = []
        for start, legs in [(220, [2]), (577, [0])]:
            if not self.single:
                legs.append(legs[0] + 1)
            free = [j for j in range(4) if j not in legs]
            hold = r[start:start + 101]
            if len(hold) == 0:
                good.append(0.)
                continue
            f = hold[:, 4:].reshape(-1, 3, 4).transpose(0, 2, 1)  # (step, wheel, substep)
            valid = (f[:, legs] > 10).all(1) & (f[:, free].sum(1) < 1) & (hold[:, :1] > 1.22)
            good.append(round(float(valid.mean()), 3))
        return dict(task=self.task, rate=rate, steps=len(r), rear=good[0], front=good[1],
                    min_gap_m=round(float(r[:, 2].min()), 3), max_drift_m=round(float(r[:, 3].max()), 3),
                    turns=round(float(r[:, 1].sum() * self.control_dt / (2 * math.pi)), 2))

    def run_sequence(self, rate):
        """Headless full sequence from rest."""
        self.reset(rate)
        reason = None
        while self.controller.tick < STEPS:
            reason = self.control_step()
            if reason:
                break
        result = self.metrics(rate)
        if reason:
            result["failure"] = reason
        print(json.dumps(result))
        return result

    def run_viewer(self, use_joystick, use_keyboard, loop):
        import mujoco.viewer

        inputs = SpinInput(self.cfg, use_joystick, use_keyboard)
        running, last_print = loop, 0.
        rate = inputs.direction * inputs.speed
        self.reset(rate if running else 0.)
        if running:
            print(f"Start: rate {rate:+.2f} rad/s")
        else:
            print("Idle. Press Enter / joystick A to start a spin")
        with mujoco.viewer.launch_passive(self.m, self.d) as viewer:
            setup_camera(viewer, self.cfg, self.base_id)
            start = time.time()
            while viewer.is_running() and time.time() - start < self.cfg["simulation_duration"]:
                tick = time.time()
                inputs.update()
                if inputs.start and not running:
                    inputs.start = False
                    rate = inputs.direction * inputs.speed
                    self.reset(rate)
                    running = True
                    print(f"\nStart: rate {rate:+.2f} rad/s")
                if inputs.abort:
                    inputs.abort = inputs.start = False
                    if running:
                        print("\nAborted")
                    self.reset(0.)
                    running = False
                if running:
                    reason = self.control_step()
                    if reason or self.controller.tick >= STEPS:
                        print("\n" + json.dumps(dict(self.metrics(rate), **(
                            {"failure": reason} if reason else {}))))
                        if loop and not reason:
                            inputs.direction = -inputs.direction
                            rate = inputs.direction * inputs.speed
                            self.reset(rate)
                            print(f"Start: rate {rate:+.2f} rad/s")
                        else:
                            self.reset(0.)
                            running = False
                            print("Idle. Press Enter / joystick A to start a spin")
                else:
                    self.hold_step()
                self.render_utils.update(np.zeros(3), np.zeros(3), self.d)
                with viewer.lock():
                    self.render_utils.update_external_rendering(viewer, ctype="viewer")
                viewer.sync()
                if running and self.d.time - last_print >= self.cfg["print_interval"]:
                    last_print = self.d.time
                    a = self.controller
                    pitch, _, w, *_ = self.state()
                    turns = sum(r[1] for r in self.records) * self.control_dt / (2 * math.pi)
                    print(f"\rstep {a.tick:3d}/{STEPS}  pitch {pitch:+.2f} (ref {a.pitch:+.2f})  "
                          f"yaw rate {w * a.side:+.2f} (ref {a.rate * a.side:+.2f})  "
                          f"turns {turns:+.2f}   ", end="", flush=True)
                remaining = self.control_dt - (time.time() - tick)
                if remaining > 0:
                    time.sleep(remaining)
        print()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", choices=["double", "single"], default="double")
    parser.add_argument("-c", "--config_file", help="default: configs/spin_<task>.yaml")
    parser.add_argument("--policy", help=".onnx or .pt; default: config policy_path or latest checkpoint")
    parser.add_argument("--no_joystick", action="store_true")
    parser.add_argument("--no_keyboard", action="store_true")
    parser.add_argument("--loop", action="store_true",
                        help="start immediately and repeat, alternating direction")
    parser.add_argument("--headless", action="store_true",
                        help="no viewer; run forward and reverse sequences and print metrics")
    parser.add_argument("--speed", type=float, help="headless peak yaw rate, default from config")
    parser.add_argument("--joystick_test", action="store_true", help="print raw joystick axes/buttons")
    args = parser.parse_args()

    if args.joystick_test:
        return joystick_test()
    deploy = SpinDeploy(args)
    if args.headless:
        speed = args.speed or deploy.cfg["speed"]
        for rate in (speed, -speed):
            deploy.run_sequence(rate)
    else:
        try:
            deploy.run_viewer(not args.no_joystick, not args.no_keyboard, args.loop)
        except KeyboardInterrupt:
            print()


if __name__ == "__main__":
    main()
