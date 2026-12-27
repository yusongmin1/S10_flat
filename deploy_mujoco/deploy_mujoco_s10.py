"""S10 / Go2W walk-these-ways MuJoCo Sim2Sim with joystick / keyboard velocity commands.

Numpy port of ``src/tasks/wtw/wtw.py``: leg targets are the default pose plus static
gravity compensation and scaled actions, wheel speeds are the commanded rolling
speed plus scaled actions, and a trot clock is appended to the observation. CPU
MuJoCo applies the same PD laws as the mjlab position / velocity actuators.
The robot (joint names, armature, limits, wheel geometry) comes from the config:
``s10_wtw.yaml`` or ``go2w_wtw.yaml``. Scene building, input handling and the
viewer helpers are shared with the spin Sim2Sim.
"""
import argparse
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")
# Otherwise SDL swallows SIGINT/SIGTERM and Ctrl+C cannot stop the program.
os.environ.setdefault("SDL_NO_SIGNAL_HANDLERS", "1")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
warnings.filterwarnings("ignore", message="pkg_resources is deprecated")

import mujoco
import numpy as np
import onnxruntime as ort
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mujoco_render_utils import MujocoRenderUtils  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = Path(__file__).resolve().parent / "configs"


def joint_names(cfg):
    """Policy-order leg and wheel joints, and the entity order used by the joint velocity
    observation (per leg: leg axes, then wheel). Defaults are the S10 names."""
    legs = cfg.get("legs", ("fl", "fr", "hl", "hr"))
    axes = cfg.get("leg_axes", ("hipx", "hipy", "knee"))
    return (tuple(f"{leg}_{axis}_joint" for leg in legs for axis in axes),
            tuple(f"{leg}_wheel_joint" for leg in legs),
            tuple(f"{leg}_{axis}_joint" for leg in legs for axis in (*axes, "wheel")))


def per_joint(value, name):
    """A scalar, or a mapping from joint axis (``FL_calf_joint`` -> ``calf``) to value."""
    return value[name.split("_")[1]] if isinstance(value, dict) else value


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def resolve_config(name):
    for candidate in (Path(name), CONFIG_DIR / name, ROOT / name):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Config file not found: {name}")


def resolve_policy(path, task):
    from export_onnx import ensure_onnx, latest_checkpoint

    return ensure_onnx(resolve(path) if path else latest_checkpoint(task))


def build_model(cfg):
    """The robot MJCF has no floor, light or motors. Add them like the mjlab plane scene."""
    spec = mujoco.MjSpec.from_file(str(resolve(cfg["xml_path"])))
    # mjlab replaces MJCF actuators and sensors with its own.
    for element in (*spec.actuators, *spec.sensors):
        spec.delete(element)
    if cfg.get("self_collision", False):
        for geom in spec.geoms:
            if geom.contype == 1:
                geom.conaffinity = 1
                geom.solref[0] = cfg["collision_solref"]
    if cfg.get("ground_only_collision", False):
        for geom in spec.geoms:
            if geom.contype or geom.conaffinity:
                geom.contype, geom.conaffinity = 1, 0
    for name in cfg.get("wheel_geoms", ()):
        geom = spec.geom(name)
        geom.friction[0] = cfg["wheel_friction"]
        geom.solimp[:3] = cfg["wheel_solimp"]
    spec.add_texture(name="groundplane", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     mark=mujoco.mjtMark.mjMARK_EDGE, rgb1=[.2, .3, .4], rgb2=[.1, .2, .3],
                     markrgb=[.8, .8, .8], width=300, height=300)
    material = spec.add_material(name="groundplane", texuniform=True, texrepeat=[4, 4],
                                 reflectance=.2)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "groundplane"
    spec.worldbody.add_geom(name="terrain", type=mujoco.mjtGeom.mjGEOM_PLANE,
                            size=[0, 0, .01], material="groundplane")
    light = spec.worldbody.add_light(name="sun", pos=[0, 0, 1.5])
    light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    for name in joint_names(cfg)[2]:
        spec.joint(name).armature = per_joint(cfg["armature"], name)
        limit = per_joint(cfg["wheel_torque_limit"] if "wheel" in name else cfg["leg_torque_limit"],
                          name)
        spec.add_actuator(name=name.replace("_joint", "_motor"), target=name,
                          trntype=mujoco.mjtTrn.mjTRN_JOINT,
                          ctrllimited=True, ctrlrange=[-limit, limit])
    m = spec.compile()
    m.opt.timestep = cfg["simulation_dt"]
    m.opt.integrator = (mujoco.mjtIntegrator.mjINT_EULER if cfg.get("integrator") == "euler"
                        else mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
    m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    m.opt.impratio = cfg["impratio"]
    m.opt.iterations = cfg["solver_iterations"]
    m.opt.ls_iterations = cfg["solver_ls_iterations"]
    return m


def joint_index(m, cfg=None):
    """qpos / dof addresses and motor ids in policy order (fl, fr, hl, hr)."""
    leg_joints, wheel_joints, all_joints = joint_names(cfg or {})

    def ids(names):
        j = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
        return m.jnt_qposadr[j], m.jnt_dofadr[j]

    def act(names):
        return np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR,
                                           n.replace("_joint", "_motor")) for n in names])

    leg_q, leg_dq = ids(leg_joints)
    wheel_q, wheel_dq = ids(wheel_joints)
    return dict(leg_q=leg_q, leg_dq=leg_dq, wheel_q=wheel_q, wheel_dq=wheel_dq,
                all_dq=ids(all_joints)[1], leg_act=act(leg_joints), wheel_act=act(wheel_joints))


def setup_camera(viewer, cfg, body_id):
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = body_id
    viewer.cam.distance = cfg["camera_distance"]
    viewer.cam.elevation = cfg["camera_elevation"]
    viewer.cam.azimuth = cfg["camera_azimuth"]


class GaitController:
    """Numpy port of ``src.tasks.wtw.wtw.GaitDrive`` for one robot."""

    stance, wheel_scale = .5, 2.

    def __init__(self, cfg, dt):
        self.dt = dt
        self.frequency = cfg["gait_frequency"]
        self.offset = np.array([0., .5, .5, 0.])
        self.left = np.array([1., -1., 1., -1.])
        self.scale = np.array([.125, .25, .25] * 4)
        self.rate = np.array([3., 1.8, 4.]) * dt
        self.bias = np.array(cfg["standing_torque"], dtype=np.float64) / cfg["leg_kp"]
        self.neutral = np.array(cfg["default_angles"], dtype=np.float64)
        self.wheel_axis = cfg["wheel_axis"]
        self.half_track = cfg["half_track"]
        self.radius = cfg["wheel_radius"]
        self.reset()

    def reset(self):
        self.phase = 0.
        self.stepping = 0.
        self.speed = np.zeros(3)
        self.leg_target = self.neutral + self.bias
        self.wheel_target = np.zeros(4)
        self._schedule()

    def process(self, actions, cmd):
        self.stepping = float(cmd[1] != 0 or cmd[2] != 0)
        self.speed += np.clip(cmd - self.speed, -self.rate, self.rate)
        vx, _, wz = self.speed
        # A joint rate of the same sign as the axis drives the robot forward.
        roll = self.wheel_axis * (vx - wz * self.left * self.half_track) / self.radius
        self.wheel_target = roll + self.wheel_scale * actions[12:]
        self.leg_target = self.neutral + self.bias + self.scale * actions[:12]
        self.phase = ((self.phase + self.dt * self.frequency) % 1) * self.stepping
        self._schedule()

    def _schedule(self):
        phase = (self.phase + self.offset) % 1
        s = self.stance
        self.feet = np.where(phase < s, .5 * phase / s, .5 + .5 * (phase - s) / (1 - s))

    def clock(self):
        return np.sin(2 * np.pi * self.feet) * self.stepping


class CommandInput:
    """Joystick (pygame) first, keyboard (pynput) as fallback and for hotkeys."""

    def __init__(self, cfg, use_joystick, use_keyboard):
        self.max_cmd = np.array(cfg["max_cmd"], dtype=np.float64)
        self.gear_speeds = {int(k): float(v) for k, v in cfg["gear_speeds"].items()}
        self.gear = int(cfg["default_gear"])
        self.cmd = np.array(cfg["cmd_init"], dtype=np.float64)
        self.key_step = np.array(cfg["key_step"], dtype=np.float64)
        self.dead_zone = cfg["joystick_dead_zone"]
        self.axes = cfg["joystick_axes"]
        self.buttons = cfg["joystick_buttons"]
        self.reset_requested = False
        self.joystick = None
        self._prev = {}
        self.pygame = None
        if use_joystick:
            self._init_joystick()
        if use_keyboard:
            self._init_keyboard()
        self._print_gear()

    @property
    def limits(self):
        return np.array([min(self.gear_speeds[self.gear], self.max_cmd[0]), *self.max_cmd[1:]])

    def _init_joystick(self):
        try:
            import pygame
        except ImportError:
            print("pygame not installed, joystick disabled")
            return
        self.pygame = pygame
        pygame.init()
        pygame.joystick.init()
        self._connect()
        if self.joystick is None:
            print("No joystick detected, using keyboard (hot-plug supported)")

    def _connect(self):
        if self.pygame.joystick.get_count() > 0:
            self.joystick = self.pygame.joystick.Joystick(0)
            self.joystick.init()
            print(f"Joystick: {self.joystick.get_name()}  "
                  "left stick = vx/vy, right stick x = yaw, LB/RB = gear, Y = reset")

    def _init_keyboard(self):
        try:
            from pynput import keyboard
        except ImportError:
            print("pynput not installed, keyboard commands disabled")
            return
        self._keys = keyboard.Key
        keyboard.Listener(on_press=self._on_key).start()
        print("Keyboard: Up/Down or 6/7 = vx, 8/9 = vy, Left/Right or -/= = yaw, "
              "End = zero, PgUp/PgDn = gear, Home = reset robot")

    def _on_key(self, key):
        k = self._keys
        char = getattr(key, "char", None)
        delta = np.zeros(3)
        if key == k.up or char == "6":
            delta[0] = 1
        elif key == k.down or char == "7":
            delta[0] = -1
        elif char == "8":
            delta[1] = 1
        elif char == "9":
            delta[1] = -1
        elif key == k.left or char == "-":
            delta[2] = 1
        elif key == k.right or char == "=":
            delta[2] = -1
        elif key == k.end:
            self.cmd[:] = 0
        elif key == k.page_up:
            self._set_gear(self.gear + 1)
            return
        elif key == k.page_down:
            self._set_gear(self.gear - 1)
            return
        elif key == k.home:
            self.reset_requested = True
            return
        else:
            return
        if self.joystick is not None:
            return
        self.cmd = self._clip(self.cmd + delta * self.key_step)
        print(f"cmd vx={self.cmd[0]:+.2f} vy={self.cmd[1]:+.2f} wz={self.cmd[2]:+.2f}")

    def _clip(self, cmd):
        cmd = np.clip(cmd, -self.limits, self.limits)
        cmd[np.abs(cmd) < 1e-6] = 0.
        return cmd

    def _set_gear(self, gear):
        gear = int(np.clip(gear, min(self.gear_speeds), max(self.gear_speeds)))
        if gear != self.gear:
            self.gear = gear
            self.cmd = self._clip(self.cmd)
            self._print_gear()

    def _print_gear(self):
        print(f"Gear {self.gear}: max vx = {self.limits[0]:.2f} m/s, "
              f"max vy = {self.limits[1]:.2f} m/s, max yaw = {self.limits[2]:.2f} rad/s")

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
            return self.cmd
        for event in self.pygame.event.get():
            if event.type == self.pygame.JOYDEVICEADDED and self.joystick is None:
                self._connect()
            elif event.type == self.pygame.JOYDEVICEREMOVED and self.joystick is not None:
                print("Joystick removed, using keyboard")
                self.joystick = None
                self.cmd[:] = 0
        if self.joystick is None:
            return self.cmd
        if self._pressed("gear_up"):
            self._set_gear(self.gear + 1)
        if self._pressed("gear_down"):
            self._set_gear(self.gear - 1)
        if self._pressed("reset"):
            self.reset_requested = True
        stick = []
        for name in ("vx", "vy", "yaw"):
            v = self.joystick.get_axis(self.axes[name])
            # Rescale past the dead zone so small commands stay reachable.
            v = 0. if abs(v) < self.dead_zone else np.sign(v) * (abs(v) - self.dead_zone) / (1 - self.dead_zone)
            stick.append(-v)
        self.cmd = self._clip(np.array(stick) * self.limits)
        return self.cmd


def joystick_test():
    """Print raw axes and buttons to find the indices for joystick_axes / joystick_buttons."""
    import pygame

    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        print("No joystick detected")
        return
    js = pygame.joystick.Joystick(0)
    js.init()
    print(f"{js.get_name()}: {js.get_numaxes()} axes, {js.get_numbuttons()} buttons. Ctrl+C to quit")
    try:
        while True:
            pygame.event.pump()
            axes = " ".join(f"{i}:{js.get_axis(i):+.2f}" for i in range(js.get_numaxes()))
            pressed = [i for i in range(js.get_numbuttons()) if js.get_button(i)]
            print(f"\raxes {axes}  buttons {pressed}        ", end="", flush=True)
            time.sleep(.05)
    except KeyboardInterrupt:
        print()


class WtwDeploy:
    def __init__(self, args):
        with open(resolve_config(args.config_file)) as f:
            self.cfg = cfg = yaml.safe_load(f)
        self.args = args
        self.dt = cfg["simulation_dt"]
        self.decimation = cfg["control_decimation"]
        self.default_angles = np.array(cfg["default_angles"], dtype=np.float64)
        self.kp, self.kd = cfg["leg_kp"], cfg["leg_kd"]
        leg_joints = joint_names(cfg)[0]
        self.leg_limit = np.array([per_joint(cfg["leg_torque_limit"], n) for n in leg_joints])
        self.wheel_limit = cfg["wheel_torque_limit"]
        self.wheel_kv = cfg["wheel_kv"]
        self.clip_actions = cfg["clip_actions"]

        self.m = build_model(cfg)
        self.d = mujoco.MjData(self.m)
        self.__dict__.update(joint_index(self.m, cfg))
        self.wheel_servo()

        policy_path = resolve_policy(args.policy or cfg.get("policy_path"), cfg.get("task", "wtw"))
        print(f"policy: {policy_path}")
        self.policy = ort.InferenceSession(str(policy_path), providers=["CPUExecutionProvider"])
        self.input_name = self.policy.get_inputs()[0].name
        num_obs = self.policy.get_inputs()[0].shape[1]
        if num_obs != 57:
            raise ValueError(f"Policy expects {num_obs} observations, wtw uses 57")

        self.controller = GaitController(cfg, self.dt * self.decimation)
        self.action = np.zeros(16, dtype=np.float32)
        self.render_utils = MujocoRenderUtils(
            self.m,
            base_body_names=tuple(cfg["base_body_names"]),
            arrow_height=cfg["arrow_height"],
            vel_arrow_height=cfg["vel_arrow_height"],
            arrow_scale=cfg["arrow_scale"],
            cmd_arrow_rgba=tuple(cfg["cmd_arrow_rgba"]),
            vel_arrow_rgba=tuple(cfg["vel_arrow_rgba"]),
            foot_force_arrow_scale=cfg["foot_force_arrow_scale"],
        )
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[2] = self.cfg["init_base_height"]
        self.d.qpos[3:7] = [1, 0, 0, 0]
        self.d.qpos[self.leg_q] = self.default_angles
        mujoco.mj_forward(self.m, self.d)
        self.controller.reset()
        self.action[:] = 0
        self.vel_filter = np.zeros(3)

    # ---------------- state and observation ----------------
    def gravity_b(self):
        w, x, y, z = self.d.qpos[3:7]
        mat = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        return mat.T @ np.array([0., 0., -1.]), mat

    def measured_velocity(self, mat):
        """Heading-frame vx, vy and world yaw rate, as used by the tracking rewards."""
        yaw = np.arctan2(mat[1, 0], mat[0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        vx, vy = self.d.qvel[0], self.d.qvel[1]
        wz = (mat @ self.d.qvel[3:6])[2]
        return np.array([c * vx + s * vy, -s * vx + c * vy, wz])

    def observation(self, cmd):
        gravity, _ = self.gravity_b()
        return np.concatenate((
            cmd,
            self.d.qvel[3:6],  # free-joint angular velocity is already in the body frame
            gravity,
            self.d.qpos[self.leg_q] - self.default_angles,
            self.d.qvel[self.all_dq] * self.cfg["joint_vel_scale"],
            self.action,
            self.controller.clock(),
        )).astype(np.float32)[None]

    # ---------------- actuation ----------------
    def wheel_servo(self):
        """Wheel velocity servos as in mjlab: ctrl is the target speed, force = kv (ctrl - qvel).

        MuJoCo integrates the kv damping implicitly. An explicit kv (target - qvel) torque
        is unstable once kv * dt exceeds twice the wheel inertia (Go2W: 2 * .005 > 2 * .0032)
        and chatters between the torque limits while a wheel is in the air.
        """
        m = self.m
        for i in self.wheel_act:
            m.actuator_gaintype[i] = mujoco.mjtGain.mjGAIN_FIXED
            m.actuator_biastype[i] = mujoco.mjtBias.mjBIAS_AFFINE
            m.actuator_gainprm[i, 0] = self.wheel_kv
            m.actuator_biasprm[i, :3] = (0., 0., -self.wheel_kv)
            m.actuator_ctrllimited[i] = 0
            m.actuator_forcelimited[i] = 1
            m.actuator_forcerange[i] = (-self.wheel_limit, self.wheel_limit)

    def apply_pd(self):
        tau_leg = self.kp * (self.controller.leg_target - self.d.qpos[self.leg_q]) \
            - self.kd * self.d.qvel[self.leg_dq]
        self.d.ctrl[self.leg_act] = np.clip(tau_leg, -self.leg_limit, self.leg_limit)
        self.d.ctrl[self.wheel_act] = self.controller.wheel_target

    def control_step(self, cmd):
        obs = self.observation(cmd)
        action = self.policy.run(None, {self.input_name: obs})[0][0]
        self.action = np.clip(action, -self.clip_actions, self.clip_actions).astype(np.float32)
        self.controller.process(self.action.astype(np.float64), cmd)
        for _ in range(self.decimation):
            self.apply_pd()
            mujoco.mj_step(self.m, self.d)

    def fallen(self, tilt=True):
        if not (np.isfinite(self.d.qpos).all() and np.isfinite(self.d.qvel).all()):
            return "NaN/Inf"
        if np.abs(self.d.qvel[6:]).max() > self.cfg["diverge_reset_vel"]:
            return "joint velocity diverged"
        gravity, _ = self.gravity_b()
        if tilt and np.arccos(np.clip(-gravity[2], -1, 1)) > self.cfg["reset_tilt"]:
            return "tilted"
        return None

    # ---------------- loops ----------------
    def run_headless(self, cmd, duration, settle=1.0):
        cmd = np.asarray(cmd, dtype=np.float64)
        steps = int(round(duration / (self.dt * self.decimation)))
        samples = []
        for i in range(steps):
            self.control_step(cmd)
            reason = self.fallen()
            if reason:
                print(f"  fell at t={self.d.time:.2f}s ({reason})")
                return None
            if self.d.time >= settle:
                samples.append(self.measured_velocity(self.gravity_b()[1]))
        mean = np.mean(samples, 0)
        print(f"  cmd ({cmd[0]:+.2f} {cmd[1]:+.2f} {cmd[2]:+.2f})  "
              f"mean ({mean[0]:+.3f} {mean[1]:+.3f} {mean[2]:+.3f})  "
              f"height {self.d.qpos[2]:.3f}")
        return mean

    def run_viewer(self, use_joystick, use_keyboard):
        import mujoco.viewer

        commands = CommandInput(self.cfg, use_joystick, use_keyboard)
        control_dt = self.dt * self.decimation
        alpha = control_dt / max(self.cfg["print_interval"], control_dt)
        last_print = 0.
        with mujoco.viewer.launch_passive(self.m, self.d) as viewer:
            setup_camera(viewer, self.cfg, self.render_utils.base_body_id)
            start = time.time()
            while viewer.is_running() and time.time() - start < self.cfg["simulation_duration"]:
                tick = time.time()
                cmd = commands.update().copy()
                reason = self.fallen(tilt=self.cfg["auto_reset"])
                if commands.reset_requested or reason:
                    print(f"[t={self.d.time:.2f}s] reset ({reason or 'requested'})")
                    commands.reset_requested = False
                    self.reset()
                self.control_step(cmd)
                measured = self.measured_velocity(self.gravity_b()[1])
                self.vel_filter += alpha * (measured - self.vel_filter)
                self.render_utils.update(cmd, measured, self.d)
                with viewer.lock():
                    self.render_utils.update_external_rendering(viewer, ctype="viewer")
                viewer.sync()
                if self.d.time - last_print >= self.cfg["print_interval"]:
                    last_print = self.d.time
                    v = self.vel_filter
                    print(f"\rcmd vx {cmd[0]:+.2f} vy {cmd[1]:+.2f} wz {cmd[2]:+.2f} | "
                          f"act vx {v[0]:+.2f} vy {v[1]:+.2f} wz {v[2]:+.2f} | "
                          f"err {abs(cmd[0]-v[0]):.2f} {abs(cmd[1]-v[1]):.2f} {abs(cmd[2]-v[2]):.2f}",
                          end="", flush=True)
                remaining = control_dt - (time.time() - tick)
                if remaining > 0:
                    time.sleep(remaining)
        print()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-c", "--config_file", default="s10_wtw.yaml")
    parser.add_argument("--policy", help=".onnx or .pt; default: config policy_path or latest checkpoint")
    parser.add_argument("--no_joystick", action="store_true")
    parser.add_argument("--no_keyboard", action="store_true")
    parser.add_argument("--headless", action="store_true",
                        help="no viewer; run fixed commands and print mean tracking")
    parser.add_argument("--cmd", type=float, nargs=3, action="append", metavar=("VX", "VY", "WZ"),
                        help="headless command, repeatable")
    parser.add_argument("--duration", type=float, default=5.0, help="headless seconds per command")
    parser.add_argument("--joystick_test", action="store_true", help="print raw joystick axes/buttons")
    args = parser.parse_args()

    if args.joystick_test:
        return joystick_test()
    deploy = WtwDeploy(args)
    if args.headless:
        cmds = args.cmd or [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, .3, 0], [0, -.3, 0],
                            [0, 0, .8], [0, 0, -.8], [.8, .25, .6]]
        print("Headless tracking (mean after the first second):")
        for cmd in cmds:
            deploy.reset()
            deploy.run_headless(cmd, args.duration)
    else:
        try:
            deploy.run_viewer(not args.no_joystick, not args.no_keyboard)
        except KeyboardInterrupt:
            print()


if __name__ == "__main__":
    main()
