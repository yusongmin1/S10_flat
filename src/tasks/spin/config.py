import math
from mjlab.actuator import BuiltinMotorActuatorCfg
from mjlab.envs import mdp
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg as Reward
from mjlab.managers.termination_manager import TerminationTermCfg as End
from mjlab.sensor import ContactMatch, ContactSensorCfg
from src.tasks.common.config import make_env, make_runner
from src.tasks.common.robot import spec, JOINTS, WHEEL_GEOMS, wheel_contacts
from . import mdp as spin
from .control import SpinCfg
from .commands import SpinRateCfg


def spin_spec():
    m = spec()
    for g in m.geoms:
        if g.contype == 1:
            g.conaffinity = 1
            g.solref[0] = 0.012
    return m


def make_spin(single, play=False):
    cfg = make_env(play=True)
    cfg.scene.num_envs = 1 if play else 4096
    robot = cfg.scene.entities["robot"]
    robot.spec_fn = spin_spec
    robot.articulation.actuators = tuple(
        BuiltinMotorActuatorCfg(
            target_names_expr=names, effort_limit=limit, armature=0.003
        )
        for names, limit in [(JOINTS, 50.0), ((".*_wheel_joint",), 14.0)]
    )
    robot.init_state.pos = (0.0, 0.0, 0.342)
    k = math.acos(math.hypot(0.1057, 0.258) / 0.36)
    h = math.atan2(-0.1057, 0.258) - k
    robot.init_state.joint_pos.update(
        {
            "f._hipy_joint": h,
            "h._hipy_joint": -h,
            "f._knee_joint": 2 * k,
            "h._knee_joint": -2 * k,
        }
    )
    ground = wheel_contacts()
    ground.fields = ("force",)
    ground.reduce = "netforce"
    ground.history_length = 3
    cfg.scene.sensors = (
        ground,
        ContactSensorCfg(
            name="illegal",
            primary=ContactMatch(
                mode="geom",
                pattern=".*_collision.*",
                exclude=WHEEL_GEOMS,
                entity="robot",
            ),
            fields=("found", "force"),
            history_length=3,
        ),
        ContactSensorCfg(
            name="self",
            primary=ContactMatch(mode="geom", pattern=WHEEL_GEOMS, entity="robot"),
            secondary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
            fields=("found", "force"),
            history_length=3,
        ),
    )
    cfg.sim.mujoco.timestep = 0.004
    cfg.sim.mujoco.integrator = "euler"
    cfg.sim.mujoco.impratio = 1.0
    cfg.sim.mujoco.iterations = 8
    cfg.sim.mujoco.ls_iterations = 10
    cfg.decimation = 3
    cfg.episode_length_s = 12.0
    cfg.commands = {
        "spin_rate": SpinRateCfg(
            resampling_time_range=(13.0, 13.0),
            speed=4.9 if single else 4.2,
            randomize=not play,
            reference_start=not play,
        )
    }
    cfg.actions = {"spin": SpinCfg(entity_name="robot", single=single)}
    cfg.observations = {
        key: ObservationGroupCfg(terms={"state": ObservationTermCfg(func=spin.observe)})
        for key in ("actor", "critic")
    }
    cfg.terminations = {
        "timeout": End(func=spin.sequence_end, time_out=True),
        "unsafe": End(func=spin.fail),
    }
    cfg.rewards = {
        name: Reward(func=f, weight=w)
        for name, f, w in [
            ("tracking", spin.tracking, 1.0),
            ("support", spin.support, 1.0),
            ("tyres", spin.tyre_cost, -1.0),
            ("smooth", mdp.action_rate_l2, -0.04),
            ("fall", mdp.is_terminated, -12.0),
        ]
    }
    cfg.metrics = {}
    return cfg


def spin_runner(single):
    cfg = make_runner()
    cfg.experiment_name = "s10_spin_single" if single else "s10_spin_double"
    for model in [cfg.actor, cfg.critic]:
        model.hidden_dims = (128, 96)
        model.obs_normalization = False
    cfg.actor.distribution_cfg.update(init_std=0.3, std_range=(0.03, 0.5))
    cfg.algorithm.learning_rate = 0.001
    cfg.algorithm.schedule = "adaptive"
    cfg.num_steps_per_env = 32
    cfg.max_iterations = 10000
    cfg.clip_actions = 2.5
    return cfg
