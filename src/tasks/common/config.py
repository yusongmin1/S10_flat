from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg as Obs
from mjlab.managers.reward_manager import RewardTermCfg as Reward
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg as End
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.scene import SceneCfg
from mjlab.sim import SimulationCfg, MujocoCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg
from mjlab.viewer import ViewerConfig

from src.tasks import EXPERIMENT
from . import rewards as r
from .commands import TwistCfg
from .control import DriveCfg
from .randomization import training_events
from .robot import JOINTS, robot, wheel_contacts


def legs(joints=JOINTS):
    return SceneEntityCfg("robot", joint_names=joints, preserve_order=True)


def observations(actor, play):
    def noise(v):
        return UniformNoiseCfg(n_min=-v, n_max=v) if actor else None
    return ObservationGroupCfg(enable_corruption=actor and not play, terms={
        "command": Obs(func=mdp.generated_commands, params={"command_name": "twist"}),
        "gyro": Obs(func=mdp.base_ang_vel, noise=noise(.2)),
        "gravity": Obs(func=mdp.projected_gravity, noise=noise(.05)),
        "leg_position": Obs(func=mdp.joint_pos_rel, params={"asset_cfg": legs()}, noise=noise(.01)),
        "joint_velocity": Obs(func=mdp.joint_vel_rel, scale=.05, noise=noise(.5)),
        "previous_action": Obs(func=mdp.last_action),
    })


def make_env(play=False, model="S10"):
    drive = DriveCfg(entity_name="robot", model=model)
    if model == "M20":
        drive.frequency, drive.clearance, drive.stance = 2., .045, .64
        drive.forward_accel, drive.command_alpha = 2.5, .12
        drive.support_scale = 1.15
        drive.damping_feedforward = False
    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(entities={"robot": robot(play, model)}, sensors=(wheel_contacts(),),
                       terrain=TerrainEntityCfg(terrain_type="plane"),
                       num_envs=1 if play else 2048, extent=2.),
        sim=SimulationCfg(nconmax=48, njmax=256, contact_sensor_maxmatch=64,
                          mujoco=MujocoCfg(timestep=.005, iterations=10, ls_iterations=20,
                                           cone="elliptic", impratio=5.)),
        decimation=4, episode_length_s=20.,
        viewer=ViewerConfig(origin_type=ViewerConfig.OriginType.ASSET_BODY,
                            entity_name="robot", body_name="base_link", distance=2.),
        commands={"twist": TwistCfg(model=model, resampling_time_range=(3., 5.))},
        actions={"drive": drive},
        observations={"actor": observations(True, play), "critic": observations(False, play)},
        rewards={
            "tracking_lin_vel": Reward(func=r.tracking, weight=3., params={"yaw": False}),
            "tracking_ang_vel": Reward(func=r.tracking, weight=1.5, params={"yaw": True}),
            "pose": Reward(func=r.leg_pose, weight=1.6),
            "quiet_legs": Reward(func=r.leg_motion, weight=-.04),
            "rolling": Reward(func=r.wheels, weight=1.),
            "contact_pattern": Reward(func=r.gait, weight=2.),
            "level": Reward(func=mdp.flat_orientation_l2, weight=-20.),
            "vertical": Reward(func=r.vertical, weight=-6.),
            "wobble": Reward(func=r.wobble, weight=-.15),
            "height": Reward(func=r.height, weight=-80.),
            "slip": Reward(func=r.slip, weight=-1.),
            "action_rate_l2": Reward(func=mdp.action_rate_l2, weight=-.018),
            "dof_acc_l2": Reward(func=mdp.joint_acc_l2, weight=-2.5e-7),
            "effort": Reward(func=mdp.joint_torques_l2, weight=-.00012),
            "dof_pos_limits": Reward(func=mdp.joint_pos_limits, weight=-3., params={"asset_cfg": legs()}),
            "fall": Reward(func=mdp.is_terminated, weight=-40.),
        },
        terminations={
            "timeout": End(func=mdp.time_out, time_out=True),
            "tilt": End(func=mdp.bad_orientation, params={"limit_angle": .85}),
            "low": End(func=mdp.root_height_below_minimum, params={"minimum_height": .29 if model == "M20" else .21}),
        })
    cfg.metrics = {
        "error_vel_xy": MetricsTermCfg(func=r.error_vel_xy),
        "error_vel_yaw": MetricsTermCfg(func=r.error_vel_yaw),
    }
    if not play:
        cfg.events.update(training_events())
    return cfg


def make_runner(experiment=EXPERIMENT):
    net = dict(hidden_dims=(256, 128, 128), activation="elu", obs_normalization=True)
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(**net, distribution_cfg={
            "class_name": "GaussianDistribution", "init_std": .4, "std_type": "log",
            "std_range": (.05, .55)}),
        critic=RslRlModelCfg(**net),
        algorithm=RslRlPpoAlgorithmCfg(learning_rate=.0008, entropy_coef=.001),
        experiment_name=experiment, logger="tensorboard", upload_model=False,
        clip_actions=3., save_interval=100, num_steps_per_env=24, max_iterations=10000)
