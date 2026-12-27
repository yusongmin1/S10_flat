"""Go2 stand training randomization adapted to the position and velocity drives.

All joints sample armature from ARMATURE_RANGE, except the Go2W legs, which
keep their measured rotor inertias.
"""
from math import log

import torch
from mjlab.actuator import BuiltinVelocityActuator
from mjlab.envs import mdp
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg as Event, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .robot import ARMATURE_RANGE, JOINTS, WHEEL_GEOMS


@requires_model_fields("actuator_gainprm", "actuator_biasprm", "actuator_forcerange",
                       "jnt_actfrcrange")
def randomize_motors(env, env_ids, kp_range, kd_range, torque_multiplier):
    """Implement strength * clip(PD, -limit, limit) for both types of servo."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    robot = env.scene["robot"]
    model = env.sim.model
    default = env.sim.get_default_field
    rows = env_ids[:, None]
    for actuator in robot.actuators:
        ctrl = actuator.global_ctrl_ids
        joints = robot.indexing.joint_ids[actuator.target_ids]
        strength = torch.empty(len(env_ids), len(ctrl), device=env.device).uniform_(
            *torque_multiplier)

        def gain(bounds):
            return strength * torch.empty_like(strength).uniform_(
                log(bounds[0]), log(bounds[1])).exp_()

        kd = gain(kd_range)
        # Velocity servos use the same Kv on target and feedback, and no Kp.
        target = kd if isinstance(actuator, BuiltinVelocityActuator) else gain(kp_range)
        model.actuator_gainprm[rows, ctrl, 0] = default("actuator_gainprm")[ctrl, 0] * target
        model.actuator_biasprm[rows, ctrl, 1] = default("actuator_biasprm")[ctrl, 1] * target
        model.actuator_biasprm[rows, ctrl, 2] = default("actuator_biasprm")[ctrl, 2] * kd
        limits = default("actuator_forcerange")[ctrl] * strength[..., None]
        model.actuator_forcerange[rows, ctrl] = limits
        # Both MJCF models also clamp the net joint torque. Keep both limits in sync.
        model.jnt_actfrcrange[rows, joints] = limits


def training_events(joints=JOINTS, wheel_geoms=WHEEL_GEOMS, links=".*_(hipx|hipy|knee)",
                    armature=(ARMATURE_RANGE, "abs")):
    ranges, operation = armature
    return {
        "armature": Event(func=dr.joint_armature, mode="startup", params={
            "ranges": ranges, "distribution": "uniform", "operation": operation,
            "shared_random": False}),
        "motors": Event(func=randomize_motors, mode="startup", params={
            "kp_range": (.9, 1.1), "kd_range": (.9, 1.1), "torque_multiplier": (.9, 1.1)}),
        "trunk_mass": Event(func=dr.body_mass, mode="startup", params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
            "operation": "add", "ranges": (-1., 1.)}),
        "link_mass": Event(func=dr.body_mass, mode="startup", params={
            "asset_cfg": SceneEntityCfg("robot", body_names=(links,)),
            "operation": "scale", "ranges": (.9, 1.1)}),
        "foot_friction": Event(func=dr.geom_friction, mode="startup", params={
            "asset_cfg": SceneEntityCfg("robot", geom_names=wheel_geoms),
            "operation": "abs", "ranges": (.3, 1.2), "shared_random": True}),
        "encoder_bias": Event(func=dr.encoder_bias, mode="startup", params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=joints), "bias_range": (-.01, .01)}),
        "trunk_com": Event(func=dr.body_com_offset, mode="startup", params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)), "operation": "add",
            "ranges": {0: (-.03, .03), 1: (-.03, .03), 2: (-.03, .03)}}),
        "joint_reset": Event(func=mdp.reset_joints_by_offset, mode="reset", params={
            "position_range": (-.1, .1), "velocity_range": (0., 0.)}),
        "push": Event(func=mdp.push_by_setting_velocity, mode="interval",
                      interval_range_s=(4., 6.), params={"velocity_range": {
                          "x": (-.5, .5), "y": (-.5, .5), "z": (-.2, .2),
                          "roll": (-.52, .52), "pitch": (-.52, .52), "yaw": (-.78, .78)}}),
    }
