"""Unitree Go2W flat walking with the S10 walk-these-ways task and randomization.

Only the robot changes: joint and wheel names, PD gains, gravity bias and the
wheel axis sign come from the Go2W model, everything else is the wtw task.
"""
from pathlib import Path

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg, BuiltinVelocityActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.spec_config import CollisionCfg

from src.tasks import GO2W_EXPERIMENT
from src.tasks.common.config import legs
from src.tasks.common.randomization import training_events
from src.tasks.common.robot import NOMINAL_ARMATURE, PLATFORMS
from .wtw import GaitDriveCfg, make_wtw, observations, wheel_contacts, wtw_runner

LEGS = ("FL", "FR", "RL", "RR")
JOINTS = tuple(f"{leg}_{axis}_joint" for leg in LEGS for axis in ("hip", "thigh", "calf"))
WHEEL_JOINTS = tuple(f"{leg}_wheel_joint" for leg in LEGS)
WHEELS = tuple(f"{leg}_wheel_link" for leg in LEGS)
WHEEL_GEOMS = tuple(f"{leg}_wheel_collision" for leg in LEGS)
# Measured reflected rotor inertia of hip/thigh and calf.
HIP_ARMATURE = .00448
KNEE_ARMATURE = .01652
KNEE_LIMIT = 45.43


def spec():
    xml = Path(__file__).resolve().parents[2] / "assets/robots/unitree_go2w/xmls/go2w.xml"
    model = mujoco.MjSpec.from_file(str(xml))
    # Scene attachment ignores child solver options. MujocoCfg owns them.
    defaults = mujoco.MjOption()
    model.option.cone = defaults.cone
    model.option.impratio = defaults.impratio
    # mjlab adds its own actuators and sensors.
    for element in (*model.actuators, *model.sensors):
        model.delete(element)
    for body in model.bodies:
        for i, geom in enumerate(body.geoms):
            if (geom.contype or geom.conaffinity) and not geom.name:
                geom.name = f"{body.name}_collision{i}"
    return model


def robot(play=False):
    p = PLATFORMS["Go2W"]
    delay = 0 if play else 3
    wheel = r"[FR][LR]_wheel_collision"
    return EntityCfg(
        spec_fn=spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=(0., 0., p.height + .005),
            joint_pos={".*_hip_joint": 0., ".*_thigh_joint": p.hip_y, ".*_calf_joint": p.knee,
                       ".*_wheel_joint": 0.},
            joint_vel={".*": 0.}),
        collisions=(CollisionCfg(
            geom_names_expr=(".*_collision.*",), contype=1, conaffinity=0,
            condim={wheel: 3, ".*": 1}, priority={wheel: 1, ".*": 0},
            friction={wheel: (.6,)}, solimp={wheel: (.9, .95, .023)}),),
        articulation=EntityArticulationInfoCfg(
            soft_joint_pos_limit_factor=.9,
            actuators=(
                BuiltinPositionActuatorCfg(target_names_expr=(".*_hip_joint", ".*_thigh_joint"),
                                           stiffness=p.kp, damping=p.kd, effort_limit=p.leg_limit,
                                           armature=HIP_ARMATURE, delay_max_lag=delay),
                BuiltinPositionActuatorCfg(target_names_expr=(".*_calf_joint",),
                                           stiffness=p.kp, damping=p.kd, effort_limit=KNEE_LIMIT,
                                           armature=KNEE_ARMATURE, delay_max_lag=delay),
                BuiltinVelocityActuatorCfg(target_names_expr=WHEEL_JOINTS,
                                           damping=p.wheel_kv, effort_limit=p.wheel_limit,
                                           armature=NOMINAL_ARMATURE, delay_max_lag=delay),
            )),
    )


def make_go2w(play=False):
    cfg = make_wtw(play)
    cfg.scene.entities = {"robot": robot(play)}
    cfg.scene.sensors = (wheel_contacts(WHEEL_GEOMS),)
    cfg.commands["twist"].model = "Go2W"
    cfg.actions = {"drive": GaitDriveCfg(entity_name="robot", model="Go2W", joints=JOINTS,
                                         wheel_joints=WHEEL_JOINTS, wheel_bodies=WHEELS)}
    cfg.observations = {"actor": observations(True, play, JOINTS),
                        "critic": observations(False, play, JOINTS)}
    cfg.rewards["dof_pos_limits"].params["asset_cfg"] = legs(JOINTS)
    cfg.terminations["low"].params["minimum_height"] = .22
    if not play:
        # Same events and ranges as S10. Leg armature is measured, so only the wheels
        # sample the S10 armature range.
        cfg.events.update(training_events(JOINTS, WHEEL_GEOMS, ".*_(hip|thigh|calf|foot_motor)"))
        cfg.events["armature"].params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=WHEEL_JOINTS)
    return cfg


def go2w_runner():
    return wtw_runner(GO2W_EXPERIMENT)
