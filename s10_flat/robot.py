from pathlib import Path

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg, BuiltinVelocityActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

LEGS = ("fl", "fr", "hl", "hr")
JOINTS = tuple(f"{leg}_{axis}_joint" for leg in LEGS for axis in ("hipx", "hipy", "knee"))
WHEELS = tuple(f"{leg}_wheel" for leg in LEGS)
WHEEL_GEOMS = tuple(w + "_collision0" for w in WHEELS)
ARMATURE_RANGE = (.001, .003)
NOMINAL_ARMATURE = sum(ARMATURE_RANGE) / 2
RADIUS = .081
HEIGHT = .38446
KP = 60.
KD = 1.5


def spec():
    return mujoco.MjSpec.from_file(str(Path(__file__).parent / "assets" / "S10.xml"))


def training_spec():
    model = spec()
    # Otherwise MuJoCo takes max(wheel, floor), masking low friction samples.
    for name in WHEEL_GEOMS:
        model.geom(name).priority = 1
    return model


def robot(play=False):
    delay = 0 if play else 3
    return EntityCfg(
        spec_fn=spec if play else training_spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=(0., 0., HEIGHT + .005),
            joint_pos={".*_hipx_joint": 0., "f._hipy_joint": -.4, "h._hipy_joint": .4,
                       "f._knee_joint": 1.1, "h._knee_joint": -1.1, ".*_wheel_joint": 0.},
            joint_vel={".*": 0.}),
        articulation=EntityArticulationInfoCfg(
            soft_joint_pos_limit_factor=.9,
            actuators=(
                BuiltinPositionActuatorCfg(target_names_expr=JOINTS, stiffness=KP,
                                           damping=KD, effort_limit=50., armature=NOMINAL_ARMATURE,
                                           delay_max_lag=delay),
                BuiltinVelocityActuatorCfg(target_names_expr=(".*_wheel_joint",),
                                           damping=.5, effort_limit=14., armature=NOMINAL_ARMATURE,
                                           delay_max_lag=delay),
            )),
    )


def wheel_contacts():
    return ContactSensorCfg(
        name="ground", fields=("found",), reduce="maxforce", num_slots=1,
        primary=ContactMatch(mode="geom", pattern=WHEEL_GEOMS,
                             entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"))
