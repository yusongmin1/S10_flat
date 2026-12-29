from dataclasses import dataclass, replace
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


@dataclass(frozen=True)
class Platform:
    radius: float
    height: float
    hip_y: float
    knee: float
    kp: float
    kd: float
    wheel_kv: float
    leg_limit: float
    wheel_limit: float
    link_length: float
    hip_to_wheel_y: float
    hip_to_wheel_x: float
    nominal_depth: float
    half_track: float
    half_wheelbase: float
    # FL, FR, HL, HR. Static inverse dynamics with the four wheels supporting
    # the model at its default pose, and gravity alone with no ground forces.
    standing_torque: tuple[float, ...]
    gravity_torque: tuple[float, ...]
    # Sign of the wheel joint axis along body +Y.
    wheel_axis: float = -1.


PLATFORMS = {
    "S10": Platform(
        radius=RADIUS, height=HEIGHT, hip_y=-.4, knee=1.1,
        kp=KP, kd=KD, wheel_kv=.5, leg_limit=50., wheel_limit=14.,
        link_length=.18, hip_to_wheel_y=.123791, hip_to_wheel_x=.04586388,
        nominal_depth=.30346257, half_track=.181191, half_wheelbase=.273564,
        standing_torque=(4.25, -2.40, -4.82, -2.71, -1.83, -3.37,
                         4.26, 2.41, 4.82, -2.72, 1.83, 3.38),
        gravity_torque=(-2.28, .018, 1.30, 2.28, .018, 1.30,
                        -2.28, -.018, -1.30, 2.28, -.018, -1.30)),
    "M20": Platform(
        radius=.09, height=.52659915, hip_y=-.6, knee=1.,
        kp=80., kd=2., wheel_kv=.6, leg_limit=76.4, wheel_limit=21.6,
        link_length=.25, hip_to_wheel_y=.158076, hip_to_wheel_x=-.04380603,
        nominal_depth=.43659915, half_track=.226576, half_wheelbase=.27029397,
        standing_torque=(8.83231, .77526, -6.88276, -8.73056, .736, -6.83057,
                         8.66143, -.72596, 6.78881, -8.58478, -.70763, 6.72903),
        gravity_torque=(-4.67752, -2.96859, 1.43757, 4.68837, -2.98266, 1.43377,
                        -4.6897, 2.97391, -1.43378, 4.67545, 2.96705, -1.43757)),
    "Go2W": Platform(
        radius=.086, height=.40756, hip_y=.8, knee=-1.5,
        kp=60., kd=1.5, wheel_kv=2., leg_limit=23.7, wheel_limit=23.7,
        link_length=.213, hip_to_wheel_y=.0955, hip_to_wheel_x=-.00695,
        nominal_depth=.32156, half_track=.1928, half_wheelbase=.1934,
        standing_torque=(-2.228, .147, 5.35, 2.228, .147, 5.35,
                         -2.026, .161, 5.042, 2.026, .161, 5.042),
        gravity_torque=(2.445, .487, -1.787, -2.445, .487, -1.787,
                        2.445, .487, -1.787, -2.445, .487, -1.787),
        wheel_axis=1.),
}


# M20S MJCF has the same geometry, masses and nominal pose as M20.
PLATFORMS["M20S"] = replace(PLATFORMS["M20"], leg_limit=140., wheel_limit=28.5)


def spec():
    xml = Path(__file__).resolve().parents[2] / "assets/robots/deep_robotics_s10/xmls/S10.xml"
    return mujoco.MjSpec.from_file(str(xml))


def m20_spec():
    xml = Path(__file__).resolve().parents[2] / "assets/robots/deep_robotics_m20/xmls/M20.xml"
    return mujoco.MjSpec.from_file(str(xml))


def m20s_spec():
    xml = Path(__file__).resolve().parents[2] / "assets/robots/deep_robotics_m20s/xmls/M20S.xml"
    model = mujoco.MjSpec.from_file(str(xml))
    # The SDK ships a standalone scene. mjlab provides its own floor and drives.
    for element in (model.geom("floor"), *model.lights, *model.actuators, *model.sensors):
        model.delete(element)
    for body in model.bodies:
        for i, geom in enumerate(g for g in body.geoms if g.contype):
            geom.name = f"{body.name}_collision{i}"
    # A separate welded box preserves the randomized base COM and inertia.
    # Compile at 1 kg so the reset event can scale the principal moments per kg.
    payload = model.body("base_link").add_body(name="payload", pos=(0., 0., .18))
    payload.add_geom(name="cargo", type=mujoco.mjtGeom.mjGEOM_BOX, size=(.21, .12, .09),
                     mass=1., contype=0, conaffinity=0, group=2, rgba=(.2, .48, .68, 1.))
    return _with_wheel_priority(model)


def training_spec():
    return _with_wheel_priority(spec())


def m20_training_spec():
    return _with_wheel_priority(m20_spec())


def _with_wheel_priority(model):
    # Otherwise MuJoCo takes max(wheel, floor), masking low friction samples.
    for name in WHEEL_GEOMS:
        model.geom(name).priority = 1
    return model


def robot(play=False, model="S10"):
    p = PLATFORMS[model]
    play_spec, train_spec = {"S10": (spec, training_spec),
                             "M20": (m20_spec, m20_training_spec),
                             "M20S": (m20s_spec, m20s_spec)}[model]
    delay = 0 if play else 3
    return EntityCfg(
        spec_fn=play_spec if play else train_spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=(0., 0., p.height + .005),
            joint_pos={".*_hipx_joint": 0., "f._hipy_joint": p.hip_y, "h._hipy_joint": -p.hip_y,
                       "f._knee_joint": p.knee, "h._knee_joint": -p.knee, ".*_wheel_joint": 0.},
            joint_vel={".*": 0.}),
        articulation=EntityArticulationInfoCfg(
            soft_joint_pos_limit_factor=.9,
            actuators=(
                BuiltinPositionActuatorCfg(target_names_expr=JOINTS, stiffness=p.kp,
                                           damping=p.kd, effort_limit=p.leg_limit,
                                           armature=NOMINAL_ARMATURE, delay_max_lag=delay),
                BuiltinVelocityActuatorCfg(target_names_expr=(".*_wheel_joint",),
                                           damping=p.wheel_kv, effort_limit=p.wheel_limit,
                                           armature=NOMINAL_ARMATURE, delay_max_lag=delay),
            )),
    )


def wheel_contacts():
    return ContactSensorCfg(
        name="ground", fields=("found",), reduce="maxforce", num_slots=1,
        primary=ContactMatch(mode="geom", pattern=WHEEL_GEOMS,
                             entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"))
