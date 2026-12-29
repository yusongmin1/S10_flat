# Default experiment of the shared base runner in config.make_runner.
EXPERIMENT = "s10_flat"
WTW_TASK = "Mjlab-Velocity-Flat-WTW-DeepRobotics-S10"
WTW_EXPERIMENT = "s10_wtw"
GO2W_TASK = "Mjlab-Velocity-Flat-WTW-Unitree-Go2W"
GO2W_EXPERIMENT = "go2w_wtw"
M20S_TASK = "Mjlab-Velocity-Flat-WTW-DeepRobotics-M20S"
M20S_EXPERIMENT = "m20s_wtw_history"
FLAT_TASKS = {"wtw": WTW_TASK, "go2w": GO2W_TASK, "m20s": M20S_TASK}
FLARE_TASK = "Mjlab-Flare-Flat-DeepRobotics-S10"
SPIN_TASKS = {
    "double": "Mjlab-Spin-Flat-DeepRobotics-S10",
    "single": "Mjlab-SingleSpin-Flat-DeepRobotics-S10",
}
CLIMB_TASK = "Mjlab-Climb-DeepRobotics-M20"
SWITCH_TASKS = {
    f"spin-{skill}": f"Mjlab-Spin{skill.title()}Switch-Flat-DeepRobotics-S10"
    for skill in ("double", "single", "flare")
}
STAND_TASK = "Mjlab-Stand-HIM-DeepRobotics-S10"
