from mjlab.tasks.registry import register_mjlab_task

from . import STAND_TASK, M20S_EXPERIMENT, M20S_TASK, SWITCH_TASKS, FLARE_TASK, CLIMB_TASK, GO2W_TASK, SPIN_TASKS, WTW_TASK
from .stand.task import make_stand, stand_runner
from .stand.runner import StandRunner
from .climb.climb import make_climb
from .climb.climb_runner import ClimbRunner
from .common.config import make_runner
from .common.runner import GroupedRunner
from .wtw.go2w import go2w_runner, make_go2w
from .wtw.m20s import make_m20s, m20s_runner, PayloadRunner
from .spin.config import make_spin, spin_runner
from .spin.switch_rewards import make_switch, switch_runner
from .spin.flare import make_flare, flare_runner
from .wtw.wtw import make_wtw, wtw_runner

register_mjlab_task(task_id=WTW_TASK, env_cfg=make_wtw(), play_env_cfg=make_wtw(play=True),
                    rl_cfg=wtw_runner(), runner_cls=GroupedRunner)
register_mjlab_task(task_id=GO2W_TASK, env_cfg=make_go2w(), play_env_cfg=make_go2w(play=True),
                    rl_cfg=go2w_runner(), runner_cls=GroupedRunner)


for name, task in SPIN_TASKS.items():
    single = name == "single"
    register_mjlab_task(
        task_id=task,
        env_cfg=make_spin(single),
        play_env_cfg=make_spin(single, True),
        rl_cfg=spin_runner(single),
        runner_cls=GroupedRunner,
    )

register_mjlab_task(task_id=CLIMB_TASK, env_cfg=make_climb(), play_env_cfg=make_climb(True),
                    rl_cfg=make_runner("m20_climb"), runner_cls=ClimbRunner)
register_mjlab_task(task_id=FLARE_TASK, env_cfg=make_flare(), play_env_cfg=make_flare(True),
                    rl_cfg=flare_runner(), runner_cls=GroupedRunner)
for name, task in SWITCH_TASKS.items():
    skill = name.removeprefix("spin-")
    register_mjlab_task(
        task_id=task,
        env_cfg=make_switch(skill),
        play_env_cfg=make_switch(skill, play=True),
        rl_cfg=switch_runner(skill),
        runner_cls=GroupedRunner,
    )

register_mjlab_task(task_id=M20S_TASK, env_cfg=make_m20s(), play_env_cfg=make_m20s(play=True),
                    rl_cfg=m20s_runner(M20S_EXPERIMENT), runner_cls=PayloadRunner)
register_mjlab_task(task_id=STAND_TASK, env_cfg=make_stand(), play_env_cfg=make_stand(True),
                    rl_cfg=stand_runner(), runner_cls=StandRunner)
