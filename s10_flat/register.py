from mjlab.tasks.registry import register_mjlab_task

from . import TASK, SPIN_TASKS
from .config import make_env, make_runner
from .spin.config import make_spin, spin_runner

register_mjlab_task(
    task_id=TASK,
    env_cfg=make_env(),
    play_env_cfg=make_env(play=True),
    rl_cfg=make_runner(),
)


for name, task in SPIN_TASKS.items():
    single = name == "single"
    register_mjlab_task(
        task_id=task,
        env_cfg=make_spin(single),
        play_env_cfg=make_spin(single, True),
        rl_cfg=spin_runner(single),
    )
