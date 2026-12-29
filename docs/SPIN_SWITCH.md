# S10 指令切换回旋

三个任务分别注册、训练、保存和加载模型。共同的基础指令为默认站立 `stand` 和四轮旋转 `four`。每个策略只学习一项额外动作。

| 任务 | 专项指令 | 权重目录（相对 logs/rsl_rl） |
| --- | --- | --- |
| spin-double | double 双后轮支撑、double_front 双前轮支撑 | s10_spin_switch_double |
| spin-single | single 左后轮支撑、single_front 左前轮支撑 | s10_spin_switch_single |
| spin-flare | flare 连续换支撑回旋 | s10_spin_switch_flare |

原混合入口 `spin` 已撤下，原权重在 `s10_spin_switch`。旧版 `double`、`single` 和 `flare` 仍为定时任务。下列命令可将 `spin-single` 换为表中任一任务。

```bash
scripts/train.sh --task spin-single
scripts/train.sh --task spin-single --agent.resume True --agent.max-iterations 1000
.venv/bin/python scripts/play.py --task spin-single
.venv/bin/python scripts/evaluate_switch.py --task spin-single --speed 4 --hold 13
.venv/bin/python deploy_mujoco/deploy_mujoco_switch.py --task spin-single
.venv/bin/python deploy_mujoco/deploy_mujoco_switch.py --task spin-single --headless four --speed -4
.venv/bin/python tests/test_switch.py
```

Viser 的 Support 菜单只显示当前任务的指令，Yaw 调节有符号转速。CPU 窗口中按 0 站立、1 四轮、2 专项动作。双腿和单腿任务还可按 3 切到前支撑。按 F 反转，方括号键调整速度。启动时默认站立，之后指令保持至更改或仿真重置。转速归零或下发 stand 回站。切换不重置关节，控制周期 12 ms。

训练每隔 0.8 至 3.6 秒独立重采样，站立占 15%，四轮占 40%，本任务专项占 45%。旋转速度绝对值 2.5 至 5 rad/s。回放无固定结束时间。试训从原混合模型 `2026-12-27_19-46-10/model_2900.pt` 分别初始化，每个任务独立运行 50 轮 PPO。默认加载各自最新的模型。手动指定权重时注意三个任务为迁移保留了相同输入维度。

新策略的指令和传感器处理见 [switch.py](../src/tasks/spin/switch.py)。在 mjlab 的回放环境中，可以直接设置指令。若使用向量环境包装器，主动发指令后更新观测缓存再推理。

```python
base = env.unwrapped
mode = base.command_manager.get_term("mode")
mode.set("four", 4.0)  # 也可在任意控制步改成 mode.set("single", -4.0) 或 mode.set()
base.observation_manager.compute(update_history=True)
obs = env.get_observations()
```

- 输入为 63 维。模式、转速、当前姿态与速度、腿部关节状态、轮速、上一次滤波后的腿目标、轮高和接地载荷。前支撑通过镜像复用后支撑策略。输出 16 维，控制腿部相对默认姿态的偏移和轮速修正。前馈轮速由实测横向力臂与指令转速计算。
- [奖励](../src/tasks/spin/switch_rewards.py)使用实测轮位、俯仰角或倾斜方向匹配姿态，检查实际支撑、侧向力和转速。四轮参考轮心纵向位置约 ±2 cm，先鼓励横向错开，再奖励纵向接近。单腿目标要求其余三轮卸载。参考姿态仅在训练奖励中计算。重置使用默认站姿，切换时不写入机器人状态。
- 回放继续检查过度倾斜、低机身、碰撞和轮间距。间距指标使用同侧前后轮纵向距离加两倍横向距离的最小值，小于 0.185 m 触发重置。该指标是几何近似，不能当作轮胎表面净距。
- 连续评估同时跑正反转和前后支撑（回旋仅测正反转）。每段后半程输出偏航速度、姿态、轮心纵向偏差、侧向力和姿态达标比例。四轮要求四轮接地且每个轮心离横轴小于 5 cm。竖起要求俯仰角超过 1.22 rad 且指定轮承重、其余轮卸载。回旋的姿态比例只统计倾斜幅度，不能据此判定完整回旋。发生重置后标记 INVALID，避免把重置后的站立误记为恢复成功。
