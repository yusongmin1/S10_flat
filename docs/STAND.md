# S10 平地三模式站立与移动

任务名为 `Mjlab-Stand-HIM-DeepRobotics-S10`，命令行简称为 `stand`。它独立于原有的回旋任务。下面的命令在 `s10_flat` 根目录运行。

## 回放和训练

```bash
# 手动选择模式与速度，初始为四足静止
.venv/bin/python scripts/play.py --task stand

# 自动回放，每 3 秒重新选择模式并同时采样速度
.venv/bin/python scripts/play.py --task stand --switch-seconds 3

# 从已有四足策略新开训练，默认迭代编号 0 到 1000
scripts/train.sh --task stand

# 续训最新检查点，保留 HIM、PPO 优化器和课程进度
scripts/train.sh --task stand --agent.resume True --agent.max-iterations 100
```

手动回放时在 Viser 的 **S10 HIM** 面板选 Support。速度全为零仍保持所选支撑。自动回放会覆盖手动输入，因此不显示手动面板。回放与评估可加 `--checkpoint 路径/model_*.pt`。

| 控制值 | Support | 含义 | 训练速度 |
|---|---|---|---|
| 0 | quad | 四足平地 WTW | 前后 ±1.2 m/s，横向 ±0.35 m/s，转向 ±1.2 rad/s |
| 1 | rear | 后两轮着地，前腿抬起 | 前后 ±0.55 m/s，横向为零 |
| 2 | front | 前两轮着地，后腿抬起 | 与后双足相同 |

```python
mode = env.command_manager.get_term("mode")
mode.set_command(1, vx=0, vy=0, wz=0)   # 后双足站立
mode.set_command(2, vx=0, vy=0, wz=2)   # 前双足原地转
mode.set_command(0, vx=.45, vy=.1, wz=0)
```

以上为三条独立指令，在非自动回放的环境中按需调用其中一条。两种双足指令都强制清除横向速度。前后方向与四足的机身朝向保持一致。互换支撑先落地，切换依据四轮接触、机身倾角、角速度与轮速。开局先静止 0.6 秒，训练每隔 3 秒从另两种模式中随机选一种。调整训练间隔时将 [make_stand](../src/tasks/stand/task.py) 的 `resampling_time_range` 上下界一并改为所需秒数。间隔包含落地和起身，过短会在切换完成前收到下一条命令。

双足采样中约 35% 静止、30% 原地旋转、15% 直行、20% 同时前后移动和转向。原地旋转随机正反向，角速度幅值下限 0.25 rad/s，上限从 0.6 线性扩大到 4 rad/s。课程依赖累计 24000 个控制步，对应默认每轮 24 步、约 1000 轮。混合运动的角速度上限为 1.2 rad/s。

## 策略与仿真

- 四足分支冻结已有 S10 WTW 的网络和归一化统计量，保留 1.5 Hz 对角步态输入。共用的 S10 仿真步长为 4 ms，控制周期为 12 ms。新训练优先使用本机的 `s10_wtw/2026-12-27_16-09-15/model_9999.pt`，找不到时选最新 WTW 权重，亦可指定环境变量 `S10_WTW_CHECKPOINT`。完整检查点包含四足分支。
- [HIM](../src/tasks/stand/him.py) 采用 go2_stand 的估计器和训练方式。策略接收连续 6 帧，每帧 124 维。估计器学习三维速度及 16 维潜变量，PPO 使用当前测量和估计结果。训练监督使用真实速度，策略不接收真实线速度。估计器更新排除重置边界。
- 双足使用镜像共享策略。起身、平衡、落地的初始反馈系数通过并行仿真回报搜索获得，随模型保存为固定参数。PPO 学习有界动作修正。没有参考动作文件、关键帧、参考动作重置或双足时钟。奖励考虑直立、轮对承重、离地、关节速度和速度跟踪。腿关节允许平衡微调，轮关节继续驱动。轮速反馈和航向误差积分在离开双足时清零。
- [ONNX 导出](../deploy_mujoco/export_onnx.py) 包含 HIM 和两条策略分支，输入为按从旧到新顺序展平的 744 维观测，输出为 16 维动作。上层换挡逻辑、轮速反馈和力矩计算仍由环境负责。

## 验证

```bash
.venv/bin/python tests/test_stand.py
.venv/bin/python scripts/evaluate_stand.py --full
.venv/bin/python scripts/evaluate_stand.py --full --interval 7
.venv/bin/python deploy_mujoco/export_onnx.py --task stand
```

完整测试包含 48 个连续过程，分别从静止或 0.45 m/s 四足行进进入前双足或后双足，切换到另一对支撑，最后恢复四足。双足速度覆盖静止、正反向 1 至 4 rad/s 原地转、前进、后退和混合运动。每个阶段的末秒至少 90% 采样点满足姿态条件，全程不重置才计入通过。双足要求抬起方向正确、俯仰角超过 1.30 rad、横滚绝对值低于 0.35 rad、机身高度超过 0.38 m、两支撑轮各承重超过 4 N、悬空轮合计低于 2 N。

通过率统计姿态与接地。速度误差单独给出。`mean_range` 为最后一秒 12 个腿关节峰峰值的平均数，单位为弧度。`axle` 为同一秒内支撑轮轴中点相对该秒起点的最大平面位移，单位为米。躯干绕轮轴转动时，两者位移不同。测试结果只适用于仿真。

## 本次训练与实测

本次使用 2048 个并行环境。从第 900 轮恢复后加入轮速与转向误差修正，训练到第 1050 轮停止。[运行目录](../logs/rsl_rl/s10_stand_him/2026-12-29_06-45-12_odometry/) 中保存了 [策略](../logs/rsl_rl/s10_stand_him/2026-12-29_06-45-12_odometry/model_1050.pt)、[ONNX](../logs/rsl_rl/s10_stand_him/2026-12-29_06-45-12_odometry/model_1050.onnx) 和 [连续回放](../logs/rsl_rl/s10_stand_him/2026-12-29_06-45-12_odometry/stand_demo.mp4)。

| 每段持续时间 | 全程通过 | 原地转圈轮轴位移 | 静止时腿关节摆幅 | 带线速度指令的前进速度平均绝对误差 |
|---|---|---|---|---|
| 3 秒 | 48/48 | 6.8 / 7.5 cm | 0.0073 / 0.0108 rad | 0.072 / 0.162 m/s |
| 7 秒 | 48/48 | 6.2 / 6.1 cm | 0.0050 / 0.0057 rad | 0.021 / 0.035 m/s |

斜线两侧依次为首次起身和换到另一对支撑的结果。统计窗口均为该阶段最后一秒。3 秒内完成换腿后，留给跟踪速度的时间较短。

运行 `.venv/bin/python scripts/evaluate_stand.py --random` 会自动采样 256 个环境，每个环境连续换 5 次。两次仿真分别通过 1270/1280、1269/1280 次，均未触发摔倒重置。随机复测仍有少量切换未达到末秒姿态与接地要求。评估脚本只在全部通过时返回 0。
