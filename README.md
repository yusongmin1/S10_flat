# 云深处 S10 与 M20 运动控制

S10 平地行走使用无参考轨迹的 walk-these-ways 任务。S10 双腿、单腿和连续托马斯回旋，以及 M20 双向高台任务共用 mjlab 注册与 RSL-RL 训练入口。[连续托马斯回旋](docs/FLARE.md)包含侧向换支撑和腾空腿横扫。双腿和单腿回旋的配置、回放、训练方法及测试结果见 [S10 回旋任务](docs/MJLAB_SPIN.md)。M20 高台见 [M20_CLIMB.md](docs/M20_CLIMB.md)。

```bash
scripts/train.sh                       # 默认训练 S10 wtw
.venv/bin/python scripts/play.py       # 默认回放 S10 wtw
.venv/bin/python scripts/play.py --task flare
.venv/bin/python scripts/evaluate_flare.py
.venv/bin/python scripts/play.py --task double
.venv/bin/python scripts/play.py --task single
scripts/train.sh --task double
scripts/train.sh --task single
```

原 S10 和 M20 平地参考步态任务（`Mjlab-Velocity-Flat-DeepRobotics-S10`、`Mjlab-Velocity-Flat-DeepRobotics-M20`）已删除。`logs/rsl_rl/s10_flat/` 和 `logs/rsl_rl/m20_flat/` 中的旧权重保留，M20 高台首次训练仍从 `m20_flat` 检查点迁移。`config.py` 的基础环境、`control.py` 的参考步态控制器和 `rewards.py` 继续供高台、回旋和 wtw 任务使用。

## 目录

| 路径 | 内容 |
| --- | --- |
| `s10_flat/` | mjlab 任务包：`wtw.py` 平地行走、`go2w.py` Go2W 平地行走、`climb.py` M20 高台、`spin/` 下的双腿、单腿和连续回旋 |
| `scripts/` | 训练、回放和评估脚本 |
| `deploy_mujoco/` | CPU MuJoCo Sim2Sim：wtw 和回旋 |
| `tests/` | 测试 |
| `docs/` | 回旋和高台任务说明 |
| `pyproject.toml` | 包构建配置与依赖 |

所有命令都在项目根目录执行。`s10_flat` 包以可编辑方式安装。训练使用 MuJoCo-Warp 和 RSL-RL PPO。

## S10 平地行走（walk-these-ways）

任务名 `Mjlab-Velocity-Flat-WTW-DeepRobotics-S10`，命令行简称 `wtw`，代码在 [wtw.py](s10_flat/wtw.py)，日志保存到 `logs/rsl_rl/s10_wtw/<运行目录>/`。地面为平面，物理仿真 200 Hz，控制和策略更新 50 Hz，每回合 20 秒。

```bash
# 新开训练，默认 2048 个并行环境、3000 轮
scripts/train.sh
# 续训最近一次训练的最新权重，追加 1000 轮
scripts/train.sh --agent.resume True --agent.max-iterations 1000

# 回放最新权重，同时在权重旁导出同名 .onnx
.venv/bin/python scripts/play.py
# 十组固定指令评估；--zero-action 只看零动作基线
.venv/bin/python scripts/evaluate.py
.venv/bin/python scripts/evaluate.py --zero-action
```

回放使用 Viser，打开终端输出的本地地址。在 S10 面板中调节 `vx`、`vy` 和 `yaw rate`。取消 Manual 后，下一次采样会恢复随机指令。也可以用 `scripts/play.py --viewer native` 在原生窗口中查看。回放和评估都支持 `--checkpoint 路径/model_*.pt`。用 `.venv/bin/python -m tensorboard.main --logdir logs/rsl_rl/s10_wtw` 查看训练曲线。

### 指令

命令为机身航向坐标系的前向速度、左向速度和绕竖直轴的偏航角速度，每隔 3 至 5 秒重采样一次。上限分别为 1.5 m/s、0.45 m/s、1.2 rad/s，正负方向均采样。

| 指令 | 训练占比 | 期望行为 |
| --- | ---: | --- |
| 全零 | 15% | 四轮支撑静止 |
| 仅纵向 | 35% | 四轮滚行 |
| 仅横向 | 15% | 对角交替迈步 |
| 仅偏航 | 15% | 对角交替迈步 |
| 三轴组合 | 20% | 滚动和对角迈步配合 |

### 动作

不使用逆运动学步态参考。策略输出 16 维：

- 前 12 维为腿关节目标偏移。目标角 = 默认角 + 静态重力补偿（四轮站立时的静力矩 / Kp）+ 动作 × `(0.125, 0.25, 0.25)` rad（hipx、hipy、knee）。
- 后 4 维为轮速偏移。轮速目标 = 指令换算的滚动轮速 + 动作 × 2 rad/s。滚动轮速由有限加速度平滑后的 vx 和偏航角速度按轮半径 0.081 m 和半轮距换算。

腿的顺序为左前、右前、左后、右后。默认角前腿 `(0, -0.4, 1.1)`、后腿 `(0, 0.4, -1.1)` rad。动作限幅 ±3。

### 步态时钟

`vy` 或 `wz` 非零时启用对角小跑排程：左前与右后同相，右前与左后错开半周期，步频 2 Hz，支撑占比 50%，摆动最高 5 cm。时钟只用于奖励和观测，不生成腿部目标。站立和纯纵向指令时时钟清零，四轮都应接地。步频、摆动高度和支撑占比在 `GaitDriveCfg` 的 `frequency`、`clearance` 和 `stance` 中调整。

### 观测

Actor 与 Critic 的输入均为 57 维。训练时仅 Actor 的传感器量加噪声。两者都排除了轮角、轮心位置以及实际基座线速度。

| 下标（左闭右开） | 输入 |
| --- | --- |
| 0–3 | 三轴速度指令 |
| 3–6 | 机身坐标系角速度 |
| 6–9 | 机身坐标系重力方向 |
| 9–21 | 12 个腿关节角相对默认角的偏差 |
| 21–37 | 16 个关节角速度乘 0.05，按模型顺序逐腿排列，每腿含轮速 |
| 37–53 | 上一步策略输出 |
| 53–57 | 四个轮的时钟 `sin(2π·相位)`，不迈步时为零 |

### 奖励

权重见 `config.py` 和 `wtw.py`。期望接触概率用 σ=0.07 的平滑正态 CDF 计算。

| 名称 | 权重 | 作用 |
| --- | ---: | --- |
| `track_xy`、`track_yaw` | 4、2.5 | 平面速度和偏航角速度跟踪 |
| `pose` | 1.6 | 腿关节靠近默认角，迈步时放宽 |
| `rolling` | 1 | 不迈步时轮速跟随滚动轮速 |
| `swing_force` | −4 | 摆动相轮子仍有接触力 |
| `stance_slip` | −4 | 支撑相轮底接地点速度，正常滚动不受罚 |
| `clearance` | −800 | 摆动相轮底高度跟踪三角形曲线，相位 0.75 处 5 cm |
| `stance_air` | −1 | 支撑相轮子离地 |
| `level`、`vertical`、`wobble`、`height` | −20、−6、−0.15、−80 | 机身水平、竖直速度、横滚俯仰角速度、机身高度 |
| `quiet_legs`、`smoothness`、`jerk`、`effort` | −0.04、−0.018、−0.01、−0.00012 | 腿关节速度、动作变化率、二阶动作差分、力矩 |
| `limits`、`fall` | −3、−40 | 腿部软关节限位、提前终止 |

倾斜超过 0.85 rad 或基座低于 0.21 m 时提前结束回合。

### 结果

2048 个环境训练 10000 轮后，第 9999 轮权重的 `evaluate.py` 结果。速度单位为 m/s 和 rad/s，角度单位为度。

```text
target (vx vy wz)     mean vx     vy     wz   |vz| tilt° |dq|° contact gait
(0.0, 0.0, 0.0)       -0.001 -0.000 -0.000  0.000  0.142  0.399  1.000  1.000
(1.0, 0.0, 0.0)        0.996 -0.000 -0.000  0.000  0.048  0.503  1.000  1.000
(-1.0, 0.0, 0.0)      -0.992  0.000 -0.000  0.000  0.173  0.315  1.000  1.000
(0.0, 0.3, 0.0)       -0.004  0.312  0.011  0.024  1.490  4.241  0.540  0.939
(0.0, -0.3, 0.0)       0.007 -0.295 -0.001  0.033  1.851  4.674  0.530  0.922
(0.0, 0.0, 0.8)       -0.001  0.010  0.802  0.034  1.448  3.978  0.531  0.928
(0.0, 0.0, -0.8)       0.001  0.002 -0.811  0.039  1.464  3.943  0.535  0.941
(0.8, 0.25, 0.6)       0.791  0.279  0.606  0.035  1.279  4.318  0.520  0.938
(0.8, -0.25, -0.6)     0.813 -0.233 -0.613  0.043  2.194  4.927  0.540  0.919
(1.5, 0.45, 1.2)       1.486  0.338  1.175  0.065  1.252  5.795  0.512  0.884
```

评估每组运行 5 秒，去掉最初 1 秒，输出后 4 秒的三轴平均速度、平均绝对垂向速度、平均倾角、腿角平均绝对偏差、接地比例及步态得分。步态得分在摆动期按轮底高度与目标的接近程度计分，支撑期按是否接地计分。

## Go2W 平地行走

任务名 `Mjlab-Velocity-Flat-WTW-Unitree-Go2W`，命令行简称 `go2w`，代码在 [go2w.py](s10_flat/go2w.py)，日志保存到 `logs/rsl_rl/go2w_wtw/<运行目录>/`。指令、动作、步态时钟、57 维观测、奖励、终止条件和训练随机化都与 S10 wtw 相同，只替换机器人。

```bash
scripts/train.sh --task go2w
.venv/bin/python scripts/play.py --task go2w
.venv/bin/python scripts/evaluate.py --task go2w
.venv/bin/python tests/test_go2w.py
```

| 项目 | Go2W | S10 |
| --- | --- | --- |
| 总质量 | 19.1 kg | 19.0 kg |
| 默认角（髋、大腿、小腿） | 0、0.8、−1.5 rad，四条腿相同，轮心基本在髋关节正下方 | 前后腿镜像 |
| 站立高度 | 0.408 m | 0.384 m |
| 轮半径、半轮距 | 0.086 m、0.193 m | 0.081 m、0.181 m |
| 轮轴方向 | +Y，正转前进 | −Y，反转前进 |
| 腿部 PD | Kp 60、Kd 1.5；限幅髋和大腿 23.7 N·m，小腿 45.43 N·m | Kp 60、Kd 1.5 |
| 轮速增益 | Kv 2，限幅 23.7 N·m | Kv 0.5 |
| 折算惯量 | 髋和大腿 0.0045、小腿 0.0165、轮 0.02 kg·m² | 0.002 kg·m² |
| 低位终止 | 基座低于 0.22 m | 0.21 m |

模型来自 `blinkmimic-main/data/go2w_description/go2w.xml`，收录在 `s10_flat/assets/go2w/`。加载时删除 MJCF 自带的轮速执行器和传感器，由 mjlab 重新配置，机器人自碰撞关闭。重力补偿偏置按四轮只受竖直支撑力的静力学计算，髋关节约 ∓2.1 N·m、小腿约 5.2 N·m。

腿部 Kp 不能用 Go2 常见的 20–40：轮子可以自由滚动，腿在水平方向只靠关节刚度支撑。零动作、以 1 m/s 前进时，Kp 25–40 的机身会逐渐抬头塌到约 −34° 俯仰，Kp 50 起才能稳定滚行。

随机化与 S10 只有两处不同：连杆质量随机化作用在 `hip`、`thigh`、`calf` 连杆上；Go2W 各关节的折算惯量差别较大，所以不像 S10 那样统一采样 0.001–0.003，而是各自乘 0.5–1.5，相对幅度与 S10 相同。

## MuJoCo Sim2Sim

`deploy_mujoco/` 参照 dreamwaq 的 `deploy_mujoco` 编写。它用 CPU MuJoCo 和 onnxruntime 运行策略，不依赖 mjlab。

### S10 wtw（摇杆控制）

`deploy_mujoco_s10.py` 把 `wtw.py` 的动作换算和步态时钟移植为 numpy，按 200 Hz 计算腿部 PD 力矩和轮速反馈力矩。物理参数与回放一致，在 `deploy_mujoco/configs/s10_wtw.yaml` 中设置。

```bash
# 窗口运行，默认加载 logs/rsl_rl/s10_wtw 下最近的 model_*.pt，首次运行时在旁边导出同名 .onnx
.venv/bin/python deploy_mujoco/deploy_mujoco_s10.py
.venv/bin/python deploy_mujoco/deploy_mujoco_s10.py --policy logs/rsl_rl/s10_wtw/<运行目录>/model_9999.pt

# 无窗口，按固定指令跑 5 秒，输出第 1 秒之后的平均速度
.venv/bin/python deploy_mujoco/deploy_mujoco_s10.py --headless --cmd 1.0 0 0 --cmd 0 0 0.8

# 查看手柄原始轴号和按键号，用于修改 joystick_axes 和 joystick_buttons
.venv/bin/python deploy_mujoco/deploy_mujoco_s10.py --joystick_test
```

手柄操作：左摇杆上下控制 `vx`，左右控制 `vy`；右摇杆左右控制偏航角速度。LB/RB 切换挡位，三挡的 `vx` 上限分别为 0.5、1.0、1.5 m/s。Y 键复位机器人。`vy` 和偏航角速度上限沿用训练值 0.45 m/s 和 1.2 rad/s。没有手柄时用键盘：上下方向键或 6/7 调 `vx`，8/9 调 `vy`，左右方向键或 -/= 调偏航角速度，End 清零，PgUp/PgDn 换挡，Home 复位。按键为全局监听，避开了 MuJoCo 查看器自带的字母和 0–5 快捷键。终端每 0.5 秒打印一次指令、实测速度（航向坐标系）和误差；画面中蓝色箭头为指令，绿色箭头为实测速度。

第 9999 轮权重在 CPU MuJoCo 中的无窗口结果与 mjlab 一致，例如横移 0.3 m/s 实测 0.322（mjlab 0.312），原地转 0.8 rad/s 实测 0.804（mjlab 0.802），组合指令 (0.8, 0.25, 0.6) 实测 (0.794, 0.282, 0.607)。

### 托马斯回旋 Sim2Sim

`deploy_mujoco/deploy_mujoco_spin.py` 运行双腿和单腿回旋。`spin/control.py` 的时序参考与动作混合、`spin/mdp.py` 的 61 维观测和终止条件已移植为 numpy。物理设置与训练相同（4 ms 欧拉积分、12 ms 策略步、开启自碰撞、腿部 PD 220/4.5），在 `configs/spin_double.yaml` 和 `configs/spin_single.yaml` 中设置。每次从静止开始，完整执行 952 步序列。

```bash
# 窗口运行，空闲时保持起始姿态，按 Enter 或手柄 A 开始一次回旋
.venv/bin/python deploy_mujoco/deploy_mujoco_spin.py --task double
.venv/bin/python deploy_mujoco/deploy_mujoco_spin.py --task single --loop   # 立即开始，正反方向交替循环

# 无窗口，正反转各跑一次，按 evaluate_spin.py 的同一套标准输出指标
.venv/bin/python deploy_mujoco/deploy_mujoco_spin.py --task single --headless --speed 4.9
```

手柄 A 开始、B 中止、X 切换方向、LB/RB 调峰值转速（每次 0.05 rad/s，限制在训练范围：双腿 4.0–4.4、单腿 4.7–5.1）。键盘 Enter 开始、Home 中止、左/右方向键选正/反转、上/下方向键调转速。方向和转速在下一次开始时生效。运行中终端打印步数、仰角与参考、偏航角速度与参考、累计圈数；结束或提前终止时输出与 `evaluate_spin.py` 相同字段的指标（终止时附原因）。

CPU MuJoCo 与 mjlab（MuJoCo-Warp）在第 1499 轮权重上的对比：

| 任务 | 方向 | 引擎 | 后轮支撑达标 | 前轮支撑达标 | 圈数 | 最大水平偏移 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 双腿 | 正 | CPU / Warp | 100% / 100% | 98.3% / 99.0% | 6.41 / 6.40 | 0.25 / 0.28 m |
| 双腿 | 反 | CPU / Warp | 98.7% / 98.0% | 100% / 100% | 6.38 / 6.38 | 0.27 / 0.27 m |
| 单腿 | 正 | CPU / Warp | 100% / 100% | 100% / 100% | 7.52 / 7.51 | 0.68 / 0.75 m |
| 单腿 | 反 | CPU / Warp | 100% / 100% | 100% / 100% | 7.56 / 7.56 | 0.61 / 0.58 m |

`play.py` 启动时会在权重旁导出同名 `.onnx`（已是最新则跳过）。也可以单独导出：`.venv/bin/python deploy_mujoco/export_onnx.py --task double --checkpoint <路径>`。

## 训练随机化

参数范围和采样时机参照 `go2_stand`，定义在 [randomization.py](s10_flat/randomization.py)。关节侧折算惯量范围由 [robot.py](s10_flat/robot.py) 的 `ARMATURE_RANGE` 控制。模型启动时，每个并行环境独立采样一次，之后的回合复位保留该环境的动力学参数。

| 时机 | 随机项 | 范围和作用方式 |
| --- | --- | --- |
| 启动 | 折算惯量 `dof_armature` | 12 个腿关节与 4 个轮关节各自独立均匀采样 0.001–0.003 kg·m²，不影响浮动基座 |
| 启动 | 质量和质心 | 基座质量加 ±1 kg，12 个腿连杆质量分别乘 0.9–1.1，基座质心三轴各偏移 ±0.03 m。保留刚体惯性张量 |
| 启动 | 电机增益 | 腿部 Kp、Kd 各自独立乘 0.9–1.1 的对数均匀倍率，轮子仅对速度增益 Kv 做同范围随机化 |
| 启动 | 电机输出 | 各电机限幅后独立乘 0.9–1.1 均匀倍率。执行器和关节的力矩限幅同步缩放 |
| 启动 | 轮地摩擦 | 每台机器人四轮共享一个 0.3–1.2 的均匀采样值，训练时轮碰撞体的摩擦优先于地面 |
| 启动 | 编码器偏置 | 腿部位置控制目标减去各自的 ±0.01 rad 偏置，轮子采用速度控制 |
| 每次复位 | 初始关节状态 | 默认角加 ±0.1 rad，初始角速度为零 |
| 每隔 4–6 秒 | 基座推扰 | x、y、z 线速度分别加 ±0.5、±0.5、±0.2 m/s，滚转、俯仰、偏航角速度分别加 ±0.52、±0.52、±0.78 rad/s |
| 每个物理步 | 执行器延迟 | 腿部位置目标和轮速目标均延迟 0–3 步，即 0–15 ms |
| 每个控制步 | Actor 均匀噪声 | 角速度 ±0.2 rad/s、重力投影 ±0.05、腿角 ±0.01 rad、关节角速度 ±0.5 rad/s（缩放后 ±0.025） |

指令、上一帧动作和时钟不加噪，Critic 使用干净观测。回放和评估关闭上述随机化，腿和轮的折算惯量固定为区间中值 0.002 kg·m²。

## 验证和复现

```bash
# 验证 wtw 观测隔离、接触排程、零动作滚行和训练随机化
.venv/bin/python tests/test_task.py
.venv/bin/python tests/test_go2w.py
.venv/bin/python tests/test_climb.py
.venv/bin/python tests/test_flare.py

# 在本机已有 mjlab 依赖的 Python 环境中重建虚拟环境
python -m venv --system-site-packages .venv
.venv/bin/python -m pip install --no-build-isolation -e .
```

S10 模型和网格来自本机 `dreamwaq_80-main_关节角度还可以上高台上不去了/resources/robots/S10/mjcf`。默认角与 PD 增益沿用配套 `legged_gym/envs/S10/s10_config.py`。随项目收录的 MJCF 去掉独立地面、灯光、传感器和原电机，由 mjlab 配置地面、驱动器和接触检测，保留圆柱轮碰撞体，关闭机器人自碰撞。当前为平地仿真任务，未做实机辨识或部署验证。
