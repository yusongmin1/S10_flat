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

原 S10 和 M20 平地参考步态任务（`Mjlab-Velocity-Flat-DeepRobotics-S10`、`Mjlab-Velocity-Flat-DeepRobotics-M20`）已删除。`logs/rsl_rl/s10_flat/` 和 `logs/rsl_rl/m20_flat/` 中的旧权重保留，M20 高台首次训练仍从 `m20_flat` 检查点迁移。`src/tasks/common` 的基础环境、参考步态控制器和奖励继续供高台、回旋和 wtw 任务使用。

## 目录

| 路径 | 内容 |
| --- | --- |
| `src/assets/robots/` | S10、M20、Go2W 的 XML 和网格 |
| `src/tasks/` | mjlab 任务：`common/` 共享环境，`wtw/` 平地行走，`climb/` M20 高台，`spin/` 双腿、单腿和连续回旋 |
| `scripts/` | 训练、回放和评估脚本 |
| `deploy_mujoco/` | CPU MuJoCo Sim2Sim：S10 / Go2W wtw 和回旋 |
| `tests/` | 测试 |
| `docs/` | 回旋和高台任务说明 |
| `pyproject.toml` | 包构建配置与依赖 |

所有命令都在项目根目录执行。`src` 包以可编辑方式安装。训练使用 MuJoCo-Warp 和 RSL-RL PPO。

## S10 平地行走（walk-these-ways）

任务名 `Mjlab-Velocity-Flat-WTW-DeepRobotics-S10`，命令行简称 `wtw`，代码在 [wtw.py](src/tasks/wtw/wtw.py)，日志保存到 `logs/rsl_rl/s10_wtw/<运行目录>/`。地面为平面，物理仿真 200 Hz，控制和策略更新 50 Hz，每回合 20 秒。

```bash
# 新开训练，默认 2048 个并行环境、10000 轮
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

`vy` 或 `wz` 非零时启用对角小跑排程：左前与右后同相，右前与左后错开半周期，步频 1.5 Hz（Go2W 为 2 Hz），支撑占比 50%，摆动最高 5 cm。时钟只用于奖励和观测，不生成腿部目标。站立和纯纵向指令时时钟清零，四轮都应接地。步频、摆动高度和支撑占比在 `GaitDriveCfg` 的 `frequency`、`clearance` 和 `stance` 中调整，S10 的步频在 `make_wtw` 中设置。Sim2Sim 的步频在配置文件的 `gait_frequency` 中设置，需与训练一致。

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

2048 个环境、1.5 Hz 步频训练 10000 轮后（运行目录 `*_1p5hz`），第 9999 轮权重的 `evaluate.py` 结果。速度单位为 m/s 和 rad/s，角度单位为度。

```text
target (vx vy wz)     mean vx     vy     wz   |vz| tilt° |dq|° contact gait
(0.0, 0.0, 0.0)       -0.001  0.000 -0.000  0.000  0.197  0.489  1.000  1.000
(1.0, 0.0, 0.0)        0.991  0.000 -0.000  0.000  0.282  0.675  1.000  1.000
(-1.0, 0.0, 0.0)      -1.001  0.000  0.000  0.000  0.382  0.502  1.000  1.000
(0.0, 0.3, 0.0)        0.017  0.315  0.008  0.029  3.023  4.381  0.548  0.946
(0.0, -0.3, 0.0)      -0.003 -0.318 -0.003  0.031  2.506  5.626  0.540  0.943
(0.0, 0.0, 0.8)        0.011  0.004  0.794  0.046  2.140  4.494  0.553  0.940
(0.0, 0.0, -0.8)      -0.011 -0.015 -0.784  0.043  1.864  4.211  0.550  0.954
(0.8, 0.25, 0.6)       0.815  0.279  0.594  0.033  2.360  4.311  0.548  0.941
(0.8, -0.25, -0.6)     0.776 -0.264 -0.581  0.039  2.887  5.605  0.548  0.949
(1.5, 0.45, 1.2)       1.430  0.360  1.124  0.076  2.673  6.254  0.544  0.816
```

评估每组运行 5 秒，去掉最初 1 秒，输出后 4 秒的三轴平均速度、平均绝对垂向速度、平均倾角、腿角平均绝对偏差、接地比例及步态得分。步态得分在摆动期按轮底高度与目标的接近程度计分，支撑期按是否接地计分。

## Go2W 平地行走

任务名 `Mjlab-Velocity-Flat-WTW-Unitree-Go2W`，命令行简称 `go2w`，代码在 [go2w.py](src/tasks/wtw/go2w.py)，日志保存到 `logs/rsl_rl/go2w_wtw/<运行目录>/`。指令、动作、步态时钟、57 维观测、奖励、终止条件和训练随机化都与 S10 wtw 相同，只替换机器人。

```bash
scripts/train.sh --task wtw
.venv/bin/python scripts/play.py --task go2w
.venv/bin/python scripts/evaluate.py --task go2w
.venv/bin/python tests/test_go2w.py
```

| 项目 | Go2W | S10 |
| --- | --- | --- |
| 总质量 | 19.5 kg | 19.0 kg |
| 默认角（髋、大腿、小腿） | 0、0.8、−1.5 rad，四条腿相同，轮心基本在髋关节正下方 | 前后腿镜像 |
| 站立高度 | 0.408 m | 0.384 m |
| 轮半径、半轮距 | 0.086 m、0.193 m | 0.081 m、0.181 m |
| 轮轴方向 | +Y，正转前进 | −Y，反转前进 |
| 腿部 PD | Kp 60、Kd 1.5；限幅髋和大腿 23.7 N·m，小腿 45.43 N·m | Kp 60、Kd 1.5 |
| 轮速增益 | Kv 2，限幅 23.7 N·m | Kv 0.5 |
| 折算惯量 | 髋和大腿 0.00448、小腿 0.01652（实测值，固定），轮 0.002 kg·m² | 0.002 kg·m² |
| 低位终止 | 基座低于 0.22 m | 0.21 m |

几何和网格来自 `blinkmimic-main/data/go2w_description/go2w.xml`，收录在 `src/assets/robots/unitree_go2w/xmls/`。小腿以下的质量按 `rl_sar_zoo-main/go2w_description/urdf/go2w_description.urdf` 修改：小腿 0.154 kg；轮毂电机定子 0.646 kg 作为 `*_foot_motor` 固定在小腿末端，不参与转动；只有 0.52 kg 的轮子（绕轮轴惯量 0.0012 kg·m²）随轮关节转动。总质量与 URDF 一致。加载时删除 MJCF 自带的轮速执行器和传感器，由 mjlab 重新配置，机器人自碰撞关闭。重力补偿偏置按四轮只受竖直支撑力的静力学计算，髋关节约 ∓2.1 N·m、小腿约 5.2 N·m。

腿部 Kp 不能用 Go2 常见的 20–40：轮子可以自由滚动，腿在水平方向只靠关节刚度支撑。零动作、以 1 m/s 前进时，Kp 25–40 的机身会逐渐抬头塌到约 −34° 俯仰，Kp 50 起才能稳定滚行。

随机化与 S10 只有两处不同：连杆质量随机化作用在 `hip`、`thigh`、`calf` 和 `foot_motor` 上；腿部折算惯量是实测值，不做随机化，只有轮子按 S10 的 0.001–0.003 kg·m² 采样。

## MuJoCo Sim2Sim

`deploy_mujoco/` 参照 dreamwaq 的 `deploy_mujoco` 编写。它用 CPU MuJoCo 和 onnxruntime 运行策略，不依赖 mjlab。

### S10 wtw（摇杆控制）

`deploy_mujoco_s10.py` 把 `wtw.py` 的动作换算和步态时钟移植为 numpy，按 200 Hz 计算腿部 PD 力矩。轮子和 mjlab 一样使用 MuJoCo 速度伺服，由隐式积分处理 Kv 阻尼。Go2W 的轮子转动惯量只有约 0.0032 kg·m²，若改为每步显式计算 `Kv·(目标 − 实际)` 力矩会不稳定，轮子悬空时会在力矩上限之间来回跳。物理参数与回放一致，在 `deploy_mujoco/configs/s10_wtw.yaml` 中设置。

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

1.5 Hz 第 9999 轮权重在 CPU MuJoCo 中的无窗口结果与 mjlab 一致，例如横移 0.3 m/s 实测 0.319（mjlab 0.315），原地转 0.8 rad/s 实测 0.798（mjlab 0.794），组合指令 (0.8, 0.25, 0.6) 实测 (0.818, 0.280, 0.599)（mjlab (0.815, 0.279, 0.594)）。

### Go2W wtw（摇杆控制）

同一个脚本，换用 `deploy_mujoco/configs/go2w_wtw.yaml`。机器人相关的差异都写在配置里：关节名（`FL/FR/RL/RR` × `hip/thigh/calf`）、默认姿态、按关节设置的惯量和力矩上限（小腿 45.43 N·m）、重力补偿力矩、轮轴方向（+1）、轮半径和半轮距。与 `go2w.py` 一样，加载时删除 MJCF 自带的轮速执行器和传感器，机器人几何体只与地面碰撞，轮子摩擦 0.6，并保留 MJCF 的关节阻尼 0.1 和摩擦损耗 0.2。编译后的模型与 mjlab 回放场景逐项一致（关节、碰撞几何体、质量）。手柄和键盘操作与 S10 相同。

```bash
# 默认加载 logs/rsl_rl/go2w_wtw 下最近的 model_*.pt
.venv/bin/python deploy_mujoco/deploy_mujoco_s10.py -c go2w_wtw.yaml
.venv/bin/python deploy_mujoco/deploy_mujoco_s10.py -c go2w_wtw.yaml --headless --policy logs/rsl_rl/go2w_wtw/<运行目录>/model_2900.pt
```

配置中的惯量与当前 `go2w.py` 相同（腿部实测值 0.00448 / 0.01652，轮子 0.002）。`2026-12-25_12-14` 之前的运行用的是腿部计算值和轮子 0.02，严格复现时改 `armature`。`2026-12-25_11-52-21/model_2900` 在 CPU MuJoCo 中的无窗口结果与 mjlab 一致：横移 0.3 m/s 实测 0.313（mjlab 0.315），原地转 0.8 rad/s 实测 0.812（mjlab 0.807），组合指令 (0.8, 0.25, 0.6) 实测 (0.799, 0.253, 0.619)（mjlab (0.808, 0.255, 0.619)）。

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

CPU MuJoCo 与 mjlab（MuJoCo-Warp）在共线站姿第 1499 轮权重（`2026-12-25_14-44-26_collinear_fade`）上的对比：

| 任务 | 方向 | 引擎 | 后轮支撑达标 | 前轮支撑达标 | 圈数 | 最大水平偏移 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 双腿 | 正 | CPU / Warp | 100% / 100% | 100% / 100% | 6.58 / 6.58 | 0.16 / 0.20 m |
| 双腿 | 反 | CPU / Warp | 100% / 100% | 100% / 100% | 6.59 / 6.60 | 0.15 / 0.16 m |
| 单腿 | 正 | CPU / Warp | 100% / 100% | 100% / 100% | 7.76 / 7.79 | 0.47 / 0.43 m |
| 单腿 | 反 | CPU / Warp | 100% / 100% | 100% / 100% | 7.76 / 7.74 | 0.75 / 0.74 m |

共线站姿与旧权重不兼容：`2026-12-24_*` 的旧权重需检出旧版 `spin/control.py` 和 `deploy_mujoco_spin.py` 回放。

`play.py` 启动时会在权重旁导出同名 `.onnx`（已是最新则跳过）。也可以单独导出：`.venv/bin/python deploy_mujoco/export_onnx.py --task double --checkpoint <路径>`。

## Go2W rl_sar 部署

Go2W wtw 策略用 `~/Downloads/rl_sar-main`（C++，onnxruntime）在 MuJoCo 和实机上运行。机器人 `go2w` 的 `base.yaml` 中 `rl_config: wtw` 选择 `policy/go2w/wtw/`，其中 `policy.onnx` 为 `go2w_wtw/2026-12-25_12-26-55_urdf_mass/model_7700.onnx`。换权重时把新的 `model_*.onnx` 覆盖到该文件。

- `library/core/wtw_gait/wtw_gait.hpp` 把 `deploy_mujoco_s10.py` 的 `GaitController` 移植为 C++：动作换算、重力补偿、滚动轮速、指令平滑和步态时钟。`config.yaml` 中的 `wtw_gait` 块启用它，观测项为 `wtw/commands`、`wtw/leg_pos`、`wtw/joint_vel`、`wtw/clock`。摇杆量乘 `command_scale (1.0, 0.45, 1.2)` 后限幅到训练范围，小于 0.05 的轴量视为零。
- 策略关节顺序为 FL、FR、RL、RR，SDK 和 MJCF 为 FR、FL、RR、RL，由 `joint_mapping` 换算。腿 Kp 60、Kd 1.5；轮子 kp 0、kd 2，以速度目标下发。
- onnxruntime 1.20.1 按架构放在 `rl_sar-main/thirdparty/onnxruntime/{x86_64,aarch64}`，CMake 按 `CMAKE_SYSTEM_PROCESSOR` 选择，Jetson 上也启用。
- MuJoCo 场景 `src/rl_sar_zoo/go2w_description/mjcf/scene_wtw.xml` 由本项目 `go2w.xml` 生成，物理参数与 `go2w_wtw.yaml` 一致（编译后质量、惯量、阻尼、惯量补偿、碰撞参数逐项相同）。`rl_sim_mujoco` 改为在每个物理步内用当前关节状态计算电机 PD（`mjcb_control`）。

```bash
cd ~/Downloads/rl_sar-main
./build_go2w.sh                  # 只编译 Go2W：x86_64 编实机 + 仿真，aarch64 只编实机
./build_go2w.sh --clean          # 删除 cmake_build 后重新编译
./build_go2w.sh --real           # 只编实机 rl_real_go2
./cmake_build/bin/rl_sim_mujoco go2w scene_wtw        # 仿真
./cmake_build/bin/rl_real_go2 <网卡名> wheel           # 实机
```

键盘：`0` 起立，`1` 进入策略，W/S、A/D、Q/E 每次增减 0.1 个摇杆量，空格清零，`P` 进入阻尼模式。实机手柄 A 起立、RB+上 进入策略、LB+X 阻尼。

C++ 与 Python Sim2Sim 逐步回放 200 个控制步，观测和动作的最大误差为 2e-6。关节状态无延迟时闭环跟踪与 Python 一致（±1 m/s 实测 0.994 / −0.995，横移 0.3 实测 0.319，转向 0.8 实测 0.816）。观测滞后一个物理步（5 ms）时，滚行不受影响，但迈步跟踪变差：横移 0.3 实测 0.20，组合指令 (0.8, 0.25, 0.6) 的 vy 只有 0.06。训练没有随机化观测延迟，实机前应留意这一点。

## 训练随机化

参数范围和采样时机参照 `go2_stand`，定义在 [randomization.py](src/tasks/common/randomization.py)。关节侧折算惯量范围由 [robot.py](src/tasks/common/robot.py) 的 `ARMATURE_RANGE` 控制。模型启动时，每个并行环境独立采样一次，之后的回合复位保留该环境的动力学参数。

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
