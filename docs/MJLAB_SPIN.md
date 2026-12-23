# S10 平地回旋任务

两个新环境沿用 [S10 Flat](../s10_flat/config.py) 的平地场景、机器人资产、Viewer、任务注册和 RSL-RL PPO，使用 MuJoCo-Warp 仿真。新环境由 Python 和批量 PyTorch 运算实现，训练、评估和回放都无需编译。

| 入口 | mjlab 任务名 | RSL-RL 实验目录 |
| --- | --- | --- |
| flat | Mjlab-Velocity-Flat-DeepRobotics-S10 | s10_flat |
| double | Mjlab-Spin-Flat-DeepRobotics-S10 | s10_spin_double |
| single | Mjlab-SingleSpin-Flat-DeepRobotics-S10 | s10_spin_single |

## 运行

在项目根目录使用现有虚拟环境。新环境安装时执行 `python -m pip install -e .` 让 mjlab 发现任务注册入口。

训练从随机初始化的网络开始，默认 4096 个并行环境、1500 轮，日志和权重位于 `logs/rsl_rl/<实验目录>/<运行目录>/`。若要继续某次实验，使用 `--agent.resume True` 并指定其运行目录名。

```bash
scripts/train.sh --task double
scripts/train.sh --task single
# 下列命令使用你选定的训练目录名
scripts/train.sh --task single --agent.resume True --agent.load-run "$RUN" --agent.max-iterations 100
```

`play.py` 和 `evaluate_spin.py` 默认加载对应实验目录下最新修改的 `model_*.pt`，没有训练记录时报错。用 `--checkpoint` 可指定任意权重。

```bash
.venv/bin/python scripts/play.py --task double
.venv/bin/python scripts/play.py --task single
.venv/bin/python scripts/evaluate_spin.py
.venv/bin/python scripts/evaluate_spin.py single --scan --output .cache/scan_single.json
.venv/bin/python scripts/evaluate_spin.py single --checkpoint "logs/rsl_rl/s10_spin_single/$RUN/model_100.pt"
```

## 设计

- [任务配置](../s10_flat/spin/config.py)从 Flat 无随机扰动场景构建，保留平地和 S10 XML。使用力矩执行器，腿部 PD 增益为 220 和 4.5，轮速反馈增益为 0.5。腿和轮力矩分别限幅至 50 和 14 N·m。每个策略步 12 ms，含三个 4 ms 物理步。
- [指令](../s10_flat/spin/commands.py)在训练时按回合随机选择转向，峰值指令在双腿 4.2、单腿 4.9 rad/s 基础上上下浮动 0.2。未启用平地速度跟踪任务中的质量、延迟或摩擦随机化。
- [动作](../s10_flat/spin/control.py)按起身、直立、落地和制动的时序计算基准关节角。策略输入 61 维观测，输出 12 个腿关节修正和 4 个共模及差动轮速控制量。第 448 步后交换前后参考。单腿抬头用左后轮，抬尾用左前轮。过渡允许多轮接地。
- 差动轮速带前馈，每 rad/s 目标转速对应 0.155 的差动指令，策略只输出修正量。
- [观测、奖励和终止](../s10_flat/spin/mdp.py)跟踪相对目标姿态误差、旋转速度和接地模式，惩罚侧向力、水平漂移、过度内收及动作突变。碰撞、同侧轮心距离小于 185 mm 或姿态偏差过大等会提前终止回合。参考序列走完 952 步时截断回合。

## 从零训练

- 参考状态初始化：训练时每次复位有 20% 从静止起步，其余在整段序列中随机选一个时刻，按该时刻的参考仰角、侧倾、高度、腿角、机身转速和轮速设置初始状态，并加小幅噪声。策略因此在训练初期就能练到抬头、直立、落地、换向和制动各阶段。回放和评估始终从静止起步。
- PPO 初始探索标准差 0.3，范围 0.03–0.5，学习率 1e-3，按 KL 自适应调整，每轮每环境采样 32 步。

## 验证

`evaluate_spin.py` 在两个并行环境中做正反转回放。每个方向从静止开始，共 952 步。两个直立窗口各取 101 个控制步，每步读取 3 个接地力样本。达标要求机身朝目标方向仰角超过 1.22 rad，指定支撑轮各超过 10 N，其余轮合计低于 1 N。圈数由世界竖直轴角速度积分估算。未走完 952 步、支撑达标率不足（双腿 85%、单腿 99%）、圈数少于 4 或同侧轮心距离小于 185 mm 时报错。以上限于仿真，未验证实机。
