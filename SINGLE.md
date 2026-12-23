# S10 单腿回旋 · PPO 强化学习

[正转视频](single_output/S10_single.mp4) · [演示权重](single_output/S10_single.pt) · [正转数据](single_output/S10_single.json) · [反转数据](single_output/reverse.json) · [原双轮任务](SPIN.md)

S10 四轮起步并适度内收，抬头时只用左后轮支撑，落回四轮后抬尾，只用左前轮支撑，最后回到四轮并停转。左右按机器人自身的朝向区分。反转只切换旋转方向，支撑腿相同。起身和落地过渡允许多轮接地。视频中的橙色髋部标记机头，接地读数来自仿真。

## 回放与检查

在项目根目录执行。工程包在 Linux 上使用 Python 3.13、g++ 和 OpenMP。首次解压后安装环境，已有本地环境可以跳过安装。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r spin-requirements.txt
```

```bash
.venv/bin/python single_demo.py
.venv/bin/python single_demo.py --reverse --save single_output/recheck.npz
.venv/bin/python -m unittest test_single test_spin
.venv/bin/python -m spin_rl.mesh_check single_output/S10_single.npz
.venv/bin/python -m spin_rl.mesh_check single_output/reverse.npz
MUJOCO_GL=egl .venv/bin/python single_demo.py --video single_output/demo.mp4
```

视频导出另需 FFmpeg、EGL 和 Noto Sans CJK。本机的网格检查依赖装在单独目录，运行网格检查命令时可在前面加 `PYTHONPATH=.cache/meshcheck`。

## 如何训练

执行 `./train_single.sh` 会在 `logs/single_retrain/` 下新建时间戳目录，保留原权重。训练从双轮 PPO 第 1300 轮开始，每轮 192 个并行环境各采样 32 步。先用 200 轮学习转移重心和卸载右轮，再用 500 轮提高右轮离地幅度、惩罚重新触地和水平漂移。共追加 4,300,800 个策略步。[第一阶段日志](single_output/training/warmup.log)和[第二阶段日志](single_output/training/single.log)沿用原轮次编号。

[环境](spin_rl/env.cpp)给定起身时序、两侧不同的腿部基准角和侧倾目标。策略每 12 ms 根据 61 维观测输出 12 个腿部角度修正量和 4 个轮速控制量，低层力矩驱动浮动基座模型。保持相同姿态参考但把网络输出置零时，回合在 1.944 秒提前结束，未转完一圈。

[评估表](single_output/training/evaluation.csv)记录了 10 个权重在 16 档速度、两个方向下的 320 次回放。演示使用第 1600 轮和 ±4.9 rad/s 峰值指令，正反转都能完成两次单腿支撑，且最大偏移小于同指令下的第 2000 轮。另附第 1500 和 2000 轮权重。其他速度可能提前终止。转速指令和实际转速会有偏差。

## 单腿支撑验证

[检测代码](spin_rl/single.py)每 4 ms 检查一次。连续单腿支撑要求朝对应方向的仰角超过 70°，指定轮法向力超过 10 N，其余三轮合计低于 1 N，且三轮最低点均离地超过 20 mm。另固定检查两段直立保持期，分别为 2.640–3.860 秒和 6.916–8.136 秒。表中离地高度和载荷只统计这两段保持期。

| 方向与支撑轮 | 最长连续支撑区间 | 时长 | 保持期达标步数 | 其余三轮最低离地 | 其余三轮最大合计载荷 |
|---|---|---:|---:|---:|---:|
| 正转左后 | 2.424–4.064 s | 1.640 s | 305/305 | 139.6 mm | 0 N |
| 正转左前 | 6.708–8.400 s | 1.692 s | 305/305 | 141.2 mm | 0 N |
| 反转左后 | 2.432–4.144 s | 1.712 s | 305/305 | 149.8 mm | 0 N |
| 反转左前 | 6.712–8.348 s | 1.636 s | 305/305 | 148.2 mm | 0 N |

[正转轨迹](single_output/S10_single.npz)与[反转轨迹](single_output/reverse.npz)包含逐物理步的法向力 `normal_4ms`、圆柱轮最低点离地高度 `clearance_4ms` 和俯仰角 `pitch_4ms`。轮序是左前、右前、左后、右后。每段回放 11.424 秒，分别转了 7.20 和 7.22 圈。基座最大水平偏移为 0.49 和 0.62 m。水平目标阶段四轮同时接地比例为 61.5% 和 64.5%。四轮旋转时前后轮心纵向间距中位数为 235 和 234 mm，单轮侧向力绝对值均值约 38 N，峰值分别为 149 和 182 N，按 12 ms 步平均力统计。

MuJoCo 中未检测到自碰撞或轮外部位触地。另用原始 STL 网格对两个方向各 2857 帧、每帧 120 对非相邻部件进行检查，均未发现相交。同侧轮胎间隙保守下界分别为 [40.17 mm](single_output/S10_single.mesh.txt) 和 [32.68 mm](single_output/reverse.mesh.txt)。结果限于此平地仿真，未做实机验证或扰动鲁棒性认证。
