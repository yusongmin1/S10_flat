# S10 连续托马斯回旋

[视频](../flare_output/flare.mp4) · [训练权重](../flare_output/flare.pt) · [数据](../flare_output/metrics.json) · [环境](../src/tasks/spin/flare.py)

独立任务 `Mjlab-Flare-Flat-DeepRobotics-S10` 使用 S10 的平地场景、XML 和力矩限制。动作参考[宇树 B2-W 官方视频](https://www.bilibili.com/video/av113700988000230?p=1)及[新闻报道中的动图](https://www.chosun.com/international/international_general/2024/12/28/FECBX4UTI5GSFKRHYYSRERJJKY/)。核对的是动图约 5–10 秒标注为 Thomas flare 的片段，前面单独的倒立旋转和后面的侧空翻不在此任务中。S10 的节奏和关节展开角按仿真可行性调整。

## 使用

在项目根目录执行。默认回放和评估固定使用 `flare_output/flare.pt`，可用 `--checkpoint` 单独指定新策略。训练保存至 `logs/rsl_rl/s10_flare/`。

```bash
.venv/bin/python scripts/play.py --task flare
.venv/bin/python scripts/evaluate_flare.py --save .cache/verify.npz --output .cache/verify.json
.venv/bin/python scripts/render_flare.py .cache/verify.npz .cache/verify.mp4
scripts/train.sh --task flare
```

渲染需要 EGL、Pillow、FFmpeg 和 Noto Sans CJK。用 `flare_output/flare.npz` 作输入可直接渲染留存轨迹。渲染器不修改机器人姿态，视角沿地面平移，橙色标记前腿。轮载为最近三个控制步的法向力均值。

## 策略和检查

- 使用 MuJoCo-Warp、mjlab 和 RSL-RL PPO。控制周期 12 ms，每次控制包含三个 4 ms 物理步。单回合共 560 步，整个回合没有中途重置或拼接动画。
- 由同一角相位产生俯仰、侧倾和轮腿伸展参考。六次抬轮目标依次是左侧、前端、右侧、后端、左侧、前端。参考峰值在 1.44、2.16、2.88、3.60、4.32 和 5.04 秒，随后收腿、四轮着地并制动。
- 输入 63 维，包括当前和前瞻指令、姿态和速度误差、关节状态、轮心高度和上一步动作。输出前 12 维是腿关节角修正，末 4 维是逐轮速度修正。ONNX 只含网络，必须配合此任务的参考与控制器使用。
- 演示权重来自初始回旋参考下从零训练的第 150 轮。随后在固定策略下调整了轮速前馈、抬轮时序、腿部参考和动作缩放。新训练从当前参考开始，结果可能不同。另一次续训在第 178 轮中断，没有用其权重替换演示策略。
- 检查每个目标附近两轮是否同时离地超过 4 cm，压力合计低于 1 N，且对侧有支撑。记录中的 `pair_air_s` 是这个条件连续满足的最长时间，`pair_clearance_m` 是两轮中较低者的峰值高度。`support` 是更严格的 10 cm 门槛在峰值周围 20 个控制步中的达标比例。侧倾或俯仰明显偏离参考、碰撞、非轮部件触地、同侧轮心间距低于 185 mm 或水平偏移超过 1.25 m 都会触发提前终止。
