"""Render recorded simulation states with a fixed camera and measured telemetry."""

from functools import lru_cache
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DT = 0.012  # three 4 ms physics steps per policy action

W, H, FPS = 1280, 720, 30
INK = "#182836"
ACCENT = "#d1531f"
MUTED = "#506678"


@lru_cache(None)
def font(size, bold=False):
    return ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-"
        + ("Bold" if bold else "Regular")
        + ".ttc",
        size,
        index=2,
    )


def overlay(frame, r, i, single=False):
    draw = ImageDraw.Draw(frame)

    def label(x, y, text, size, color=INK, bold=False):
        draw.text((x, y), text, font=font(size, bold), fill=color, anchor="lm")

    t = r["t"][i]
    _, pitch, _, speed = r["angle"][i]
    window = slice(max(0, i - 3), i + 1)
    forces = abs(r["lateral"][window]).mean(0)
    load = r["normal"][window].mean(0)
    if single:
        forces = load
    draw.rounded_rectangle((36, 38, 336, 635), 18, fill="#f8fafb")
    label(
        64,
        78,
        "S10   /   单腿回旋" if single else "S10   /   托马斯回旋",
        25,
        bold=True,
    )
    label(64, 118, "PPO   ·   MuJoCo 仿真", 17, MUTED)
    draw.line((64, 152, 306, 152), "#cbd6dc", 2)
    phase = "内收旋转"
    if abs(pitch) > 0.18:
        phase = "后轮支撑" if pitch > 0 else "前轮支撑"
    elif abs(r["target"][i, 1]) < 0.1:
        phase = "起转准备" if t < 1 else "减速收尾"
    if single and abs(pitch) > 0.18:
        sample = i * 3 + 2
        active = np.flatnonzero(r["normal_4ms"][sample] > 1.0)
        phase = "换支撑"
        if len(active) == 1 and abs(pitch) > np.radians(70):
            phase = ("左前", "右前", "左后", "右后")[active[0]] + "单腿支撑"
    label(64, 193, phase, 32, ACCENT, True)
    for n, (name, value) in enumerate(
        [
            ("转速", f"{speed * 60 / (2 * np.pi):.1f} rpm"),
            ("仰角", f"{np.degrees(pitch):+.1f}°"),
        ]
    ):
        label(64, 254 + 46 * n, name, 20, MUTED)
        label(166, 254 + 46 * n, value, 24, bold=True)
    draw.line((64, 341, 306, 341), "#cbd6dc", 2)
    label(64, 380, "轮地法向力" if single else "轮地侧向力", 21, bold=True)
    label(258, 380, "N", 18, MUTED)
    for n, name in enumerate(["左前", "右前", "左后", "右后"]):
        y = 427 + 41 * n
        label(64, y, name, 18, MUTED)
        draw.rounded_rectangle((118, y - 5, 237, y + 5), 5, fill="#dfe6eb")
        length = min(119, round(forces[n] * (0.57 if single else 1.1)))
        if length:
            draw.rounded_rectangle((118, y - 5, 118 + length, y + 5), 4, fill="#227a83")
        label(253, y, f"{forces[n]:.1f}" if load[n] > 1 else "—", 18, bold=True)
    label(64, 596, "最近 48 ms 的绝对值均值", 16, MUTED)
    label(44, 674, f"{t:05.2f}  /  {len(r['t']) * DT:.2f} s", 19, INK, True)
    draw.line((220, 676, 1234, 676), "#f1f5f8", 5)
    draw.line((220, 676, 220 + 1014 * i / len(r["t"]), 676), ACCENT, 5)


def line(scene, p, q, width, rgb):
    geom = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(
        geom,
        mj.mjtGeom.mjGEOM_LINE,
        np.zeros(3),
        np.zeros(3),
        np.eye(3).ravel(),
        np.array([*rgb, 1], np.float32),
    )
    mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_LINE, width, np.array(p), np.array(q))
    scene.ngeom += 1


def frames(m, r, samples, single=False):
    d = mj.MjData(m)
    opt = mj.MjvOption()
    opt.geomgroup[1] = 0
    opt.sitegroup[:] = 0
    m.geom("floor").rgba[:] = [0.71, 0.77, 0.81, 1.0]
    m.vis.headlight.ambient[:] = [0.45] * 3
    m.vis.headlight.diffuse[:] = [0.36] * 3
    m.vis.quality.shadowsize = 2048
    for g in np.flatnonzero(m.geom_group == 2):
        name = m.body(m.geom_bodyid[g]).name
        color = [0.13, 0.18, 0.22]
        if "wheel" in name:
            color = [0.075, 0.09, 0.115]
        elif "hipy" in name:
            color = [0.75, 0.79, 0.8]
        elif "knee" in name:
            color = [0.26, 0.33, 0.39]
        elif name.startswith("f"):
            color = [1.0, 0.32, 0.065]
        m.geom_matid[g] = -1
        m.geom_rgba[g, :3] = color
    cam = mj.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = 118, -28, 1.80
    cam.lookat[:] = [-0.26, -0.15, 0.34]
    # Smooth camera translation only. Yaw and pitch of the camera stay fixed.
    xy = np.pad(r["pos"][:, :2], ((30, 30), (0, 0)), mode="edge")
    follow = np.stack(
        [np.convolve(row, np.ones(61) / 61, mode="valid") for row in xy.T], 1
    )
    with mj.Renderer(m, H, W) as renderer:
        for i in samples:
            cam.lookat[:2] = follow[i] - [0.26, 0.15]
            d.qpos[:] = r["pos"][i]
            mj.mj_forward(m, d)
            renderer.update_scene(d, cam, scene_option=opt)
            scene = renderer.scene
            for k in range(-14, 15):
                a = k * 0.25
                for p, q in [
                    ([a, -3, 0.0005], [a, 3, 0.0005]),
                    ([-3, a, 0.0005], [3, a, 0.0005]),
                ]:
                    line(scene, p, q, 1, [0.47, 0.54, 0.61])
            frame = Image.fromarray(renderer.render())
            overlay(frame, r, i, single)
            yield frame


def render(model, result, path, single=False):
    count = round(len(result["t"]) * DT * FPS)
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
        for frame in frames(
            model, result, (round(k / (DT * FPS)) for k in range(count)), single=single
        ):
            writer.stdin.write(frame.tobytes())
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError("ffmpeg failed")
