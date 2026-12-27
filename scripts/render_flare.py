"""Render the actual mjlab trajectory saved by evaluate_flare.py."""

from pathlib import Path
import argparse
import os
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco as mj


def render(source, output, index):
    data = np.load(source)
    a = data["records"][:, index]
    a[:, 24:26] -= a[0, 24:26].copy()
    ends = np.flatnonzero(a[:, 0])
    if len(ends):
        a = a[: ends[0] + 1]
    spec = mj.MjSpec.from_file(
        str(Path(__file__).resolve().parents[1] / "src/assets/robots/deep_robotics_s10/xmls/S10.xml")
    )
    spec.worldbody.add_geom(
        type=mj.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.1], rgba=[0.75, 0.80, 0.82, 1]
    )
    spec.worldbody.add_light(pos=[1, -2, 4], dir=[-0.25, 0.5, -1], castshadow=True)
    m = spec.compile()
    m.vis.global_.offwidth = 1280
    m.vis.global_.offheight = 720
    m.vis.headlight.ambient[:] = 0.44
    for g in np.where(m.geom_group == 2)[0]:
        name = m.body(m.geom_bodyid[g]).name
        m.geom_matid[g] = -1
        m.geom_rgba[g, :3] = (
            [0.09, 0.14, 0.18]
            if "wheel" in name or "base" in name
            else ([1, 0.32, 0.05] if name.startswith("f") else [0.56, 0.67, 0.71])
        )
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    cam.azimuth = 119
    cam.elevation = -26
    cam.distance = 1.94
    opt = mj.MjvOption()
    opt.geomgroup[1] = 0
    font = lambda n: ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", n, index=2
    )
    title, body, num = font(30), font(20), font(24)
    xy = np.pad(a[:, 24:26], ((15, 15), (0, 0)), mode="edge")
    follow = np.array([np.convolve(v, np.ones(31) / 31, mode="valid") for v in xy.T]).T
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-s",
        "1280x720",
        "-pix_fmt",
        "rgb24",
        "-r",
        "30",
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
        str(output),
    ]
    with (
        mj.Renderer(m, 720, 1280) as renderer,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer,
    ):
        for k in range(round(len(a) * 0.012 * 30)):
            i = round(k / (0.012 * 30))
            d.qpos[:] = a[i, 24:]
            mj.mj_forward(m, d)
            cam.lookat[:] = [*follow[i], 0.32]
            cam.lookat[:2] -= [0.21, 0.12]
            renderer.update_scene(d, cam, scene_option=opt)
            sc = renderer.scene
            for b in np.arange(-3, 3.01, 0.25):
                for x, y in [
                    ([b, -3, 0.001], [b, 3, 0.001]),
                    ([-3, b, 0.001], [3, b, 0.001]),
                ]:
                    g = sc.geoms[sc.ngeom]
                    mj.mjv_initGeom(
                        g,
                        mj.mjtGeom.mjGEOM_LINE,
                        np.zeros(3),
                        np.zeros(3),
                        np.eye(3).flatten(),
                        np.array([0.45, 0.52, 0.55, 1], dtype="f"),
                    )
                    mj.mjv_connector(
                        g, mj.mjtGeom.mjGEOM_LINE, 1, np.array(x), np.array(y)
                    )
                    sc.ngeom += 1
            im = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(im)
            dark = "#173441"
            draw.rounded_rectangle((28, 33, 313, 395), 18, fill="#f7fafb")

            def label(x, y, msg, f=body, c=dark):
                draw.text((x, y), msg, font=f, fill=c, anchor="lm")

            label(49, 70, "S10   托马斯回旋", title)
            label(49, 111, "mjlab    /    PPO    /    仿真", body, "#567280")
            label(49, 162, f"转速     {a[i, 3] * 30 / np.pi:+.1f} rpm", num)
            label(49, 211, "轮地法向力   N")
            normal = a[max(0, i - 2) : i + 1, 8:20].reshape(-1, 4, 3).mean((0, 2))
            for j, v in enumerate(normal):
                y = 251 + 37 * j
                label(49, y, ["左前", "右前", "左后", "右后"][j])
                draw.rounded_rectangle((104, y - 5, 219, y + 5), 4, fill="#dce6ea")
                if v > 1:
                    draw.rounded_rectangle(
                        (104, y - 5, 104 + min(v / 180, 1) * 115, y + 5),
                        4,
                        fill="#007771",
                    )
                label(230, y, f"{v:.0f}")
            label(43, 675, f"{i * 0.012:.2f} s    /    {len(a) * 0.012:.2f} s")
            draw.rectangle((0, 713, 1280 * i / len(a), 719), fill="#ff722f")
            writer.stdin.write(im.tobytes())
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError("FFmpeg failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    render(args.source, args.output, args.index)
