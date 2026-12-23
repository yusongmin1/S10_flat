import ctypes as ct
from pathlib import Path
import subprocess
import mujoco as mj
import numpy as np

HERE = Path(__file__).resolve().parent
OBS, ACT = 61, 16


def model():
    spec = mj.MjSpec.from_file(str(HERE.parent / "s10_flat/assets/S10.xml"))
    spec.worldbody.add_geom(
        name="floor",
        type=mj.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.1],
        friction=[1, 0.005, 0.001],
    )
    spec.worldbody.add_light(
        pos=[1.0, -1.0, 3.0],
        dir=[-0.3, 0.3, -1.0],
        diffuse=[0.55] * 3,
        specular=[0.2] * 3,
        castshadow=True,
    )
    m = spec.compile()
    m.opt.timestep = 0.004
    m.opt.iterations = 8
    m.opt.ls_iterations = 10
    m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
    m.dof_armature[6:] = 0.003
    m.geom_conaffinity[m.geom_contype == 1] = 1
    m.geom_solref[:, 0] = 0.012
    m.vis.global_.offwidth = 1280
    m.vis.global_.offheight = 720
    return m


def library(balance=False, soft=False, single=False):
    root = Path(mj.__file__).parent
    cpp = HERE / "env.cpp"
    lib = (
        HERE
        / "__pycache__"
        / ("balance.so" if balance else ("soft.so" if soft else "spin.so"))
    )
    if single:
        lib = lib.with_name(
            "single_warmup.so" if single == "single_warmup" else "single.so"
        )
    lib.parent.mkdir(exist_ok=True)
    if not lib.exists() or lib.stat().st_mtime < cpp.stat().st_mtime:
        subprocess.run(
            [
                "g++",
                "-O3",
                "-march=native",
                "-fopenmp",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(cpp),
                *(
                    ["-DBALANCE_STAGE"]
                    if balance
                    else (["-DSOFT_STAGE"] if soft else [])
                ),
                *(["-DSINGLE_STAGE"] if single else []),
                *(["-DSINGLE_WARMUP"] if single == "single_warmup" else []),
                "-I" + str(root / "include"),
                str(root / ("libmujoco.so." + mj.__version__)),
                "-Wl,-rpath," + str(root),
                "-o",
                str(lib) + ".tmp",
            ],
            check=True,
        )
        Path(str(lib) + ".tmp").replace(lib)
    lib = ct.CDLL(str(lib))
    lib.create.restype = ct.c_void_p
    return lib


class Batch:
    def __init__(
        self, n=256, seed=123, threads=16, balance=False, soft=True, single=False
    ):
        self.m = model()
        self.lib = library(balance, soft, single)
        self.ptr = ct.c_void_p(self.lib.create(ct.c_void_p(self.m._address), n, seed))
        self.threads = threads
        self.obs = np.empty((n, OBS), np.float32)
        self.reward = np.empty(n, np.float32)
        self.done = np.empty(n, np.float32)
        self.step(np.zeros((n, ACT), np.float32), first=True)

    def step(self, act, level=1.0, first=False):
        assert (
            act.shape == (len(self.obs), ACT)
            and act.dtype == np.float32
            and act.flags.c_contiguous
        )
        self.lib.batch(
            self.ptr,
            *(
                ct.c_void_p(a.ctypes.data)
                for a in (act, self.obs, self.reward, self.done)
            ),
            int(first),
            self.threads,
            ct.c_float(level),
        )
        return self.obs, self.reward, self.done

    def close(self):
        if self.ptr:
            self.lib.destroy(self.ptr)
            self.ptr = None
