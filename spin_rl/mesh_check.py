"""Independent narrow-phase checks on the original STL triangles, in body frames."""

import argparse
from pathlib import Path
import fcl
import mujoco as mj
import numpy as np
import trimesh

ASSETS = Path(__file__).resolve().parents[1] / "s10_flat/assets"


def audit(poses, stride=1):
    m = mj.MjModel.from_xml_path(str(ASSETS / "S10.xml"))
    d = mj.MjData(m)
    bodies = {}
    radii = {}
    wheel_distances = []
    for i in range(1, m.nbody):
        mesh = trimesh.load(
            ASSETS / "meshes" / (m.body(i).name + ".STL"), process=False
        )
        if m.body(i).name.endswith("_wheel"):
            radii[i] = np.linalg.norm(mesh.vertices, axis=1).max()
        geom = fcl.BVHModel()
        geom.beginModel(len(mesh.faces), len(mesh.vertices))
        geom.addSubModel(
            np.asarray(mesh.vertices), np.asarray(mesh.faces, dtype=np.int32)
        )
        geom.endModel()
        bodies[i] = fcl.CollisionObject(geom)
    pairs = [
        (i, j) for i in bodies for j in bodies if j > i and m.body_parentid[j] != i
    ]
    first = {}
    req = fcl.CollisionRequest()
    for frame, q in enumerate(poses[::stride]):
        d.qpos[:] = q
        mj.mj_kinematics(m, d)
        # Bounding spheres enclose all tyre vertices and every triangle.
        wheel_distances.append(
            [np.linalg.norm(d.xpos[i] - d.xpos[j]) for i, j in ((5, 13), (9, 17))]
        )
        for i, obj in bodies.items():
            obj.setTransform(fcl.Transform(d.xmat[i].reshape(3, 3), d.xpos[i]))
        for i, j in pairs:
            if (i, j) not in first and fcl.collide(
                bodies[i], bodies[j], req, fcl.CollisionResult()
            ):
                first[i, j] = frame * stride
    distances = np.array(wheel_distances)
    bound = distances - [radii[5] + radii[13], radii[9] + radii[17]]
    print("non-adjacent pairs per frame", len(pairs))
    print("min same-side wheel-centre distance (mm)", round(1000 * distances.min(), 2))
    print("lower bound on same-side tyre clearance (mm)", round(1000 * bound.min(), 2))
    return {(m.body(i).name, m.body(j).name): frame for (i, j), frame in first.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trajectory")
    p.add_argument("--stride", type=int, default=1)
    a = p.parse_args()
    data = np.load(a.trajectory)
    q = data["physics"] if "physics" in data else data["pos"]
    hits = audit(q, a.stride)
    print(
        len(q[:: a.stride]),
        "frames checked, first collision index by non-adjacent body pair:",
        hits,
    )
    raise SystemExit(bool(hits))
