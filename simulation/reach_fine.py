import os
import ctypes as ct, subprocess
import numpy as np
import mujoco as mj
from pathlib import Path


def loadverify():
    root = Path(mj.__file__).parent
    path = Path("__pycache__/reach_fine.so").resolve()
    path.parent.mkdir(exist_ok=True)
    if os.name == "nt":
        path = Path("solver64.dll").resolve()
        if mj.__version__ != "4.2.0":
            raise RuntimeError("Requires MuJoCo 4.2.0")
    elif (
        not path.exists()
        or path.stat().st_mtime < Path("reach_fine.cpp").stat().st_mtime
    ):
        subprocess.run(
            [
                "g++",
                "-O3",
                "-shared",
                "-fPIC",
                "-std=c++17",
                "reach_fine.cpp",
                "-I" + str(root / "include"),
                str(next(root.glob("libmujoco.so.*"))),
                "-Wl,-rpath," + str(root),
                "-o",
                str(path),
            ],
            check=True,
        )
    f = ct.CDLL(str(path)).verify
    P, I, F = ct.c_void_p, ct.c_int, ct.c_double
    f.argtypes = [P] * 5 + [I, I, F, P, P, I, I, P, F]
    return f


verify = loadverify()


def checkpart(z, part, step=0.002):
    n = 0
    if not hasattr(z, "tags"):
        z.tags = np.array(
            [
                4
                if k.startswith("disc")
                else (
                    1
                    if k.startswith("collisionleft_gripper")
                    else 2
                    if k.startswith("collisionright_gripper")
                    else 0
                )
                if "finger_link" in k
                else 0
                for k in z.names
            ],
            dtype=np.int32,
        )
    h = np.zeros(3)
    for a in part:
        q = np.ascontiguousarray(a.points, dtype=np.float64)
        if np.any(q < z.m.jnt_range[:32, 0] - 1e-7) or np.any(
            q > z.m.jnt_range[:32, 1] + 1e-7
        ):
            raise ValueError("Joint limits")
        if a.holder < 0:
            A = np.zeros(7)
            A[:3] = a.anchor[0]
            mj.mju_mat2Quat(A[3:], np.ascontiguousarray(a.anchor[1]).ravel())
        else:
            A = np.ascontiguousarray(a.anchor, dtype=np.float64)
        support = z.m.geom(a.support).id if a.support else -1
        t = verify(
            z.m._address,
            z.d._address,
            z.ro._address,
            z.rd._address,
            q.ctypes.data,
            len(q),
            z.gids0[a.holder] if a.holder >= 0 else -1,
            z.rad + z.reach - 0.012,
            A.ctypes.data,
            z.tags.ctypes.data,
            sum(1 << v for v in a.contact),
            support,
            h.ctypes.data,
            step,
        )
        if t < 0:
            return (
                a.name,
                z.names[int(h[0])],
                z.names[int(h[1])],
                round(float(h[2]), 3),
            ), n - t
        n += t
    return None, n
