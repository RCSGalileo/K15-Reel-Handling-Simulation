from scene import *
from scipy.spatial.transform import Rotation
from collections import Counter
import time

W = np.arange(4)
L = np.arange(4, 11)
R = np.arange(18, 25)
J = np.r_[W, L, R]
arm = [L, R]
drive = [11, 25]
ref = np.zeros(32)
ref[W] = [-0.54, -1.12, -0.58, 0]
ref[L] = [1.78, -1.46, -1.59, -2, -1.73, 0.26, -0.2]
ref[R] = [-1.57, -1.4, 1.89, -1.6, 2, 0.42, 0.15]
M = np.array(
    [
        [
            float(urdf["left_gripper_" + n + "_joint"].find("mimic").get(u))
            for u in ["multiplier", "offset"]
        ]
        for n in [
            "left_bar",
            "left_finger",
            "left_parallel_bar",
            "right_bar",
            "right_finger",
            "right_parallel_bar",
        ]
    ]
)


def width(q, s, v):
    i = drive[s]
    q[i] = v
    q[i + 1 : i + 7] = M[:, 0] * v + M[:, 1]


for s in range(2):
    width(ref, s, 0.04)


def grasp(k):
    # Derived from inner jaw support surfaces of Air-2 at full closure on the rim
    t = CFG["rim"][k]
    from scipy.optimize import brentq

    def gap(v):
        a = -M[0, 0] * v - M[0, 1]
        return 2 * (0.030141 + 0.040359 * np.cos(a) - 0.037365 * np.sin(a) - 0.025627)

    v = brentq(lambda v: gap(v) - t, 0, 0.09)
    a = -M[0, 0] * v - M[0, 1]
    return v, 0.10415 + 0.040359 * np.sin(a) + 0.037365 * np.cos(a) + 0.06355


def gripR(angle, sign=1):
    # radial approach. X closes parallel to reel axis, Z points into reel
    x = np.array([0, 0, sign])
    z = np.array([-np.sin(angle), np.cos(angle), 0])
    return np.column_stack([x, np.cross(z, x), z])


def frame(center, radius, reach, axis):
    return center - axis[:, 2] * (radius + reach - 0.012), axis


class Solver:
    def __init__(self, k, station=None, pretty=False, stocked=None):
        self.k = k
        self.rad, self.t = REEL[k][:2]
        self.close, self.reach = grasp(k)
        self.open = self.close + 0.009
        self.station = station or CFG["station"]
        self.m = m = compile_scene(k, self.station, pretty, stocked)
        self.d = d = mj.MjData(m)
        self.gids = [m.body(s + "_gripper_base_link").id for s in sides]
        self.ro = compile_scene(k, self.station, robotonly=True)
        self.rd = mj.MjData(self.ro)
        self.gids0 = [self.ro.body(s + "_gripper_base_link").id for s in sides]
        self.bounds = m.jnt_range[:32].T
        self.names = [m.geom(i).name for i in range(m.ngeom)]
        self.scene = {n: m.geom(n).id for n, _, _, _ in allstock() if n in self.names}
        self.occ = list(self.scene.values())
        self.occupy(stocked or [])
        self.rng = np.random.default_rng(CFG["seed"])
        self.causes = Counter()

    def occupy(self, stocked):
        m = self.m
        for inds, on in [(self.occ, False), ([self.scene[n] for n in stocked], True)]:
            if len(inds):
                m.geom_contype[inds] = 2 if on else 0
                m.geom_conaffinity[inds] = 5 if on else 0
        self.occ = inds

    def fk(self, q, s):
        d = self.rd
        d.qpos[:] = q
        mj.mj_kinematics(self.ro, d)
        i = self.gids0[s]
        return d.xpos[i].copy(), d.xmat[i].reshape(3, 3).copy()

    def target(self, c, ori):
        return frame(c, self.rad, self.reach, ori)

    def ik(self, q, tasks, free=True, iters=70, strict=True, reg=0):
        m = self.ro
        d = self.rd
        q = q.copy()
        ids = [self.gids0[s] for s, _, _ in tasks]
        idx = np.concatenate(([W] if free else []) + [arm[s] for s, _, _ in tasks])
        low = self.bounds[0, idx] + 0.0001
        high = self.bounds[1, idx] - 0.0001
        q[idx] = np.clip(q[idx], low, high)
        N = len(ids) * 6
        jac = np.zeros((N, m.nv))
        e = np.zeros(N)
        I = np.eye(N)
        prev = 1e5
        stuck = 0
        for j in range(iters):
            d.qpos[:] = q
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            for t, (_, p, ori) in enumerate(tasks):
                b = ids[t]
                u = t * 6
                e[u : u + 3] = p - d.xpos[b]
                a = np.empty(3)
                mj.mju_subQuat(a, ori, d.xquat[b])
                e[u + 3 : u + 6] = 0.32 * (d.xmat[b].reshape(3, 3) @ a)
                mj.mj_jacBody(m, d, jac[u : u + 3], jac[u + 3 : u + 6], b)
                jac[u + 3 : u + 6] *= 0.32
            err = e @ e
            if err < (1e-11 if strict else 1e-7):
                return q
            if abs(prev - err) < 1e-9 or err > prev * 0.999:
                stuck += 1
            else:
                stuck = 0
            if stuck > 5:
                break
            prev = err
            H = jac[:, idx]
            damping = np.clip(err * 0.025, 0.000008, 0.008)
            for _ in range(3):
                v = H.T @ np.linalg.solve(H @ H.T + damping * I, e)
                bad = ((q[idx] < low + 1e-6) & (v < 0)) | (
                    (q[idx] > high - 1e-6) & (v > 0)
                )
                if not bad.any():
                    break
                H[:, bad] = 0
            q[idx] = np.clip(q[idx] + v / max(1, abs(v).max() / 0.26), low, high)
        return None

    def task(self, s, p, R):
        return s, np.array(p), quat(R)

    def check(self, q, c, O, held=(0, 1), support=None, debug=False):
        m = self.m
        d = self.d
        d.qpos[:32] = q
        d.qpos[32:35] = c
        d.qpos[35:] = quat(O)
        mj.mj_fwdPosition(m, d)
        if d.ncon == 0:
            return None
        for co in d.contact:
            a, b = [self.names[g] for g in co.geom]
            if a.startswith("disc"):
                a, b = b, a
            if b.startswith("disc"):
                if support and a == support and co.dist >= -0.00006:
                    continue
                if (
                    any(
                        a.startswith("collision" + sides[s] + "_gripper")
                        and "finger_link" in a
                        for s in held
                    )
                    and co.dist >= -0.000055
                ):
                    continue
            if co.dist > 0:
                continue
            hit = (a, b, round(co.dist * 1000, 3))
            if debug:
                print(hit)
            else:
                return hit
        return None

    def show(self, q):
        for s in [0, 1]:
            p, R = self.fk(q, s)
            print(s, p.round(3), (p + R[:, 2] * self.reach).round(3), R.round(2))
