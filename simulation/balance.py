from posture import *
import ctypes as ct, subprocess


def build():
    path = Path(mj.__file__).parent
    binary = Path("__pycache__/balance.so").resolve()
    if os.name == "nt":
        binary = Path("solver64.dll").resolve()
        if mj.__version__ != "4.2.0":
            raise RuntimeError("Requires MuJoCo 4.2.0")
    elif (
        not binary.exists()
        or binary.stat().st_mtime < Path("balance.cpp").stat().st_mtime
    ):
        binary.parent.mkdir(exist_ok=True)
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                "-fPIC",
                "-shared",
                "balance.cpp",
                "-I" + str(path / "include"),
                str(next(path.glob("libmujoco.so.*"))),
                "-Wl,-rpath," + str(path),
                "-o",
                str(binary),
            ],
            check=True,
        )
    f = ct.CDLL(str(binary)).solve
    f.argtypes = [ct.c_void_p] * 5 + [ct.c_int, ct.c_int, ct.c_double]
    return f


solve = build()


class Balanced(Planner):
    def __init__(self, k, station=None):
        super().__init__(k, station)
        self.bounds = np.ascontiguousarray(self.bounds)
        self.bounds[0, W] = np.maximum(self.bounds[0, W], ref[W] - np.pi / 12)
        self.bounds[1, W] = np.minimum(self.bounds[1, W], ref[W] + np.pi / 12)

    def ik(self, q, tasks, free=True, iters=48, weight=0.17):
        z = q.copy()
        t = np.array([[self.gids0[s], arm[s][0], *p, *o] for s, p, o in tasks])
        if solve(
            self.ro._address,
            self.rd._address,
            z.ctypes.data,
            t.ctypes.data,
            self.bounds.ctypes.data,
            len(t),
            iters,
            weight if free else 0,
        ):
            if (
                abs(z[0] - z[1] + z[2]) < 0.17453
                and abs(signals(z)[-1] - neutral[-1]) < 99.94
            ):
                return z

    def line(self, q, s, delta, n, other=False):
        p, o = self.fk(q, s)
        points = [q]
        fixed = [self.task(1 - s, *self.fk(q, 1 - s))] if other else []
        for j in range(1, n + 1):
            t = self.task(s, p + delta * (j / n), o)
            for w in (0, 0.14, 0.55):
                a = self.ik(q, [t] + (fixed if w else []), weight=w, iters=25)
                if a is not None:
                    break
            if a is None:
                return
            q = a
            points.append(q)
        return points

    def hubs(self, count=5, budget=100):
        out = []
        for i in range(budget):
            a, b = self.rng.uniform(0.40, 1.18, 2)
            c = np.array(
                [
                    self.base[0] + self.rng.uniform(-0.04, 0.23),
                    -self.rad - self.rng.uniform(0.016, 0.115),
                    self.rng.uniform(0.98, 1.48),
                ]
            )
            F = [gripR(-a, -1), gripR(b, 1)]
            q = ref.copy()
            q[3] = np.clip(self.yaw * 0.45, -0.16, 0.16)
            if i % 3:
                q[np.r_[L, R]] += self.rng.uniform(-0.52, 0.52, 14)
            if i % 2:
                q[:3] += [-0.08, 0.1, 0.04]
            q = self.ik(
                q,
                [self.task(s, *self.target(c, F[s])) for s in (0, 1)],
                weight=[0.08, 0.26, 0.54][i % 3],
            )
            if q is None:
                continue
            for s in (0, 1):
                width(q, s, self.close)
            if self.check(q, c, I):
                continue
            parts = []
            for s in (0, 1):
                loose = toggle(q, s, self.open)
                line = self.line(loose, s, -0.087 * F[s][:, 2], 6, True)
                if line is None:
                    break
                p = [
                    PathPart(
                        ("receive", "release")[s], [q, loose], 1 - s, F[1 - s], (0, 1)
                    ),
                    PathPart(
                        ("receive", "release")[s], line, 1 - s, F[1 - s], (1 - s,)
                    ),
                ]
                parts.extend(reverse(p) if s == 0 else p)
            if len(parts) == 4 and not self.validate(parts, 0.038):
                out.append((F, parts))
                if len(out) >= count:
                    break
        return sorted(
            out, key=lambda h: np.linalg.norm(h[1][1].points[-1][:4] - ref[:4])
        )

    def pickup(self, p, F, budget=40):
        c = start(self.k, p)
        support = f"spring{p}plate"
        for i in range(budget):
            a = (
                [-0.66, -0.95, -0.27, -1.18, -0.47, -0.1][i]
                if i < 6
                else self.rng.uniform(-1.48, 0.22)
            )
            r = gripR(a, 1)
            o = r @ F.T
            q = ref.copy()
            q[L] = idle(0)
            if i % 3:
                q[R] += self.rng.uniform(-0.66, 0.66, 7)
            if i % 4 == 2:
                q[W] += [0.135, -0.13, -0.13, 0.16]
            if i % 4 == 3:
                q[W] += [0.05, -0.08, -0.02, -0.12]
            q = self.ik(
                q,
                [self.task(1, *self.target(c, r))],
                weight=[0.10, 0.32, 0.45, 0.58][i % 4],
            )
            if q is None:
                self.causes[("pick", "IK", "")] += 1
                continue
            width(q, 1, self.close)
            width(q, 0, self.open)
            h = self.check(q, c, o, (1,), support)
            if h:
                self.causes[("pick", *h[:2])] += 1
                continue
            q0 = toggle(q, 1, self.open)
            app = self.line(q0, 1, -r[:, 2] * 0.065, 6)
            if app is None:
                continue
            dz = S["pin_exposed"] + 0.076
            lift = self.line(q, 1, np.array([0, 0, dz]), 22)
            if lift is None:
                continue
            parts = [
                PathPart("approach", app[::-1], -1, (c, o), (), support),
                PathPart("close_R", [q0, q], -1, (c, o), (1,), support),
                PathPart("lift", lift, 1, F, (1,), support),
            ]
            if not self.validate(parts, 0.025):
                yield parts

    def place(self, l, i, F, budget=40, deep=False):
        c = cell(self.k, l, i)
        support = f"shelf{l}"
        angles = {
            1: [0.52, 0.69, 0.41, 0.58, 0.30, 0.77],
            2: [0.31, 0.16, 0, 0.39, -0.21, 0.24],
            3: [0.03, -0.23, 0.25, -0.38, 0.34, 0],
            4: [-0.25, 0, -0.38, 0.15, -0.12, -0.50],
            5: [-0.42, -0.58, -0.23, -0.53, -0.32, -0.65],
            6: [-0.72, -0.69, -0.77, -0.83, -0.64, -0.88],
        }[l]
        for j in range(budget):
            angle = (
                angles[j % 6] if j < 12 else self.rng.uniform(min(angles), max(angles))
            )
            if deep and j >= 18:
                angle = self.rng.uniform(
                    *{
                        1: (0.11, 0.55),
                        2: (-0.55, 0.50),
                        3: (-0.66, 0.61),
                        4: (-0.73, 0.62),
                        5: (-0.71, 0.25),
                        6: (-0.78, -0.62),
                    }[l]
                )
            ori = (
                rot(0, angle)
                @ rot(1, np.pi / 2)
                @ gripR(0, -1 if deep and j >= 25 and j % 5 == 1 else 1)
            )
            o = ori @ F.T
            q = ref.copy()
            q[R] = idle(1)
            if l <= 2:
                q[L] = [0.35, -1.1, -1.82, -1.51, -1.55, 0.15, 1.03]
            if l >= 5:
                q[L] = [1.97, -1.18, -1.73, -1.28, -1.74, 0.24, -0.61]
            if j:
                q[L] += self.rng.uniform(-0.82, 0.82, 7)
            if j > 10 and j % 4 == 0:
                q[L] = self.rng.uniform(*self.bounds[:, L])
            if j % 3 == 1:
                q[W] += [-0.08, 0.14, 0.08, 0.15]
            if j % 3 == 2:
                q[W] += [-0.08, 0.16, 0.12, -0.13]
            if l == 6:
                q[W] = [-0.63, -1.38, -0.84, self.rng.uniform(-0.25, 0.25)]
            if deep and j >= 18 and l != 6:
                if c[0] < 0.08:
                    q[W] = [-0.624, -1.108, -0.64, 0.243]
                if c[0] > 0.32:
                    q[W] = [-0.61, -0.91, -0.446, -0.237]
            q = self.ik(
                q,
                [self.task(0, *self.target(c, ori))],
                weight=[0.19, 0.47, 0.72, 0.09, 0.37][j % 5],
            )
            if q is None:
                self.causes[("place", "IK", "")] += 1
                continue
            width(q, 0, self.close)
            width(q, 1, self.open)
            hit = self.check(q, c, o, (0,), support)
            if hit:
                self.causes[("place", *hit[:2])] += 1
                continue
            loose = toggle(q, 0, self.open)
            retreat = self.line(loose, 0, np.array([0, -0.082, 0]), 7)
            if retreat is None:
                continue
            seat = self.line(q, 0, np.array([0, 0, 0.006]), 2)
            if seat is None:
                continue
            preinsert = 0.014 if deep and j % 3 else 0.041
            advance = self.line(
                seat[-1],
                0,
                np.array([0, -2 * self.rad - preinsert, 0]),
                math.ceil((2 * self.rad + preinsert) / 0.012),
            )
            if advance is None:
                self.causes[("insert", "IK", "")] += 1
                continue
            parts = [
                PathPart("insert", advance[::-1], 0, F, (0,)),
                PathPart("seat", seat[::-1], 0, F, (0,), support),
                PathPart("open_L", [q, loose], -1, (c, o), (0,), support),
                PathPart("retreat", retreat, -1, (c, o), (), support),
            ]
            if not self.validate(parts, 0.028):
                yield parts

    def bridge(self, q0, q1, s, F, tries=0):
        name = "carry_R" if s else "flip_L"
        # Retract towards the torso before slewing past the rack's right upright.
        for j in range(tries + 1):
            pts = [q0, q1]
            if j:
                a = 0.5 if j <= 2 else self.rng.uniform(0.37, 0.68)
                mid = (1 - a) * q0 + a * q1
                mid[arm[s][3]] -= (
                    [0, 0.52, 0.86][j] if j <= 2 else self.rng.uniform(0.32, 1.07)
                )
                mid[arm[s][0]] += (-1 if s else 1) * (
                    0.18 if j <= 2 else self.rng.uniform(-0.5, 0.54)
                )
                if j >= 2:
                    mid[arm[1 - s]] = idle(1 - s)
                    mid[arm[s]] += self.rng.uniform(-0.24, 0.24, 7)
                mid[J] = np.clip(mid[J], *self.bounds[:, J])
                pts.insert(1, mid)
            parts = [PathPart(name, pts, s, F, (s,))]
            if j and self.check(mid, *self.pose(mid, s, F), (s,)):
                continue
            if not self.validate(parts, 0.085):
                return parts
