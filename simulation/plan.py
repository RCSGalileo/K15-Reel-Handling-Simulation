from solver import *
from dataclasses import dataclass

I = np.eye(3)


def toggle(q, s, w):
    a = q.copy()
    width(a, s, w)
    return a


def idle(s):
    return np.array([2.18, -1.14, -1.55, -0.79, -1.6, 0, 0]) * (
        [1] * 7 if s == 0 else [-1, 1, -1, 1, -1, 1, -1]
    )


@dataclass
class PathPart:
    name: str
    points: list
    holder: int  # -1 = fixed
    anchor: object = None
    contact: tuple = ()
    support: str = None

    def reverse(self):
        return PathPart(
            self.name,
            list(reversed(self.points)),
            self.holder,
            self.anchor,
            self.contact,
            self.support,
        )


def reverse(parts):
    return [a.reverse() for a in parts[::-1]]


class Planner(Solver):
    def __init__(self, k, station=None):
        super().__init__(k, station)
        self.bounds = self.bounds.copy()
        # Search guard from the base vs. middle waist convex sweep.
        self.bounds[0, 0] = -0.635
        self.yaw = np.deg2rad(90 - self.station[2])
        self.base = np.array([*self.station[:2], 0])

    def line(self, q, s, delta, n, other=False):
        p, o = self.fk(q, s)
        points = [q]
        fixed = [self.task(1 - s, *self.fk(q, 1 - s))] if other else []
        for j in range(1, n + 1):
            q = self.ik(q, [self.task(s, p + delta * j / n, o)] + fixed, iters=21)
            if q is None:
                return
            points.append(q)
        return points

    def pose(self, q, holder, anchor):
        if holder < 0:
            return anchor
        p, r = self.fk(q, holder)
        return p + r[:, 2] * (self.rad + self.reach - 0.012), r @ anchor.T

    def samples(self, part, step=0.04):
        if step <= 0.006 and part.name in (
            "lift",
            "insert",
            "seat",
            "approach",
            "retreat",
            "close_R",
            "open_L",
            "receive",
            "release",
        ):
            step = min(0.0025, step)
        yield part.points[0]
        for u, v in zip(part.points, part.points[1:]):
            if np.any(u < self.m.jnt_range[:32, 0] - 1e-7) or np.any(
                u > self.m.jnt_range[:32, 1] + 1e-7
            ):
                raise ValueError("joint limit")
            n = int(np.ceil(np.max(np.abs(u - v)) / step))
            for i in range(1, n + 1):
                yield v if i == n else u + (v - u) * (i / n)

    def validate(self, parts, step=0.04, log=None):
        for a in parts:
            for q in self.samples(a, step):
                c, o = self.pose(q, a.holder, a.anchor)
                hit = self.check(q, c, o, a.contact, a.support)
                if hit:
                    self.causes[(a.name, *hit[:2])] += 1
                    return (a.name, *hit)
                if log is not None:
                    log.append((a.name, self.d.qpos.copy()))
        return None

    def hubs(self, count=4, budget=100):
        out = []
        for i in range(budget):
            a = self.rng.uniform(0.55, 0.94)
            c = self.base + np.array(
                [
                    self.rng.uniform(0.0, 0.18),
                    abs(self.station[1]) - self.rad - self.rng.uniform(0.082, 0.18),
                    self.rng.uniform(1.12, 1.36),
                ]
            )
            F = [gripR(-a, -1), gripR(a, 1)]
            q = ref.copy()
            q[3] = self.yaw
            q[W] += [0.12, 0.35, 0.17, 0]
            if i % 3:
                q[J] += self.rng.uniform(-0.28, 0.28, len(J))
            q = self.ik(q, [self.task(s, *self.target(c, F[s])) for s in (0, 1)])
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
            if len(parts) == 4 and not self.validate(parts, 0.02):
                out.append((F, parts))
                if len(out) == count:
                    break
        return out

    def pickup(self, p, F, budget=40):
        c = start(self.k, p)
        support = f"spring{p}plate"
        for i in range(budget):
            a = self.rng.uniform(-1.12, 0.17) if i else -0.35
            r = gripR(a, 1)
            o = r @ F.T
            q = ref.copy()
            q[W] = [
                -0.49,
                self.rng.uniform(-1.6, -0.7),
                -0.66,
                self.rng.uniform(-1.15, 0.18),
            ]
            q[L] = idle(0)
            q[R] += self.rng.uniform(-0.65, 0.65, 7)
            q = self.ik(q, [self.task(1, *self.target(c, r))])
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

    def place(self, l, i, F, budget=30):
        c = cell(self.k, l, i)
        support = f"shelf{l}"
        dx = self.station[0] - c[0]
        for j in range(budget):
            angle = (
                [-0.31, -0.18, -0.44, 0][j % 4]
                if l >= 5
                else ([0.0, 0.24, 0.43, 0.1][j % 4] if l == 1 else 0)
            )
            ori = rot(0, angle) @ rot(1, np.pi / 2) @ gripR(0, 1)
            o = ori @ F.T
            q = ref.copy()
            q[R] = idle(1)
            q[3] = self.yaw + np.clip(dx - 0.3, -0.7, 0.9)
            q[W[:3]] = [-0.48, -1.1, -0.64] if l < 5 else [-0.57, -1.7, -0.82]
            if j:
                q[L] += self.rng.uniform(-0.85, 0.85, 7)
                q[W] += self.rng.uniform(-0.55, 0.55, 4)
                if l == 6 and j % 2 == 0:
                    q[W] = [-0.58, -1.93, -0.94, self.yaw] + self.rng.uniform(
                        -0.17, 0.17, 4
                    )
                if l >= 5 or j % 3 == 1:
                    q[R] = (
                        [-1.72, -0.6, 1.36, -2.1, 1.53, 0.22, 0]
                        if j % 3 != 1
                        else [-1.94, -0.8, 1.45, -1.46, 1.55, 0.22, 0]
                    )
            if l == 6 and j % 3 == 0:
                q[J] = [
                    -0.54205,
                    -2.11967,
                    -1.17112,
                    0.26675,
                    1.96225,
                    -1.635,
                    -1.8591,
                    -1.5853,
                    -1.5847,
                    0.3627,
                    -0.32454,
                    -1.94,
                    -0.8,
                    1.45,
                    -1.46,
                    1.55,
                    0.22,
                    0,
                ]
                if j:
                    q[J] += self.rng.uniform(-0.22, 0.22, 18)
                ori = rot(0, -0.44) @ rot(1, np.pi / 2) @ gripR(0, 1)
                o = ori @ F.T
            q = self.ik(q, [self.task(0, *self.target(c, ori))])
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
            advance = self.line(
                seat[-1],
                0,
                np.array([0, -2 * self.rad - 0.041, 0]),
                math.ceil((2 * self.rad + 0.041) / 0.012),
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
        key = "carry_R" if s else "flip_L"
        for i in range(tries + 1):
            pts = [q0, q1]
            if i:
                mid = (q0 + q1) / 2
                mid[W[1]] += self.rng.uniform(0.1, 0.38)
                mid[W[2]] += self.rng.uniform(0.05, 0.35)
                mid[arm[s]] += self.rng.uniform(-0.22, 0.22, 7)
                mid[arm[1 - s]] = idle(1 - s)
                mid[J] = np.clip(mid[J], *self.bounds[:, J])
                pts.insert(1, mid)
            parts = [PathPart(key, pts, s, F, (s,))]
            if not self.validate(parts, 0.055):
                return parts
