"""Full-feed K15 kinematics. All positions in SI, index posts and slots from zero internally."""

import os

os.environ["K15_CONFIG"] = "five/config.yaml"
from optimize import *
from pathlib import Path

D = Path("five")
layouts = ["ac", "ad", "bc", "bd"]


def source(layout, p):
    return layout[int(p == 2)]


def feed(layout, p):
    return [f"feed_{source(layout, j)}_{j}" for j in range(5) if j != p]


def makepick(z, hubs, p, num=480):
    z.rng = np.random.default_rng(120100 + p)
    picks = []
    F = hubs[0][0][1]
    for a in z.pickup(p, F, num):
        picks.append(a)
        if len(picks) >= 24:
            break
    # Additional close-range approaches, keeping at least 10 mm radial clearance.
    if len(picks) < 5:
        for a in z.short_pick(p, F, 1400):
            picks.append(a)
            if len(picks) >= 14:
                break
    out = []
    ct = Counter()
    for path in sorted(picks, key=cost):
        q = path[-1].points[-1]
        r = z.fk(path[1].points[-1], 1)[1]
        if z.validate(path, 0.006):
            continue
        for j, (f, h) in enumerate(hubs):
            if ct[j] >= 1:
                continue
            bridge = z.bridge(q, h[0].points[0], 1, f[1], 10)
            if not bridge:
                continue
            pick = [
                PathPart(
                    v.name,
                    v.points,
                    v.holder,
                    (v.anchor[0], r @ f[1].T) if v.holder < 0 else f[1],
                    v.contact,
                    v.support,
                )
                for v in path
            ]
            part = pick + bridge + h
            if not z.validate(part, 0.006) and measure(part)["waist_ok"]:
                out.append(part)
                ct[j] += 1
        if len(out) >= 6:
            break
    return sorted(out, key=cost), len(picks)


class Full(Balanced):
    def short_pick(self, p, F, budget=40):
        c = start(self.k, p)
        support = f"spring{p}plate"
        for i in range(budget):
            a = (
                [-0.66, -0.95, -0.27, -1.18, -0.47, -0.1][i]
                if i < 6
                else self.rng.uniform(-1.55, 0.96)
            )
            r = gripR(a, 1)
            o = r @ F.T
            q = ref.copy()
            q[L] = idle(0)
            if i % 3:
                q[R] += self.rng.uniform(-0.66, 0.66, 7)
            if i % 5 == 0:
                q[W] += [0.205, -0.15, -0.2, 0.22]
            elif i % 4 == 2:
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
            app = self.line(q0, 1, -r[:, 2] * 0.026, 6)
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


import hashlib


def loadheads(u, p):
    with gzip.open(D / "heads" / f"{u}{p}.gz", "rt") as f:
        return [unpack(a) for a in json.load(f)["parts"]]


def continuity(z, path):
    gap = ang = 0
    for a, b in zip(path, path[1:]):
        assert np.max(abs(a.points[-1] - b.points[0])) < 1e-8
        p, o = z.pose(a.points[-1], a.holder, a.anchor)
        t, r = z.pose(b.points[0], b.holder, b.anchor)
        gap = max(gap, np.linalg.norm(t - p))
        ang = max(ang, Rot.from_matrix(o @ r.T).magnitude())
    return gap, ang


def pathid(path):
    a = pack(path)
    return hashlib.sha256(json.dumps(a).encode()).hexdigest()[:16]
