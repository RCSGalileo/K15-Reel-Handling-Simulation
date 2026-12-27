"""Ground plane in millimetres, yaw in degrees counterclockwise from +X."""

from math import sin, cos, radians, hypot, isfinite

INITIAL = [460, -695, 104, 1180, 300, 0]


def rotate(a, x, y):
    c, s = cos(radians(a)), sin(radians(a))
    return x * c - y * s, x * s + y * c


def posts(t):
    return [
        (t[3] + x, t[4] + y)
        for x, y in (
            rotate(t[5], i, j)
            for i, j in [(-210, -210), (210, -210), (0, 0), (-210, 210), (210, 210)]
        )
    ]


def nearest(t):
    return min(
        (1, 2, 4, 5),
        key=lambda p: round(
            hypot(posts(t)[p - 1][0] - t[0], posts(t)[p - 1][1] - t[1]), 6
        ),
    )


def overlap(A, B):
    for a in [A[2], A[2] + 90, B[2], B[2] + 90]:

        def extent(o):
            x, y = rotate(o[2] - a, 1, 0)
            return abs(x) * o[3] + abs(y) * o[4]

        if abs(rotate(-a, A[0] - B[0], A[1] - B[1])[0]) >= extent(A) + extent(B) - 1e-7:
            return False
    return True


def invalid(t):
    if (
        not isinstance(t, list)
        or len(t) != 6
        or not all(
            type(x) in (int, float) and isfinite(x) and abs(x) <= 100000 for x in t
        )
    ):
        return "位姿参数无效"
    x, y, a, c, d, b = t
    dx, dy = rotate(a, 9.7, 0)
    robot = (x + dx, y + dy, a, 335, 274)
    stand = (c, d, b, 300, 300)
    rack = (0, 200, 0, 580, 200)
    if overlap(robot, rack):
        return "底盘与大架重叠"
    if overlap(robot, stand):
        return "底盘与弹簧架重叠"
    if overlap(stand, rack):
        return "弹簧架与大架重叠"
    if c < 580 + 300 * sum(map(abs, rotate(b, 1, 0))) - 1e-7:
        return "请将弹簧架移到大架右侧"
    for j, (xx, yy) in enumerate(posts(t)):
        for o, s in [(robot, "底盘"), (rack, "大架")]:
            u, v = rotate(-o[2], xx - o[0], yy - o[1])
            if hypot(max(0, abs(u) - o[3]), max(0, abs(v) - o[4])) < (
                190.5 if j == 2 else 89
            ):
                return "P%d 料盘投影与%s重叠" % (j + 1, s)
    return ""


def forecast(t, row, db):
    """Distance and facing screen only. Never supplies a playable result."""
    x, y, a = t[:3]
    l, i, k = row["layer"], row["slot"], row["model"]
    sx, sy = posts(t)[row["post"] - 1]
    u, v = rotate(-a, sx - x, sy - y)
    radius = dict(a=89, b=89, c=165, d=190.5)[k]
    if (
        u < -215
        or v < -1140
        or v > 270
        or hypot(u - 139, v + 225, 435) > 1090 + radius
        or hypot(u, v) < 340
    ):
        return False
    if not 42 < a % 360 < 150 or not -1030 < y < -365:
        return False
    dx, dy = rotate(-a, 1000 * db["xx"][str(l)][i - 1] - x, 5 + radius - y)
    height = 1000 * db["levels"][l - 1] + radius
    if (
        dx < 120
        or dy < -415
        or dy > [600, 630, 620, 630, 696, 370][l - 1]
        or (l >= 5 and dy < (-165 if l == 5 else 0))
        or hypot(dx - 139, dy - 225, max(0, abs(height - 1311) - 95))
        > [1125, 1050, 1050, 1050, 1190, 1310][l - 1]
    ):
        return False
    if k in "ab" and any(
        q.startswith("stock_") and q.endswith((f"_{l}_{i - 2}", f"_{l}_{i}"))
        for q in row["stock"]
    ):
        return False
    return True
