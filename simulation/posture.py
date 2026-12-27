"""K15 task-space waist limits and paired measurement for 32-DoF trajectories."""

from batch import *

ROOT = Path("optimized")


def signals(w):
    a, b, c, r = np.asarray(w).T[:4]
    t = a - b + c
    # K15 URDF: height at midpoint of shoulder yaw pivots. Opposite mount offsets cancel.
    h = 0.19 + 0.33 * np.cos(a) + 0.38 * np.cos(a - b) + 0.521 * np.cos(t)
    return np.stack([*np.rad2deg([a, b, c, r, t]), 1000 * h], axis=-1)


labels = ["lower_deg", "mid_deg", "upper_deg", "yaw_deg", "tilt_deg", "height_mm"]
neutral = signals(ref)
limits = np.array([15, 15, 15, 15, 10, 100])


def measure(parts):
    knots = np.vstack([p.points for p in parts])[:, :4]
    n = np.maximum(
        1, np.ceil(np.abs(np.diff(knots, axis=0)).max(axis=1) / 0.002).astype(int)
    )
    x = np.interp(np.arange(n.sum() + 1), np.r_[0, n.cumsum()], np.arange(len(knots)))
    w = np.column_stack([np.interp(x, np.arange(len(knots)), v) for v in knots.T])
    v = signals(w) - neutral
    peak = np.abs(v).max(axis=0)
    d = np.abs(np.diff(v, axis=0)).sum(axis=0)
    return dict(
        waist_ok=int(np.all(peak <= limits + 1e-7)),
        travel_deg=d[:4].sum(),
        **{
            m + "_" + k: round(float(f), 6)
            for m, y in zip(["peak", "range", "travel"], [peak, np.ptp(v, axis=0), d])
            for k, f in zip(labels, y)
        },
    )


def writecsv(path, rows):
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)
