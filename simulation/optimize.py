"""Replan paired cases with a single fixed station and bounded K15 posture."""

from balance import *
import sys
from collections import defaultdict


def cost(parts):
    q = np.vstack([a.points for a in parts])
    return float(
        abs(np.diff(q[:, :4], axis=0)).sum()
        + 0.34 * abs(q[:, :4] - ref[:4]).max(axis=0).sum()
        + 0.006 * abs(np.diff(q[:, J], axis=0)).sum()
    )


def hubset(z):
    hubs = z.hubs(14 if z.k == "d" else 9, 320)
    return [(F, h) for F, h in hubs if not z.validate(h, STEP)]
