"""Generate reusable trajectories and test paired tasks. Indexing in CSV is 1-based."""

import json, csv, gzip, argparse, multiprocessing as mp
from plan import *
from pathlib import Path

OUT = Path(os.getenv("K15_OUT", "results"))
STEP = 0.006


def pack(parts):
    return [
        [
            x.name,
            np.array(x.points).tolist(),
            x.holder,
            [np.asarray(y).tolist() for y in x.anchor],
            list(x.contact),
            x.support,
        ]
        for x in parts
    ]


def unpack(parts):
    return [
        PathPart(
            n,
            list(np.array(a)),
            s,
            tuple(map(np.array, f)) if s < 0 else np.array(f),
            tuple(con),
            support,
        )
        for n, a, s, f, con, support in parts
    ]


def trace(z):
    return [(list(t), n) for t, n in z.causes.most_common(6)]


def diagnostics(t):
    if t:
        a = t[0][0]
        return list(a[:3]) + [""]
    return ["search", "no_sample", "", ""]
