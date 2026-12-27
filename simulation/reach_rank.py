from pathlib import Path
from collections import Counter
import csv, statistics, json, sys, shutil

R = Path("trials")


def load(path):
    r = list(csv.DictReader(path.open()))
    assert len(r) == 4400 == len(set(x["id"] for x in r))
    return {x["id"]: x for x in r}


def good(a):
    return [x for x in a if x["ok"] == "1"]


def cov(a):
    return {(int(r["layer"]), int(r["slot"])) for r in good(a)}


def fraction(a):
    return len(good(a)) / len(a)


def metrics(data, near):
    rows = list(data.values())
    rates = {
        str(p): fraction([r for r in rows if r["post"] == str(p)]) for p in range(1, 6)
    }
    for k in "cd":
        rates[k] = fraction([r for r in rows if r["model"] == k])
    # Balanced layout counts (4 x 2 x 126 and 2 x 2 x 46). Aggregate fractions equal means of per-layout fractions.
    v = dict(
        main=0.5 * rates[str(near)] + 0.25 * (rates["c"] + rates["d"]),
        secondary=sum(rates[x] for x in "1245" if x != str(near)) / 3,
        passed=len(good(rows)),
        travel=statistics.mean(float(r["travel_deg"]) for r in good(rows))
        if good(rows)
        else 0,
        **rates,
    )
    for mode in ["empty", "random"]:
        a = [r for r in rows if r["mode"] == mode]
        v[mode] = len(cov(a))
        v[mode + "_pass"] = len(good(a))
    return v


def rank(v):
    return v["main"], v["secondary"], v["passed"], -v["travel"]
