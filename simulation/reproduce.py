"""Rebuild both paired trials using locally supplied robot assets."""

import argparse
import csv
import json
from pathlib import Path
from compute import solve
from prepare import setup, publish_local, REEL, ring

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    results = Path("../results")
    meta = json.loads((results / "selection.json").read_text())
    for name in ["initial", meta["w"]]:
        if (Path("trials") / name).exists():
            raise SystemExit(
                f"Move existing trials/{name} before starting a new paired run."
            )
    for name, phase in [("initial", "initial"), (meta["w"], "recommended")]:
        solve(name, meta["results"][name]["pose"], workers=args.workers)
        with open(f"trials/{name}/cases.csv") as f:
            flags = {r["id"]: r["ok"] for r in csv.DictReader(f)}
        with open(results / "tasks.csv") as f:
            changed = [
                r["id"]
                for r in csv.DictReader(f)
                if flags.get(r["id"]) != r[phase + "_ok"]
            ]
        print(name, "different task outcomes", len(changed), changed[:5], flush=True)
    Path("assets").mkdir(exist_ok=True)
    for key, (r, t, h, _) in REEL.items():
        file = Path("assets") / (key + "_stock.stl")
        if not file.exists():
            ring(file, r * 1000, t * 500, h * 1000)
    setup()
    if not publish_local():
        raise RuntimeError("Missing completed trials")
