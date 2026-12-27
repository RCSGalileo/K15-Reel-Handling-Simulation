"""Independent FK and collision replay of one representative per layout, source & mode.
Also check all archived paths for endpoints, limits and holder continuity."""

from five import *
from geometry import *


def audit(job):
    path, rows = job
    z = Full(path.name[0])
    with gzip.open(path.with_suffix(".json.gz"), "rt") as f:
        lib = json.load(f)
    ct = 0
    for r in rows:
        z.occupy(r["stock"].split())
        q = unpack(lib[r["head"]]) + unpack(lib[r["tail"]])
        vals = []
        assert not z.validate(q, 0.002, vals), r["id"]
        assert len(vals) == int(r["frames"])
        assert np.all(
            abs(signals(np.array([q[:4] for _, q in vals])) - neutral) <= limits + 1e-6
        )
        ct += len(vals)
    return ct


if __name__ == "__main__":
    d = Path("trials") / sys.argv[1]
    t = json.loads((d / "summary.json").read_text())["pose"]
    configure(t)
    cohort = {}
    for r in csv.DictReader(open(d / "cases.csv")):
        if r["ok"] == "1":
            cohort.setdefault(
                (r["layout"], r["mode"], r["post"], r["layer"]), []
            ).append(r)
    parts = {}
    for group in cohort.values():
        r = max(group, key=lambda x: int(x["frames"]))
        parts.setdefault(d / "parts" / (r["library"] + ".csv"), []).append(r)
    with mp.Pool(6, initializer=configure, initargs=(t,)) as pool:
        ct = sum(pool.map(audit, parts.items(), 1))
    print("Independent MuJoCo contact replay", len(cohort), ct, flush=True)
    allpeak = np.zeros(6)
    rows = []
    for p in sorted((d / "parts").glob("*.csv")):
        with gzip.open(p.with_suffix(".json.gz"), "rt") as f:
            lib = json.load(f)
        z = Full(p.name[0])
        cache = {}
        for r in csv.DictReader(p.open()):
            if r["ok"] != "1":
                continue
            key = (r["head"], r["tail"])
            if key not in cache:
                path = unpack(lib[key[0]]) + unpack(lib[key[1]])
                assert [v.name for v in path] == [
                    "approach",
                    "close_R",
                    "lift",
                    "carry_R",
                    "receive",
                    "receive",
                    "release",
                    "release",
                    "flip_L",
                    "insert",
                    "seat",
                    "open_L",
                    "retreat",
                ]
                assert (
                    np.linalg.norm(
                        start(r["model"], int(r["post"]) - 1) - path[0].anchor[0]
                    )
                    < 1e-8
                )
                assert (
                    np.linalg.norm(
                        cell(r["model"], int(r["layer"]), int(r["slot"]) - 1)
                        - path[-1].anchor[0]
                    )
                    < 1e-8
                )
                pos, ang = continuity(z, path)
                assert pos < 2.5e-5 and ang < 6e-5
                v = measure(path)
                assert v["waist_ok"]
                peak = np.array([v["peak_" + l] for l in labels])
                allpeak = np.maximum(peak, allpeak)
                cache[key] = dict(zip(labels, peak))
            rows.append(dict(id=r["id"], frames=r["frames"], **cache[key]))
    writecsv(d / "audit.csv", rows)
    status = dict(
        peaks=allpeak.tolist(),
        rows=len(rows),
        frames=sum(int(r["frames"]) for r in rows),
        rechecked=len(cohort),
        sampleframes=ct,
    )
    print(status)
    (d / "audit.json").write_text(json.dumps(status))
