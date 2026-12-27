"""Apply the same extra bridge budget to disconnected paths in every station."""

from reach_solve import *


def extend(z, b, e, f, seed):
    rng = np.random.default_rng(seed)
    for j in range(114):
        s = rng.uniform(0.18, 0.89)
        q = (1 - s) * b + s * e
        q[L] += rng.uniform(-1.0, 1.0, 7) * (0.28 if j < 10 else 0.9)
        q[L[3]] -= rng.uniform(0.12, 1.0)
        q[L[0]] += rng.uniform(-0.1, 0.72)
        if j % 3:
            q[R] = idle(1)
        if j % 5 == 1:
            q[:4] = ref[:4]
        q[J] = np.clip(q[J], *z.bounds[:, J])
        if z.check(q, *z.pose(q, 0, f), (0,)):
            continue
        pts = [b, q, e]
        if j % 3 == 0:
            q2 = (q + e) * 0.5
            q2[L] += rng.uniform(-0.55, 0.55, 7)
            q2[J] = np.clip(q2[J], *z.bounds[:, J])
            pts.insert(2, q2)
        a = PathPart("flip_L", pts, 0, f, (0,))
        if not checkpart(z, [a], 0.085)[0]:
            yield a


def recover(item):
    directory, stem = item
    k = stem[0]
    prefix = directory / "parts" / stem
    rows = list(csv.DictReader(prefix.with_suffix(".csv").open()))
    with gzip.open(prefix.with_suffix(".json.gz"), "rt") as f:
        lib = json.load(f)
    z = Full(k)
    reuse = {}
    added = []
    trials = {}
    for r in rows:
        if r["phase"] != "join":
            continue
        u, p, l, i = (
            r["layout"],
            int(r["post"]) - 1,
            int(r["layer"]),
            int(r["slot"]) - 1,
        )
        if (l, i) not in trials:
            z.occupy([])
            z.rng = np.random.default_rng(2309 + 100 * l + i)
            trials[l, i] = list(
                itertools.islice(
                    z.place(l, i, gripR(-0.7, -1), 700 if l == 6 else 480, True), 10
                )
            )
        z.occupy(r["stock"].split())

        def candidates():
            for hd in loadheads(u, p):
                if checkpart(z, hd, 0.03)[0]:
                    continue
                f = hd[-1].anchor
                key = (pathid(hd), l, i)
                if key in reuse:
                    yield hd, reuse[key]
                for j, ins in enumerate(links(z, hd, trials[l, i], k, l, i)):
                    if checkpart(z, ins, 0.04)[0]:
                        continue
                    for q in itertools.islice(
                        extend(
                            z, hd[-1].points[-1], ins[0].points[0], f, 7800 + 10 * i + j
                        ),
                        3,
                    ):
                        yield hd, [q] + ins

        for hd, tail in candidates():
            if checkpart(z, tail, 0.035)[0]:
                continue
            pos, ang = continuity(z, hd + tail)
            if pos > 2.5e-5 or ang > 6e-5:
                continue
            vals = measure(hd + tail)
            if not vals["waist_ok"]:
                continue
            hit, n = checkpart(z, hd + tail)
            if hit:
                continue
            a, b = pathid(hd), pathid(tail)
            lib[a] = pack(hd)
            lib[b] = pack(tail)
            reuse[a, l, i] = tail
            r.update(
                ok=1,
                phase="",
                obj1="",
                obj2="",
                depth_mm="",
                head=a,
                tail=b,
                frames=n,
                boundary_mm=round(pos * 1000, 7),
                boundary_mrad=round(ang * 1000, 7),
                travel_deg=round(vals["travel_deg"], 3),
            )
            added.append(r["id"])
            break
    if added:
        with gzip.open(prefix.with_suffix(".json.gz"), "wt") as f:
            json.dump(lib, f, separators=(",", ":"))
        writecsv(prefix.with_suffix(".csv"), rows)
    print(directory.name, stem, "added", len(added), flush=True)
    return added
