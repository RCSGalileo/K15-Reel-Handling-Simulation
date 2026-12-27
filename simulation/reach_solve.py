"""Independent stationary trials. Build every candidate from scratch; never inherit previous qpos."""

import five as base
from five import *
from reach_fine import checkpart

root = Path(os.getenv("K15_TRIALS", "trials"))


def setup(name, t, sel=None):
    global work, selected
    selected = sel
    work = root / name
    base.D = work
    configure(t)


def head(task):
    u, p = task
    k = source(u, p)
    z = Full(k)
    z.occupy(feed(u, p))
    h = hubset(z)
    z.causes.clear()
    a, n = makepick(z, h, p) if h else ([], 0)
    dis = trace(z)
    if not a and h:
        extra = z.hubs(18, 700)
        if extra:
            a, nn = makepick(z, extra, p)
            n += nn
    if not a and not h:
        dis = [[["receive", "IK", ""], 1]]
    if not a and n:
        dis = [[["carry_R", "search", ""], n]] + dis
    if not a and not dis:
        dis = [[["pick", "search", ""], 1]]
    print(work.name, u, p + 1, "picks", n, "heads", len(a), dis[:1], flush=True)
    with gzip.open(work / "heads" / f"{u}{p}.gz", "wt") as f:
        json.dump(dict(parts=[pack(t) for t in a], causes=dis, picks=n), f)


def links(z, head, approaches, k, l, i):
    f = head[-1].anchor
    for approach in approaches:
        o = z.fk(approach[2].points[0], 0)[1] @ f.T
        insert = [
            PathPart(
                a.name,
                a.points,
                a.holder,
                (cell(k, l, i), o) if a.holder < 0 else f,
                a.contact,
                a.support,
            )
            for a in approach
        ]
        yield insert


def run(task):
    k, l, beg = task
    stem = f"{k}{l}_{beg}"
    t0 = time.time()
    folder = work / "parts"
    z = Full(k)
    out = []
    stored = {}
    audit = {}
    meta = {}
    feeds = [
        (u, p)
        for u in layouts
        for p in range(5)
        if source(u, p) == k and (not selected or (u, p) == tuple(selected[:2]))
    ]
    heads = {x: loadheads(*x) for x in feeds}
    keys = {id(t): pathid(t) for group in heads.values() for t in group}
    failed = {}
    for (u, p), v in heads.items():
        if not v:
            with gzip.open(work / "heads" / f"{u}{p}.gz", "rt") as f:
                failed[u, p] = diagnostics(json.load(f)["causes"])

    # Only reuse checks within exactly the same occupancy. Head and tail hashes include grasp anchors.
    def segment(key, part, occ):
        where = (key, tuple(occ))
        if where not in audit:
            audit[where] = checkpart(z, part)
        return audit[where]

    for i in range(beg, min(beg + 8, len(X[l]))):
        if selected and selected[3] and selected[4] != i:
            continue
        z.occupy([])
        z.rng = np.random.default_rng(2309 + 100 * l + i)
        z.causes.clear()
        pl = (
            []
            if not any(heads.values())
            else list(
                itertools.islice(
                    z.place(l, i, gripR(-0.7, -1), 700 if l == 6 else 480, True), 5
                )
            )
        )
        diag = diagnostics(trace(z))
        meta[i] = dict(samples=len(pl), causes=trace(z))
        for (u, p), group in heads.items():
            src = feed(u, p)
            seed = CFG["seed"] + ord(k) * 100000 + l * 10000 + i * 10 + p
            rack = [x for x in stock(seed, k, p, l, i) if x.startswith("stock_")]
            for mode in ("empty", "random"):
                if selected and mode != selected[2]:
                    continue
                occ = src + (rack if mode == "random" else [])
                z.occupy(occ)
                r = dict(
                    id=f"{u}-{k}-{l}-{i + 1:02d}-{p + 1}-{mode}",
                    layout=u,
                    model=k,
                    layer=l,
                    slot=i + 1,
                    post=p + 1,
                    mode=mode,
                    seed=seed,
                    ok=0,
                    phase="",
                    obj1="",
                    obj2="",
                    depth_mm="",
                    library=stem,
                    head="",
                    tail="",
                    frames=0,
                    boundary_mm="",
                    boundary_mrad="",
                    travel_deg="",
                    stock=" ".join(occ),
                )
                out.append(r)
                if not group:
                    g = failed[u, p]
                    r.update(phase=g[0], obj1=g[1], obj2=g[2])
                    continue
                if not pl:
                    r.update(phase=diag[0], obj1=diag[1], obj2=diag[2])
                    continue
                failures = Counter()
                blocked = False
                for hd in group:
                    hk = keys[id(hd)]
                    h = checkpart(z, hd, 0.055)[0]
                    if h:
                        failures[h] += 1
                        continue
                    checked = False
                    for j, insert in enumerate(links(z, hd, pl, k, l, i)):
                        h = checkpart(z, insert, 0.044)[0]
                        if h:
                            failures[h] += 1
                            if (
                                k in "ab"
                                and h[0] == "insert"
                                and any(
                                    v.startswith("stock_")
                                    and v.endswith((f"_{l}_{i - 1}", f"_{l}_{i + 1}"))
                                    for v in h[1:3]
                                )
                                and sum(
                                    n for g, n in failures.items() if g[0] == "insert"
                                )
                                >= 5
                            ):
                                blocked = True
                                break
                            continue
                        f = hd[-1].anchor
                        z.rng = np.random.default_rng(1020 + l * 1000 + i * 10 + j)
                        bridge = z.bridge(
                            hd[-1].points[-1], insert[0].points[0], 0, f, 9
                        )
                        if not bridge:
                            continue
                        h = checkpart(z, bridge, 0.056)[0]
                        if h:
                            failures[h] += 1
                            continue
                        if not checked:
                            h, n = segment(hk, hd, occ)
                            checked = True
                            if h:
                                failures[h] += 1
                                break
                        tail = bridge + insert
                        path = hd + tail
                        pos, ang = continuity(z, path)
                        if pos > 2.5e-5 or ang > 6e-5:
                            continue
                        vals = measure(path)
                        if not vals["waist_ok"]:
                            continue
                        tk = pathid(tail)
                        h, m = segment(tk, tail, occ)
                        if h:
                            failures[h] += 1
                            continue
                        for key, part in [(hk, hd), (tk, tail)]:
                            if key not in stored:
                                stored[key] = pack(part)
                        r.update(
                            ok=1,
                            head=hk,
                            tail=tk,
                            frames=n + m,
                            boundary_mm=round(pos * 1000, 7),
                            boundary_mrad=round(ang * 1000, 7),
                            travel_deg=round(vals["travel_deg"], 3),
                        )
                        break
                    if r["ok"] or blocked:
                        break
                if not r["ok"]:
                    g = next(
                        (h for h, n in failures.most_common() if h[0] == "insert"), None
                    ) or (
                        failures.most_common(1)[0][0]
                        if failures
                        else ("join", "search", "", "")
                    )
                    r["phase"], r["obj1"], r["obj2"], r["depth_mm"] = g
    with gzip.open(folder / (stem + ".json.gz"), "wt") as f:
        json.dump(stored, f, separators=(",", ":"))
    (folder / (stem + ".json")).write_text(json.dumps(meta))
    writecsv(folder / (stem + ".csv"), out)
    print(
        work.name,
        stem,
        len(out),
        sum(r["ok"] for r in out),
        round(time.time() - t0, 1),
        flush=True,
    )
    return out
