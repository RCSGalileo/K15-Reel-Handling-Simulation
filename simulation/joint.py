from five import *


def near():
    return min(
        [0, 1, 3, 4],
        key=lambda p: round(np.linalg.norm(post(p)[:2] - CFG["station"][:2]), 9),
    )


def probe2(x):
    t, k, p = x
    configure(t)
    z = Full(k)
    z.occupy(feed("ac" if k == "c" else "ad", p))
    hubs = z.hubs(14 if k == "d" else 9, 320)
    got = {}
    if hubs:
        z.rng = np.random.default_rng(120100 + p)
        for a in itertools.islice(
            itertools.chain(
                z.pickup(p, hubs[0][0][1], 220), z.short_pick(p, hubs[0][0][1], 300)
            ),
            12,
        ):
            for j, (f, h) in enumerate(hubs):
                if j not in got and z.bridge(
                    a[-1].points[-1], h[0].points[0], 1, f[1], 7
                ):
                    got[j] = 1
            if len(got) >= 4:
                break
    v = []
    if got and (p == 2 or p == near()):
        for l in REEL[k][3]:
            n = 0
            for i in np.linspace(0, len(X[l]) - 1, 9, dtype=int).tolist():
                z.rng = np.random.default_rng(2309 + 100 * l + i)
                for path in itertools.islice(
                    z.place(l, i, hubs[0][0][0], 155 if l == 6 else 75, True), 3
                ):
                    if any(
                        z.bridge(
                            hubs[j][1][-1].points[-1],
                            path[0].points[0],
                            0,
                            hubs[j][0][0],
                            3,
                        )
                        for j in got
                    ):
                        n += 1
                        break
            v.append(n)
    return [len(got), v]


if __name__ == "__main__":
    s = sorted([json.loads(x) for x in open("screen.jsonl")], reverse=True)
    robots = [s[0][1][:3]]
    for _, t, _ in s:
        if len(robots) < 9 and all(
            abs(r[0] - t[0]) + abs(r[1] - t[1]) + 5 * abs(r[2] - t[2]) >= 51
            for r in robots
        ):
            robots.append(t[:3])
    if [460, -695, 104] not in robots:
        robots.append([460, -695, 104])
    ts = [[460, -695, 104, 1180, 300, 0]] + [
        [*r, *u]
        for u in [
            [960, -220, 0],
            [1030, -330, 12],
            [1100, -390, -18],
            [1110, -100, 92],
            [1190, -250, 0],
            [1040, -70, 0],
            [1060, -255, -75],
            [1130, 100, 25],
        ]
        for r in robots
    ]
    jobs = []
    for t in ts:
        configure(t)
        jobs.extend(
            [(t, "a", near()), (t, "c", 2), (t, "d", 2)]
            + [(t, "a", p) for p in [0, 1, 3, 4] if p != near()]
        )
    with mp.Pool(8) as pool, open("joint.jsonl", "w") as f:
        a = pool.imap(probe2, jobs)
        for t in ts:
            v = [next(a) for _ in range(6)]
            score = sum(
                (np.mean(b) / 9 if b else 0) * w
                for (_, b), w in zip(v, [0.5, 0.25, 0.25])
            )
            print(
                json.dumps([round(score, 6), sum(int(i > 0) for i, j in v[3:]), t, v]),
                file=f,
                flush=True,
            )
