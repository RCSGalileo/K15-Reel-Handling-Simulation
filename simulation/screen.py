from five import *


def probe(x):
    t, k = x
    configure(t)
    z = Full(k)
    z.occupy([])
    v = []
    for l in REEL[k][3]:
        n = 0
        for i in np.linspace(0, len(X[l]) - 1, 11, dtype=int).tolist():
            z.rng = np.random.default_rng(2309 + 100 * l + i)
            n += int(
                next(z.place(l, i, gripR(-0.7, -1), 180 if l == 6 else 90, True), None)
                is not None
            )
        v.append(n)
    return v


if __name__ == "__main__":
    ts = [
        [*r, 1180, 300, 0]
        for r in itertools.product(
            [340, 390, 420, 445, 460, 480, 510],
            [-645, -675, -695, -715, -735],
            [94, 99, 104, 109, 114],
        )
    ]
    with mp.Pool(8) as pool, open("screen.jsonl", "w") as f:
        a = pool.imap(probe, [(t, k) for t in ts for k in "acd"])
        for t in ts:
            v = [next(a) for _ in range(3)]
            print(
                json.dumps(
                    [
                        round(
                            sum(
                                np.mean(b) * w / 11
                                for b, w in zip(v, [0.5, 0.25, 0.25])
                            ),
                            6,
                        ),
                        t,
                        v,
                    ]
                ),
                file=f,
                flush=True,
            )
