from five import *
from geometry import *


def test(t):
    configure(t)
    z = Full("a")
    z.occupy(feed("ad", 1))
    h = hubset(z)
    if not h:
        return [0, 0, t]
    a, n = makepick(z, h[:4], 1, 260)
    if not a:
        return [0, n, t]
    ck = 0
    for key in "cd":
        z = Full(key)
        z.occupy(feed("a" + key, 2))
        h = hubset(z)
        a, _ = makepick(z, h[:5], 2, 240) if h else ([], 0)
        if not a:
            continue
        for l, nums in (
            [(1, [7, 12, 17, 20]), (5, [1, 6, 11, 14])]
            if key == "c"
            else [(1, [7, 12, 17, 20]), (6, [11, 12, 13, 14])]
        ):
            for i in nums:
                z.occupy([])
                z.rng = np.random.default_rng(2309 + 100 * l + i)
                pl = list(
                    itertools.islice(z.place(l, i, gripR(-0.7, -1), 350, True), 3)
                )
                z.occupy(feed("a" + key, 2))
                if any(
                    z.bridge(hd[-1].points[-1], q[0].points[0], 0, hd[-1].anchor, 5)
                    and not z.validate(q, 0.035)
                    for hd in a[:3]
                    for q in pl
                ):
                    ck += 1
    return [ck, n, t]


if __name__ == "__main__":
    tasks = [
        [390, -735, 109, x, y, a]
        for x, y, a in itertools.product(
            [1160, 1180, 1200, 1220], [-200, -245, -290], [-5, -3, 0]
        )
    ]
    with mp.Pool(8) as pool, open("focus.jsonl", "w") as f:
        for r in pool.imap_unordered(test, tasks):
            print(json.dumps(r), file=f, flush=True)
