"""One fresh workspace per request, also used for the optimization finalists."""

from reach_recover import *
import reach_solve as solver
from geometry import invalid, nearest
from reach_export import data, compact
from reach_rank import metrics, load


def solve(name, t, scope="all", u="ac", p=1, mode="empty", l=3, i=25, workers=6):
    from jobs import check

    if (
        not isinstance(name, str)
        or not name
        or any(not (ch.isalnum() or ch in "_-") for ch in name)
    ):
        raise ValueError(
            "Use a fresh trial name with letters, digits, underscores or hyphens"
        )
    check(dict(t=t, scope=scope, u=u, p=p, mode=mode, l=l, i=i))
    if invalid(t):
        raise ValueError(invalid(t))
    starttime = time.monotonic()
    k = source(u, p - 1)
    sel = (
        None if scope == "all" else (u, p - 1, mode, l if scope == "one" else 0, i - 1)
    )
    setup(name, t, sel)
    d = solver.work
    for sub in ("heads", "parts"):
        (d / sub).mkdir(parents=True)
    (d / "config.yaml").write_text(yaml.safe_dump(CFG, sort_keys=False))
    a = [(v, j) for j in [2, 0, 4, 3, 1] for v in layouts] if not sel else [(u, p - 1)]
    b = [
        (key, level, n)
        for key in ("dcab" if not sel else k)
        for level in REEL[key][3]
        for n in range(0, len(X[level]), 8)
        if scope != "one" or (l == level and n < i <= n + 8)
    ]
    total = (
        4400
        if not sel
        else 1
        if scope == "one"
        else sum(len(X[level]) for level in REEL[k][3])
    )
    rows = []

    def progress(msg):
        print(
            "@"
            + compact(
                dict(
                    step=msg,
                    total=total,
                    done=len(rows),
                    passed=sum(int(r["ok"]) for r in rows),
                    seconds=round(time.monotonic() - starttime, 2),
                )
            ),
            flush=True,
        )

    progress("求解右臂取盘与双臂交接")
    with mp.Pool(
        min(len(b), workers, 8), initializer=setup, initargs=(name, t, sel)
    ) as pool:
        for n, _ in enumerate(pool.imap_unordered(head, a), 1):
            progress(f"取盘与交接 {n}/{len(a)}")
        for part in pool.imap_unordered(run, b):
            rows += part
            progress("入库与全路径碰撞复核")
        assert len(rows) == len({r["id"] for r in rows}) == total
        jobs = [
            (d, stem)
            for stem in sorted({r["library"] for r in rows if r["phase"] == "join"})
        ]
        lookup = {x["id"]: x for x in rows}
        for n, added in enumerate(pool.imap_unordered(recover, jobs), 1):
            for key in added:
                lookup[key]["ok"] = 1
            progress(f"补搜翻转路径 {n}/{len(jobs)}")
    rows = [
        r for f in sorted((d / "parts").glob("*.csv")) for r in csv.DictReader(f.open())
    ]
    assert len(rows) == total
    writecsv(d / "cases.csv", rows)
    progress("生成可回放轨迹")
    db = data(d)
    if not sel:
        s = dict(pose=t, near=nearest(t), **metrics(load(d / "cases.csv"), nearest(t)))
        print(s, flush=True)
    else:
        s = dict(pose=t, near=nearest(t))
    s["duration"] = round(time.monotonic() - starttime, 2)
    (d / "summary.json").write_text(compact(s))
    with gzip.open(d / "result.gz", "wt", encoding="utf-8", compresslevel=3) as f:
        f.write(compact(db))
    progress("完成")


if __name__ == "__main__":
    mp.freeze_support()
    if os.environ.get("K15_SPAWN_TEST") == "1":
        mp.set_start_method("spawn")
    for job in sys.argv[1:]:
        solve(**json.loads(job))
