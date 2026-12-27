"""Validate the public paired results and rebuild the data-only views (standard library)."""

import csv
import json
import math
from collections import Counter
from pathlib import Path
from simulation.geometry import nearest, invalid
from simulation.reach_rank import metrics, rank

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
MODES = ("empty", "random")
LAYOUTS = ("ac", "ad", "bc", "bd")
LEVELS = {"a": [2, 3, 4], "b": [2, 3, 4], "c": [1, 5], "d": [1, 6]}
SIZES = [23, 42, 42, 42, 23, 23]
COLORS = ["#dce5eb", "#e07b54", "#54d6ae", "#115b66"]


def read_csv(name):
    with (OUT / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def ensure(ok, message):
    if not ok:
        raise ValueError(message)


def roster():
    for mode in MODES:
        for layout in LAYOUTS:
            for p in range(1, 6):
                model = layout[int(p == 3)]
                for level in LEVELS[model]:
                    for slot in range(1, SIZES[level - 1] + 1):
                        yield (
                            f"{layout}-{model}-{level}-{slot:02}-{p}-{mode}",
                            (layout, model, str(p), mode, str(level), str(slot)),
                        )


def evaluate():
    meta = json.loads((OUT / "selection.json").read_text())
    configs = meta["results"]
    ensure(max(configs, key=lambda k: rank(configs[k])) == meta["w"], "candidate rank")
    for v in configs.values():
        ensure(not invalid(v["pose"]) and nearest(v["pose"]) == v["near"], "layout")
    rows = read_csv("tasks.csv")
    expected = dict(roster())
    ensure(
        len(rows) == len(expected) == 4400 and set(expected) == {r["id"] for r in rows},
        "task roster",
    )
    for r in rows:
        ensure(
            expected[r["id"]]
            == tuple(
                r[k] for k in ["layout", "model", "post", "mode", "layer", "slot"]
            ),
            r["id"],
        )
    packed = {}
    for prefix, key in [("initial", "initial"), ("recommended", meta["w"])]:
        trial = {
            r["id"]: dict(
                r,
                **{
                    k: r[prefix + "_" + k]
                    for k in ("ok", "travel_deg", "frames", "phase")
                },
            )
            for r in rows
        }
        for r in trial.values():
            ensure(
                r["ok"] in ("0", "1")
                and (r["ok"] == "1") == (r["phase"] == "") == (int(r["frames"]) > 0),
                r["id"],
            )
        result = metrics(trial, configs[key]["near"])
        for k, v in result.items():
            ensure(math.isclose(v, configs[key][k], abs_tol=1e-8), prefix + " " + k)
        packed[prefix] = result
    audit = json.loads((OUT / "audit.json").read_text())
    ensure(
        audit["rows"] == packed["recommended"]["passed"]
        and sum(int(r["recommended_frames"]) for r in rows) == audit["frames"],
        "frame count",
    )
    ensure(
        len(audit["peaks"]) == 6
        and all(0 <= v <= m for v, m in zip(audit["peaks"], [15, 15, 15, 15, 10, 100])),
        "waist",
    )
    maps = {}
    for r in rows:
        group = f"{r['mode']}/{r['layout']}/{r['post']}"
        state = int(r["initial_ok"]) + 2 * int(r["recommended_ok"])
        for name in (group, r["mode"]):
            grid = maps.setdefault(name, [[None] * n for n in SIZES])
            l, i = int(r["layer"]) - 1, int(r["slot"]) - 1
            grid[l][i] = (grid[l][i] or 0) | state
    slots = {
        (r["工况"], int(r["层"]), int(r["槽"])): int(r["初始至少一次通过"])
        + 2 * int(r["推荐至少一次通过"])
        for r in read_csv("slots.csv")
    }
    ensure(
        slots
        == {
            (m, l, i): v
            for m in MODES
            for l, row in enumerate(maps[m], 1)
            for i, v in enumerate(row, 1)
        },
        "slot coverage",
    )
    screening = Counter(x["筛选阶段"] for x in read_csv("screening.csv"))
    ensure(screening == {"入库": 175, "联合": 81, "局部": 36}, "screening")
    return packed, maps


def draw(maps):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="608" viewBox="0 0 1120 608" role="img" aria-label="初始与推荐布局的正面槽位覆盖对比">',
        '<rect width="1120" height="608" rx="16" fill="#f3f7f9"/>',
        '<g font-family="Arial,Microsoft YaHei,sans-serif" fill="#16384a">',
    ]

    def text(x, y, s, size=15, weight=400, color="#16384a", anchor="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{s}</text>'
        )

    text(34, 42, "K15    /    195 槽覆盖对比", 26, 700)
    for j, (i, label) in enumerate(
        [(3, "均通过"), (2, "新增"), (1, "失去"), (0, "均未通过")]
    ):
        x = 648 + 111 * j
        parts.append(
            f'<rect x="{x}" y="26" width="16" height="16" rx="3" fill="{COLORS[i]}"/>'
        )
        text(x + 23, 40, label, 15)
    for j, m in enumerate(MODES):
        grid = maps[m]
        y = 87 + 248 * j
        text(34, y, ["空架", "随机占用"][j], 20, 700)
        a, b = [sum(bool(v & mask) for row in grid for v in row) for mask in (1, 2)]
        text(1080, y, f"{a} → {b} / 195", 20, 700, "#115b66", "end")
        for l, row in enumerate(grid, 1):
            yy = y + 14 + 32 * (l - 1)
            text(34, yy + 18, f"L{l}", 15, 700)
            w = 922 / len(row)
            for i, v in enumerate(row):
                x = 77 + w * i
                parts.append(
                    f'<rect x="{x:.2f}" y="{yy}" width="{w - 2:.2f}" height="26" rx="3" fill="{COLORS[v]}"/>'
                )
                text(
                    round(x + w / 2 - 1, 1),
                    yy + 17,
                    i + 1,
                    12,
                    400,
                    "#ffffff" if v == 3 else "#102f3b",
                    "middle",
                )
            text(
                1080,
                yy + 18,
                f"{sum(bool(v & 1) for v in row)} → {sum(bool(v & 2) for v in row)}",
                15,
                600,
                "#115b66",
                "end",
            )
    text(
        34,
        585,
        "每个格子代表一个正面槽位。任一适用任务通过即计入该工况，行末为初始与推荐布局的覆盖数。",
        15,
    )
    parts.append("</g></svg>")
    (ROOT / "docs/coverage.svg").write_text("\n".join(parts) + "\n", encoding="utf8")


def main():
    vals, maps = evaluate()
    draw(maps)
    page = (ROOT / "docs/report.template.html").read_text(encoding="utf8")
    (OUT / "report.html").write_text(
        page.replace("__MAPS__", json.dumps(maps, separators=(",", ":"))),
        encoding="utf8",
    )
    for k, r in vals.items():
        print(
            f"{k:12}  empty {r['empty']}/195  random {r['random']}/195  paths {r['passed']}/4400  weighted {r['main']:.2%}  mean waist {r['travel']:.2f} deg"
        )
    print(
        "Verified 4400 paired tasks, 390 occupancy/slot results and 6 layout summaries (ranking)."
    )


if __name__ == "__main__":
    main()
