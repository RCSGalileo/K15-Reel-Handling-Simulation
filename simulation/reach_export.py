"""Build a portable MuJoCo playback scene and a matching browser scene from calibrated MJCF."""

from five import *

from base64 import b64encode


def compact(o):
    return json.dumps(o, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def xyzw(x):
    return np.roll(x, -1).round(10).tolist()


def v(x):
    return np.round(x, 9).tolist()


def blob(a, fmt):
    return b64encode(np.array(a, dtype=fmt).tobytes()).decode()


def makeclip(parts):
    result = []
    speed = (
        np.array([float(urdf[n].find("limit").get("velocity")) for n in jointnames])
        * 0.70
    )
    for part in parts:
        dt = [
            max(0.008, float(np.max(abs(a - b) / speed)))
            for a, b in zip(part.points, part.points[1:])
        ]
        anchor = [v(a) for a in part.anchor] if part.holder < 0 else v(part.anchor)
        result.append(
            [
                part.name,
                part.holder,
                anchor,
                np.round(np.array(part.points), 10).tolist(),
                dt,
            ]
        )
    return result


def data(D):
    global jointnames
    m = compile_scene("a", robotonly=True)
    jointnames = [m.joint(i).name for i in range(32)]
    rows = []
    clips = {}
    for f in sorted((D / "parts").glob("*.csv")):
        with gzip.open(f.with_suffix(".json.gz"), "rt") as h:
            lib = json.load(h)
        for r in csv.DictReader(open(f)):
            for name in ("layer", "slot", "post", "ok", "frames", "seed"):
                r[name] = int(r[name])
            r["stock"] = r["stock"].split()
            r.pop("library")
            if r["ok"]:
                for key in (r["head"], r["tail"]):
                    if key not in clips:
                        clips[key] = makeclip(unpack(lib[key]))
            rows.append(r)
    rows.sort(key=lambda r: (r["layer"], r["slot"], r["layout"], r["post"], r["mode"]))
    return dict(rows=rows, clips=clips, pose=CFG["layout_mm_deg"])
