"""Portable MJCF generator. All lengths in metres. Run in this directory."""

import os, math, itertools, yaml, numpy as np, xml.etree.ElementTree as E
from pathlib import Path
from scipy.spatial.transform import Rotation as Rot
from functools import lru_cache
import mujoco as mj

CFG = yaml.safe_load(Path(os.getenv("K15_CONFIG", "five/config.yaml")).read_text())
S = CFG["spring"]
A = CFG["rack"]
REEL = CFG["reels"]
if not Path("source/k15-air-2.urdf").is_file():
    raise FileNotFoundError(
        "Missing licensed model. See docs/reproduction.md or run ../analyze.py for data-only analysis."
    )
U = E.parse("source/k15-air-2.urdf")
urdf = {j.get("name"): j for j in U.findall("joint")}
sides = ["left", "right"]


def vec(a):
    return " ".join(f"{i:.11g}" for i in np.ravel(a))


def rot(a, t):
    return Rot.from_rotvec(np.eye(3)[a] * t).as_matrix()


def quat(R):
    return np.roll(Rot.from_matrix(R).as_quat(), 1)


def origin(j):
    o = j.find("origin")
    return (
        {}
        if o is None
        else dict(
            pos=o.get("xyz", "0 0 0"),
            quat=vec(
                np.roll(
                    Rot.from_euler(
                        "xyz", np.fromstring(o.get("rpy", "0 0 0"), sep=" ")
                    ).as_quat(),
                    1,
                )
            ),
        )
    )


def el(p, tag, **kw):
    return E.SubElement(
        p,
        tag,
        {
            k: (vec(v) if isinstance(v, (tuple, list, np.ndarray)) else str(v))
            for k, v in kw.items()
        },
    )


def slots():
    for l, w in enumerate(A["widths"], 1):
        pitch = w + A["divider"]
        n = int((A["usable"] - A["divider"] + 1e-8) / pitch)
        yield l, (np.arange(n) - (n - 1) / 2) * pitch


X = dict(slots())


def cell(k, l, i):
    r = REEL[k][0]
    return np.array([X[l][i], r + A["setback"], A["supports"][l - 1] + r])


def post(p):
    a, b = [(-1, -1), (1, -1), (0, 0), (-1, 1), (1, 1)][p]
    c = np.array(S.get("center", [1.18, 0.30]) + [S["support_z"]])
    return c + rot(2, np.deg2rad(S.get("yaw", 0))) @ np.array([a, b, 0]) * (
        S["pitch"] / 2
    )


def configure(layout):
    x, y, t, sx, sy, st = layout
    CFG["station"] = [x / 1000, y / 1000, t]
    S.update(
        center=[sx / 1000, sy / 1000],
        yaw=st,
        front=(sy - 300) / 1000,
        gap=(
            sx
            - 580
            - 300 * (abs(math.cos(math.radians(st))) + abs(math.sin(math.radians(st))))
        )
        / 1000,
    )
    CFG["layout_mm_deg"] = list(layout)


def start(k, p):
    return post(p) + [0, 0, REEL[k][1] / 2]


def candidates(k):
    return [
        p
        for p in range(5)
        if all(
            np.linalg.norm(post(p) - post(j)) > REEL[k][0] + S["pin_r"]
            for j in range(5)
            if j != p
        )
    ]


def stock(seed, k, p, l, i):
    rng = np.random.default_rng(seed)
    rows = []
    for ll, xx in slots():
        for ii in range(len(xx)):
            if (ll, ii) != (l, i) and rng.random() < CFG["density"]:
                opts = [a for a in REEL if ll in REEL[a][3]]
                rows.append(f"stock_{rng.choice(opts)}_{ll}_{ii}")
    used = [(k, p)]
    for pp in rng.permutation(5):
        for a in rng.permutation(list(REEL)):
            if pp in candidates(a) and all(
                np.linalg.norm(post(pp) - post(j)) > REEL[a][0] + REEL[b][0] + 0.003
                for b, j in used
            ):
                used.append((str(a), int(pp)))
                rows.append(f"feed_{a}_{pp}")
                break
    return rows


def allstock():
    for k in REEL:
        for l in REEL[k][3]:
            for i in range(len(X[l])):
                yield f"stock_{k}_{l}_{i}", k, cell(k, l, i), rot(1, np.pi / 2)
        for p in candidates(k):
            yield f"feed_{k}_{p}", k, start(k, p), np.eye(3)


def path(m):
    # Resolve package://<description-package>/assets/... or relative paths.
    name = m.get("filename")
    if name.startswith("package://"):
        name = name[len("package://") :].split("/", 1)[1]
    src = Path("source").resolve()
    target = (src / name).resolve()
    if not target.is_relative_to(src) or not target.is_file():
        raise FileNotFoundError(f"Mesh missing or outside source/: {name}")
    return target.relative_to(src.parent).as_posix()


def robot(world, asset, root, station, pretty):
    b = el(
        world,
        "body",
        name="base_link",
        pos=[*station[:2], 0],
        quat=quat(rot(2, np.deg2rad(station[2]))),
    )
    eq = el(root, "equality")

    def build(body):
        n = body.get("name")
        link = U.find(f"link[@name='{n}']")
        for part in ["visual", "collision"] if pretty else ["collision"]:
            vis = part == "visual"
            for i, g in enumerate(link.findall(part)):
                mesh = g.find("geometry/mesh")
                if mesh is None:
                    continue
                mn = part + n + str(i)
                el(
                    asset,
                    "mesh",
                    name=mn,
                    file=path(mesh),
                    maxhullvert=128 if vis else 512,
                )
                dark = any(
                    a in n
                    for a in [
                        "gripper",
                        "camera",
                        "pitch_mid",
                        "wrist_yaw",
                        "shoulder_yaw",
                        "elbow",
                        "head_neck",
                    ]
                )
                color = ".15 .21 .27 1" if dark else ".83 .87 .91 1"
                if n == "base_link" and i:
                    color = ".12 .15 .18 1"
                el(
                    body,
                    "geom",
                    name=mn,
                    type="mesh",
                    mesh=mn,
                    group=2 if vis else 3,
                    contype=0 if vis else 1,
                    conaffinity=0 if vis else 7,
                    rgba=color if vis or not pretty else "0 0 0 0",
                    **origin(g),
                )
        for j in urdf.values():
            if j.find("parent").get("link") != n or "leader" in j.get("name"):
                continue
            child = j.find("child").get("link")
            c = el(body, "body", name=child, **origin(j))
            if j.get("type") != "fixed" and not child.startswith("head_"):
                lim = j.find("limit")
                el(c, "inertial", pos="0 0 0", mass=1, diaginertia=".01 .01 .01")
                el(
                    c,
                    "joint",
                    name=j.get("name"),
                    axis=j.find("axis").get("xyz"),
                    type="slide" if j.get("type") == "prismatic" else "hinge",
                    range=lim.get("lower") + " " + lim.get("upper"),
                )
                m = j.find("mimic")
                if m is not None:
                    el(
                        eq,
                        "joint",
                        joint1=j.get("name"),
                        joint2=m.get("joint"),
                        polycoef=m.get("offset") + " " + m.get("multiplier") + " 0 0 0",
                    )
            build(c)

    build(b)
    ct = el(root, "contact")
    for a in ["base_link", "waist_base_link"]:
        el(ct, "exclude", body1=a, body2="waist_pitch_lower_link")
    # The flange, linkage pins, integral camera housings and bearings are mated parts.
    for side in sides:
        links = [
            b.get("name")
            for b in world.iter("body")
            if b.get("name").startswith(side + "_gripper")
            and "width" not in b.get("name")
        ]
        for a, b in itertools.combinations(links, 2):
            if "finger_link" in a and "finger_link" in b:
                continue
            el(ct, "exclude", body1=a, body2=b)
        for a, b in [
            ("arm_forearm_roll", "arm_wrist_yaw"),
            ("arm_wrist_pitch", "arm_wrist_yaw"),
            ("arm_wrist_pitch", "wrist_camera"),
            ("arm_wrist_yaw", "wrist_camera"),
            ("wrist_camera", "gripper_base"),
        ]:
            el(
                ct,
                "exclude",
                body1=side + "_" + a + "_link",
                body2=side + "_" + b + "_link",
            )


def scene(k="a", station=None, pretty=False, stocked=None, initial=0, robotonly=False):
    station = CFG["station"] if station is None else station
    root = E.Element("mujoco", model="K15 reel transfer / kinematics")
    el(
        root,
        "compiler",
        angle="radian",
        autolimits="true",
        fusestatic="false",
        inertiafromgeom="false",
        discardvisual="false",
    )
    el(root, "option", gravity="0 0 0", timestep=0.005)
    v = el(root, "visual")
    el(v, "global", offwidth=1600, offheight=1100)
    el(v, "map", znear=0.008, zfar=18)
    el(v, "quality", shadowsize=2048)
    el(
        v,
        "headlight",
        ambient=".48 .48 .48",
        diffuse=".51 .51 .51",
        specular=".12 .12 .12",
    )
    asset = el(root, "asset")
    world = el(root, "worldbody")
    robot(world, asset, root, station, pretty)
    if robotonly:
        return root

    def geom(name, p, size, col="steel", typ="box", solid=True, **kw):
        if name in ("cart", "pedestal"):
            kw["quat"] = quat(rot(2, np.deg2rad(S.get("yaw", 0))))
        colors = dict(
            steel=".72 .78 .83 1",
            edge=".30 .39 .45 1",
            white=".88 .91 .94 1",
            black=".08 .13 .17 1",
            green=".08 .51 .44 1",
            teal=".13 .65 .67 1",
            orange=".97 .49 .11 1",
            gray=".45 .52 .58 1",
        )
        el(
            world,
            "geom",
            name=name,
            type=typ,
            pos=p,
            size=np.array(size) / (2 if typ == "box" else 1),
            rgba=colors.get(col, col),
            contype=2 if solid else 0,
            conaffinity=5 if solid else 0,
            **kw,
        )

    geom(
        "ground",
        [0, 0, -0.025],
        [6, 6, 0.05],
        ".33 .40 .46 1" if not pretty else "0 0 0 0",
    )
    if pretty:
        el(
            asset,
            "texture",
            type="2d",
            name="grid",
            builtin="checker",
            width=512,
            height=512,
            rgb1=".19 .26 .32",
            rgb2=".205 .275 .335",
            mark="edge",
            markrgb=".25 .33 .39",
        )
        el(
            asset,
            "material",
            name="floor",
            texture="grid",
            texrepeat="1 1",
            texuniform="true",
            reflectance="0",
            specular="0",
        )
        el(
            world,
            "geom",
            type="plane",
            material="floor",
            size=[0, 0, 0.1],
            contype=0,
            conaffinity=0,
        )
        el(
            asset,
            "texture",
            type="skybox",
            builtin="gradient",
            rgb1=".16 .26 .32",
            rgb2=".40 .5 .55",
            width=512,
            height=512,
        )
    w, d, h, H = A["drawing"]
    for t in [-1, 1]:
        geom(
            f"side{t}",
            [t * 0.544, 0.2, (h + 0.03) / 2],
            [0.037, 0.4, h - 0.03],
            "white",
        )
        geom(f"panel{t}", [t * 0.571, 0.2, 1.46], [0.018, 0.29, 0.19], "edge")
        geom(
            f"light{t}", [t * 0.544, 0.035, (H + h) / 2], [0.025, 0.028, H - h], "edge"
        )
        for y in [0.035, 0.365]:
            geom(
                f"foot{t}_{y}",
                [t * 0.544, y, 0.015],
                [0.026, 0.015],
                "black",
                "cylinder",
            )
        if pretty:
            geom(
                f"screen{t}",
                [t * 0.581, 0.2, 1.46],
                [0.003, 0.25, 0.154],
                "black",
                solid=False,
            )
            for a, col in enumerate(["green", "orange", "teal"]):
                geom(
                    f"led{t}_{a}",
                    [t * 0.544, -0.002, H - 0.04 - a * 0.05],
                    [0.044, 0.046, 0.04],
                    col,
                )
    for l, xx in slots():
        z = A["supports"][l - 1]
        ph = A["sheet"]
        pitch = xx[1] - xx[0]
        di = A["divider"]
        dh = A["divider_height"]
        geom(f"shelf{l}", [0, d / 2, z - ph / 2], [1.056, d, ph], "edge")
        if pretty:
            geom(
                f"rail{l}",
                [0, -0.001, z - 0.023],
                [1.054, 0.003, 0.044],
                "white",
                solid=False,
            )
            for i, x in enumerate(xx):
                geom(
                    f"id{l}_{i}",
                    [x, -0.003, z - 0.019],
                    [0.009, 0.002, 0.012],
                    "black",
                    solid=False,
                )
        spans = (
            [(A["divider_inset"], d - A["divider_inset"])]
            if l not in [2, 3, 4]
            else [(A["divider_inset"], 0.19), (0.21, d - A["divider_inset"])]
        )
        for i, x in enumerate(np.r_[xx, xx[-1] + pitch] - pitch / 2):
            for j, (y0, y1) in enumerate(spans):
                name = f"wire_{l}_{i}_{j}_"
                for n, y in enumerate([y0, y1]):
                    geom(name + str(n), [x, y, z + dh / 2], [di, di, dh], "steel")
                geom(
                    name + "top",
                    [x, (y0 + y1) / 2, z + dh - di / 2],
                    [di, y1 - y0, di],
                    "gray",
                )
    sx, sy, sz = S["size"]
    cx, cy, _ = post(2)
    geom("cart", [cx, cy, sz - 0.032], [sx, sy, 0.064], "white")
    geom(
        "pedestal",
        [cx, cy, (sz - 0.064) / 2],
        [sx - 0.045, sy - 0.04, sz - 0.064],
        "edge",
    )
    for p in range(5):
        x, y, z = post(p)
        name = "spring" + str(p)
        geom(
            name + "coil",
            [x, y, (z + sz - 0.01) / 2],
            [0.011, (z - sz - 0.01) / 2],
            "gray",
            "cylinder",
        )
        geom(
            name + "plate",
            [x, y, z - 0.005],
            [S["plate_r"], 0.005],
            "green",
            "cylinder",
        )
        geom(
            name + "pin",
            [x, y, z + S["pin_exposed"] / 2],
            [S["pin_r"], S["pin_exposed"] / 2],
            "steel",
            "cylinder",
        )
        if pretty:
            for j, zj in enumerate(np.arange(sz + 0.012, z - 0.016, 0.018)):
                geom(
                    name + "rib" + str(j),
                    [x, y, zj],
                    [0.012, 0.002],
                    "steel",
                    "cylinder",
                    False,
                )
    if pretty:
        el(
            world,
            "light",
            pos=[0.5, -1, 4],
            dir=[-0.15, 0.1, -1],
            diffuse=[0.40, 0.40, 0.40],
            castshadow="true",
        )
        for a in REEL:
            el(
                asset,
                "mesh",
                name="cad" + a,
                file="assets/" + a + "_stock.stl",
                scale=[0.001] * 3,
                maxhullvert=140,
                inertia="shell",
            )
    for n, a, p, R in allstock():
        if stocked is not None and n not in stocked:
            continue
        r, t = REEL[a][:2]
        on = True
        geom(
            n,
            p,
            [r, t / 2],
            ".32 .46 .53 1" if on and not pretty else "0 0 0 0",
            "cylinder",
            on,
            quat=quat(R),
        )
        if pretty and on:
            el(
                world,
                "geom",
                type="mesh",
                mesh="cad" + a,
                rgba=".76 .81 .85 1" if a in "ac" else ".22 .29 .36 1",
                pos=p,
                quat=quat(R),
                contype=0,
                conaffinity=0,
            )
    r, t, hole, _ = REEL[k]
    b = el(world, "body", name="payload", pos=start(k, initial))
    el(b, "freejoint", name="reel_pose")
    el(b, "inertial", pos=[0, 0, 0], mass=0.2, diaginertia=[0.001] * 3)
    if pretty:
        el(
            asset,
            "mesh",
            name="targetCAD",
            file="assets/" + k + "_mm.stl",
            scale=[0.001] * 3,
            maxhullvert=240,
            inertia="shell",
        )
        el(
            b,
            "geom",
            type="mesh",
            mesh="targetCAD",
            rgba=".98 .42 .045 1",
            contype=0,
            conaffinity=0,
        )
    # Eight convex sectors: inscribed outer boundary (256 samples), open bore.
    layers = [("rim", r, CFG["rim"][k])]
    if t > CFG["rim"][k]:
        layers.append(("hub", 0.033, t))
    for region, r, t in layers:
        for j in range(8):
            points = []
            for z in [-t / 2, t / 2]:
                for a in np.linspace(-np.pi / 8, np.pi / 8, 33):
                    points.append([r * np.cos(a), r * np.sin(a), z])
                for s in [-1, 1]:
                    points.append([hole, s * hole * np.tan(np.pi / 8), z])
            if j == 0:
                el(asset, "mesh", name=region, vertex=np.array(points))
            el(
                b,
                "geom",
                name="disc" + region + str(j),
                type="mesh",
                mesh=region,
                quat=quat(rot(2, j * np.pi / 4)),
                contype=4,
                conaffinity=3,
                rgba="0 0 0 0" if pretty else "1 .5 .1 1",
                group=3,
            )
    return root


def compile_scene(*args, **kwargs):
    return mj.MjModel.from_xml_string(
        E.tostring(scene(*args, **kwargs), encoding="unicode")
    )
