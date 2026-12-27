"""Build local visualization resources from a licensed model and local results."""

from reach_export import *
from geometry import INITIAL
from pathlib import Path
import shutil, struct

win = Path(".")
web = Path("web")


def ring(path, radius, halfwidth, bore):
    # Original geometric proxy in mm, unrelated to any CAD triangle data.
    faces = []

    def edge(a):
        x, y = np.cos(a), np.sin(a)
        return [
            (r * x, r * y, z)
            for r, z in [
                (radius, -halfwidth),
                (radius, halfwidth),
                (bore, halfwidth),
                (bore, -halfwidth),
            ]
        ]

    for j in range(96):
        a, b = [edge(k * np.pi / 48) for k in (j, j + 1)]
        for i in range(4):
            k = (i + 1) % 4
            faces.extend([(a[i], b[i], b[k]), (a[i], b[k], a[k])])
    with path.open("wb") as f:
        f.write(struct.pack("<80sI", b"Parametric reel proxy", len(faces)))
        for a, b, c in faces:
            normal = np.cross(np.subtract(b, a), np.subtract(c, a))
            normal /= np.linalg.norm(normal)
            f.write(struct.pack("<12fH", *normal, *a, *b, *c, 0))


def setup():
    configure(INITIAL)
    root = scene("a", pretty=True, stocked=None)
    world = root.find("worldbody")
    # All visible stock comes from the four CAD meshes. Collision envelopes are used in the planner.
    prev = None
    for g in list(world.findall("geom")):
        if g.get("name", "").startswith(("feed_", "stock_")):
            prev = g.get("name")
            world.remove(g)
        elif prev:
            g.set("name", prev)
            g.set("rgba", "0 0 0 0")
            prev = None
    b = world.find("body[@name='payload']")
    for g in list(b.findall("geom")):
        b.remove(g)
    for k in REEL:
        el(
            b,
            "geom",
            name="moving_" + k,
            type="mesh",
            mesh="cad" + k,
            contype=0,
            conaffinity=0,
            rgba="1 .43 .035 " + ("1" if k == "a" else "0"),
        )
    for mesh in list(root.find("asset").findall("mesh")):
        if mesh.get("name") in ["targetCAD", "rim", "hub"]:
            root.find("asset").remove(mesh)
            continue
    for tag in feed("ac", 0):
        world.find(f"geom[@name='{tag}']").set("rgba", ".52 .66 .72 1")
    for l, xx in slots():
        for i, x in enumerate(xx):
            el(
                world,
                "geom",
                name=f"slot_{l}_{i}",
                type="box",
                size=[(xx[1] - xx[0]) * 0.43, 0.004, 0.011],
                pos=[x, -0.01, A["supports"][l - 1] - 0.023],
                contype=0,
                conaffinity=0,
                rgba=".12 .39 .43 1",
            )
    q = ref.copy()
    q[L] = idle(0)
    q[R] = idle(1)
    root.find("option").set("gravity", "0 0 0")
    el(
        el(root, "keyframe"),
        "key",
        name="standby",
        qpos=np.r_[q, start("a", 0), 1, 0, 0, 0],
    )
    E.indent(root)
    E.ElementTree(root).write(win / "scene.xml", encoding="utf-8")
    m = mj.MjModel.from_xml_path(str(win / "scene.xml"))
    assert (
        m.nq == 39
        and np.max(abs(m.jnt_pos[:32])) < 1e-10
        and np.allclose(m.qpos0[:32], 0)
    )
    bodies = []
    geom = []
    meshdata = {}
    for j in range(m.nbody):
        a = m.body(j)
        h = int(m.body_jntadr[j])
        bodies.append(
            [
                a.name,
                int(m.body_parentid[j]),
                v(a.pos),
                xyzw(a.quat),
                h,
                int(m.jnt_type[h]) if h >= 0 else 0,
                v(m.jnt_axis[h]) if h >= 0 else [0] * 3,
            ]
        )
    for j in range(m.ngeom):
        g = m.geom(j)
        name = g.name
        if not (name.startswith(("stock_", "feed_", "moving_")) or g.rgba[3] > 0.01):
            continue
        typ = int(m.geom_type[j])
        mid = int(m.geom_dataid[j])
        if typ == int(mj.mjtGeom.mjGEOM_PLANE):
            continue
        if typ == int(mj.mjtGeom.mjGEOM_MESH) and mid not in meshdata:
            a, b = m.mesh_vertadr[mid], m.mesh_faceadr[mid]
            vert = m.mesh_vert[a : a + m.mesh_vertnum[mid]]
            face = m.mesh_face[b : b + m.mesh_facenum[mid]]
            meshdata[mid] = [blob(vert, "<f4"), blob(face, "<u4")]
        geom.append(
            [
                name,
                int(m.geom_bodyid[j]),
                typ,
                mid,
                v(g.pos),
                xyzw(g.quat),
                v(g.size),
                v(g.rgba[:3]),
            ]
        )
    (web / "scene.js").write_text(
        "window.SCENE=" + compact(dict(b=bodies, g=geom, m=meshdata)) + ";\n"
    )
    print(len(bodies), len(geom), len(meshdata), m.ngeom, flush=True)


def publish_local():
    meta = json.loads(Path("../results/selection.json").read_text())
    result = []
    for name in ["initial", meta["w"]]:
        path = Path("trials") / name / "result.gz"
        if not path.is_file():
            return False
        with gzip.open(path, "rt", encoding="utf8") as f:
            db = json.load(f)
        if (
            db["pose"] != meta["results"][name]["pose"]
            or len({r["id"] for r in db["rows"]}) != 4400
        ):
            raise ValueError(f"Expected 4400 tasks at the paired layout in {path}")
        result.append(db)
    db, best = result
    m = mj.MjModel.from_xml_path("scene.xml")
    db.update(
        standby=m.key_qpos[0, :32].tolist(),
        station=CFG["station"],
        xx={k: v(x) for k, x in slots()},
        levels=A["supports"],
        offset={k: float(REEL[k][0] + grasp(k)[1] - 0.012) for k in REEL},
        posts={k: [v(start(k, p)) for p in range(5)] for k in REEL},
    )
    for obj, js, gz, var in [
        (db, "data.js", "data.json.gz", "DB"),
        (best, "best.js", "best.gz", "BEST"),
    ]:
        content = compact(obj)
        (web / js).write_text("window." + var + "=" + content + ";\n", encoding="utf8")
        with gzip.open(gz, "wt", encoding="utf8") as f:
            f.write(content)
    shutil.copyfile("../results/tasks.csv", web / "comparison.csv")
    shutil.copyfile("../results/report.html", web / "report.html")
    return True


if __name__ == "__main__":
    Path("assets").mkdir(exist_ok=True)
    for key, (r, t, h, _) in REEL.items():
        file = Path("assets") / (key + "_stock.stl")
        if not file.exists():
            ring(file, r * 1000, t * 500, h * 1000)
    setup()
    print(
        "Local playback ready"
        if publish_local()
        else "Scene ready. Run the two full trials then repeat this command."
    )
