"""Standalone five-reel player. MuJoCo FK drives the carried reel throughout each grasp."""

from pathlib import Path
import os, json, gzip, time, sys
import glfw, numpy as np, mujoco as mj
from PIL import Image, ImageDraw, ImageFont
from functools import lru_cache

os.chdir(Path(__file__).resolve().parent)
PH = dict(
    approach="接近料盘",
    close_R="右爪夹持",
    lift="提离中心销",
    carry_R="右臂转运",
    receive="左臂接盘",
    release="右臂松开",
    flip_L="左臂翻转",
    insert="插入库位",
    seat="落座",
    open_L="左爪松开",
    retreat="撤手",
    place="入库姿态",
    pick="右臂抓取",
    join="路径衔接",
)
SIZE = {"a": "7A", "b": "7B", "c": "13", "d": "15"}
INK = "#153448"
TEXT = "#577183"
GREEN = "#007b70"
ORANGE = "#ac4a21"


NAMES = ["角盘", "角盘", "中央", "角盘", "角盘"]
DISKS = dict(a="普通 7 寸", b="双窗 7 寸", c="13 寸", d="15 寸")
LAYOUTS = ["ac", "ad", "bc", "bd"]


def format_layout(u):
    return f"中央 {DISKS[u[1]]}  /  四角 {DISKS[u[0]]}"


def frame(db, r):
    if not r["ok"]:
        return [], 0.0
    clips = db["clips"][r["head"]] + db["clips"][r["tail"]]
    t = 0.0
    out = []
    for name, holder, anchor, pts, dt in clips:
        for x, y, s in zip(pts, pts[1:], dt):
            out.append((t, t + s, np.array(x), np.array(y), holder, anchor, name))
            t += s
        out.append(
            (t, t + 0.09, np.array(pts[-1]), np.array(pts[-1]), holder, anchor, name)
        )
        t += 0.09
    return out, t


from jobs import Runner
from geometry import INITIAL, rotate, posts, invalid, nearest, forecast
from collections import Counter


def yaw(a):
    b = np.deg2rad(a) / 2
    return np.array([np.cos(b), 0, 0, np.sin(b)])


class Player:
    def __init__(self):
        self.db = json.load(gzip.open("data.json.gz", "rt", encoding="utf8"))
        self.m = m = mj.MjModel.from_xml_path("scene.xml")
        self.d = mj.MjData(m)
        self.grip = [m.body(s + "_gripper_base_link").id for s in ("left", "right")]
        self.tags = {
            m.geom(j).name: j
            for j in range(m.ngeom)
            if m.geom(j).name.startswith(("feed_", "stock_", "moving_", "slot_"))
        }
        self.by = {}
        for r in self.db["rows"]:
            self.by.setdefault((r["mode"], r["layout"], r["post"]), {})[
                r["layer"], r["slot"]
            ] = r
        self.mode = "empty"
        self.layout = "ac"
        self.post = 1
        self.speed = 1.0
        self.running = False
        self.menu = None
        self.groups = self.by
        self.runner = Runner()
        self.key = None
        self.scope = "post"
        self.cache = {}
        self.rev = 0
        self.edit = -1
        self.fixed = {
            j: (m.geom_pos[j].copy(), m.geom_quat[j].copy())
            for j in range(m.ngeom)
            if m.geom(j).name.startswith(("spring", "pedestal", "cart", "feed_"))
        }

        def archive(db):
            return ({r["id"]: r for r in db["rows"]}, db["clips"])

        self.initial = archive(self.db)
        with gzip.open("best.gz", "rt") as f:
            db = json.load(f)
        self.winner = archive(db)
        self.best = db["pose"]
        self.r = dict(layer=3, slot=25)
        self.apply(INITIAL)

    def apply(self, t):
        self.cancel()
        self.t6 = list(t)
        self.warning = invalid(t)
        self.near = nearest(t)
        x, y, a, c, d, b = t
        self.gap = round(c - 580 - 300 * sum(map(abs, rotate(b, 1, 0))))
        self.running = False
        m = self.m
        m.body("base_link").pos[:2] = [x / 1000, y / 1000]
        m.body("base_link").quat[:] = yaw(a)
        quat = yaw(b)
        for j, (pos, q) in self.fixed.items():
            dx, dy = rotate(b, pos[0] - 1.18, pos[1] - 0.30)
            m.geom_pos[j, :2] = [c / 1000 + dx, d / 1000 + dy]
            m.geom_sameframe[j] = mj.mjtSameFrame.mjSAMEFRAME_NONE
            mj.mju_mulQuat(m.geom_quat[j], quat, q)
        self.active = self.cache.get(
            tuple(t),
            self.initial
            if t == INITIAL
            else self.winner
            if t == self.best
            else ({}, {}),
        )
        self.db["clips"] = self.active[1]
        self.msg = (
            "已载入 4,400 条精确结果"
            if len(self.active[0]) == 4400
            else "预估仅检查距离、朝向、邻槽"
        )
        self.refresh()

    def refresh(self):
        self.rev += 1
        self.by = {}
        pts = posts(self.t6)
        for p in range(1, 6):
            k = self.layout[int(p == 3)]
            vals = {}
            for ix, r in self.groups[self.mode, self.layout, p].items():
                row = self.active[0].get(r["id"])
                if not row:
                    row = dict(
                        r,
                        ok=0,
                        head="",
                        tail="",
                        pending=True,
                        pred=not self.warning and forecast(self.t6, r, self.db),
                        phase="布局冲突" if self.warning else "快速预估",
                        obj1="尚未精确验证",
                        obj2="",
                    )
                vals[ix] = row
            self.by[self.mode, self.layout, p] = vals
        self.choose(self.r["layer"], self.r["slot"])

    def cancel(self):
        if self.key:
            self.runner.cancel(self.key)
            self.key = None
            self.msg = "已取消，之前的结果保留"

    def start_job(self):
        if self.key or self.warning:
            return
        self.running = False
        try:
            self.key = self.runner.start(
                dict(
                    t=self.t6,
                    scope=self.scope,
                    u=self.layout,
                    p=self.post,
                    mode=self.mode,
                    l=self.r["layer"],
                    i=self.r["slot"],
                )
            )
            self.jobname = (
                "全部"
                if self.scope == "all"
                else self.layout
                + " P"
                + str(self.post)
                + (" 空" if self.mode == "empty" else " 随机")
                + (
                    f" {self.r['layer']}-{self.r['slot']}"
                    if self.scope == "one"
                    else ""
                )
            )
            self.msg = "求解器启动中"
        except Exception as ex:
            self.msg = "无法启动 " + str(ex)[:40]

    def poll(self):
        if not self.key:
            return
        try:
            s = self.runner.status(self.key)
            self.msg = f"{self.jobname}  {s['step']}   {s['done']}/{s['total']}  通过 {s['passed']}"
            if s.get("error"):
                raise ValueError(s["error"])
            if not s.get("ready"):
                return
            db = json.loads(gzip.decompress(self.runner.result(self.key)))
            self.key = None
            if db["pose"] != self.t6:
                return
            a, b = self.active
            self.active = (
                {**a, **{r["id"]: r for r in db["rows"]}},
                {**b, **db["clips"]},
            )
            self.cache[tuple(self.t6)] = self.active
            if len(self.cache) > 6:
                del self.cache[next(iter(self.cache))]
            self.db["clips"] = self.active[1]
            causes = Counter(
                PH.get(r["phase"], r["phase"]) for r in db["rows"] if not r["ok"]
            )
            if causes:
                self.msg += "   " + "、".join(
                    f"{k} {v}" for k, v in causes.most_common(2)
                )
            self.refresh()
        except Exception as ex:
            self.cancel()
            self.msg = "验证中止 " + str(ex)[:48]

    def editbar(self, W, H):
        im = Image.new("RGB", (1440, 120), "#eaf1f3")
        d = ImageDraw.Draw(im)

        def button(x, y, w, label, key, on=False):
            d.rounded_rectangle((x, y, x + w, y + 39), 7, fill=GREEN if on else "white")
            d.text(
                (x + w / 2, y + 19),
                label,
                font=font(17, True),
                fill="white" if on else INK,
                anchor="mm",
            )
            self.buttons.append(("bar", x, y, x + w, y + 39, key))

        def text(x, y, s, color=INK):
            d.text((x, y), s, font=font(17, False), fill=color, anchor="lm")

        button(18, 13, 104, "视角", "camera", self.edit < 0)
        button(130, 13, 116, "拖动 K15", "robot", self.edit == 0)
        button(254, 13, 126, "拖动弹簧架", "cart", self.edit == 3)
        x, y, a, c, f, b = self.t6
        text(
            400,
            32,
            f"K15  ({x}, {y})  {a}°     弹簧架  ({c}, {f})  {b}°     横向净距 {self.gap} mm     最近 P{self.near}",
        )
        button(1110, 13, 150, "恢复初始布局", "init")
        button(1270, 13, 152, "一键推荐布局", "best", True)
        for j, (code, label) in enumerate(
            [("one", "单槽"), ("post", "当前盘"), ("all", "全部")]
        ):
            button(
                18 + j * 96,
                66,
                89,
                label,
                "postScope" if code == "post" else code,
                code == self.scope,
            )
        button(
            309,
            66,
            129,
            "取消计算" if self.key else "精确验证",
            "solve",
            not self.warning,
        )
        text(454, 86, self.warning or self.msg, ORANGE if self.warning else GREEN)
        text(
            1065,
            86,
            "编辑时左拖平移 · 右拖旋转 · 方向键微调"
            if self.edit >= 0
            else "切换拖动对象后，在三维区按住鼠标移动",
            TEXT,
        )
        return np.ascontiguousarray(
            np.asarray(im.resize((W, H), Image.Resampling.BILINEAR))[::-1]
        )

    def onplane(self, w, a, b, z):
        W, H = glfw.get_window_size(w)
        fwd = np.mean([v.forward for v in self.sc.camera], axis=0)
        up = np.mean([v.up for v in self.sc.camera], axis=0)
        eye = np.mean([v.pos for v in self.sc.camera], axis=0)
        half = H * 310 / 1020
        scale = np.tan(np.deg2rad(self.m.vis.global_.fovy / 2)) / half
        ray = fwd + scale * (
            (a - W * 520 / 1440) * np.cross(fwd, up) + (H * 430 / 1020 - b) * up
        )
        if abs(ray[2]) < 0.05:
            return None
        return (eye + ray * ((z - eye[2]) / ray[2]))[:2] * 1000

    def name(self, p):
        return f"P{p} {NAMES[p - 1]}  ·  {DISKS[self.layout[int(p == 3)]]}"

    def label(self, p):
        rows = self.by[self.mode, self.layout, p]
        unknown = all(v.get("pending") for v in rows.values())
        label = "估 " if unknown else "过 "
        count = sum(v.get("pred", False) if unknown else v["ok"] for v in rows.values())
        return f"{self.name(p)}  {'最近' if p == self.near else ''}   {label}{count} / {len(rows)}"

    def choose(self, l, i):
        self.menu = None
        self.current = self.by[self.mode, self.layout, self.post]
        r = self.current.get((l, i))
        if r is None:
            r = next(
                (v for v in self.current.values() if v["ok"]),
                next(iter(self.current.values())),
            )
            l, i = r["layer"], r["slot"]
        self.r = r
        self.passed = sum(v["ok"] for v in self.current.values())
        self.t = 0.0
        self.running = False
        stock = set(r["stock"])
        self.path, self.duration = frame(self.db, r)
        for name, j in self.tags.items():
            if name.startswith("slot_"):
                _, a, b = name.split("_")
                sel = (int(a), int(b) + 1) == (l, i)
                candidate = self.current.get((int(a), int(b) + 1))
                c = (
                    [1, 0.42, 0.02, 1]
                    if sel
                    else [0.69, 0.74, 0.78, 1]
                    if candidate is None or self.warning
                    else (
                        [0.95, 0.83, 0.52, 1]
                        if candidate["pred"]
                        else [0.75, 0.83, 0.9, 1]
                    )
                    if candidate.get("pending")
                    else [0.13, 0.6, 0.53, 1]
                    if candidate["ok"]
                    else [0.78, 0.34, 0.29, 1]
                )
            elif name in stock:
                c = (
                    [0.48, 0.61, 0.70, 1]
                    if name.split("_")[1] in "ac"
                    else [0.24, 0.33, 0.40, 1]
                )
            elif name == "moving_" + r["model"]:
                c = [1, 0.38, 0.02, 1]
            else:
                c = [0, 0, 0, 0]
            self.m.geom_rgba[j] = c
        self.seek(0)

    def seek(self, t):
        self.t = float(np.clip(t, 0, self.duration))
        d = self.d
        m = self.m
        k = self.r["model"]
        if not self.path:
            d.qpos[:32] = self.db["standby"]
            d.qpos[32:35] = self.db["posts"][k][self.r["post"] - 1]
            d.qpos[32:34] = np.array(posts(self.t6)[self.post - 1]) / 1000
            d.qpos[35:] = yaw(self.t6[5])
            self.phase = self.r["phase"]
        else:
            u, v, a, b, h, A, self.phase = next(x for x in self.path if x[1] >= self.t)
            d.qpos[:32] = a + (b - a) * ((self.t - u) / (v - u))
            if h < 0:
                p, R = A
            else:
                mj.mj_kinematics(m, d)
                j = self.grip[h]
                g = d.xmat[j].reshape(3, 3)
                p = d.xpos[j] + self.db["offset"][k] * g[:, 2]
                R = g @ np.array(A).T
            d.qpos[32:35] = p
            mj.mju_mat2Quat(d.qpos[35:], np.ascontiguousarray(R).ravel())
        mj.mj_forward(m, d)

    def toggle(self):
        if not self.path:
            return
        if self.t >= self.duration:
            self.seek(0)
        self.running = not self.running

    def home(self):
        self.cam = mj.MjvCamera()
        mj.mjv_defaultCamera(self.cam)
        self.cam.lookat[:] = [0.44, -0.12, 1.03]
        self.cam.distance = 3.7
        self.cam.azimuth = 126
        self.cam.elevation = -22

    def change(self, action):
        r = self.r
        l, i = r["layer"], r["slot"]
        if isinstance(action, tuple):
            if action[0] in ("layout", "post"):
                setattr(self, action[0], action[1])
                self.refresh()
            elif action in self.current:
                self.choose(*action)
        elif action in ("layout", "post"):
            self.menu = None if self.menu == action else action
            self.running = False
        elif action in ("empty", "random"):
            self.mode = action
            self.refresh()
        elif action in ("camera", "robot", "cart"):
            self.edit = {"camera": -1, "robot": 0, "cart": 3}[action]
            self.running = False
        elif action in ("best", "init"):
            self.apply(self.best if action == "best" else INITIAL)
            self.home()
        elif action in ("one", "postScope", "all"):
            self.scope = "post" if action == "postScope" else action
        elif action == "solve":
            if self.key:
                self.cancel()
            else:
                self.start_job()
        elif action == "speed":
            self.speed = {1.0: 0.5, 0.5: 0.25, 0.25: 2.0, 2.0: 1.0}[self.speed]
        elif action == "home":
            self.home()
        elif action == "play":
            self.toggle()
        elif action == "start":
            self.running = False
            self.seek(0)

    def panel(self, kind, W, H):
        # Draw in logical coordinates, then scale to the framebuffer.
        w, h = (400, 620) if kind == "side" else (1440, 280)
        im = Image.new("RGB", (w, h), "#f4f7f9")
        d = ImageDraw.Draw(im)

        def txt(x, y, t, size=18, col=INK, anc="lm", bold=False):
            d.text((x, y), t, font=font(size, bold), fill=col, anchor=anc)

        def btn(x, y, w, h, label, act, on=False):
            d.rounded_rectangle(
                (x, y, x + w, y + h), 8, fill=GREEN if on else "#e0e9ed"
            )
            txt(x + w / 2, y + h / 2, label, 18, "white" if on else INK, "mm", True)
            self.buttons.append((kind, x, y, x + w, y + h, act))

        r = self.r
        if kind == "side":
            d.rectangle((0, 0, 400, 76), fill=INK)
            txt(24, 26, "K15   /   料盘搬运", 24, "white", bold=True)
            txt(24, 56, "MUJOCO     ·     五盘满载     /     轮足固定", 15, "#aadbd6")
            btn(22, 94, 170, 41, "大架空架", "empty", self.mode == "empty")
            btn(204, 94, 172, 41, "随机占用", "random", self.mode == "random")
            txt(24, 172, f"第 {r['layer']} 层    {r['slot']:02d} 号槽", 26, bold=True)
            txt(
                375,
                172,
                "布局无效"
                if self.warning
                else ("预估可达" if r.get("pred") else "预估困难")
                if r.get("pending")
                else "通过"
                if r["ok"]
                else "未通过",
                21,
                GREEN if r["ok"] else ORANGE,
                "rm",
                True,
            )

            def dropdown(y, label, act):
                d.rounded_rectangle(
                    (24, y, 376, y + 38),
                    7,
                    fill="white",
                    outline=GREEN if self.menu == act else "#b7c9d3",
                )
                txt(36, y + 19, label, 17)
                d.polygon([(347, y + 16), (361, y + 16), (354, y + 24)], fill=GREEN)
                self.buttons.append((kind, 24, y, 376, y + 38, act))

            dropdown(200, format_layout(self.layout), "layout")
            dropdown(247, self.label(self.post), "post")
            txt(24, 303, r["id"], 15, TEXT)
            txt(
                375,
                303,
                "待验证" if r.get("pending") else "精确验证",
                15,
                TEXT,
                "rm",
            )
            d.line((24, 322, 376, 322), fill="#c5d1d9")
            txt(24, 354, PH.get(self.phase, self.phase), 22, bold=True)
            if self.path:
                txt(375, 354, f"{self.t:.2f} / {self.duration:.2f} s", 16, TEXT, "rm")
                d.rounded_rectangle((28, 392, 372, 400), 4, fill="#c5d1d9")
                x = 28 + 344 * self.t / self.duration
                d.rectangle((28, 392, x, 400), fill=GREEN)
                d.ellipse((x - 9, 387, x + 9, 405), fill=GREEN)
                self.buttons.append((kind, 18, 370, 384, 420, "seek"))
                btn(24, 432, 124, 42, "暂停" if self.running else "播放", "play", True)
                btn(160, 432, 96, 42, "回起点", "start")
                btn(268, 432, 108, 42, f"{self.speed:g} ×", "speed")
                txt(24, 508, f"腰部四轴总行程  {float(r['travel_deg']):.1f}°", 16, TEXT)
            else:
                txt(24, 386, "无完整轨迹，显示供料初态", 17, ORANGE)
                problem = (
                    "未找到限幅内的逆解"
                    if r["obj1"] == "IK"
                    else " / ".join([r["obj1"], r["obj2"]])
                )
                for j in range(3):
                    txt(24, 418 + 24 * j, problem[j * 35 : (j + 1) * 35], 15, TEXT)
            btn(24, 557, 118, 39, "视角复位", "home")
            txt(159, 578, "左键旋转 · 右键平移 · 滚轮缩放", 14, TEXT)
            if self.menu:
                top = 239 if self.menu == "layout" else 286
                opts = LAYOUTS if self.menu == "layout" else range(1, 6)
                self.buttons = [
                    b
                    for b in self.buttons
                    if b[-1] in ("layout", "post", "empty", "random")
                ]
                d.rounded_rectangle(
                    (21, top, 379, top + 44 * len(opts) + 8),
                    9,
                    fill="white",
                    outline="#aac7cd",
                    width=2,
                )
                for j, key in enumerate(opts):
                    label = (
                        format_layout(key) if self.menu == "layout" else self.label(key)
                    )
                    btn(
                        26,
                        top + 4 + 44 * j,
                        348,
                        41,
                        label,
                        (self.menu, key),
                        getattr(self, self.menu) == key,
                    )
        else:
            txt(32, 31, self.name(self.post), 21, bold=True)
            pending = sum(bool(a.get("pending")) for a in self.current.values())
            est = sum(bool(a.get("pred")) for a in self.current.values())
            txt(
                295,
                31,
                "绿 通过   红 未通过   黄 预估可达   蓝 预估困难   灰 不适用   橙框 选中",
                17,
                TEXT,
            )
            txt(
                1402,
                31,
                "布局无效"
                if self.warning
                else f"通过 {self.passed} / {len(self.current)}    待验 {pending}   其中预估可达 {est}"
                if pending
                else f"已验证通过 {self.passed} / {len(self.current)}     {self.passed / len(self.current):.1%}",
                20,
                GREEN,
                "rm",
                True,
            )
            for l, n in enumerate([23, 42, 42, 42, 23, 23], 1):
                y = 48 + 36 * (l - 1)
                txt(
                    32,
                    y + 16,
                    f"{l} 层   " + ["13/15", "7", "7", "7", "13", "15"][l - 1] + " 寸",
                    16,
                )
                for i in range(1, n + 1):
                    item = self.current.get((l, i))
                    rate = item["ok"] if item else 0
                    x = 164 + (i - 1) * 1248 / n
                    end = x + 1248 / n - 3
                    color = (
                        "#e0e7eb"
                        if item is None or self.warning
                        else ("#f4d685" if item.get("pred") else "#c0d4e7")
                        if item.get("pending")
                        else "#146e68"
                        if rate
                        else "#f5c8be"
                    )
                    d.rounded_rectangle(
                        (x, y, end, y + 30),
                        4,
                        fill=color,
                        outline="#ff831c"
                        if (l, i) == (r["layer"], r["slot"])
                        else color,
                        width=3,
                    )
                    txt(
                        (x + end) / 2,
                        y + 15,
                        str(i),
                        15,
                        "white" if rate else "#788a94" if item is None else "#713326",
                        "mm",
                    )
                    if item:
                        self.buttons.append((kind, x, y, end, y + 30, (l, i)))
        return np.ascontiguousarray(
            np.asarray(im.resize((W, H), Image.Resampling.BILINEAR))[::-1]
        )

    def mouse(self, w, btn, action, mods):
        a, b = glfw.get_cursor_pos(w)
        self.last = (a, b)
        if action != glfw.PRESS:
            self.drag = None
            return
        W, H = glfw.get_window_size(w)
        x = a / W * 1440
        y = b / H * 1020 - 120
        if 0 <= y < 620 and x < 1040:
            if self.edit >= 0 and btn in (0, 1):
                self.drag = "translate" if btn == 0 else "spin"
                self.anchor = (
                    a,
                    self.onplane(w, a, b, 0.38 if self.edit == 0 else 0.83),
                    self.t6.copy(),
                )
                return
            self.menu = None
            self.drag = "orbit" if btn == 0 else "pan"
            return
        kind = "side" if y < 620 else "map"
        if y < 0:
            kind = "bar"
            y += 120
        elif kind == "side":
            x -= 1040
        else:
            y -= 620
        for region, u, v, end, bottom, key in self.buttons:
            if region == kind and u <= x <= end and v <= y <= bottom:
                if key == "seek":
                    self.drag = "seek"
                    self.running = False
                    self.seek((x - 28) * self.duration / 344)
                else:
                    self.change(key)
                break
        else:
            self.menu = None

    def move(self, w, a, b):
        if self.drag is None:
            return
        W, H = glfw.get_window_size(w)
        if self.drag in ("translate", "spin"):
            a0, p0, start = self.anchor
            j = self.edit
            t = start.copy()
            p = self.onplane(w, a, b, 0.38 if j == 0 else 0.83)
            if self.drag == "spin":
                t[j + 2] += round((a - a0) * 0.5)
            elif p is not None and p0 is not None:
                t[j] += round(float(p[0] - p0[0]))
                t[j + 1] += round(float(p[1] - p0[1]))
            if t != self.t6:
                self.apply(t)
        elif self.drag == "seek":
            self.seek((a / W * 1440 - 1068) * self.duration / 344)
        else:
            x, y = self.last
            mj.mjv_moveCamera(
                self.m,
                mj.mjtMouse.mjMOUSE_ROTATE_V
                if self.drag == "orbit"
                else mj.mjtMouse.mjMOUSE_MOVE_V,
                (a - x) / H,
                (b - y) / H,
                self.cam,
            )
        self.last = (a, b)

    def wheel(self, w, x, y):
        self.cam.distance = np.clip(self.cam.distance * 0.89**y, 0.32, 9.0)

    def keyboard(self, w, key, code, action, mods):
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE and self.menu:
            self.menu = None
        elif key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(w, True)
        elif key == glfw.KEY_SPACE:
            self.toggle()
        elif self.edit >= 0 and key in [
            glfw.KEY_RIGHT,
            glfw.KEY_LEFT,
            glfw.KEY_UP,
            glfw.KEY_DOWN,
            glfw.KEY_Q,
            glfw.KEY_E,
        ]:
            t = self.t6.copy()
            step = 10 if mods & glfw.MOD_SHIFT else 1
            j = [
                glfw.KEY_RIGHT,
                glfw.KEY_LEFT,
                glfw.KEY_UP,
                glfw.KEY_DOWN,
                glfw.KEY_Q,
                glfw.KEY_E,
            ].index(key)
            t[self.edit + j // 2] += step * (1 if j % 2 == 0 else -1)
            self.apply(t)
        elif key in (glfw.KEY_RIGHT, glfw.KEY_LEFT):
            self.running = False
            self.seek(self.t + (0.06 if key == glfw.KEY_RIGHT else -0.06))
        elif key == glfw.KEY_R:
            self.home()

    def show(self, test=False):
        if not glfw.init():
            raise RuntimeError("OpenGL initialization failed")
        if test:
            glfw.window_hint(glfw.VISIBLE, False)
        w = glfw.create_window(
            1350, 956, "K15  /  MuJoCo    •    五盘满载与全槽位验证", None, None
        )
        if not w:
            raise RuntimeError("OpenGL window creation failed")
        if not test:
            glfw.maximize_window(w)
        glfw.set_window_size_limits(w, 1040, 650, glfw.DONT_CARE, glfw.DONT_CARE)
        glfw.make_context_current(w)
        glfw.swap_interval(1)
        self.home()
        self.drag = None
        self.buttons = []
        self.sc = mj.MjvScene(self.m, maxgeom=4500)
        opt = mj.MjvOption()
        ctx = mj.MjrContext(self.m, mj.mjtFontScale.mjFONTSCALE_100)
        glfw.set_mouse_button_callback(w, self.mouse)
        glfw.set_cursor_pos_callback(w, self.move)
        glfw.set_scroll_callback(w, self.wheel)
        glfw.set_key_callback(w, self.keyboard)
        prev = time.monotonic()
        state = None
        cols = None
        while not glfw.window_should_close(w):
            self.poll()
            now = time.monotonic()
            if self.running:
                self.seek(self.t + min(0.12, now - prev) * self.speed)
                if self.t >= self.duration:
                    self.running = False
            prev = now
            W, H = glfw.get_framebuffer_size(w)
            if W < 5 or H < 5:
                glfw.wait_events_timeout(0.1)
                continue
            X = round(W * 1040 / 1440)
            Y = round(H * 280 / 1020)
            B = round(H * 120 / 1020)
            mj.mjv_updateScene(
                self.m, self.d, opt, None, self.cam, mj.mjtCatBit.mjCAT_ALL, self.sc
            )
            mj.mjr_render(mj.MjrRect(0, Y, X, H - Y - B), self.sc, ctx)
            tag = (
                W,
                H,
                self.r["id"],
                self.t,
                self.running,
                self.speed,
                self.menu,
                self.rev,
                self.msg,
                self.edit,
                self.scope,
                self.key,
            )
            if state != tag:
                self.buttons = []
                bar = self.editbar(W, B)
                side = self.panel("side", W - X, H - Y - B)
                if cols != (W, H, self.r["id"], self.rev):
                    strip = self.panel("map", W, Y)
                    mapbtn = [b for b in self.buttons if b[0] == "map"]
                    cols = (W, H, self.r["id"], self.rev)
                else:
                    self.buttons.extend(mapbtn)
                state = tag
            mj.mjr_drawPixels(bar.ravel(), None, mj.MjrRect(0, H - B, W, B), ctx)
            mj.mjr_drawPixels(
                side.ravel(), None, mj.MjrRect(X, Y, W - X, H - Y - B), ctx
            )
            mj.mjr_drawPixels(strip.ravel(), None, mj.MjrRect(0, 0, W, Y), ctx)
            if test:
                pic = np.empty((H, W, 3), np.uint8)
                mj.mjr_readPixels(pic.ravel(), None, mj.MjrRect(0, 0, W, H), ctx)
                Image.fromarray(pic[::-1]).save("native.png")
                assert len([x for x in self.buttons if x[0] == "map"]) == 126
                for label,j in [('cart',3),('robot',0)]:
                    self.change(label)
                    self.anchor=(385,self.onplane(w,385,280,.83 if j==3 else .38),self.t6.copy())
                    self.drag='translate'
                    self.move(w,421,294)
                    assert self.t6[j:j+2]!=INITIAL[j:j+2] and not self.path
                    self.drag='spin'
                    self.move(w,565,280)
                    assert self.t6[j+2]==INITIAL[j+2]+90
                    if j==3: assert self.near==4 and self.post==1
                    self.change("init")
                self.change("best")
                assert self.t6==self.best and self.path
                self.change("init")
                self.change("camera")
                print("PASS native 3D drag, yaw, nearest, best, restore")
                self.drag = "orbit"
                self.last = (140, 100)
                self.move(w, 200, 132)
                assert self.cam.azimuth != 126
                self.wheel(w, 0, 1)
                assert self.cam.distance < 3.7
                self.drag = "seek"
                self.move(w, 1150, 200)
                assert self.t > 0
                self.change("random")
                self.change((2, 1))
                assert not self.path
                self.change("post")
                self.buttons = []
                self.panel("side", 400, 620)
                assert len([b for b in self.buttons if isinstance(b[-1], tuple)]) == 5
                self.change(("post", 3))
                assert (
                    self.post == 3
                    and len(self.current) == 46
                    and self.r["layer"] in (1, 5)
                )
                self.change(("layout", "ad"))
                self.change((6, 16))
                assert self.r["layer"] == 6 and self.r["model"] == "d"
                self.change(("post", 1))
                self.change(("layout", "ac"))
                self.change("empty")
                self.change((3, 25))
                self.toggle()
                assert self.running
                print(
                    "PASS camera, zoom, timeline, condition, 195 cells, dropdowns, playback"
                )
                break
            glfw.swap_buffers(w)
            glfw.wait_events_timeout(0.006 if self.running else 0.03)
        self.runner.close()
        ctx.free()
        glfw.destroy_window(w)
        glfw.terminate()


@lru_cache(None)
def font(size, bold):
    if os.name == "nt":
        path = (
            Path(os.environ["WINDIR"])
            / "Fonts"
            / ("msyhbd.ttc" if bold else "msyh.ttc")
        )
        return ImageFont.truetype(str(path) if path.is_file() else "simsun.ttc", size)
    return ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-"
        + ("Bold" if bold else "Regular")
        + ".ttc",
        size,
        index=2,
    )


if __name__ == "__main__":
    Player().show("--test" in sys.argv)
