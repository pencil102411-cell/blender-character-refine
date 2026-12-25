"""机位定义，所有脚本共用（不依赖 Blender，外面的 Python 也能用）"""
import json, math
import numpy as np

FRONT = {"+X": 0, "+Y": 90, "-X": 180, "-Y": -90}


def basis(front, az, el):
    """相机所在方向 d、画面右 r、画面上 u。az 正数转向角色自己的左手边"""
    if front not in FRONT:
        raise SystemExit(f"front 只能是 {list(FRONT)}；模型斜着放的话先转正")
    a, e = math.radians(FRONT[front] + az), math.radians(el)
    d = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])
    r = np.array([-math.sin(a), math.cos(a), 0.])
    return d, r, np.cross(d, r)


def rel(cfg, at):
    """相对头部中心的位置：at = [往前, 往角色左手边, 往上]，单位是头部画面高度"""
    f, l, u = basis(cfg.get("front", "-Y"), 0, 0)
    return (np.array(cfg["head"]["center"], float) + (at[0] * f + at[1] * l + at[2] * u) * cfg["head"]["size"]).tolist()


def load_views(path):
    c = json.load(open(path, encoding="utf-8"))
    head, body = c["head"], c["body"]
    H, B = head["size"], body["size"]
    V = {  # 角度、俯仰、看哪、画面高度、像素
        "front": (0, 0, head["center"], H, 1000), "l35": (35, 0, head["center"], H, 1000), "r35": (-35, 0, head["center"], H, 1000),
        "l90": (90, 0, head["center"], H, 1000), "r90": (-90, 0, head["center"], H, 1000), "low": (0, -30, head["center"], H, 1000),
        "low_l": (30, -25, head["center"], H, 1000), "low_r": (-30, -25, head["center"], H, 1000), "top": (0, 45, head["center"], H, 1000),
        "back": (180, 3, body["center"], B, 1200), "back_l": (135, 15, body["center"], B, 1200), "back_r": (-135, 15, body["center"], B, 1200),
        "full": (0, 0, body["center"], B, 1200), "full34": (40, 8, body["center"], B, 1200), "full_l90": (90, 0, body["center"], B, 1200), "full_r90": (-90, 0, body["center"], B, 1200)}
    V = {k: {"az": a, "el": e, "t": t, "size": s, "res": r} for k, (a, e, t, s, r) in V.items()}
    for k, v in c.get("extra", {}).items():
        q = {"az": 0, "el": 0, "res": 900, **v}
        if "at" in q:
            q["t"], q["size"] = rel(c, q["at"]), q["size"] * H
        V[k] = q
    c.setdefault("light_center", rel(c, [.09, 0, -.64]))  # 灯对着锁骨附近
    return c, V


def wh(v):
    return v["res"] if isinstance(v["res"], list) else [v["res"]] * 2
