"""project_photo.py 和 apply_tone.py 共用：把网格的点投到某个视角的画面上，算可见、朝向和多边形遮罩（Blender 自带 Python，无 scipy）"""
import numpy as np
from views import basis, wh


def get(c, k, w, t="f4"):
    x = np.empty(len(c) * w, t)
    c.foreach_get(k, x)
    return x.reshape(-1, w) if w > 1 else x


def ss(p, q, t):
    s = np.clip((t - p) / (q - p), 0, 1)
    return s * s * (3 - 2 * s)


def lin(c):
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def box(m, r):
    """三次方框模糊 ≈ 高斯"""
    r = max(1, int(r))
    for _ in range(3):
        for ax in (0, 1):
            p = np.pad(m, [(r + 1, r) if i == ax else (0, 0) for i in (0, 1)], mode="edge").cumsum(ax)
            m = (np.take(p, range(2 * r + 1, p.shape[ax]), ax) - np.take(p, range(0, p.shape[ax] - 2 * r - 1), ax)) / (2 * r + 1)
    return m


class View:
    """x、y 是画面像素，z 越大越靠近相机，f 是朝向相机的程度，vis 是不是最前面一层"""

    def __init__(s, ob, cfg, v_):
        me = ob.data
        M = np.array(ob.matrix_world)
        s.W, s.H = wh(v_)
        D, R, s.U = basis(cfg.get("front", "-Y"), v_["az"], v_["el"])
        s.px, s.T = v_["size"] / s.H, np.array(v_["t"], float)
        s.v = get(me.vertices, "co", 3) @ M[:3, :3].T + M[:3, 3]
        n = get(me.vertex_normals, "vector", 3) @ np.linalg.inv(M[:3, :3])
        s.f = n @ D / np.maximum(np.linalg.norm(n, axis=1), 1e-9)
        d = s.v - s.T
        s.x, s.y, s.z = d @ R / s.px + s.W / 2, s.H / 2 - d @ s.U / s.px, d @ D
        s.inside = (s.x > 1) & (s.x < s.W - 2) & (s.y > 1) & (s.y < s.H - 2)
        G = np.full((s.H // 2 + 1, s.W // 2 + 1), -1e9)
        iy, ix = np.clip(s.y / 2, 0, s.H // 2).astype(int), np.clip(s.x / 2, 0, s.W // 2).astype(int)
        np.maximum.at(G, (iy[s.inside], ix[s.inside]), s.z[s.inside])
        s.vis = s.z > G[iy, ix] - .012 * cfg["head"]["size"] / .22  # 只要第一层，不穿透到后脑和口腔

    def at(s, m):
        """画面上的图采样到每个点，画面外是 0"""
        q = m[np.clip(s.y, 0, s.H - 1).astype(int), np.clip(s.x, 0, s.W - 1).astype(int)]
        return np.where(s.inside if m.ndim == 2 else s.inside[:, None], q, 0)

    def poly(s, P, soft, inner=False):
        """多边形遮罩，soft 是渐变宽度；inner=True 时渐变全放在圈内，圈外一点不沾"""
        yy, xx = np.mgrid[0:s.H, 0:s.W] + .5
        m = np.zeros((s.H, s.W), bool)
        for q in P:
            r = np.zeros_like(m)
            for (x1, y1), (x2, y2) in zip(q, q[1:] + q[:1]):
                if y1 != y2:
                    r ^= ((y1 > yy) != (y2 > yy)) & (xx < (x2 - x1) * (yy - y1) / (y2 - y1) + x1)
            m |= r
        b = box(m.astype(float), soft / 2.2)
        return np.clip((b - .5) * 2, 0, 1) if inner else b


def set_attr(me, name, x):
    if name in me.attributes:
        me.attributes.remove(me.attributes[name])
    if x.ndim == 1:
        me.attributes.new(name, "FLOAT", "POINT").data.foreach_set("value", x.astype("f4"))
    else:
        me.attributes.new(name, "FLOAT_COLOR", "POINT").data.foreach_set("color", np.c_[x[:, :3], np.ones(len(x))].astype("f4").ravel())


def base_image(m):
    """顺着底色往上找第一张贴图，中间隔着别的节点也能找到"""
    for x in m.node_tree.nodes if m and m.node_tree else []:
        if x.type == "BSDF_PRINCIPLED" and x.inputs["Base Color"].is_linked:
            todo, seen = [x.inputs["Base Color"].links[0].from_node], set()
            while todo:
                q = todo.pop(0)
                if q.type == "TEX_IMAGE" and q.image and not q.image.name.endswith("_脸部投影"):  # 贴上去的照片不算
                    return q.image
                if q.name not in seen:
                    seen.add(q.name)
                    todo += [l.from_node for s in q.inputs for l in s.links]


def own_materials(ob, slots=None):
    """要改的材质先确保只有这个物体在用，不然会把别的物体一起改坏。返回 {槽位: 材质}"""
    import bpy
    me = ob.data
    if not me.materials:
        m = bpy.data.materials.new("M_" + ob.name)
        m.use_nodes = True
        me.materials.append(m)
        print("这个物体没有材质，新建了一个")
    out = {}
    for i in range(len(me.materials)) if slots is None else slots:
        i = min(int(i), len(me.materials) - 1)
        m = me.materials[i]
        if m is None or not m.node_tree or not any(q.type == "BSDF_PRINCIPLED" for q in m.node_tree.nodes):
            print(f"材质槽 {i} 没有 Principled 材质，跳过")
            continue
        if m.users > 1:
            m = me.materials[i] = m.copy()
            print("材质有别的物体在用，已复制一份", m.name)
        out[i] = m
    return out
