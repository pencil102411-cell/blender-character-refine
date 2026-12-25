"""交付前的数值检查。只读，不保存。
blender -b 模型.blend --python-exit-code 1 -P check_blend.py -- [--body 本体物体名] [--dump 点位.npz]
  --body  主网格的名字；不写就取点数最多的网格
  --dump  把主网格的世界坐标存出来，给 verts_diff.py 核对“没打算动的地方真的没动”
"""
import bpy, sys
import numpy as np

a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
opt = {"--body": None, "--dump": None}
for k in opt:
    if k in a:
        opt[k] = a[a.index(k) + 1]
bad = []


def get(col, name, w, t="f4"):
    x = np.empty(len(col) * w, t)
    col.foreach_get(name, x)
    return x.reshape(-1, w) if w > 1 else x


def islands(n, e):
    """最小编号传播 + 指针跳跃，Blender 自带的 Python 没有 scipy"""
    p = np.arange(n)
    while len(e):
        q = p[e]
        m = q.min(1)
        g = q[:, 0] != q[:, 1]
        if not g.any():
            break
        np.minimum.at(p, q[g].max(1), m[g])
        while True:
            p2 = p[p]
            if (p2 == p).all():
                break
            p = p2
        e = e[p[e[:, 0]] != p[e[:, 1]]]
    return p


meshes = [o for o in bpy.data.objects if o.type == "MESH"]
if not meshes:
    raise SystemExit("工程里没有网格")
body = bpy.data.objects[opt["--body"]] if opt["--body"] else max(meshes, key=lambda o: len(o.data.vertices))
dg = bpy.context.evaluated_depsgraph_get()
for o in bpy.data.objects:
    if o.type == "MESH":
        v = get(o.data.vertices, "co", 3)
        nan = int((~np.isfinite(v)).sum())
        print(f"网格 {o.name}：{len(v)} 点 {len(o.data.polygons)} 面，材质 {[m.name if m else '空' for m in o.data.materials]}，父级 {o.parent.name if o.parent else '无'}{'，渲染时隐藏' if o.hide_render else ''}")
        if nan:
            bad.append(f"{o.name} 有 {nan} 个坏点（NaN）")
    elif o.type == "CURVES":
        c = o.data
        v = get(c.attributes["position"].data, "vector", 3)
        nan = int((~np.isfinite(v)).sum())
        ev = o.evaluated_get(dg)
        print(f"毛发 {o.name}：{len(c.curves)} 根 {len(c.points)} 点，视图里显示 {len(ev.data.curves)} 根，父级 {o.parent.name if o.parent else '无'}")
        if nan:
            bad.append(f"{o.name} 有 {nan} 个坏点（NaN）")
        if len(c.curves) > 20000 and len(ev.data.curves) > len(c.curves) * .5:
            print("  提醒：视图里几乎全显示，打开工程会卡，加“视图减毛”")

me = body.data
n = len(me.vertices)
li = get(me.loops, "vertex_index", 1, "i4")
le = get(me.loops, "edge_index", 1, "i4")
ls = get(me.polygons, "loop_start", 1, "i4")
co = get(me.vertices, "co", 3)
ext = float(np.ptp(co, axis=0).max())
cnt = np.bincount(le, minlength=len(me.edges))
used = np.zeros(n, bool)
used[li] = True
print(f"主网格 {body.name}：孤立边 {int((cnt == 0).sum())}，孤立点 {int((~used).sum())}，三面以上共用的边 {int((cnt > 2).sum())}，退化面 {int((get(me.polygons, 'area', 1) < ext ** 2 * 1e-14).sum())}")
if (cnt == 0).any():
    bad.append("主网格有孤立边")
_, w = np.unique(np.round(co / (ext * 2e-6)).astype(np.int64), axis=0, return_inverse=True)  # 贴图接缝处点是分开的，先按位置合并再数碎块
w = w.ravel()
poly = np.repeat(np.arange(len(ls)), np.diff(np.r_[ls, len(li)]))
p = islands(int(w.max()) + 1, np.stack([w[li], w[li[ls]][poly]], 1).astype(np.int64))
lab = p[np.unique(w[li])]
_, size = np.unique(lab, return_counts=True)
size = np.sort(size)[::-1]
print(f"按面连通共 {len(size)} 块，最大几块 {size[:5].tolist()}，小于 100 点的 {int((size < 100).sum())} 块")
if len(size) > 1:
    print("  提醒：删过东西的网格常留下悬浮碎块，从俯视和背后 45° 看有没有露出来")

for i in bpy.data.images:
    if i.source == "FILE" and i.users and not i.packed_file:
        bad.append(f"贴图没打包：{i.name}")
print("贴图", [(i.name, tuple(i.size), "已打包" if i.packed_file else "未打包") for i in bpy.data.images if i.source == "FILE"])
if bpy.data.libraries:
    bad.append(f"有外部链接：{[l.filepath for l in bpy.data.libraries]}")

ob = [o for o in bpy.data.objects if o.type in ("MESH", "CURVES", "CURVE") and o != body]
p0 = {o.name: o.matrix_world.translation.copy() for o in ob}
root = body
while root.parent:
    root = root.parent
step = max(1., float(np.abs(root.matrix_world.translation).max()) * .1)
root.location.x += step
bpy.context.view_layer.update()
now = {k: (bpy.data.objects[k].matrix_world.translation - q).length for k, q in p0.items()}
lost = [k for k, q in now.items() if q < 1e-3 * step]
root.location.x -= step
bpy.context.view_layer.update()
print(f"移动本体时一起走的：{len(p0) - len(lost)}/{len(p0)}")
if lost:
    bad.append(f"移动本体会掉队：{lost}")
s = bpy.context.scene
print("引擎", s.render.engine, "设备", s.cycles.device if s.render.engine == "CYCLES" else "-", "机位", s.camera.name if s.camera else "无")
if s.render.engine != "CYCLES" and any(o.type == "CURVES" for o in bpy.data.objects):
    bad.append("有真实毛发但渲染引擎不是 Cycles，毛发材质出不来")
if not s.camera or not any(o.type == "LIGHT" and not o.hide_render for o in bpy.data.objects):
    bad.append("工程里没有机位或灯光，按 F12 出不了图；用 render_views.py --save 存一份")
if opt["--dump"]:
    M = np.array(body.matrix_world)
    np.savez(opt["--dump"], v=(co @ M[:3, :3].T + M[:3, 3]).astype("f4"))
    print("点位已存", opt["--dump"])
print("结论：" + ("通过" if not bad else "要处理 " + str(len(bad)) + " 条"))
for b in bad:
    print("  -", b)
