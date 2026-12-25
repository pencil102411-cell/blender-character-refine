"""图上看到一块不对的东西，先问清它是哪个物体、在哪个坐标，再动手改。凭位置猜经常改错地方。
blender -b 模型.blend --python-exit-code 1 -P ray_probe.py -- views.json 视角名 x y [半径像素=6]
x y 是 render_views.py 出的那张图上的像素。打出一片 7×7 的射线，每格写“物体编号:深度”；-- 表示这里没有东西，也就是透出了背景（小洞）。
毛发打不到（曲线不参与射线），打到的是毛发后面的网格。
"""
import bpy, sys, os
sys.dont_write_bytecode = True
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from views import load_views, basis, wh

a = sys.argv[sys.argv.index("--") + 1:]
cfg, V = load_views(a[0])
v = V[a[1]]
x, y = float(a[2]), float(a[3])
w = float(a[4]) if len(a) > 4 else 6
r = wh(v)
d, R, U = [Vector(q) for q in basis(cfg.get("front", "-Y"), v["az"], v["el"])]
s, t = v["size"] / r[1], Vector(v["t"])
far = cfg["body"]["size"] * 4
dg, sc = bpy.context.evaluated_depsgraph_get(), bpy.context.scene
ids, rows, mid = {}, [], None
for dy in np.linspace(-w, w, 7):
    row = []
    for dx in np.linspace(-w, w, 7):
        o = t + R * ((x + dx - r[0] / 2) * s) + U * ((r[1] / 2 - y - dy) * s) + d * far
        hit, loc, nor, face, ob, _ = sc.ray_cast(dg, o, -d)
        if not hit:
            row.append("   --   ")
            continue
        k = ids.setdefault(ob.name, len(ids) + 1)
        row.append(f"{k}:{(loc - t).dot(d) / cfg['body']['size'] * 1e4:6.0f}")
        if abs(dx) < .01 and abs(dy) < .01:
            mid = ob, loc, nor, face
    rows.append("  ".join(row))
print("\n".join(rows))
print("编号：", {i: n for n, i in ids.items()}, "；深度单位是画面全高的万分之一，越大越靠近相机")
if mid:
    ob, loc, nor, face = mid
    e = ob.evaluated_get(dg).data
    vs = list(e.polygons[face].vertices)
    print(f"中心：{ob.name}，坐标 {[round(c, 4) for c in loc]}，法线 {[round(c, 2) for c in nor]}，面 {face}")
    m = e.materials[e.polygons[face].material_index] if e.materials else None
    print("  材质", m.name if m else "无")
    for at in e.attributes:
        if at.domain == "POINT" and at.data_type == "FLOAT" and not at.name.startswith("."):
            print("  属性", at.name, [round(at.data[i].value, 2) for i in vs])
else:
    print("中心：什么都没打到，是透出背景的洞")
