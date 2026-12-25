"""把网格导出成 npz 在外面算，算完写回。写回一律另存新文件，不覆盖来源。
导出：blender -b 源.blend --python-exit-code 1 -P mesh_io.py -- export 物体名 mesh.npz
  得到 v（世界坐标）、t（三角面）、uv（每个三角角一份，没有就没有）、c（每点颜色，从底色贴图取，线性）
加密：blender -b 源.blend --python-exit-code 1 -P mesh_io.py -- subdivide 物体名 2 新版.blend
  每级面数 ×4，形状和贴图不变。面数低的模型（全身不到五十万面）先加密，不然下颌贴不准
写回：blender -b 源.blend --python-exit-code 1 -P mesh_io.py -- write 物体名 改好的.npz 新版.blend
  npz 里的 v 写回坐标（点数必须和导出时一样）；其他名字以 a_ 开头的数组写成顶点属性：一维 = 数值，N×3 = 颜色
"""
import bpy, sys, os
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from view_lib import base_image

a = sys.argv[sys.argv.index("--") + 1:]
mode, ob = a[0], bpy.data.objects[a[1]]
me = ob.data
n = len(me.vertices)
M = np.array(ob.matrix_world)


if mode == "export":
    v = np.empty(n * 3, "f4")
    me.vertices.foreach_get("co", v)
    v = v.reshape(-1, 3) @ M[:3, :3].T.astype("f4") + M[:3, 3].astype("f4")
    lt = me.loop_triangles
    me.calc_loop_triangles()
    t, l = np.empty(len(lt) * 3, "i4"), np.empty(len(lt) * 3, "i4")
    lt.foreach_get("vertices", t)
    lt.foreach_get("loops", l)
    out = {"v": v, "t": t.reshape(-1, 3)}
    im = next((q for q in map(base_image, me.materials) if q), None)
    if me.uv_layers:
        uv = np.empty(len(me.loops) * 2, "f4")
        me.uv_layers[0].uv.foreach_get("vector", uv)
        uv = uv.reshape(-1, 2)[l]
        out["uv"] = uv.reshape(-1, 3, 2)
        if im:
            w, h = im.size
            px = np.empty(w * h * im.channels, "f4")
            im.pixels.foreach_get(px)
            px = px.reshape(h, w, -1)[..., :3]
            c = px[np.clip((uv[:, 1] % 1 * h).astype(int), 0, h - 1), np.clip((uv[:, 0] % 1 * w).astype(int), 0, w - 1)]
            if im.colorspace_settings.name == "sRGB" and not im.is_float:  # pixels 给的是文件里的原值
                c = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
            out["c"] = (np.stack([np.bincount(t, c[:, k], n) for k in range(3)], 1) / np.maximum(np.bincount(t, minlength=n), 1)[:, None]).astype("f4")
    np.savez(a[2], **out)
    print(f"导出 {ob.name}：{n} 点 {len(lt)} 三角面，范围 {v.min(0).round(3).tolist()} ～ {v.max(0).round(3).tolist()}，颜色贴图 {im.name if im else '无'}")
elif mode == "subdivide":
    if os.path.exists(a[3]):
        raise SystemExit(f"{a[3]} 已存在，换个新版本名")
    x = ob.modifiers.new("加密", "SUBSURF")
    x.subdivision_type, x.levels, x.render_levels = "SIMPLE", int(a[2]), int(a[2])
    with bpy.context.temp_override(object=ob, active_object=ob, selected_objects=[ob], selected_editable_objects=[ob]):
        bpy.ops.object.modifier_move_to_index(modifier=x.name, index=0)
        print("加密", bpy.ops.object.modifier_apply(modifier=x.name))
    print(f"{n} 点 → {len(ob.data.vertices)} 点")
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a[3]), compress=True)
elif mode == "write":
    d, out = np.load(a[2]), a[3]
    if os.path.exists(out):
        raise SystemExit(f"{out} 已存在，换个新版本名")
    if "v" in d:
        v = d["v"].astype("f8")
        if len(v) != n or not np.isfinite(v).all():
            raise SystemExit(f"点数不对（{len(v)} / {n}）或有坏点")
        I = np.linalg.inv(M)
        old = np.empty(n * 3, "f4")
        me.vertices.foreach_get("co", old)
        new = (v @ I[:3, :3].T + I[:3, 3]).astype("f4")
        moved = np.abs(new - old.reshape(-1, 3)).max(1) > 1e-6
        new[~moved] = old.reshape(-1, 3)[~moved]  # 没动的点保持原值，来回换算不引入误差
        # 带自定义法线的网格（Tripo、扫描件常见）：改了形状，原来的法线就对不上了，动过的地方会出现假阴影
        cn = me.has_custom_normals
        me.vertices.foreach_set("co", new.ravel())
        me.update()
        if cn:
            with bpy.context.temp_override(object=ob, active_object=ob, selected_objects=[ob], selected_editable_objects=[ob]):
                print("清除自定义法线", bpy.ops.mesh.customdata_custom_splitnormals_clear())
            me.shade_smooth()
        print(f"挪动 {int(moved.sum())} 点")
    for k in d.files:
        if k.startswith("a_"):
            x, nm = d[k].astype("f4"), k[2:]
            if nm in me.attributes:
                me.attributes.remove(me.attributes[nm])
            if x.ndim == 1:
                me.attributes.new(nm, "FLOAT", "POINT").data.foreach_set("value", x)
            else:
                me.attributes.new(nm, "FLOAT_COLOR", "POINT").data.foreach_set("color", np.c_[x[:, :3], np.ones(n, "f4")].ravel())
            print("写属性", nm, x.shape)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
    print("已存", out)
else:
    raise SystemExit("第一个参数要是 export、subdivide 或 write")
