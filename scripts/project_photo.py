"""把（压平过明暗的）参考图贴到模型脸上：第二套 UV + 渐变遮罩 + 材质混合。原贴图不改，关掉遮罩就还原。
blender -b 源.blend --python-exit-code 1 -P project_photo.py -- views.json 视角名 贴图.png masks.json 物体名 输出.blend [选项]
  masks.json：{"贴": [[[x,y],…]], "眼": [[[x,y],…],…]}  “贴”圈脸，边缘留在发际线和耳前；“眼”圈两只眼，那里睫毛和眼窝朝向乱，放宽朝向限制，否则眼角会漏出旧贴图
  --feather 28     脸边缘渐变宽度（像素）
  --match 1        按过渡带的平均颜色把旧贴图的皮肤调到和照片一致（1 开 0 关），这是脖子和脸接得上的关键
UV 跟着网格走，以后移动、缩放模型都不会错位；不要用世界坐标投影。
"""
import bpy, sys, os, json
sys.dont_write_bytecode = True
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from views import load_views
from view_lib import View, base_image, get, lin, own_materials, set_attr, ss

a = sys.argv[sys.argv.index("--") + 1:]
opt = {"--feather": 28., "--match": 1.}
for k in list(opt):
    if k in a:
        i = a.index(k)
        opt[k] = float(a[i + 1])
        del a[i:i + 2]
vf, vn, img, mk, name, out = a
if os.path.exists(out):
    raise SystemExit(out + " 已存在，换个新版本名")
cfg, VV = load_views(vf)
ob = bpy.data.objects[name]
me = ob.data
n = len(me.vertices)
P_ = View(ob, cfg, VV[vn])
W, H, v, x, y, z, f, U, T = P_.W, P_.H, P_.v, P_.x, P_.y, P_.z, P_.f, P_.U, P_.T
K = json.load(open(mk, encoding="utf-8"))
face, eye, vis = P_.at(P_.poly(K["贴"], opt["--feather"], True)), P_.at(P_.poly(K.get("眼", []), 6)), P_.vis
w = (face * (ss(.38, .72, f) * (1 - eye) + ss(-.05, .12, f) * eye) * vis).astype("f4")
print(f"贴照片的点 {int((w > .5).sum())}，过渡带 {int(((w > .02) & (w < .98)).sum())}")
if (w > .5).sum() < 100:
    raise SystemExit("几乎没有点被选中：检查 views.json 的朝向、中心，和“贴”的坐标")

if "FaceProj" in me.uv_layers:
    me.uv_layers.remove(me.uv_layers["FaceProj"])
li = get(me.loops, "vertex_index", 1, "i4")
act = me.uv_layers[0].name if me.uv_layers else None
uv = me.uv_layers.new(name="FaceProj")
uv.uv.foreach_set("vector", np.stack([x / W, 1 - y / H], 1).astype("f4")[li].ravel())
if act:
    me.uv_layers[act].active = True
    me.uv_layers[act].active_render = True
set_attr(me, "贴脸", w)

im = bpy.data.images.load(os.path.abspath(img))
im.name = name + "_脸部投影"
im.pack()
mi = get(me.polygons, "material_index", 1, "i4")
lt = np.repeat(mi, get(me.polygons, "loop_total", 1, "i4"))
slots = np.unique(lt[w[li] > .02])


def pixels(i):
    q = np.empty(i.size[0] * i.size[1] * i.channels, "f4")
    i.pixels.foreach_get(q)
    return q.reshape(i.size[1], i.size[0], -1)[..., :3]


for s, m in own_materials(ob, slots).items():
    nt = m.node_tree
    N, L = nt.nodes.new, nt.links.new
    b = next(q for q in nt.nodes if q.type == "BSDF_PRINCIPLED")
    uvn, tx, at_ = N("ShaderNodeUVMap"), N("ShaderNodeTexImage"), N("ShaderNodeAttribute")
    uvn.uv_map, tx.image, tx.extension, at_.attribute_name = "FaceProj", im, "EXTEND", "贴脸"
    L(uvn.outputs[0], tx.inputs[0])
    gain = (1, 1, 1)
    src = b.inputs["Base Color"].links[0].from_socket if b.inputs["Base Color"].is_linked else None
    old_im = base_image(m)
    if opt["--match"] and not (old_im and act):
        print("没找到旧的底色贴图，跳过肤色匹配；脸和脖子接不上时用 tone_ratio.py 单独校")
    if opt["--match"] and old_im and act:
        P0, P1 = pixels(old_im), pixels(im)
        q = np.where((lt == s) & (w[li] > .15) & (w[li] < .85) & (f[li] > .35))[0]
        q = q[:: max(1, len(q) // 200000)]
        u0 = get(me.uv_layers[act].uv, "vector", 2)[q]
        c0 = lin(P0[(u0[:, 1] % 1 * (P0.shape[0] - 1)).astype(int), (u0[:, 0] % 1 * (P0.shape[1] - 1)).astype(int)])
        c1 = lin(P1[((1 - y[li[q]] / H) * (P1.shape[0] - 1)).astype(int), (x[li[q]] / W * (P1.shape[1] - 1)).astype(int)])
        sk = (c0[:, 0] > c0[:, 1] * 1.18) & (c1[:, 0] > c1[:, 1] * 1.18) & (c0.mean(1) > .08) & (c1.mean(1) > .08)  # 只拿皮肤算，头发和阴影混进来会偏色
        if sk.sum() > 200:
            g0, g1_ = np.median(c0[sk], 0), np.median(c1[sk], 0)
            print("过渡带皮肤颜色（线性）：旧贴图", g0.round(3).tolist(), "照片", g1_.round(3).tolist())
            gain = np.clip(g1_ / g0, .35, 2.5)
            print("旧贴图皮肤 → 照片皮肤的倍率", gain.round(3).tolist())
            r = np.where(li >= 0)[0]
            uu = get(me.uv_layers[act].uv, "vector", 2)
            ca = lin(P0[(uu[:, 1] % 1 * (P0.shape[0] - 1)).astype(int), (uu[:, 0] % 1 * (P0.shape[1] - 1)).astype(int)])
            sa = ss(1.30, 1.50, ca[:, 0] / (ca[:, 1] + 1e-4)) * ss(.05, .12, ca.mean(1)) * (z[li] > z[w > .5].min() - .6 * cfg["head"]["size"]) * (v[li] @ U > (T @ U) - .75 * cfg["head"]["size"])
            sv = np.bincount(li, sa, n) / np.maximum(np.bincount(li, minlength=n), 1)
            set_attr(me, "旧皮肤", sv)
            g, ga = N("ShaderNodeMix"), N("ShaderNodeAttribute")
            g.data_type, g.blend_type, g.clamp_result, ga.attribute_name = "RGBA", "MULTIPLY", False, "旧皮肤"
            L(ga.outputs["Fac"], g.inputs[0])
            L(src, g.inputs[6])
            g.inputs[7].default_value = (*gain, 1)
            src = g.outputs[2]
        else:
            print("过渡带里皮肤太少，没有校肤色；用 tone_ratio.py 单独校")
    mx = N("ShaderNodeMix")
    mx.data_type = "RGBA"
    L(at_.outputs["Fac"], mx.inputs[0])
    if src:
        L(src, mx.inputs[6])
    else:
        mx.inputs[6].default_value = b.inputs["Base Color"].default_value
    L(tx.outputs[0], mx.inputs[7])
    L(mx.outputs[2], b.inputs["Base Color"])
    for sock, val in (("Roughness", .58), ("Metallic", 0.), ("Specular IOR Level", .3)):  # 只在脸上改；直接改材质总参数会连靴子、皮带一起变哑光
        i_ = b.inputs[sock]
        q = N("ShaderNodeMix")
        L(at_.outputs["Fac"], q.inputs[0])
        if i_.is_linked:
            L(i_.links[0].from_socket, q.inputs[2])
        else:
            q.inputs[2].default_value = i_.default_value
        q.inputs[3].default_value = val
        L(q.outputs[0], i_)
    if b.inputs["Normal"].is_linked and b.inputs["Normal"].links[0].from_node.type == "NORMAL_MAP":  # 生成模型的法线贴图带着假皱纹，脸上关掉
        nm = b.inputs["Normal"].links[0].from_node
        q = N("ShaderNodeMath")
        q.operation = "MULTIPLY_ADD"
        L(at_.outputs["Fac"], q.inputs[0])
        q.inputs[1].default_value, q.inputs[2].default_value = -nm.inputs["Strength"].default_value, nm.inputs["Strength"].default_value
        L(q.outputs[0], nm.inputs["Strength"])
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
print("已存", out)
