"""把算好的发丝写成 Blender 真实毛发：曲线 + 毛发材质 + 视图只显示一小部分（渲染时全出）。
blender -b 模型.blend --python-exit-code 1 -P hair_curves.py -- 发丝.npz 物体名 输出.blend [--kind hair|fur] [--parent 本体名] [--view 0.1]
npz：X（根数×每根点数×3，从发根到发梢，世界坐标）、R（根数×点数，半径）、C（根数×3，线性颜色）、S（根数，0–1 随机数）
     dk（可选，根数）：发根渐深那一段占整根的比例，中缝和刘海发根靠它压暗
默认材质数值是银灰长发和近黑皮草实测好看的，换发色只改 C。
"""
import bpy, sys, os
import numpy as np

a = sys.argv[sys.argv.index("--") + 1:]
opt = {"--kind": "hair", "--parent": None, "--view": "0.1"}
for k in opt:
    if k in a:
        i = a.index(k)
        opt[k] = a[i + 1]
        del a[i:i + 2]
f, name, out = a[:3]
if os.path.exists(out):
    raise SystemExit(out + " 已存在，换个新版本名")
D = np.load(f)
X, R, C, S = [np.asarray(D[k], "f4") for k in "XRCS"]
M, K, _ = X.shape
fur = opt["--kind"] == "fur"
if not (np.isfinite(X).all() and np.isfinite(R).all()):
    raise SystemExit("发丝里有坏点")

# 粗糙度、径向粗糙度、每根明暗差、发根压到多暗、折射率
rough, rad, var, root, ior = (.30, .50, .25, .22, 1.5) if fur else (.31, .42, .16, .10, 1.55)
m = bpy.data.materials.new("M_" + name)
m.use_nodes = True
nt = m.node_tree
nt.nodes.clear()
N, L = nt.nodes.new, nt.links.new
attr = lambda n: (lambda q: (setattr(q, "attribute_name", n), q)[1])(N("ShaderNodeAttribute"))
o, h, info, ramp = N("ShaderNodeOutputMaterial"), N("ShaderNodeBsdfHairPrincipled"), N("ShaderNodeHairInfo"), N("ShaderNodeValToRGB")
h.model, h.parametrization = "CHIANG", "COLOR"
e = ramp.color_ramp.elements
e[0].color, e[1].color = (root, root * .97, root * .98, 1), (1, 1, 1, 1)
if fur:  # 皮草：根暗、中间正常、毛尖略亮，层次靠这个
    e[1].position = .55
    e.new(1.0).color = (1.45, 1.40, 1.42, 1)
    L(info.outputs["Intercept"], ramp.inputs[0])
else:  # 头发：渐深长度每根不同；发根同时压低折射率，否则中缝会反光发白
    dv, mi = N("ShaderNodeMath"), N("ShaderNodeMapRange")
    dv.operation = "DIVIDE"
    L(info.outputs["Intercept"], dv.inputs[0])
    L(attr("发根").outputs["Fac"], dv.inputs[1])
    L(dv.outputs[0], ramp.inputs[0])
    for i, v in zip(range(1, 5), (.30, 1.0, 1.14, ior)):
        mi.inputs[i].default_value = v
    L(dv.outputs[0], mi.inputs[0])
    L(mi.outputs[0], h.inputs["IOR"])
mix, hs, mr = N("ShaderNodeMix"), N("ShaderNodeHueSaturation"), N("ShaderNodeMapRange")
mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
mix.inputs[0].default_value = 1
L(attr("毛色").outputs["Color"], mix.inputs[6])
L(ramp.outputs[0], mix.inputs[7])
L(mix.outputs[2], hs.inputs["Color"])
mr.inputs[3].default_value, mr.inputs[4].default_value = 1 - var, 1 + var
L(attr("随机").outputs["Fac"], mr.inputs[0])
L(mr.outputs[0], hs.inputs["Value"])
L(hs.outputs[0], h.inputs["Color"])
h.inputs["Roughness"].default_value, h.inputs["Radial Roughness"].default_value, h.inputs["Random Roughness"].default_value = rough, rad, .2
if fur:
    h.inputs["IOR"].default_value = ior
L(h.outputs[0], o.inputs[0])

cu = bpy.data.hair_curves.new(name)
cu.add_curves([K] * M)
cu.attributes["position"].data.foreach_set("vector", X.ravel())
(cu.attributes.get("radius") or cu.attributes.new("radius", "FLOAT", "POINT")).data.foreach_set("value", R.ravel())
cu.attributes.new("毛色", "FLOAT_COLOR", "CURVE").data.foreach_set("color", np.c_[C, np.ones(M, "f4")].astype("f4").ravel())
cu.attributes.new("随机", "FLOAT", "CURVE").data.foreach_set("value", S)
if not fur:
    cu.attributes.new("发根", "FLOAT", "CURVE").data.foreach_set("value", np.maximum(D["dk"] if "dk" in D else np.full(M, .08), .02).astype("f4"))
cu.materials.append(m)
ob = bpy.data.objects.new(name, cu)
bpy.context.scene.collection.objects.link(ob)

gn = f"视图减毛 {float(opt['--view']):g}"
g = bpy.data.node_groups.get(gn)
if not g:
    g = bpy.data.node_groups.new(gn, "GeometryNodeTree")
    g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    q = g.interface.new_socket("视图显示比例", in_out="INPUT", socket_type="NodeSocketFloat")
    q.default_value, q.min_value, q.max_value = float(opt["--view"]), 0, 1
    g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    G = g.nodes.new
    gi, go, vp, rv, cp, an, de = G("NodeGroupInput"), G("NodeGroupOutput"), G("GeometryNodeIsViewport"), G("FunctionNodeRandomValue"), G("FunctionNodeCompare"), G("FunctionNodeBooleanMath"), G("GeometryNodeDeleteGeometry")
    de.domain, cp.operation = "CURVE", "GREATER_THAN"
    for x, y in ((next(s for s in rv.outputs if s.enabled), cp.inputs[0]), (gi.outputs[1], cp.inputs[1]), (cp.outputs[0], an.inputs[0]), (vp.outputs[0], an.inputs[1]), (gi.outputs[0], de.inputs[0]), (an.outputs[0], de.inputs[1]), (de.outputs[0], go.inputs[0])):
        g.links.new(x, y)
ob.modifiers.new("视图减毛", "NODES").node_group = g
if opt["--parent"]:
    p = bpy.data.objects[opt["--parent"]]
    ob.parent = p
    ob.matrix_parent_inverse = p.matrix_world.inverted()
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
print(f"{name}：{M} 根 × {K} 点，材质 {m.name}，已存 {out}")
