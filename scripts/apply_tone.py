"""把 tone_ratio.py 算出的校色系数写到模型上：存成顶点属性“脸部调色”，在材质里乘到底色上。可以重复跑，系数会累乘。
blender -b 源.blend --python-exit-code 1 -P apply_tone.py -- views.json 视角名 系数.npy masks.json 物体名 输出.blend [选项]
  --feather 30      “用”那个范围的边缘渐变宽度（像素）
  --front 1.0       只校离最前面这么深以内的点（占头部画面高度的比例，往后渐隐）；脸后面还有别的东西被带到时调小
系数只来自正面看得到的地方：侧过去的面渐隐到 1，下巴底和耳后不校，免得把外推的数值糊上去变成黑带。
"""
import bpy, sys, os, json
sys.dont_write_bytecode = True
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from views import load_views
from view_lib import View, get, own_materials, set_attr, ss

a = sys.argv[sys.argv.index("--") + 1:]
opt = {"--feather": 30., "--front": 1.}
for k in list(opt):
    if k in a:
        i = a.index(k)
        opt[k] = float(a[i + 1])
        del a[i:i + 2]
vf, vn, npy, mk, name, out = a
if os.path.exists(out):
    raise SystemExit(out + " 已存在，换个新版本名")
cfg, VV = load_views(vf)
ob = bpy.data.objects[name]
me = ob.data
n = len(me.vertices)
P = View(ob, cfg, VV[vn])
R = np.load(npy).astype(float)
if R.shape[:2] != (P.H, P.W):
    raise SystemExit(f"系数图 {R.shape[:2]} 和视角 {P.H}×{P.W} 尺寸不同")
reg = P.poly(json.load(open(mk, encoding="utf-8"))["用"], opt["--feather"], True)
m = P.at(reg) * ss(-.02, .30, P.f) * P.vis
near = P.z[m > .5].max() if (m > .5).any() else 0
m = m * ss(opt["--front"], opt["--front"] * .7, (near - P.z) / cfg["head"]["size"])
t = 1 + (P.at(R) - 1) * m[:, None]

# 沿表面抹几遍，去掉可见与不可见交界处的碎点；贴图接缝处的点按位置合并，免得接缝变成一条色线
_, w = np.unique(np.round(P.v / (P.px * .01)).astype(np.int64), axis=0, return_inverse=True)
w = w.ravel()
K = w.max() + 1
e = get(me.edges, "vertices", 2, "i4")
e = w[e]
e = e[e[:, 0] != e[:, 1]]
hot = np.zeros(K, bool)
hot[w[m > .001]] = True
e = e[hot[e].any(1)]
deg = np.bincount(e.ravel(), minlength=K)
X = np.stack([np.bincount(w, t[:, k], K) for k in range(3)], 1) / np.bincount(w, minlength=K)[:, None]
for _ in range(12):
    S = np.stack([np.bincount(e[:, 0], X[e[:, 1], k], K) + np.bincount(e[:, 1], X[e[:, 0], k], K) for k in range(3)], 1)
    q = deg > 0
    X[q] = .5 * X[q] + .5 * S[q] / deg[q, None]
t = X[w]
old = me.attributes.get("脸部调色")
if old:
    t = t * get(old.data, "color", 4)[:, :3]
set_attr(me, "脸部调色", t)
print(f"校色的点 {int((m > .5).sum())}，系数 {t.min(0).round(2).tolist()} ～ {t.max(0).round(2).tolist()}{'（和上一轮累乘）' if old else ''}")

for mt in own_materials(ob, np.unique(get(me.polygons, "material_index", 1, "i4"))).values():
    nt = mt.node_tree
    if any(q.type == "ATTRIBUTE" and q.attribute_name == "脸部调色" for q in nt.nodes):
        continue
    b = next(q for q in nt.nodes if q.type == "BSDF_PRINCIPLED")
    i = b.inputs["Base Color"]
    at, mx = nt.nodes.new("ShaderNodeAttribute"), nt.nodes.new("ShaderNodeMix")
    at.attribute_name, mx.data_type, mx.blend_type, mx.clamp_result = "脸部调色", "RGBA", "MULTIPLY", False
    mx.inputs[0].default_value = 1
    if i.is_linked:
        nt.links.new(i.links[0].from_socket, mx.inputs[6])
    else:
        mx.inputs[6].default_value = i.default_value
    nt.links.new(at.outputs["Color"], mx.inputs[7])
    nt.links.new(mx.outputs[2], i)
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
print("已存", out)
