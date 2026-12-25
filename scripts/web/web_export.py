"""上网站第 1 步：从精修好的 .blend 只读导出网页要用的东西。不改、不保存原工程。
blender -b 成品.blend --python-exit-code 1 -P web_export.py -- web_config.json 输出目录

每个网格：减面 → 把材质烘成贴图（底色、透明、粗糙金属、物体空间法线）→ 存 m_名字.npz。照片贴脸、校色、渐隐搭接都会烘进去。
每组真实毛发（CURVES）：整份导出 → h_名字.npz（X 位置，R 半径，C 线性颜色）。
导出的就是按 F12 能渲染到的东西：修改器、形态键、实例都算上；相机图标关着的、集合被排除的不导，最后会列出来。
坐标在这里换成网页的：x 右、y 上、z 朝前，单位不变。配置写法见 assets/web_config_example.json。
"""
import bpy, bmesh, json, sys, time
from pathlib import Path
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

cfg_path, out = sys.argv[sys.argv.index("--") + 1:][:2]
cfg = json.loads(Path(cfg_path).read_text(encoding="utf8"))
out = Path(out).resolve()              # Blender 存图时，相对路径会跑到盘符根目录去
out.mkdir(parents=True, exist_ok=True)
for old in [*out.glob("m_*"), *out.glob("h_*"), *out.glob("t_*")]:
    old.unlink()                      # 上一次的结果不留，免得删掉的物体还混在里面
t0 = time.time()
say = lambda *a: print(f"{time.time() - t0:5.1f}s", *a, flush=True)
F = {"+X": (1, 0, 0), "-X": (-1, 0, 0), "+Y": (0, 1, 0), "-Y": (0, -1, 0)}[cfg["front"]]
AXES = np.array([(-F[1], F[0], 0), (0, 0, 1), F], "f8")     # 网页的 x、y、z 各是模型里的哪个方向
web = lambda p: (np.asarray(p, "f8") @ AXES.T).astype("f4")
safe = lambda n: "".join(c if c.isalnum() or c in "_-" else "_" for c in n)


def read(seq, key, n, kind="f4"):
    a = np.empty(n, kind)
    seq.foreach_get(key, a)
    return a


notes = []


def warn(*a):
    """当场打印，最后再汇总一遍，免得夹在日志里没看见"""
    notes.append(" ".join(map(str, a)))
    say("  注意：", *a)


def rule(name):
    return {"tris": 20000, "texture": 1024, **cfg.get("meshes", {}).get("*", {}), **cfg.get("meshes", {}).get(name, {})}


def reduce(o, target, keep):
    """减面。keep：[x, y, z, 半径, 留多少] 的球（模型坐标），里面多留面；脸、手、眼周要写"""
    m = o.data
    tris = sum(len(p.vertices) - 2 for p in m.polygons)
    if not target or tris <= target:
        return tris
    # GLB 导进来的网格在贴图接缝处是断开的，不先焊上，减面会把缝拉开，露出背面，看着像一条条黑线和黑点
    weld = o.modifiers.new("web_weld", "WELD")
    weld.merge_threshold = 2e-6 * TALL
    with bpy.context.temp_override(object=o, active_object=o, selected_objects=[o]):
        bpy.ops.object.modifier_apply(modifier=weld.name)
    m = o.data
    tris = sum(len(p.vertices) - 2 for p in m.polygons)
    mod = o.modifiers.new("web", "DECIMATE")
    mod.ratio, mod.use_collapse_triangulate = target / tris, True
    if keep:
        co = read(m.vertices, "co", len(m.vertices) * 3).reshape(-1, 3) @ np.array(o.matrix_world)[:3, :3].T + np.array(o.matrix_world)[:3, 3]
        k = np.zeros(len(co))
        for x, y, z, r, *amount in keep:
            d = np.linalg.norm(co - [x, y, z], axis=1) / r
            k = np.maximum(k, np.clip((1.25 - d) / .5, 0, 1) * (amount[0] if amount else .5))
        g = o.vertex_groups.new(name="web_keep")
        w = np.round(1 - k, 2)
        for v in np.unique(w):
            g.add(np.where(w == v)[0].tolist(), float(v), "REPLACE")
        mod.vertex_group, mod.vertex_group_factor = g.name, cfg.get("keep_factor", .05)
    with bpy.context.temp_override(object=o, active_object=o, selected_objects=[o]):
        bpy.ops.object.modifier_apply(modifier=mod.name)
    return len(o.data.polygons)


SHADERS = {"BSDF_PRINCIPLED", "BSDF_DIFFUSE", "BSDF_GLOSSY", "BSDF_METALLIC", "BSDF_GLASS", "BSDF_REFRACTION", "BSDF_TRANSLUCENT", "BSDF_SHEEN", "BSDF_TOON", "SUBSURFACE_SCATTERING", "BSDF_TRANSPARENT", "EMISSION"}


def emission(nt, what):
    """把着色器都换成只发光的，好烘出 what：color 底色、alpha 透明、rm 粗糙和金属。节点组里面的也换。
    what 是 nrm 时只去掉透明、不换着色器：透明的地方烘不出法线，是一片灰，渐隐边上会变成一条脏线。返回有没有透明"""
    n, link = nt.nodes, nt.links.new
    clear = any(x.type == "BSDF_TRANSPARENT" for x in n)
    for x in [x for x in n if x.type == "GROUP" and x.node_tree and any(k.type == "SHADER" for k in x.outputs)]:
        x.node_tree = x.node_tree.copy()
        clear |= emission(x.node_tree, what)
    if what != "alpha":               # 和透明混在一起的，只取不透明那一边
        for x in [x for x in n if x.type == "MIX_SHADER"]:
            src = [s.links[0].from_socket for s in x.inputs[1:] if s.links]
            solid = [s for s in src if s.node.type != "BSDF_TRANSPARENT"]
            if len(src) == 2 and len(solid) == 1:
                for l in list(x.outputs[0].links):
                    link(solid[0], l.to_socket)
    if what == "nrm":
        for a in [x.inputs["Alpha"] for x in n if x.type in SHADERS and "Alpha" in x.inputs]:
            for l in list(a.links): nt.links.remove(l)
            a.default_value = 1
        return clear
    for x in [x for x in n if x.type in SHADERS]:
        e, a = n.new("ShaderNodeEmission"), x.inputs.get("Alpha")

        def feed(name, to, other):
            s = x.inputs.get(name)
            if s and s.links: link(s.links[0].from_socket, to)
            else: to.default_value = s.default_value if s else other
        if x.type == "BSDF_TRANSPARENT":
            e.inputs[0].default_value = (0, 0, 0, 1)
        elif what == "alpha":
            if a and a.links:
                link(a.links[0].from_socket, e.inputs[0]); clear = True
            else:
                v = a.default_value if a else 1
                e.inputs[0].default_value = (v, v, v, 1); clear |= v < .999
        elif what == "color":
            feed("Base Color" if "Base Color" in x.inputs else "Color", e.inputs[0], (.8, .8, .8, 1))
        else:
            j = n.new("ShaderNodeCombineColor")
            feed("Roughness", j.inputs[0], .6)
            feed("Metallic", j.inputs[1], 1. if x.type in ("BSDF_GLOSSY", "BSDF_METALLIC") else 0.)
            link(j.outputs[0], e.inputs[0])
        for l in list(x.outputs[0].links):
            link(e.outputs[0], l.to_socket)
    return clear


def plain(mat):
    """整个材质就是一个不带贴图的 Principled：返回它的颜色和粗糙度；不是就返回 None"""
    n = mat.node_tree.nodes
    out = next((x for x in n if x.type == "OUTPUT_MATERIAL" and x.is_active_output), None)
    p = out and out.inputs[0].links and out.inputs[0].links[0].from_node
    keys = dict(color="Base Color", roughness="Roughness", metallic="Metallic", alpha="Alpha")
    if not p or p.type != "BSDF_PRINCIPLED" or any(p.inputs[k].links for k in keys.values()):
        return None
    v = {k: p.inputs[i].default_value for k, i in keys.items()}
    return {**v, "color": list(v["color"])[:3]}


def unwrap(o, keep):
    """展一套新 UV（WebUV）。AI 模型自带的 UV 常有互相盖住的大三角，直接烘会串色。keep 里的部位单独展，分到 3 倍边长"""
    m = o.data
    mw = np.array(o.matrix_world)
    centre = read(m.polygons, "center", len(m.polygons) * 3).reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
    big = np.zeros(len(centre), bool)
    for x, y, z, r, *_ in keep or []:
        big |= np.linalg.norm(centre - [x, y, z], axis=1) < r
    if len(m.uv_layers) > 7:
        raise SystemExit(f"{o.name[4:]} 已经有 8 套 UV，删掉不用的再导")
    m.uv_layers.active = m.uv_layers.new(name="WebUV")       # 贴图照旧用原来那套取色，只是往新的这套上烘
    for part in (big, ~big):
        if part.any():
            m.polygons.foreach_set("select", part)
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.context.tool_settings.mesh_select_mode = (False, False, True)
            bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0)
            bpy.ops.object.mode_set(mode="OBJECT")
    uv = read(m.uv_layers["WebUV"].uv, "vector", len(m.loops) * 2).reshape(-1, 2)
    uv[np.repeat(big, read(m.polygons, "loop_total", len(m.polygons), "i4"))] *= 3
    m.uv_layers["WebUV"].uv.foreach_set("vector", uv.ravel())
    m.polygons.foreach_set("select", np.ones(len(m.polygons), bool))
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.pack_islands(rotate=False, margin=.002)
    bpy.ops.object.mode_set(mode="OBJECT")


def pixels(img):
    a = np.empty(img.size[0] * img.size[1] * 4, "f4")
    img.pixels.foreach_get(a)
    return a.reshape(img.size[1], img.size[0], 4)


def bake(o, size, tag, keep, high):
    """展新 UV，烘 t_名字_color / alpha / rm / nrm.png。high 是减面前的样子：法线从它身上取，低面数的手和脸才不会一棱一棱"""
    m = o.data
    bpy.ops.object.select_all(action="DESELECT")
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    unwrap(o, keep)
    original, done = [s.material for s in o.material_slots], []
    for what, px in (("color", size), ("alpha", size // 2), ("rm", size // 2), ("nrm", size)):
        clear, temp = False, []
        img = bpy.data.images.new("bake", px, px, alpha=False, float_buffer=False)
        img.colorspace_settings.name = "sRGB" if what == "color" else "Non-Color"
        for s, mat in zip(o.material_slots, original):
            c = mat.copy(); temp.append(c); s.material = c
            clear |= emission(c.node_tree, what)
            t = c.node_tree.nodes.new("ShaderNodeTexImage")
            t.image = img
            c.node_tree.nodes.active = t
        if what != "alpha" or clear:
            b = bpy.context.scene.render.bake
            b.margin, b.use_selected_to_active = max(4, px // 128), bool(high and what == "nrm")
            if what == "nrm":
                b.normal_space, b.normal_r, b.normal_g, b.normal_b = "OBJECT", "POS_X", "POS_Y", "POS_Z"
            if b.use_selected_to_active:
                for s, c in zip(high.material_slots, temp): s.material = c
                b.use_selected_to_active = False          # 先烘一遍低模自己的，等下补洞用
                bpy.ops.object.bake(type="NORMAL")
                own = pixels(img)
                b.use_selected_to_active = True
                b.use_cage, b.cage_extrusion, b.max_ray_distance = False, .004 * TALL, .008 * TALL
                high.hide_render = False
                high.select_set(True)
            r = bpy.ops.object.bake(type="NORMAL" if what == "nrm" else "EMIT")
            if r != {"FINISHED"}:
                raise SystemExit(f"{o.name[4:]} 的 {what} 没烘成：{r}")
            if b.use_selected_to_active:
                high.select_set(False)
                got = pixels(img)     # 贴片的开口边上射线会打空，留下一圈坏点，网页上是一条细线。方向长度不对的、连同旁边两格，换成低模的
                bad = np.abs(np.linalg.norm(got[..., :3] * 2 - 1, axis=2) - 1) > .06
                for _ in range(2):
                    bad[1:] |= bad[:-1].copy(); bad[:-1] |= bad[1:].copy(); bad[:, 1:] |= bad[:, :-1].copy(); bad[:, :-1] |= bad[:, 1:].copy()
                got[bad] = own[bad]
                img.pixels.foreach_set(got.ravel())
            img.filepath_raw, img.file_format = str(out / f"t_{tag}_{what}.png"), "PNG"
            img.save()
            if what == "color":
                if pixels(img)[..., :3].max() < .02:
                    warn(f"{o.name[4:]} 的底色烘出来全黑，看看材质是不是用了这里不认识的着色器")
            done.append(what)
            say("  烘", o.name[4:], what, px)
        for s, mat in zip(o.material_slots, original):
            s.material = mat
        for c in temp:
            bpy.data.materials.remove(c)
        bpy.data.images.remove(img)
    return done


sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.samples, sc.cycles.use_denoising = 1, False
sc.render.use_persistent_data = True      # 大贴图不用每烘一次就重新读一遍
prefs = bpy.context.preferences.addons.get("cycles")
if prefs:
    for kind in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
        try:
            prefs.preferences.compute_device_type = kind
            prefs.preferences.get_devices()
            if any(d.type == kind for d in prefs.preferences.devices):
                for d in prefs.preferences.devices: d.use = d.type == kind
                sc.cycles.device = "GPU"
                break
        except TypeError:
            pass

say("烘图用", sc.cycles.device)

# ---------------------------------------------------------------- 让视图和 F12 渲染看到的一样，再取算完修改器、形态键、实例的结果
layer = bpy.context.view_layer
if bpy.context.mode != "OBJECT":
    bpy.ops.object.mode_set(mode="OBJECT")
known = {o.name for o in bpy.data.objects}
for name in [n for n in [*cfg.get("meshes", {}), *cfg.get("strands", {})] if n != "*" and n not in known]:
    raise SystemExit(f"配置里的「{name}」在工程里找不到，现有：{sorted(known)}")
for name in cfg.get("strands", {}):
    if bpy.data.objects[name].type != "CURVES":
        raise SystemExit(f"配置 strands 里的「{name}」不是真实毛发（Hair Curves），是 {bpy.data.objects[name].type}。粒子毛发先转成曲线毛发")


def walk(c):
    yield c
    for x in c.children: yield from walk(x)


for c in bpy.data.collections: c.hide_viewport = c.hide_render
for c in walk(layer.layer_collection): c.hide_viewport = False
for o in bpy.data.objects:
    o.hide_viewport = o.hide_render
    for mod in o.modifiers:
        mod.show_viewport = mod.show_render
        if mod.type in ("SUBSURF", "MULTIRES"): mod.levels = mod.render_levels
    if any(p.settings.type == "HAIR" for p in o.particle_systems):
        warn(f"{o.name} 有粒子毛发，不会导出。先转成曲线毛发，再写进 strands")
for o in layer.objects: o.hide_set(False)
sc.render.simplify_subdivision = sc.render.simplify_subdivision_render
for g in bpy.data.node_groups:        # 毛发常用“是否视图”节点让视图只显示一成；这里要全部的
    for x in [x for x in g.nodes if x.type == "IS_VIEWPORT"]:
        for to in [l.to_socket for l in x.outputs[0].links]:
            no = g.nodes.new("FunctionNodeInputBool")
            no.boolean = False
            g.links.new(no.outputs[0], to)
layer.update()
dg = bpy.context.evaluated_depsgraph_get()
index = {"meshes": [], "strands": []}

parts = {}                            # 物体名 → [(位置, 网格)]。同一个物体的多个实例并成一件
twice = {i.object.original.name for i in dg.object_instances if i.is_instance and i.parent and i.parent.original == i.object.original}
for i in dg.object_instances:
    src = i.object.original
    if src.name in twice and src.type != "MESH" and not i.is_instance:
        continue                      # 曲线、文字会列两遍：自己一遍，算出来的网格一遍
    if i.object.type not in ("MESH", "CURVE", "SURFACE", "FONT", "META") or not i.show_self or rule(src.name).get("skip"):
        continue
    mesh = bpy.data.meshes.new_from_object(i.object, preserve_all_data_layers=True, depsgraph=dg)
    if not mesh or not len(mesh.polygons):
        continue
    for k, slot in enumerate(src.material_slots):
        if slot.link == "OBJECT" and k < len(mesh.materials): mesh.materials[k] = slot.material
    parts.setdefault(src.name, []).append((i.matrix_world.copy(), mesh))

for name in cfg.get("strands", {}):
    o = bpy.data.objects[name]
    if name not in layer.objects or not o.visible_get():
        warn(f"毛发 {name} 渲染不可见，没导出")
        continue
    c, own = o.evaluated_get(dg).data, cfg["strands"][name]
    P, n = len(c.points), len(c.curves)
    if not n:
        raise SystemExit(f"{name} 算完修改器一根毛都没有")
    mw = np.array(o.matrix_world)
    X = read(c.attributes["position"].data, "vector", P * 3).reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
    R = read(c.attributes["radius"].data, "value", P) if "radius" in c.attributes else np.full(P, 1e-4, "f4")
    size = read(c.curves, "points_length", n, "i4")
    if size.min() < 2:
        raise SystemExit(f"{name} 有只剩一个点的毛，先在 Blender 里删掉")
    if len(set(size)) > 1:            # 每根点数不一样：统一成一样多
        K = min(int(size.max()), 32)
        t = np.linspace(0, 1, K) * (size - 1)[:, None]
        a = np.minimum(t.astype(int), size[:, None] - 2)
        f, a = (t - a).astype("f4"), a + (np.cumsum(size) - size)[:, None]
        X, R = X[a] * (1 - f[..., None]) + X[a + 1] * f[..., None], R[a] * (1 - f) + R[a + 1] * f
    colour = own.get("colour_attribute") or next((a.name for a in c.attributes if a.domain == "CURVE" and a.data_type in ("FLOAT_COLOR", "BYTE_COLOR")), None)
    if colour and (colour not in c.attributes or c.attributes[colour].domain != "CURVE"):
        raise SystemExit(f"{name} 没有「{colour}」这个每根一个的颜色属性，有：{[a.name for a in c.attributes]}")
    if colour:
        C, where = read(c.attributes[colour].data, "color", n * 4).reshape(n, 4)[:, :3], colour
    else:
        node = next((x for m in o.data.materials if m and m.node_tree for x in m.node_tree.nodes if x.type in ("BSDF_PRINCIPLED", "BSDF_HAIR_PRINCIPLED", "BSDF_HAIR")), None)
        k = node and next((node.inputs[k] for k in ("Base Color", "Color") if k in node.inputs), None)
        one = own.get("colour") or (list(k.default_value)[:3] if k and not k.links else None)
        where = "配置" if own.get("colour") else "材质"
        if not one:
            one, where = [.2, .15, .12], "默认深棕"
            warn(f"毛发 {name} 没有每根的颜色，材质里的颜色又是连线算的，先用了深棕。在配置里写 colour: [r, g, b]（线性值）")
        C = np.tile(one, (n, 1)).astype("f4")
    np.savez(out / f"h_{safe(name)}.npz", X=web(X).reshape(n, -1, 3), R=R.reshape(n, -1) * float(np.cbrt(abs(np.linalg.det(mw[:3, :3])))), C=C)
    index["strands"].append(name)
    say("毛发", name, n, "根", X.size // 3 // n, "点", "颜色取自", where)

# ---------------------------------------------------------------- 列出没导出的，免得少了东西没人发现
for o in bpy.data.objects:
    if o.name in parts or o.name in cfg.get("strands", {}) or rule(o.name).get("skip") or o.type not in ("MESH", "CURVE", "CURVES", "SURFACE", "FONT", "META"):
        continue
    why = "真实毛发，没写进配置的 strands" if o.type == "CURVES" and not o.hide_render else "相机图标关着，渲染不可见" if o.hide_render else "所在集合被排除或不渲染" if o.name not in layer.objects or not o.visible_get() else "没有面"
    notes.append(f"没导出 {o.name}：{why}")
if not parts:
    raise SystemExit("一个能渲染的网格都没有：\n" + "\n".join(notes))
for o in bpy.data.objects: o.hide_render = True          # 从这里起只渲染下面新建的副本，原来的都不动
todo = []
for name, items in parts.items():
    where, mesh = items[0]
    if len(items) > 1:
        bm = bmesh.new()
        for w, x in items:
            x.transform(w)
            if w.determinant() < 0: x.flip_normals()
            bm.from_mesh(x)
        bm.to_mesh(mesh)
        bm.free()
        where = where.Identity(4)
        say("  并成一件", name, len(items), "个实例")
    o = bpy.data.objects.new("web " + name, mesh)
    sc.collection.objects.link(o)
    o.matrix_world = where
    todo.append((name, o))
layer.update()
corners = [o.matrix_world @ Vector(c) for _, o in todo for c in o.bound_box]
TALL = max(c.z for c in corners) - min(c.z for c in corners)
GREY = bpy.data.materials.new("web grey")
if not GREY.node_tree: GREY.use_nodes = True
tags = set()
for name, o in todo:
    r, tag = rule(name), safe(name)
    while tag in tags: tag += "_"      # “左 耳”和“左_耳”会变成同一个文件名
    tags.add(tag)
    if not o.data.materials:
        paint = o.data.color_attributes.active_color
        mat = GREY
        if paint:                     # 扫描来的常常只有顶点色、没有材质
            mat = GREY.copy()
            v = mat.node_tree.nodes.new("ShaderNodeVertexColor")
            v.layer_name = paint.name
            mat.node_tree.links.new(v.outputs[0], next(x for x in mat.node_tree.nodes if x.type == "BSDF_PRINCIPLED").inputs["Base Color"])
        else:
            warn(f"{name} 没有材质，先用了灰色")
        o.data.materials.append(mat)
    for k, mat in enumerate(o.data.materials):
        if not mat or not mat.node_tree: o.data.materials[k] = GREY      # 空的材质槽
    before, high = sum(len(p.vertices) - 2 for p in o.data.polygons), None
    if r.get("tris") and before > r["tris"] * 1.2:
        high = o.copy()
        high.data = o.data.copy()
        sc.collection.objects.link(high)
    after = reduce(o, r.get("tris"), r.get("keep"))
    for _, other in todo:             # 别的物体不进渲染，烘得快好几倍
        other.hide_render = other is not o
    m = o.data
    used = sorted(set(read(m.polygons, "material_index", len(m.polygons), "i4").clip(0, len(m.materials) - 1).tolist()))
    flat, done = plain(m.materials[used[0]]) if len(used) == 1 else None, []
    if r.get("texture", 1024) and (not flat or "texture" in cfg.get("meshes", {}).get(name, {})):
        done = bake(o, r.get("texture", 1024), tag, r.get("keep"), high)
    elif not flat:
        flat = plain(m.materials[used[0]])
        warn(f"{name} 的 texture 写了 0，但材质不止一个颜色，只取了第一个材质")
    flat = flat or {"color": [.8, .8, .8], "roughness": .6, "metallic": 0., "alpha": 1.}
    if high:
        spare = high.data
        bpy.data.objects.remove(high)
        bpy.data.meshes.remove(spare)
    m.calc_loop_triangles()
    t = len(m.loop_triangles)
    mw = np.array(o.matrix_world)
    co = read(m.vertices, "co", len(m.vertices) * 3).reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
    no = read(m.vertices, "normal", len(m.vertices) * 3).reshape(-1, 3) @ np.linalg.inv(mw[:3, :3])
    tri = read(m.loop_triangles, "vertices", t * 3, "i4").reshape(-1, 3)
    if np.linalg.det(mw[:3, :3]) < 0: tri = tri[:, ::-1]
    layer = m.uv_layers.get("WebUV") or (m.uv_layers[0] if m.uv_layers else None)
    uv = read(layer.uv, "vector", len(m.loops) * 2).reshape(-1, 2)[read(m.loop_triangles, "loops", t * 3, "i4")].reshape(-1, 3, 2) if layer else np.zeros((t, 3, 2), "f4")
    if done:                          # 展开后不到一两个像素的碎三角，贴图上没有它的位置，会显成黑点：借旁边大三角的颜色
        e1, e2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
        area = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 2
        edge = np.max([np.linalg.norm(e, axis=1) for e in (e1, e2, e2 - e1)], 0)
        thin = area / (edge + 1e-12) * r.get("texture", 1024) < .6
        if thin.any() and not thin.all():
            mid, wide = co[tri].mean(1), np.where(~thin)[0]
            tree = KDTree(len(wide))
            for k, v in enumerate(mid[wide]): tree.insert(v, k)
            tree.balance()
            uv = uv.copy()
            uv[thin] = uv[wide[[tree.find(v)[1] for v in mid[thin]]]].mean(1)[:, None]
            say("  借色的碎三角", int(thin.sum()))
    if np.linalg.det(mw[:3, :3]) < 0: uv = uv[:, ::-1]
    turn = AXES @ (mw[:3, :3] / np.cbrt(abs(np.linalg.det(mw[:3, :3]))))      # 烘出来的法线在物体坐标里，网页里要转过去
    np.savez(out / f"m_{tag}.npz", P=web(co), N=web(no / (np.linalg.norm(no, axis=1, keepdims=True) + 1e-12)), F=tri, U=uv, turn=turn.astype("f4"))
    index["meshes"].append(dict(name=name, tag=tag, baked=done, **{k: r.get(k, v) for k, v in flat.items()}))
    say("网格", name, before, "→", after, "面", "烘了" if done else "单色", " ".join(done))
(out / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf8")
say("导出完成，原工程没有保存")
if notes:
    print(f"\n要看一眼的 {len(notes)} 条：\n  " + "\n  ".join(notes), flush=True)
