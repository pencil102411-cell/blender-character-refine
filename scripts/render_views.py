"""固定机位出检查图。只渲染，不保存工程。
blender -b 模型.blend --python-exit-code 1 -P render_views.py -- views.json 输出目录 [视角…] [选项]
  不写视角名就出 views.json 里 "default" 列的那几张；写 all 出全部
  --hide 头发,墨镜      名字里带这些字的物体不渲染（检查底模时藏头发用）
  --prefix v2_          输出文件名前缀，方便和别的版本并排
  --clay                全部换成灰模材质，只看形状
  --flat                关掉灯，只留均匀环境光：暗斑还在就是贴图或校色的问题，不是阴影
  --depth               另存 前缀视角_depth.npy（离相机的距离，单位也是像素，背景是 inf），给 contour_error.py 用
  --scene-lights        用工程自带的灯，不加本脚本的五盏
  --samples 32          采样数
  --save 新版.blend      把这五盏灯、环境、色彩管理和第一个视角的机位存进一个新工程，交付时用；打开就能按 F12 出同样的图
views.json 的写法见 assets/views_example.json。az 是相机绕角色转的角度：0 正面，正数转向角色自己的左手边。
检查图和校色都依赖这套灯，换了灯要重校。
"""
import bpy, sys, os
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from views import load_views, basis, wh


def parse(a):
    o = {"hide": [], "prefix": "", "clay": False, "flat": False, "depth": False, "scene-lights": False, "samples": 32, "save": ""}
    pos, i = [], 0
    while i < len(a):
        if a[i].startswith("--"):
            k = a[i][2:]
            if k not in o:
                raise SystemExit("不认识的选项 " + a[i])
            if isinstance(o[k], bool):
                o[k] = True
            else:
                i += 1
                o[k] = a[i].split(",") if k == "hide" else int(a[i]) if k == "samples" else a[i]
        else:
            pos.append(a[i])
        i += 1
    return pos, o


def place(o, front, az, el, target, dist):
    d, r, u = basis(front, az, el)
    m = o.matrix_world.copy()
    for i in range(3):
        m[i][0], m[i][1], m[i][2], m[i][3] = r[i], u[i], d[i], target[i] + d[i] * dist
    m[3][0] = m[3][1] = m[3][2] = 0
    m[3][3] = 1
    o.matrix_world = m


LIGHTS = [("左前主光", 32, 28, 9, .8, (1, .97, .95)), ("右前补光", -50, 10, 2.2, 1.2, (.9, .93, 1)), ("左后暖光", 150, 35, 11, .5, (1, .78, .66)),
          ("右后冷光", -150, 35, 8, .5, (.75, .8, 1)), ("正面柔光", 4, -14, 2.6, 1.0, (1, .97, .95))]


def main():
    pos, o = parse(sys.argv[sys.argv.index("--") + 1:])
    cfg, V = load_views(pos[0])
    out, names = os.path.abspath(pos[1]), pos[2:] or cfg.get("default", ["front", "l35", "r35", "full"])
    if names == ["all"]:
        names = list(V)
    bad = [n for n in names if n not in V]
    if bad:
        raise SystemExit(f"没有这些视角：{bad}；可用：{list(V)}")
    if o["save"] and (os.path.exists(o["save"]) or o["hide"] or o["clay"] or o["flat"] or o["scene-lights"]):
        raise SystemExit("--save 要写一个还不存在的文件名，并且不能和 --hide、--clay、--flat、--scene-lights 一起用")
    os.makedirs(out, exist_ok=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    p = bpy.context.preferences.addons["cycles"].preferences
    for t in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            p.compute_device_type = t
            p.get_devices()
            if any(d.type == t for d in p.devices):
                break
        except TypeError:
            continue
    for d in p.devices:
        d.use = d.type != "CPU"
    s.cycles.device = "GPU" if any(d.use for d in p.devices) else "CPU"
    s.cycles.samples, s.cycles.use_denoising, s.cycles.adaptive_threshold, s.cycles.max_bounces, s.cycles.transmission_bounces = o["samples"], True, .04, 8, 6
    s.render.use_persistent_data = True
    s.render.resolution_percentage = 100
    s.view_settings.view_transform, s.view_settings.exposure, s.view_settings.look = "Standard", cfg.get("exposure", .45), "None"
    height = cfg["body"]["size"] / 1.08
    k = height / .98  # 灯是按全高 0.98 单位调的，别的尺寸等比放大
    front = cfg.get("front", "-Y")
    if not o["scene-lights"]:
        for x in bpy.data.objects:
            if x.type == "LIGHT":
                x.hide_render = True
        w = bpy.data.worlds.new("检查_环境")
        s.world = w
        w.use_nodes = True
        b = [n for n in w.node_tree.nodes if n.type == "BACKGROUND"][0]
        b.inputs[0].default_value, b.inputs[1].default_value = (.42, .42, .44, 1), 1.6 if o["flat"] else .62
    lights = []
    if not (o["scene-lights"] or o["flat"]):
        for n, az, el, e, sz, c in LIGHTS:
            d = bpy.data.lights.new("检查_" + n, "AREA")
            d.energy, d.shape, d.size, d.color = e * k * k, "DISK", sz * k, c
            x = bpy.data.objects.new("检查_" + n, d)
            s.collection.objects.link(x)
            lights.append((x, az, el))
    if o["clay"]:
        m = bpy.data.materials.new("检查_灰模")
        m.use_nodes = True
        b = [n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"][0]
        b.inputs["Base Color"].default_value, b.inputs["Roughness"].default_value = (.6, .6, .6, 1), .7
        s.view_layers[0].material_override = m
    hid = [x for x in bpy.data.objects if any(h and h in x.name for h in o["hide"])]
    for x in hid:
        x.hide_render = True
    if o["hide"]:
        print("藏起来的物体：", [x.name for x in hid] or "没有匹配到，检查名字")
    cam = bpy.data.objects.new("检查_机位", bpy.data.cameras.new("检查_机位"))
    s.collection.objects.link(cam)
    s.camera, cam.data.type, cam.data.clip_end, cam.data.clip_start = cam, "ORTHO", 100 * k, .001 * k
    lc = cfg.get("light_center", cfg["head"]["center"])
    vl = s.view_layers[0]
    for n in names:
        v = V[n]
        follow = v["az"] if abs(v["az"]) >= 80 else 0  # 侧面和背面让灯跟着机位转，否则和原图的打光对不上
        for x, az, el in lights:
            place(x, front, az + follow, el, lc, 1.3 * k)
        dist = 4 * k
        place(cam, front, v["az"], v["el"], v["t"], dist)
        r = wh(v)
        cam.data.sensor_fit = "VERTICAL"
        cam.data.ortho_scale, s.render.resolution_x, s.render.resolution_y = v["size"], r[0], r[1]
        im = s.render.image_settings
        if hasattr(im, "media_type"):
            im.media_type = "IMAGE"
        im.file_format, im.color_mode = "PNG", "RGB"
        f = os.path.join(out, f"{o['prefix']}{n}")
        s.render.filepath = f + ".png"
        if os.path.exists(f + ".png"):
            os.remove(f + ".png")  # 先清掉旧图，渲染失败时不会对着旧图下结论
        bpy.ops.render.render(write_still=True)
        if not os.path.exists(f + ".png"):
            raise SystemExit("图没写出来：" + f + ".png")
        if o["depth"]:
            keep = s.cycles.samples, s.cycles.use_denoising
            s.cycles.samples, s.cycles.use_denoising, vl.use_pass_z = 1, False, True
            if hasattr(im, "media_type"):
                im.media_type = "MULTI_LAYER_IMAGE"
            im.file_format, im.color_depth = "OPEN_EXR_MULTILAYER", "32"
            s.render.filepath = f + "_z.exr"
            bpy.ops.render.render(write_still=True)
            np.save(f + "_depth.npy", read_z(f + "_z.exr") / (v["size"] / r[1]))
            os.remove(f + "_z.exr")
            vl.use_pass_z, (s.cycles.samples, s.cycles.use_denoising) = False, keep
        print("出图", f + ".png", flush=True)
    if o["save"]:
        v = V[names[0]]
        place(cam, front, v["az"], v["el"], v["t"], 4 * k)
        cam.data.ortho_scale, (s.render.resolution_x, s.render.resolution_y) = v["size"], wh(v)
        for x, az, el in lights:
            place(x, front, az, el, lc, 1.3 * k)
        for x in [cam] + [q[0] for q in lights]:
            x.name = x.name.replace("检查_", "")
        w.name, s.cycles.samples, s.render.filepath = "环境", 128, "//"
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(o["save"]), compress=True)
        print("已存", o["save"])


def read_z(path):
    import OpenImageIO as oi
    i, k = oi.ImageInput.open(path), 0
    if i is None:
        raise SystemExit("深度图没写出来：" + path)
    while i.seek_subimage(k, 0):
        sp = i.spec()
        for j, c in enumerate(sp.channelnames):
            if c.endswith("Depth.Z") or c.endswith("Depth.V") or c == "Z":
                z = np.array(i.read_image(k, 0, 0, sp.nchannels, "float"))[:, :, j]
                i.close()
                return np.where(z > 1e9, np.inf, z).astype("f4")
        k += 1
    raise SystemExit("深度通道没找到")


if __name__ == "__main__":
    main()
