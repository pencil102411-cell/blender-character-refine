# blender -b scene.blend -P shots.py -- shots.json outdir
import bpy, sys, json, math, os
from mathutils import Vector, Euler
cfg, outd = sys.argv[sys.argv.index("--")+1:][:2]
cfg=json.load(open(cfg,encoding="utf-8")); s=bpy.context.scene
s.render.engine="BLENDER_EEVEE"; s.eevee.taa_render_samples=32
try: s.eevee.use_raytracing=False
except Exception: pass
s.view_settings.view_transform=cfg.get("vt","Standard"); s.render.image_settings.file_format="PNG"
w=bpy.data.worlds.new("w"); s.world=w; w.use_nodes=True
bg=[n for n in w.node_tree.nodes if n.type=="BACKGROUND"][0]; bg.inputs[0].default_value=(.55,.55,.56,1); bg.inputs[1].default_value=cfg.get("world",.8)
cam=bpy.data.objects.new("cam",bpy.data.cameras.new("cam")); s.collection.objects.link(cam); s.camera=cam; cam.data.type="ORTHO"; cam.data.clip_end=100
lights=[]
for az,el,e in ((-40,35,2.4),(45,20,1.0),(180,40,1.2)):
    l=bpy.data.objects.new("l",bpy.data.lights.new("l","SUN")); l.data.energy=e*cfg.get("light",1); l.data.angle=.15; s.collection.objects.link(l); lights.append((l,az,el))
def aim(o,az,el,tgt,d=5):
    a,e=math.radians(az),math.radians(el)
    v=Vector((math.sin(a)*math.cos(e),-math.cos(a)*math.cos(e),math.sin(e)))
    o.location=Vector(tgt)+v*d; o.rotation_euler=(-v).to_track_quat("-Z","Y").to_euler()
if cfg.get("clay"):
    m=bpy.data.materials.new("clay"); m.use_nodes=True
    b=[n for n in m.node_tree.nodes if n.type=="BSDF_PRINCIPLED"][0]; b.inputs["Base Color"].default_value=(.6,.6,.6,1); b.inputs["Roughness"].default_value=.7
    s.view_layers[0].material_override=m
off=cfg.get("front_az",0)
for h in cfg["shots"]:
    az=h["az"]+off; aim(cam,az,h.get("el",0),h["t"]); cam.data.ortho_scale=h["scale"]
    for l,a,e in lights: aim(l,az+a,e,h["t"])
    s.render.resolution_x,s.render.resolution_y=h.get("res",[900,1200]); s.render.filepath=os.path.join(outd,h["name"]+".png"); bpy.ops.render.render(write_still=True)
print("@@JSON@@done")
