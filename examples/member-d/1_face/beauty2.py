import bpy,sys,json,math,os
from mathutils import Vector
s_,which=sys.argv[sys.argv.index("--")+1:][:2]; s=bpy.context.scene; s.render.engine="CYCLES"
p=bpy.context.preferences.addons["cycles"].preferences
for t in("OPTIX","CUDA"):
    try: p.compute_device_type=t; p.get_devices(); break
    except Exception as e: print(e)
for d in p.devices: d.use=d.type!="CPU"
s.cycles.device="GPU"; s.cycles.samples=64; s.cycles.use_denoising=True; s.view_settings.view_transform="Standard"; s.view_settings.exposure=.45
w=bpy.data.worlds.new("w"); s.world=w; b=[n for n in w.node_tree.nodes if n.type=="BACKGROUND"][0]; b.inputs[0].default_value=(.42,.42,.44,1); b.inputs[1].default_value=.75
cam=bpy.data.objects.new("c",bpy.data.cameras.new("c")); s.collection.objects.link(cam); s.camera=cam; cam.data.type="ORTHO"
def at(o,az,el,t,d):
    a,e=math.radians(az+90),math.radians(el); v=Vector((math.sin(a)*math.cos(e),-math.cos(a)*math.cos(e),math.sin(e))); o.location=Vector(t)+v*d; o.rotation_euler=(-v).to_track_quat("-Z","Y").to_euler()
for az,el,e,sz,c in((32,28,9,.8,(1,.97,.95)),(-50,10,2.2,1.2,(.9,.93,1)),(150,35,11,.5,(1,.78,.66)),(-150,35,8,.5,(.75,.8,1))):
    l=bpy.data.objects.new("l",bpy.data.lights.new("l","AREA")); l.data.energy=e; l.data.size=sz; l.data.color=c; s.collection.objects.link(l); at(l,az,el,(-.05,0,.25),1.3)
sh={"c":[("o_f",0,0,(-.06,0,.39),.22,1100,1100)],"a":[("b_f",0,0,(-.06,0,.39),.22,1100,1100),("b_l",35,0,(-.07,0,.39),.22,1100,1100),("b_r",-35,0,(-.07,0,.39),.22,1100,1100)],"b":[("b_full",0,0,(0,0,0),1.06,900,1200),("b_34",40,8,(0,0,0),1.12,900,1200)]}[which]
for n,az,el,t,sc,rx,ry in sh:
    at(cam,az,el,t,4); cam.data.ortho_scale=sc; s.render.resolution_x,s.render.resolution_y=rx,ry; s.render.filepath=f"{s_}/out/{n}.png"; bpy.ops.render.render(write_still=True)
