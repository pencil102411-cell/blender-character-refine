import bpy,sys,json,math,os
from mathutils import Vector
s_,which=sys.argv[sys.argv.index("--")+1:][:2]; s=bpy.context.scene; s.render.engine="CYCLES"
p=bpy.context.preferences.addons["cycles"].preferences
for t in("OPTIX","CUDA"):
    try: p.compute_device_type=t; p.get_devices(); break
    except Exception as e: print(e)
for d in p.devices: d.use=d.type!="CPU"
s.cycles.device="GPU"; s.cycles.samples=32; s.cycles.use_denoising=True; s.cycles.adaptive_threshold=.04; s.cycles.max_bounces=8; s.cycles.transmission_bounces=6; s.render.use_persistent_data=True; s.view_settings.view_transform="Standard"; s.view_settings.exposure=.45
w=bpy.data.worlds.new("w"); s.world=w; b=[n for n in w.node_tree.nodes if n.type=="BACKGROUND"][0]; b.inputs[0].default_value=(.42,.42,.44,1); b.inputs[1].default_value=.62
cam=bpy.data.objects.new("c",bpy.data.cameras.new("c")); s.collection.objects.link(cam); s.camera=cam; cam.data.type="ORTHO"
def at(o,az,el,t,d):
    a,e=math.radians(az+90),math.radians(el); v=Vector((math.sin(a)*math.cos(e),-math.cos(a)*math.cos(e),math.sin(e))); o.location=Vector(t)+v*d; o.rotation_euler=(-v).to_track_quat("-Z","Y").to_euler()
LG=[]
for az,el,e,sz,c in((32,28,9,.8,(1,.97,.95)),(-50,10,2.2,1.2,(.9,.93,1)),(150,35,11,.5,(1,.78,.66)),(-150,35,8,.5,(.75,.8,1)),(4,-14,2.6,1.0,(1,.97,.95))):
    l=bpy.data.objects.new("l",bpy.data.lights.new("l","AREA")); l.data.energy=e; l.data.shape="DISK"; l.data.size=sz; l.data.color=c; LG.append(l); s.collection.objects.link(l); at(l,az,el,(-.05,0,.25),1.3)
V=sys.argv[sys.argv.index("--")+3:]; import time; T0=time.time()
if "nohair" in V:
    V.remove("nohair"); which+="_nh"
    for o in bpy.data.objects:
        if o.type=="CURVES": o.hide_render=True
if "noglass" in V:
    V.remove("noglass")
    for o in bpy.data.objects:
        if o.name.startswith("墨镜"): o.hide_render=True
EA={}
for k_,y_,g_ in(("L",.044,1),("R",-.0445,-1)):
    for m_,az_,el_ in(("f",0,0),("q",35*g_,0),("s",80*g_,0),("b",140*g_,0),("u",35*g_,-35)): EA["e"+k_+m_]=("e"+k_+m_,az_,el_,(-.115,y_,.362),.045,600,600)
EA.update({"fp":("fp",0,0,(-.06,0,.375),.15,1000,1000),"fp35":("fp35",35,0,(-.07,0,.365),.15,900,900),"fp90":("fp90",90,0,(-.09,0,.365),.15,900,900),"nf":("nf",0,0,(-.1,0,.33),.10,800,800),"ns":("ns",90,0,(-.1,0,.33),.10,800,800),"nr":("nr",-90,0,(-.1,0,.33),.10,800,800),"nq":("nq",35,0,(-.1,0,.33),.10,800,800),"nu":("nu",20,-25,(-.1,0,.33),.10,800,800)})
VV={**EA,"part":("part",0,30,(-.075,0,.468),.07,800,800),"coat":("coat",0,0,(-.05,0,.115),.38,1000,1000),"csid":("csid",75,5,(-.1,0,.12),.40,1000,1000),"f":("f",0,0,(-.06,0,.39),.22,1000,1000),"l":("l",35,0,(-.07,0,.39),.22,1000,1000),"r":("r",-35,0,(-.07,0,.39),.22,1000,1000),"full":("full",0,0,(0,0,0),1.06,900,1200),"34":("34",40,8,(0,0,0),1.12,900,1200),"top":("top",0,0,(-.1,0,.22),.62,1000,1000),"back":("back",180,3,(-.15,0,.22),.62,1000,1000),"side":("side",88,3,(-.14,0,.22),.62,1000,1000),"lock":("lock",35,0,(-.075,.045,.375),.07,700,700),"neck":("neck",35,8,(-.117,.067,.306),.11,800,800),"part":("part",0,35,(-.09,0,.47),.12,800,800),"bl":("bl",135,20,(-.2,.03,.24),.40,900,900),"br":("br",-135,20,(-.2,-.03,.24),.40,900,900),"up":("up",0,45,(-.14,0,.32),.46,900,900),"ends":("ends",0,0,(-.05,0,.12),.18,900,900),"tip":("tip",180,3,(-.2,0,.06),.22,1000,1000),"bang":("bang",0,0,(-.05,0,.415),.10,1000,1000)}
if "额头" in bpy.data.objects: q_=bpy.data.objects["额头"]; q_.visible_shadow=False; q_.visible_diffuse=False; q_.visible_glossy=False
sh=[VV[k] for k in V]
for n,az,el,t,sc,rx,ry in sh:
    if n in("back","side","tip"):   # 背面、侧面把灯跟着机位转，和原图的打光一致
        for i_,(a0,e0) in enumerate(((32,28),(-50,10),(150,35),(-150,35),(4,-14))): at(LG[i_],a0+az,e0,(-.05,0,.25),1.3)
    at(cam,az,el,t,4); cam.data.ortho_scale=sc; s.render.resolution_x,s.render.resolution_y=rx,ry; s.render.filepath=f"{s_}/h/{which}_{n}.png"; bpy.ops.render.render(write_still=True)
