# 头部各方向正交图：底色（不含调色）、调色系数、位置，全部线性 EXR
import bpy,sys,math,numpy as np
from mathutils import Vector,Matrix
W=sys.argv[-1]; sc=bpy.context.scene
for l in [o for o in bpy.data.objects if o.type=="LIGHT"]: bpy.data.objects.remove(l)
for b in [n for n in sc.world.node_tree.nodes if n.type=="BACKGROUND"]: b.inputs[1].default_value=0
for o in bpy.data.objects:
    if o.name.startswith(("墨镜","耳环")): o.hide_render=True
sc.render.engine="CYCLES"; sc.cycles.use_denoising=False; sc.cycles.samples=16; sc.cycles.use_adaptive_sampling=False; sc.cycles.transparent_max_bounces=12; sc.render.film_transparent=True; sc.view_settings.view_transform="Raw"; sc.view_settings.exposure=0
sc.render.image_settings.file_format="OPEN_EXR"; sc.render.image_settings.color_depth="32"; sc.render.image_settings.color_mode="RGBA"; sc.render.resolution_percentage=100
c=bpy.data.cameras.new("a"); co=bpy.data.objects.new("a",c); sc.collection.objects.link(co); c.type="ORTHO"; c.clip_end=50; sc.camera=co
VIEW={"F":(0,0,(-.09,0,.385),.16,3200),"L":(68,0,(-.10,0,.385),.18,1800),"R":(-68,0,(-.10,0,.385),.18,1800),"U":(0,-58,(-.09,0,.345),.14,1400),"B":(180,0,(-.10,0,.385),.18,900),"T":(0,80,(-.10,0,.40),.18,900)}
def shot(k,tag):
    az,el,t,s_,px=VIEW[k]; a,e=math.radians(az),math.radians(el); d=Vector((math.cos(a)*math.cos(e),math.sin(a)*math.cos(e),math.sin(e))); R=Vector((-math.sin(a),math.cos(a),0)); U=d.cross(R); t=Vector(t)
    co.matrix_world=Matrix(((R.x,U.x,d.x,t.x+3*d.x),(R.y,U.y,d.y,t.y+3*d.y),(R.z,U.z,d.z,t.z+3*d.z),(0,0,0,1))); c.ortho_scale=s_; sc.render.resolution_x=sc.render.resolution_y=px; sc.render.filepath=f"{W}/map_{k}_{tag}.exr"; bpy.ops.render.render(write_still=True)
mats=[m for m in bpy.data.materials if m.node_tree]; tones=[]; emis=[]
for m in mats:
    nt=m.node_tree
    for n in [n for n in nt.nodes if n.type=="BSDF_PRINCIPLED"]:
        e=nt.nodes.new("ShaderNodeEmission"); b=n.inputs["Base Color"]
        if b.links: nt.links.new(b.links[0].from_socket,e.inputs[0])
        else: e.inputs[0].default_value=b.default_value
        emis.append((nt,e,b.links[0].from_socket if b.links else None,tuple(b.default_value)))
        for l in list(n.outputs[0].links): nt.links.new(e.outputs[0],l.to_socket)
    for n in nt.nodes:
        if n.type=="MIX" and n.blend_type=="MULTIPLY" and any(l.from_node.type=="ATTRIBUTE" and l.from_node.attribute_name=="脸部调色" for i in n.inputs for l in i.links): tones.append((nt,n)); print("tone",m.name,n.inputs[0].default_value)
for nt,n in tones: n.inputs[0].default_value=0
for k in VIEW: shot(k,"col")
# 调色：输出属性本身（没有该属性的部件输出 1）
for nt,e,src,dv in emis:
    for l in list(e.inputs[0].links): nt.links.remove(l)
    a=[n for t,n in tones if t==nt]
    if a:
        at=[l.from_node for i in a[0].inputs for l in i.links if l.from_node.type=="ATTRIBUTE"][0]; nt.links.new(at.outputs["Color"],e.inputs[0])
    else: e.inputs[0].default_value=(1,1,1,1)
for k in("F","L","R","U"): shot(k,"tone")
# 位置：只要本体、耳朵、领口
for o in bpy.data.objects:
    if o.name in("额头","脖子_侧面"): o.hide_render=True
p=bpy.data.materials.new("pos"); p.use_nodes=True; nt=p.node_tree; nt.nodes.clear(); g=nt.nodes.new("ShaderNodeNewGeometry"); e=nt.nodes.new("ShaderNodeEmission"); o_=nt.nodes.new("ShaderNodeOutputMaterial"); nt.links.new(g.outputs["Position"],e.inputs[0]); nt.links.new(e.outputs[0],o_.inputs[0])
bpy.context.view_layer.material_override=p; sc.cycles.samples=1; sc.cycles.pixel_filter_type="BOX"; sc.cycles.filter_width=.01
for k in VIEW: shot(k,"pos")
print("ok")
