# v3 身体：最终底色、粗糙度/金属度、法线（物体空间），烘到它自己的展开图上（4096）
import bpy,sys,time,numpy as np
W=sys.argv[-1]; t0=time.time(); sc=bpy.context.scene; o=bpy.data.objects["成员D_修脸"]; print("材质",[m.name for m in o.data.materials],"UV",[u.name for u in o.data.uv_layers],"修改器",[m.name for m in o.modifiers])
sc.render.engine="CYCLES"; p=bpy.context.preferences.addons["cycles"].preferences; p.compute_device_type="OPTIX" if "OPTIX" in [x[0] for x in p.get_device_types(bpy.context)] else "CUDA"; p.get_devices(); [setattr(d,"use",True) for d in p.devices]; sc.cycles.device="GPU"; sc.cycles.samples=1; sc.cycles.use_denoising=False
for q in bpy.data.objects:
    if q!=o: q.hide_render=True
bpy.context.view_layer.objects.active=o; [x.select_set(x==o) for x in bpy.context.view_layer.objects]; o.data.uv_layers.active=o.data.uv_layers["UVMap"]
sc.render.bake.margin=6; sc.render.bake.use_clear=True
ims={k:bpy.data.images.new("bk_"+k,4096,4096,float_buffer=True) for k in("col","orm","nor")}
def target(k):
    for m in o.data.materials: n=m.node_tree.nodes.get("BK") or m.node_tree.nodes.new("ShaderNodeTexImage"); n.name="BK"; n.image=ims[k]; m.node_tree.nodes.active=n
def bake(k,**a): target(k); bpy.ops.object.bake(**a); a_=np.empty(4096*4096*4,"f4"); ims[k].pixels.foreach_get(a_); np.save(f"{W}/bk_{k}.npy",a_.reshape(4096,4096,4)[...,:3].astype("f2")); print(k,round(time.time()-t0,1),flush=True)
bake("nor",type="NORMAL",normal_space="OBJECT")
em=[]
for m in o.data.materials:
    nt=m.node_tree
    for n in [n for n in nt.nodes if n.type=="BSDF_PRINCIPLED"]:
        e=nt.nodes.new("ShaderNodeEmission"); em.append((nt,n,e)); [nt.links.new(e.outputs[0],l.to_socket) for l in list(n.outputs[0].links)]
        for nm in("Base Color","Roughness","Metallic"): i=n.inputs[nm]; print(m.name,nm,"<-",(i.links[0].from_node.type,i.links[0].from_node.label or i.links[0].from_node.name) if i.links else i.default_value)
def src(nt,n,nm,to):
    i=n.inputs[nm]; [nt.links.remove(l) for l in list(to.links)]
    if i.links: nt.links.new(i.links[0].from_socket,to)
    else: v=i.default_value; to.default_value=v if hasattr(to.default_value,"__len__")==hasattr(v,"__len__") else ((v,v,v,1) if hasattr(to.default_value,"__len__") else v[0])
for nt,n,e in em: src(nt,n,"Base Color",e.inputs[0])
bake("col",type="EMIT")
for nt,n,e in em: c=nt.nodes.new("ShaderNodeCombineColor"); src(nt,n,"Roughness",c.inputs[1]); src(nt,n,"Metallic",c.inputs[2]); [nt.links.remove(l) for l in list(e.inputs[0].links)]; nt.links.new(c.outputs[0],e.inputs[0])
bake("orm",type="EMIT"); print("ok",round(time.time()-t0,1))
