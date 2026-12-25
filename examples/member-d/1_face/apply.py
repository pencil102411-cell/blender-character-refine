import bpy,sys,numpy as np
s,hair,out=sys.argv[sys.argv.index("--")+1:][:3]; hair=float(hair); z=np.load(s+"/out/fix.npz")
o=[o for o in bpy.data.objects if o.type=="MESH"][0]; m=o.data; Mi=np.linalg.inv(np.array(o.matrix_world))
v=z["v"]@Mi[:3,:3].T+Mi[:3,3]; m.vertices.foreach_set("co",v.astype(np.float32).ravel()); m.update()
n=z["n"]@np.array(o.matrix_world)[:3,:3]; m.normals_split_custom_set_from_vertices(n.astype(np.float32))
for k in("wf","wm","wh"):
    a=m.attributes.new(k,"FLOAT","POINT"); a.data.foreach_set("value",z[k])
# 颜色匹配：过渡带皮肤的 Tripo 颜色 -> 原图颜色
img=[i for i in bpy.data.images if i.name.startswith("Color")][0]; W,H=img.size; px=np.empty(W*H*4,np.float32); img.pixels.foreach_get(px); px=px.reshape(H,W,4)
A=bpy.data.images.load(s+"/out/A_flat.png"); a=np.empty(1600*1600*4,np.float32); A.pixels.foreach_get(a); a=a.reshape(1600,1600,4)
uv=np.empty(len(m.loops)*2,np.float32); m.uv_layers[0].uv.foreach_get("vector",uv); uv=uv.reshape(-1,2); vi=np.empty(len(m.loops),np.int32); m.loops.foreach_get("vertex_index",vi)
V=np.zeros((len(m.vertices),2),np.float32); V[vi]=uv
P=z["v"]; X=800+P[:,1]/.15*1600; Y=800-(P[:,2]-.375)/.15*1600
q=(z["wf"]>.9)&(((abs(X-470)<60)|(abs(X-1130)<60))&(Y>820)&(Y<1000)); lin=lambda c:np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)
t=lin(px[(V[q,1]*H).astype(int)%H,(V[q,0]*W).astype(int)%W,:3]).mean(0); r=lin(a[(1599-Y[q]).astype(int),X[q].astype(int),:3]).mean(0); g=r/t; print("skin gain",g,"n",q.sum())
col=lin(px[(V[:,1]*H).astype(int).clip(0,H-1),(V[:,0]*W).astype(int).clip(0,W-1),:3]); rg=col[:,0]/(col[:,1]+1e-4); lum=col.mean(1)
u=np.clip((rg-1.22)/.25,0,1)*np.clip((lum-.12)/.12,0,1)*(P[:,2]>.27); 
ww=np.maximum(u,0).astype(np.float32); 
a_=m.attributes.new("sk","FLOAT","POINT"); a_.data.foreach_set("value",ww)
mt=m.materials[0]; nt=mt.node_tree; N=nt.nodes; L=nt.links; b=[x for x in N if x.type=="BSDF_PRINCIPLED"][0]
def src(sock): return sock.links[0].from_socket if sock.links else None
def attr(k):
    x=N.new("ShaderNodeAttribute"); x.attribute_name=k; return x.outputs["Fac"]
def mix(fac,c1,c2,typ="RGBA"):
    x=N.new("ShaderNodeMix"); x.data_type=typ; i=[q for q in x.inputs if q.enabled]; L.new(fac,i[0]) if hasattr(fac,"links") else None
    for so,c in((i[1],c1),(i[2],c2)):
        if hasattr(c,"links"): L.new(c,so)
        else: so.default_value=c
    return [q for q in x.outputs if q.enabled][0]
wf,wm,wh=attr("wf"),attr("wm"),attr("wh")
lu=m.uv_layers.new(name="FaceProj",do_init=False); pu=np.stack([P[:,1]/.15+.5,.5+(P[:,2]-.375)/.15],1).astype(np.float32)[vi]; m.uv_layers["FaceProj"].uv.foreach_set("vector",pu.ravel()); m.uv_layers.active_index=0; m.uv_layers[0].active_render=True
cb=N.new("ShaderNodeUVMap"); cb.uv_map="FaceProj"
for x in N:
    if x.type=="TEX_IMAGE" and not x.inputs[0].links:
        u0=N.new("ShaderNodeUVMap"); u0.uv_map=m.uv_layers[0].name; L.new(u0.outputs[0],x.inputs[0])
T=N.new("ShaderNodeTexImage"); T.image=A; T.extension="EXTEND"; T.interpolation="Cubic"; L.new(cb.outputs[0],T.inputs[0])
c0=src(b.inputs["Base Color"]); mu=N.new("ShaderNodeMix"); mu.data_type="RGBA"; mu.blend_type="MULTIPLY"; i=[q for q in mu.inputs if q.enabled]; i[0].default_value=1; L.new(c0,i[1]); i[2].default_value=(*g,1); c1=mix(attr('sk'),c0,[q for q in mu.outputs if q.enabled][0])
c2=mix(wf,c1,T.outputs[0])
if hair>0:
    k=N.new("ShaderNodeMath"); k.operation="MULTIPLY"; L.new(wh,k.inputs[0]); k.inputs[1].default_value=hair; mx=N.new("ShaderNodeMath"); mx.operation="MAXIMUM"; L.new(k.outputs[0],mx.inputs[0]); L.new(wf,mx.inputs[1]); c2=mix(mx.outputs[0],c1,T.outputs[0])
L.new(c2,b.inputs["Base Color"])
r0=src(b.inputs["Roughness"]); L.new(mix(wm,r0,.58,"FLOAT"),b.inputs["Roughness"]); m0=src(b.inputs["Metallic"]); L.new(mix(wm,m0,0.0,"FLOAT"),b.inputs["Metallic"])
for x in N:
    if x.type=="NORMAL_MAP": L.new(mix(wm,1.0,0.0,"FLOAT"),x.inputs["Strength"])
b.inputs["Specular IOR Level"].default_value=.3
A.name='成员D_脸部投影贴图'; bpy.ops.file.pack_all(); o.name='成员D_修脸'; bpy.ops.wm.save_as_mainfile(filepath=out,compress=True)
