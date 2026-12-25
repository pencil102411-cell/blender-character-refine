import bpy,sys,numpy as np
s=sys.argv[sys.argv.index("--")+1]
def get(ob):
    me=ob.data; n=len(me.vertices); v=np.empty(n*3,np.float32); me.vertices.foreach_get("co",v); M=np.array(ob.matrix_world); v=v.reshape(-1,3).astype(float)@M[:3,:3].T+M[:3,3]
    uv=np.empty(len(me.loops)*2,np.float32); me.uv_layers["UVMap"].uv.foreach_get("vector",uv); return v,uv,len(me.polygons)
ob=bpy.data.objects["成员D_修脸"]; v,uv,f=get(ob)
print("objs",len(bpy.data.objects),"verts",len(v),"faces",f,"nan",int(np.isnan(v).sum()),"uvs",[u.name for u in ob.data.uv_layers])
for i in bpy.data.images: print("img",i.name,tuple(i.size),"packed",bool(i.packed_file or len(i.packed_files)),"users",i.users)
for o in bpy.data.objects:
    if o!=ob and o.type=="MESH": w=np.empty(len(o.data.vertices)*3,np.float32); o.data.vertices.foreach_get("co",w); print(" ",o.name,len(o.data.polygons),"nan",int(np.isnan(w).sum()))
with bpy.data.libraries.load(s+"/out/m.blend") as (a,b): b.objects=[x for x in a.objects]
c=[o for o in b.objects if o and o.type=="MESH"][0]; bpy.context.scene.collection.objects.link(c); bpy.context.view_layer.update(); v0,uv0,f0=get(c)
d=np.linalg.norm(v-v0,axis=1); q=d>1e-5; print("orig faces",f0,"uv max diff",float(np.abs(uv-uv0).max())); print("moved",int(q.sum()),"max",d.max().round(4),"z",v0[q,2].min().round(4),v0[q,2].max().round(4))
