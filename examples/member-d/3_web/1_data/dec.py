# Blender：按权重减面。输入 dec_in.npz（多组 co_k,tri_k,keep_k,n_k），输出 dec_out.npz
import bpy,sys,numpy as np
W=sys.argv[-1]; d=np.load(W+"/dec_in.npz"); out={}
for k in d["names"]:
    co,tri,keep,target=d["co_"+k],d["tri_"+k],d["keep_"+k],int(d["n_"+k]); me=bpy.data.meshes.new(k); me.vertices.add(len(co)); me.vertices.foreach_set("co",co.astype("f4").ravel()); me.loops.add(tri.size); me.loops.foreach_set("vertex_index",tri.ravel().astype("i4")); me.polygons.add(len(tri)); me.polygons.foreach_set("loop_start",np.arange(0,tri.size,3,dtype="i4")); me.update()
    ob=bpy.data.objects.new(k,me); bpy.context.scene.collection.objects.link(ob); g=ob.vertex_groups.new(name="k"); w=np.round(np.clip(1-keep,0,1),2)
    for v in np.unique(w): g.add(np.where(w==v)[0].tolist(),float(v),"REPLACE")
    m=ob.modifiers.new("d","DECIMATE"); m.ratio=target/len(tri); m.vertex_group="k"; m.vertex_group_factor=1.0 if k!="face" else .6; m.use_collapse_triangulate=True
    e=ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); e.calc_loop_triangles(); X=np.empty(len(e.vertices)*3,"f4"); t=np.empty(len(e.loop_triangles)*3,"i4"); e.vertices.foreach_get("co",X); e.loop_triangles.foreach_get("vertices",t); out["co_"+k]=X.reshape(-1,3); out["tri_"+k]=t.reshape(-1,3); print(k,len(tri),"->",len(t)//3)
np.savez(W+"/dec_out.npz",**out)
