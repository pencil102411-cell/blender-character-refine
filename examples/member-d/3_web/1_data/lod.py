import bpy,numpy as np,sys; W=sys.argv[-1]; d=np.load(W+"/lod_in.npz"); o={}; T=[13000,700,1400,3200,900,240]
for k in range(6):
    P,F,U=d[f"P{k}"],d[f"F{k}"],d[f"U{k}"]
    if not len(F): continue
    me=bpy.data.meshes.new("m"); me.from_pydata(P.tolist(),[],F.tolist()); l=me.uv_layers.new(name="u"); l.data.foreach_set("uv",U.astype("f4").ravel()); ob=bpy.data.objects.new("m",me); bpy.context.scene.collection.objects.link(ob); md=ob.modifiers.new("d","DECIMATE"); md.ratio=min(1,T[k]/len(F)); md.use_collapse_triangulate=True
    e=ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); e.calc_loop_triangles(); n=len(e.loop_triangles); tl=np.empty(n*3,"i4"); e.loop_triangles.foreach_get("loops",tl); tv=np.empty(n*3,"i4"); e.loop_triangles.foreach_get("vertices",tv); v=np.empty(len(e.vertices)*3,"f4"); e.vertices.foreach_get("co",v); uv=np.empty(len(e.loops)*2,"f4"); e.uv_layers[0].data.foreach_get("uv",uv); o[f"P{k}"]=v.reshape(-1,3); o[f"F{k}"]=tv.reshape(-1,3); o[f"U{k}"]=uv.reshape(-1,2)[tl]; print("->",k,len(F),n)
np.savez(W+"/lod_out.npz",**o)
