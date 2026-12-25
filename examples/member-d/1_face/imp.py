import bpy, sys, json, time, numpy as np
src, out = sys.argv[sys.argv.index("--")+1:][:2]
bpy.ops.wm.read_factory_settings(use_empty=True)
t=time.time(); bpy.ops.import_scene.gltf(filepath=src); r={"import_s":round(time.time()-t,1)}
r["objects"]=[]; lo=np.full(3,1e9); hi=-lo
for o in bpy.data.objects:
    if o.type!="MESH": continue
    m=o.data; n=len(m.vertices); c=np.empty(n*3,np.float32); m.vertices.foreach_get("co",c); c=c.reshape(-1,3)
    M=np.array(o.matrix_world); c=c@M[:3,:3].T+M[:3,3]; lo=np.minimum(lo,c.min(0)); hi=np.maximum(hi,c.max(0))
    r["objects"].append({"name":o.name,"verts":n,"polys":len(m.polygons),"loops":len(m.loops),"uv":[u.name for u in m.uv_layers],"mats":[x.name for x in m.materials]})
r["bbox_min"]=lo.tolist(); r["bbox_max"]=hi.tolist()
r["images"]=[{"n":i.name,"size":list(i.size),"cs":i.colorspace_settings.name} for i in bpy.data.images]
bpy.ops.wm.save_as_mainfile(filepath=out)
print("@@JSON@@"+json.dumps(r,ensure_ascii=False))
