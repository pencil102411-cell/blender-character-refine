import bpy,numpy as np,sys
def arr(m): a=np.empty(len(m.vertices)*3,"f4"); m.vertices.foreach_get("co",a); return a.reshape(-1,3)
out={}
for o in bpy.data.objects:
    if o.type=="MESH": a=arr(o.data); print("MESH",o.name,len(a),len(o.data.polygons),"nan",int(np.isnan(a).sum()),[m.name for m in o.data.materials],"parent",o.parent.name if o.parent else None,"hide",o.hide_render)
    if o.type=="CURVES":
        c=o.data; a=np.empty(len(c.points)*3,"f4"); c.attributes["position"].data.foreach_get("vector",a); r=np.empty(len(c.points),"f4"); c.attributes["radius"].data.foreach_get("value",r); dg=bpy.context.evaluated_depsgraph_get(); a=a.reshape(-1,3); print("CURVES",o.name,len(c.curves),len(c.points),"nan",int(np.isnan(a).sum()),"bbox",a.min(0).round(3),a.max(0).round(3),"r",r.min(),r.max(),"viewport",len(o.evaluated_get(dg).data.curves),[m.name for m in c.materials])
print("IMAGES",[(i.name,tuple(i.size),bool(i.packed_file),i.users) for i in bpy.data.images])
print("LINKS",[l.filepath for l in bpy.data.libraries],"cam",bpy.context.scene.camera and bpy.context.scene.camera.name,"engine",bpy.context.scene.render.engine)
b=arr(bpy.data.objects["成员D_修脸"].data); np.save(sys.argv[sys.argv.index("--")+1],b)

me=bpy.data.objects["成员D_修脸"].data; ec=np.zeros(len(me.edges),"i4"); le=np.empty(len(me.loops),"i4"); me.loops.foreach_get("edge_index",le); np.add.at(ec,le,1); vv=np.zeros(len(me.vertices),bool); li=np.empty(len(me.loops),"i4"); me.loops.foreach_get("vertex_index",li); vv[li]=1; print("LOOSE edges",int((ec==0).sum()),"verts",int((~vv).sum()))
body=bpy.data.objects["成员D_修脸"]; b0={o.name:o.matrix_world.translation.copy() for o in bpy.data.objects if o.type in("MESH","CURVES")}; body.location.x+=1; bpy.context.view_layer.update(); print("FOLLOW fail",[n for n,p in b0.items() if abs((bpy.data.objects[n].matrix_world.translation-p).x-1)>1e-5],"checked",len(b0)); print("DEVICE",bpy.context.scene.cycles.device)
