# 从 v3 只读导出全部网格、毛发、贴图到 npz，另存一份只有头部的小工程（不带毛发），后面都用它们，不再反复打开 280MB 的原文件
import bpy,sys,numpy as np,os
W=sys.argv[-1]
def rd(seq,key,n,t="f4"): a=np.empty(n,t); seq.foreach_get(key,a); return a
for o in bpy.data.objects:
    if o.type=="MESH":
        d=o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh() if o.modifiers else o.data; d.calc_loop_triangles(); n=len(d.vertices); t=len(d.loop_triangles); mw=np.array(o.matrix_world)
        co=rd(d.vertices,"co",n*3).reshape(-1,3)@mw[:3,:3].T+mw[:3,3]; tri=rd(d.loop_triangles,"vertices",t*3,"i4").reshape(-1,3); lp=rd(d.loop_triangles,"loops",t*3,"i4")
        k=dict(co=co.astype("f4"),no=rd(d.vertices,"normal",n*3).reshape(-1,3),tri=tri)
        for u in d.uv_layers: k["uv_"+u.name]=rd(u.uv,"vector",len(d.loops)*2).reshape(-1,2)[lp].reshape(-1,3,2)
        for a in d.attributes:
            if a.domain=="POINT" and a.data_type in("FLOAT","FLOAT_COLOR") : c=1 if a.data_type=="FLOAT" else 4; k["a_"+a.name]=rd(a.data,"value" if c==1 else "color",n*c).reshape(n,c).squeeze()
        np.savez(f"{W}/m_{o.name}.npz",**k)
    elif o.type=="CURVES":
        c=o.data; P,K=len(c.points),len(c.curves); k=dict(X=rd(c.attributes["position"].data,"vector",P*3).reshape(K,-1,3),R=rd(c.attributes["radius"].data,"value",P).reshape(K,-1),C=rd(c.attributes["毛色"].data,"color",K*4).reshape(K,4)[:,:3],S=rd(c.attributes["随机"].data,"value",K))
        if "发根" in c.attributes: k["dk"]=rd(c.attributes["发根"].data,"value",K)
        np.savez(f"{W}/h_{o.name}.npz",**k)
for i in bpy.data.images:
    if i.packed_file: open(f"{W}/img_{i.name.split('_')[0]}.bin","wb").write(i.packed_file.data)
for o in [o for o in bpy.data.objects if o.type=="CURVES" or o.name.startswith("皮草")]: bpy.data.objects.remove(o)
bpy.ops.outliner.orphans_purge(do_recursive=True)
bpy.ops.wm.save_as_mainfile(filepath=W+"/nohair.blend",compress=False,copy=True); print("ok")
