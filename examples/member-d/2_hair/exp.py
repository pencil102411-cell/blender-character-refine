import bpy,sys,numpy as np,time
s=sys.argv[sys.argv.index("--")+1]; t0=time.time()
ob=bpy.data.objects["成员D_修脸"]; me=ob.data; n=len(me.vertices); v=np.empty(n*3,np.float32); me.vertices.foreach_get("co",v); M=np.array(ob.matrix_world); print("matrix",M.round(3).tolist()); v=v.reshape(-1,3)@M[:3,:3].T.astype("f4")+M[:3,3].astype("f4")
t=np.empty(len(me.loops),np.int32); me.loops.foreach_get("vertex_index",t); t=t.reshape(-1,3)
uv=np.empty(len(me.loops)*2,np.float32); me.uv_layers["UVMap"].uv.foreach_get("vector",uv); uv=uv.reshape(-1,2)
im=[i for i in bpy.data.images if i.name.startswith("Color_")][0]; W,H=im.size; px=np.empty(W*H*4,np.float32); im.pixels.foreach_get(px); px=px.reshape(H,W,4)
def smp(px,q): h,w=px.shape[:2]; return px[np.clip((q[:,1]%1*h).astype(int),0,h-1),np.clip((q[:,0]%1*w).astype(int),0,w-1),:3]
c=smp(px,uv); fl=t.reshape(-1); C=np.stack([np.bincount(fl,c[:,k],n) for k in range(3)],1)/np.maximum(np.bincount(fl,minlength=n),1)[:,None]
A={a:(lambda x:(me.attributes[a].data.foreach_get("value",x),x)[1])(np.empty(n,np.float32)) for a in ("wf","wm","wh","hz_const","hz_desat","hz_head","sz_skin")}
np.savez(s+"/h/mesh.npz",v=v,t=t,C=C.astype("f4"),**A)
print("objs",[o.name for o in bpy.data.objects]); print("done",n,len(t),round(time.time()-t0,1))
