import bpy,sys,numpy as np
s=sys.argv[-1]; o=[o for o in bpy.data.objects if o.type=="MESH"][0]; m=o.data
img=[i for i in bpy.data.images if i.name.startswith("Color")][0]; W,H=img.size; px=np.empty(W*H*4,np.float32); img.pixels.foreach_get(px); px=px.reshape(H,W,4)
uv=np.empty(len(m.loops)*2,np.float32); m.uv_layers[0].uv.foreach_get("vector",uv); uv=uv.reshape(-1,2); vi=np.empty(len(m.loops),np.int32); m.loops.foreach_get("vertex_index",vi)
V=np.zeros((len(m.vertices),2),np.float32); V[vi]=uv; np.save(s+"/out/col.npy",px[(V[:,1]*H).astype(int).clip(0,H-1),(V[:,0]*W).astype(int).clip(0,W-1),:3])
