import bpy,sys,numpy as np
o=[o for o in bpy.data.objects if o.type=="MESH"][0]; m=o.data; M=np.array(o.matrix_world)
v=np.empty(len(m.vertices)*3,np.float32); m.vertices.foreach_get("co",v); v=v.reshape(-1,3)@M[:3,:3].T+M[:3,3]
f=np.empty(len(m.loops),np.int32); m.loops.foreach_get("vertex_index",f)
np.savez(sys.argv[-1],v=v.astype(np.float32),f=f.reshape(-1,3))
