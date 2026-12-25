import openvdb as vdb,numpy as np,time,sys
t0=time.time(); d=np.load("w.npz"); v=d["v"].astype("f4"); t=d["t"].astype("u4"); V=.0015; lo=np.array([-.34,-.23,-.16],"f4"); n=np.array([260,307,360]); 
k=(v[t][:,:,2].max(1)>-.17)&(v[t][:,:,2].min(1)<.39); 
g=vdb.FloatGrid.createLevelSetFromPolygons((v-lo)/V,triangles=t,transform=vdb.createLinearTransform(1.0),halfWidth=3.0)
a=np.empty(tuple(n),"f4"); g.copyToArray(a,ijk=(0,0,0)); np.savez("sdf.npz",a=a.astype("f2"),lo=lo,V=V); print("sdf",a.shape,(a<0).mean(),round(time.time()-t0,1))
