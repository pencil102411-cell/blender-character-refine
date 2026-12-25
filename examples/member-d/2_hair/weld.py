from lib import *; from splat import *; import time; t0=time.time()
d=np.load("mesh.npz"); v=d["v"].astype("f8"); t=d["t"]
k=np.round(v/2e-6).astype(np.int64); _,first,inv=np.unique(k,axis=0,return_index=True,return_inverse=True); inv=inv.ravel(); n=len(first)
T=inv[t]; g=(T[:,0]!=T[:,1])&(T[:,1]!=T[:,2])&(T[:,2]!=T[:,0]); T=T[g]; V=v[first]; cnt=np.bincount(inv,minlength=n)[:,None]; C=np.stack([np.bincount(inv,d["C"][:,j],n) for j in range(3)],1)/cnt
at={a:np.bincount(inv,d[a],n)/cnt[:,0] for a in("wf","wm","wh","hz_const","hz_desat","hz_head","sz_skin")}
N=vnorm(V,T); np.savez("w.npz",v=V,t=T,C=C,N=N,inv=inv,**at); print("welded",n,len(T),time.time()-t0)
