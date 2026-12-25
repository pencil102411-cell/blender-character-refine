# 影厅用的低面身体：按种类拆开送去减面
import numpy as np,json
m=json.load(open("web/b.json")); b=open("web/b.bin","rb").read(); B=lambda k,w:np.frombuffer(b,m[k][2],m[k][1],m[k][0]).reshape(-1,w); P,I,K,U=B("pos",3),B("idx",3).astype(int),np.round(B("kind",2)[:,0]).astype(int),B("uv",2); d={}
for k in range(6):
    f=I[K[I[:,0]]==k]; p=np.round(P[f.ravel()]/2e-6).astype("i8"); u,ix,inv=np.unique(p,axis=0,return_index=True,return_inverse=True); t=inv.reshape(-1,3); g=(t[:,0]!=t[:,1])&(t[:,1]!=t[:,2])&(t[:,0]!=t[:,2]); d[f"P{k}"]=P[f.ravel()][ix]; d[f"F{k}"]=t[g]; d[f"U{k}"]=U[f][g].reshape(-1,2)
np.savez("lod_in.npz",**d); print({k:len(d[f"F{k}"]) for k in range(6)})
