# 减面后的身体：分出旧头发垫层（纯色）和其余；清掉碎块
import numpy as np; from scipy.spatial import cKDTree; from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
d=np.load("dec_out_b.npz"); h=np.load("body_hi.npz"); m=np.load("m_成员D_修脸.npz"); P,F=d["co_body"].astype(float),d["tri_body"]; uv=np.zeros((len(m["co"]),2)); uv[m["tri"].ravel()]=m["uv_UVMap"].reshape(-1,2); C=np.load("bk_col.npy",mmap_mode="r"); t=(uv[h["src"]]*4096).astype(int).clip(0,4095); c=np.asarray(C[t[:,1],t[:,0]]).astype("f4"); hz=m["a_hz_const"][h["src"]]
gf=np.zeros(len(F),bool); F=np.r_[F,d["tri_under"]+len(P)]; P=np.r_[P,d["co_under"]]; gf=np.r_[gf,np.ones(len(d["tri_under"]),bool)]
l=connected_components(coo_matrix((np.ones(len(F)*2),(np.r_[F[:,0],F[:,1]],np.r_[F[:,1],F[:,2]])),shape=(len(P),len(P))),directed=False)[1]; s=np.bincount(l[F[:,0]]); k=s[l[F[:,0]]]>40; F,gf=F[k],gf[k]
hand=cKDTree(h["P"][h["sk"]]).query(P)[0]<.006; hand|=(np.abs(P-np.array([-.032,.077,.015]))<np.array([.02,.024,.026])).all(1)
print("面",len(F),"垫层",gf.sum(),"手",hand[F].all(1).sum(), "垫层范围",P[F[gf]].reshape(-1,3).min(0).round(2),P[F[gf]].reshape(-1,3).max(0).round(2)); np.savez("body_lo.npz",P=P,F=F,gf=gf,hand=hand)
