# 身体（脸以下）：焊接接缝、挑出看得见的面、按重要程度给减面权重 → dec_in_b.npz
import numpy as np; from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components; from scipy.spatial import cKDTree
m=np.load("m_成员D_修脸.npz"); co,tri=m["co"].astype(float),m["tri"]; vis=np.load("bvis.npy"); TOP=.300
def weld(P,F,eps=2.5e-5):
    q=np.round(P/eps).astype(np.int64); _,i,inv=np.unique(q@np.array([1,1<<21,1<<42]),return_index=True,return_inverse=True); f=inv[F]; f=f[(f[:,0]!=f[:,1])&(f[:,1]!=f[:,2])&(f[:,0]!=f[:,2])]; return P[i],f,i
def comp(n,F): return connected_components(coo_matrix((np.ones(len(F)*2),(np.r_[F[:,0],F[:,1]],np.r_[F[:,1],F[:,2]])),shape=(n,n)),directed=False)[1]
keep=(co[tri][:,:,2].max(1)<TOP)&(vis[tri].max(1)>1); P,F,src=weld(co,tri[keep]); l=comp(len(P),F); s=np.bincount(l[F[:,0]]); print("焊接后",len(P),len(F),"连通块",(s>0).sum(),np.sort(s)[::-1][:12]); F=F[s[l[F[:,0]]]>150]
u,inv=np.unique(F,return_inverse=True); P,src,F=P[u],src[u],inv.reshape(-1,3)
# 手：肤色区域（底色红明显高于蓝），在展开图上取色
import cv2; a=cv2.imdecode(np.fromfile("img_Color.bin","u1"),1)[...,::-1]; a=cv2.resize(a,(2048,2048),interpolation=cv2.INTER_AREA)/255.; uv=np.zeros((len(co),2)); uv[tri.ravel()]=m["uv_UVMap"].reshape(-1,2); c=a[((1-uv[src,1])*2048).astype(int).clip(0,2047),(uv[src,0]*2048).astype(int).clip(0,2047)]
sk=(c[:,0]>.55)&(c[:,0]-c[:,2]>.08); T=cKDTree(P); sk=np.array([sk[i].mean() for i in T.query(P,k=24)[1]])>.4; ls=comp(len(P),F[sk[F].all(1)]); b=np.bincount(ls[sk],minlength=ls.max()+1); print("肤色块",[(int(n),P[sk&(ls==i)].min(0).round(3).tolist(),P[sk&(ls==i)].max(0).round(3).tolist()) for i,n in sorted(enumerate(b),key=lambda x:-x[1])[:8]])
np.savez("body_hi.npz",P=P,F=F,src=src,sk=sk,col=c)
L=np.load("m_皮草_内衬.npz"); LP,LF,_=weld(L["co"].astype(float),L["tri"])
B=np.load("bk_col.npy",mmap_mode="r"); t=(uv[src]*4096).astype(int).clip(0,4095); bc=np.asarray(B[t[:,1],t[:,0]]).astype("f4"); g=(bc.max(1)-bc.min(1)<.03)&(bc.mean(1)>.06)&(bc.mean(1)<.5)&~(np.abs(P-np.array([-.032,.077,.015]))<np.array([.02,.024,.026])).all(1); g&=(P[:,2]>.03)|((P[:,0]<-.12)&(P[:,2]>-.13)&(P[:,2]>-.04)); g=np.array(g[T.query(P,k=24)[1]].mean(1))>.5; uf=g[F].mean(1)>.5; print("头发垫层面",uf.sum())   # 旧头发留下的垫层单独减，只起遮挡作用
def sub(q): u,i=np.unique(F[q],return_inverse=True); return P[u],i.reshape(-1,3)
BP,BF=sub(~uf); UP,UF=sub(uf)
w=np.zeros(len(BP),"f4"); np.savez("dec_in.npz.b",names=1) if 0 else None
np.savez("dec_in_b.npz",names=["body","liner","under"],co_under=UP.astype("f4"),tri_under=UF,keep_under=np.zeros(len(UP),"f4"),n_under=3000,co_body=BP.astype("f4"),tri_body=BF,keep_body=w,n_body=56000,co_liner=LP.astype("f4"),tri_liner=LF,keep_liner=np.zeros(len(LP),"f4"),n_liner=6000); print("内衬",len(LF))
