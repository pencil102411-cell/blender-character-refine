# 内衬在头发下面的地方往里收，避免顶出头发
from lib import *; from scipy.spatial import cKDTree; import sys,time; t0=time.time()
s=dict(np.load("shell0.npz"));
# 去掉裙边、领口的细条碎片，只留主体
T0=s["T"]; n0=len(s["P"]); A0=adj(n0,T0); one=np.ones(n0); bd=np.zeros(n0); e_=np.sort(np.vstack([T0[:,[0,1]],T0[:,[1,2]],T0[:,[2,0]]]),1); u_,c_=np.unique(e_,axis=0,return_counts=True); bd[u_[c_==1].ravel()]=1; w0=1-bd; Pa0=avg(A0)
for _ in range(8): w0=np.minimum(w0,Pa0@w0+1e-3) if _<2 else Pa0@w0*(1-bd)
kp=w0>.45; j=np.where(kp)[0]; nc,cl=cg.connected_components(A0[j][:,j],directed=False); m_=np.bincount(cl).argmax(); core=np.zeros(n0,bool); core[j[cl==m_]]=1
for _ in range(4): core=core|((Pa0@core.astype(float))>.01)
tk=T0[core[T0].all(1)]; u,inv=np.unique(tk,return_inverse=True); print("shell keep",len(u),"of",n0,"comps",nc)
for q in list(s): s[q]=s[q][u] if q!="T" and s[q].shape[:1]==(n0,) else s[q]
s["T"]=inv.reshape(-1,3)
P,N,T=s["P"].astype("f8"),s["N"].astype("f8"),s["T"]; X=np.load(sys.argv[1])["X"][:,:44:2]; H=X.reshape(-1,3).astype("f8"); H=H[(H[:,2]<.42)&(H[:,2]>.02)]; H=H[np.random.default_rng(0).choice(len(H),min(len(H),900000),replace=False)]
d,k=cKDTree(H).query(P,k=12,distance_upper_bound=.016,workers=-1); ok=k<len(H); e=H[np.where(ok,k,0)]-P[:,None]; h=(e*N[:,None]).sum(2); tan=np.linalg.norm(e-h[...,None]*N[:,None],axis=2); use=ok&(tan<.0045); hm=np.where(use,h,9).min(1)
push=np.where(hm<9,np.clip(.0065-hm,0,.016),0); A=adj(len(P),T); Pa=avg(A); p0=push.copy()
for _ in range(14): push=np.maximum(Pa@push,p0*.92)
push=smooth(Pa,push,4); P=P-N*push[:,None]; P=smooth(Pa,P,2,.5); n2=vnorm(P,T); n2=smooth(Pa,n2,3); n2/=np.linalg.norm(n2,axis=1,keepdims=True); s["P"],s["N"]=P,n2; s["D"]=s["D"]-n2*(s["D"]*n2).sum(1,keepdims=True); s["D"]/=np.linalg.norm(s["D"],axis=1,keepdims=True)+1e-9
np.savez("shell.npz",**s); print("shellfix pushed",(push>.001).sum(),"max",push.max().round(4),round(time.time()-t0,1))
