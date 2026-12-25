# 全身遮光：粗一点的全身体素（身体、内衬、头、头发、皮草），给身体、内衬、垫层、皮草各点烘 8 方位 + 天光 → bodyvis.npz；顺便抽皮草
import numpy as np,time; from concurrent.futures import ThreadPoolExecutor; from scipy.ndimage import map_coordinates,gaussian_filter; from scipy.spatial import cKDTree
t0=time.time(); say=lambda *a:print(f"{time.time()-t0:5.1f}s",*a,flush=True); rng=np.random.default_rng(5); unit=lambda v:v/(np.linalg.norm(v,axis=-1,keepdims=True)+1e-12)
Vx=.0036; lo=np.array([-.36,-.25,-.51]); hi=np.array([.36,.25,.51]); dim=np.ceil((hi-lo)/Vx).astype(int)
def splat(X,R,gain):
    mid=(X[:,1:]+X[:,:-1])/2; ar=np.linalg.norm(np.diff(X,axis=1),axis=2)*(R[:,1:]+R[:,:-1]); i=((mid-lo)/Vx).astype(int).reshape(-1,3); ok=((i>=0)&(i<dim)).all(1); return np.bincount(np.ravel_multi_index(i[ok].T,dim),ar.ravel()[ok],int(dim.prod())).reshape(dim).astype("f4")/Vx**3*gain
def shell(co,tri,n=3):
    s=np.zeros(dim,bool); c=co[tri].astype(float); a=np.linalg.norm(np.cross(c[:,1]-c[:,0],c[:,2]-c[:,0]),axis=1)/2; p=rng.choice(len(c),int(a.sum()/Vx**2*14),p=a/a.sum()); q=np.einsum("ijk,ij->ik",c[p],rng.dirichlet((1,1,1),len(p))); i=((q-lo)/Vx).astype(int); i=i[((i>=0)&(i<dim)).all(1)]; s[tuple(i.T)]=True; return s
hl=np.load("h_头发_长发.npz"); fu=np.load("h_皮草_外套.npz"); q=np.load("body_lo.npz"); d=np.load("dec_out_b.npz"); hd=np.load("head.npz")
hv=splat(hl["X"],hl["R"],.42); fv=splat(fu["X"],fu["R"],.5); sh=shell(q["P"],q["F"])|shell(d["co_liner"],d["tri_liner"])|shell(hd["P"],hd["F"][np.isin(hd["fpart"],[0,5])]); say("体素",dim,"皮草半径",fu["R"].mean(),"长",np.linalg.norm(np.diff(fu["X"],axis=1),axis=2).sum(1).mean())
sigma=gaussian_filter(np.where(sh,260.,hv+fv),.6).astype("f4"); STEP=.0045*1.3**np.arange(16); AT=np.cumsum(STEP)-STEP*.5+.003
def thr(Q,d):
    tau=np.zeros(len(Q),"f4")
    for t,s in zip(AT,STEP): tau+=map_coordinates(sigma,((Q+d*t-lo)/Vx-.5).T,order=1,mode="constant")*s
    return np.exp(-tau)
EL=np.radians(26); ring=[]
for k in range(8): a=k*np.pi/4; e=np.array([np.cos(a)*np.cos(EL),np.sin(a)*np.cos(EL),np.sin(EL)]); ring.append([unit(e+rng.normal(0,.16,3)) for _ in range(3)])
k=np.arange(18)+.5; sky=[np.array([np.cos(a)*np.sqrt(1-b*b),np.sin(a)*np.sqrt(1-b*b),b]) for a,b in zip(np.pi*(1+5**.5)*k,1-2*k/18*.72)]
def light(Q):
    with ThreadPoolExecutor(8) as ex: T=np.array(list(ex.map(lambda e:thr(Q,e),[x for r in ring for x in r]+sky)))
    return np.concatenate([T[:24].reshape(8,3,-1).mean(1),T[24:].mean(0)[None]]).T.astype("f4")
def nrm(P,F): n=np.zeros_like(P); f=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]); [np.add.at(n,F[:,c],f) for c in range(3)]; return unit(n)
P=q["P"]; N=nrm(P,q["F"]); L=d["co_liner"].astype(float); LN=nrm(L,d["tri_liner"])
n=54000; p=rng.permutation(len(fu["X"]))[:n]; X=fu["X"][p][:,[0,2,4,6,8]]; R=fu["R"][p][:,[0,2,4,6,8]]
np.savez("bodyvis.npz",N=N,vb=light(P+N*.006),LN=LN,vl=light(L+LN*.006),FX=X,FR=R,FC=fu["C"][p],FS=fu["S"][p],vf=light(X.reshape(-1,3).astype(float)).reshape(n,5,9),ratio=len(fu["X"])/n); np.savez("smallvis.npz",**{f:light(np.load(f"m_{f}.npz")["co"].astype(float)+np.load(f"m_{f}.npz")["no"]*.004) for f in ("墨镜_镜框","墨镜_镜腿鼻梁","墨镜_鼻托","耳环金扣_左","耳环金扣_右","耳环钩_左","耳环钩_右","耳环链_左","耳环链_右","耳环珍珠_左","耳环珍珠_右","墨镜_镜片")}); say("完成")
