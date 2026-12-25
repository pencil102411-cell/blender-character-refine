# 抽发丝、烘遮光（8 个方位 + 天光）→ hair.npz；头部顶点也烘一份 → headvis.npy
import numpy as np,time; from concurrent.futures import ThreadPoolExecutor; from scipy.ndimage import map_coordinates,gaussian_filter,binary_dilation,binary_fill_holes; from scipy.spatial import cKDTree
t0=time.time(); say=lambda *a:print(f"{time.time()-t0:5.1f}s",*a,flush=True); rng=np.random.default_rng(5); unit=lambda v:v/(np.linalg.norm(v,axis=-1,keepdims=True)+1e-12)
hl=np.load("h_头发_长发.npz"); hb=np.load("h_头发_刘海.npz"); fu=np.load("h_皮草_外套.npz"); m=np.load("m_成员D_修脸.npz")
Vx=.0022; lo=np.array([-.34,-.23,-.06]); hi=np.array([-.02,.23,.50]); dim=np.ceil((hi-lo)/Vx).astype(int)
def splat(X,R,gain):
    mid=(X[:,1:]+X[:,:-1])/2; ar=np.linalg.norm(np.diff(X,axis=1),axis=2)*(R[:,1:]+R[:,:-1]); i=((mid-lo)/Vx).astype(int).reshape(-1,3); ok=((i>=0)&(i<dim)).all(1); return np.bincount(np.ravel_multi_index(i[ok].T,dim),ar.ravel()[ok],int(dim.prod())).reshape(dim).astype("f4")/Vx**3*gain
hv=splat(hl["X"],hl["R"],.42)+splat(hb["X"],hb["R"],.42); say("长发",hv.max(),"平均密度",hv[hv>0].mean()); fv=splat(fu["X"],fu["R"],.5); say("皮草")
co,tri=m["co"],m["tri"]; near=(co[:,2]>-.06)&(co[:,0]<-.02); sh=np.zeros(dim,bool); c=co[tri[near[tri].all(1)]]
for _ in range(4): q=np.einsum("ijk,ij->ik",c,rng.dirichlet((1,1,1),len(c))); i=((q-lo)/Vx).astype(int); i=i[((i>=0)&(i<dim)).all(1)]; sh[tuple(i.T)]=True
for f in("额头","耳朵_左","耳朵_右","脖子_侧面","高领领口","皮草_内衬"):
    q=np.load(f"m_{f}.npz")["co"]; i=((q-lo)/Vx).astype(int); i=i[((i>=0)&(i<dim)).all(1)]; sh[tuple(i.T)]=True
say("体素",dim,sh.mean())
sigma=gaussian_filter(np.where(sh,420.,hv+fv),.6).astype("f4"); np.savez_compressed("vox.npz",hv=hv.astype("f2"),fv=fv.astype("f2"),sh=sh,lo=lo,Vx=Vx)
STEP=.0030*1.25**np.arange(18); AT=np.cumsum(STEP)-STEP*.5+.0022
def thr(Q,d):
    tau=np.zeros(len(Q),"f4")
    for t,s in zip(AT,STEP): tau+=map_coordinates(sigma,((Q+d*t-lo)/Vx-.5).T,order=1,mode="constant")*s
    return np.exp(-tau)
EL=np.radians(26); ring=[]
for k in range(8):
    a=k*np.pi/4; d=np.array([np.cos(a)*np.cos(EL),np.sin(a)*np.cos(EL),np.sin(EL)]); ring.append([unit(d+rng.normal(0,.16,3)) for _ in range(3)])
k=np.arange(18)+.5; sky=[np.array([np.cos(a)*np.sqrt(1-b*b),np.sin(a)*np.sqrt(1-b*b),b]) for a,b in zip(np.pi*(1+5**.5)*k,1-2*k/18*.72)]
def light(Q):
    dirs=[x for r in ring for x in r]+sky
    with ThreadPoolExecutor(8) as ex: T=np.array(list(ex.map(lambda d:thr(Q,d),dirs)))
    return np.concatenate([T[:24].reshape(8,3,-1).mean(1),T[24:].mean(0)[None]]).T
def pick(h,n,K):
    X=h["X"]; q=rng.permutation(len(X))[:n]; X=X[q]; s=np.concatenate([np.zeros((n,1)),np.cumsum(np.linalg.norm(np.diff(X,axis=1),axis=2),1)],1); L=s[:,-1:]; s/=L; row=np.arange(n); Y=np.empty((n,K,3),"f4"); Rr=np.empty((n,K),"f4"); R=h["R"][q]
    for j,v in enumerate(np.linspace(0,1,K)): i=np.clip((s<v).sum(1),1,X.shape[1]-1); f=((v-s[row,i-1])/(s[row,i]-s[row,i-1]+1e-9))[:,None]; Y[:,j]=X[row,i-1]*(1-f)+X[row,i]*f; Rr[:,j]=(R[row,i-1:i][:,0] if False else R[row,i-1])*(1-f[:,0])+R[row,i]*f[:,0]
    return Y,Rr,h["C"][q],h["S"][q],h["dk"][q],L[:,0]
h=np.load("head.npz"); H=light(h["P"]+h["N"]*.0045); 
from scipy.spatial import cKDTree
k=np.where((h["part"]==0)&(h["P"][:,0]>-.1)&(np.abs(h["P"][:,2]-.383)<.02))[0]; H[k]=np.median(H[k][cKDTree(h["P"][k]).query(h["P"][k],k=17)[1]],1)
cw=h["cdw"][k]; o_=k[cw<.05]; dd,ii=cKDTree(h["P"][o_]).query(h["P"][k],k=20); c_=np.clip(cw*1.6,0,1)[:,None]; H[k]=H[k]*(1-c_)+H[o_][ii].mean(1)*c_
# 内帽被旧发壳的体素挡死了，改用旁边发丝内层的可见度
r_=np.load("hair.npz"); X_=r_["X"].reshape(-1,3); v_=r_["vis"].reshape(-1,9); c_=np.where(h["cap"])[0]; d_,i_=cKDTree(X_).query(h["P"][c_],k=24); H[c_]=np.maximum(v_[i_].mean(1),.17)
H*=(1-.85*np.clip(h["lipd"]*1.3,0,1))[:,None]   # 唇缝里照不到光
np.save("headvis.npy",H.astype("f4")); say("头部遮光",H.mean(0).round(2))
