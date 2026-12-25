from lib import *; from scipy.spatial import cKDTree; import time; t0=time.time()
d=np.load("w.npz"); s=np.load("s0.npz"); v,C,N,t=d["v"],d["C"],d["N"],d["t"]; hair=s["hair"]&(d["v"][:,2]>-.03)&~((d["v"][:,2]<.06)&(d["v"][:,0]>-.06)); n=len(v)
# 可见度：26 个方向的深度缓冲
def vis(v,N,res=900):
    o=np.zeros(len(v)); 
    for a in range(0,360,30):
        for e in(-15,20,55):
            A_,E_=np.radians(a),np.radians(e); D=np.array([np.cos(A_)*np.cos(E_),np.sin(A_)*np.cos(E_),np.sin(E_)]); r=np.array([-np.sin(A_),np.cos(A_),0]); u=np.cross(D,r)
            i=((v@r+.6)/1.2*res).astype(int); j=((v@u+.6)/1.2*res).astype(int); z=v@D; q=np.clip(j,0,res-1)*res+np.clip(i,0,res-1); b=np.full(res*res,-9.); np.maximum.at(b,q,z); o+=(z>b[q]-.004)*np.clip(N@D,0,1)
    return o
V=vis(v,N); hi=np.where(hair)[0]; print("hair",len(hi),"vis",(V[hi]>.3).mean(),time.time()-t0)
A=adj(n,t); P=avg(A); L=C.mean(1); vs=smooth(P,v,8); Ns=smooth(P,N,6); Ns/=np.linalg.norm(Ns,axis=1,keepdims=True)+1e-9
AA=A[hi][:,hi].tocoo(); i,j=AA.row,AA.col; e=v[hi[j]]-v[hi[i]]; l2=(e**2).sum(1)+1e-12
w=((N[hi[j]]-N[hi[i]])**2).sum(1)/l2*1e-6+((L[hi[j]]-L[hi[i]])**2)/l2*4e-6; w=np.minimum(w,np.percentile(w,97)); e/=np.sqrt(l2)[:,None]
M=np.stack([np.bincount(i,w*e[:,a]*e[:,b],len(hi)) for a,b in((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))],1); M/=(M[:,:3].sum(1,keepdims=True)+1e-9)**.6
p=vs[hi]; nn=Ns[hi]; rng=np.random.default_rng(1); sm=rng.choice(len(hi),90000,replace=False)
def pool(src,Msrc,dst,ndst,nsrc,K):
    _,k=cKDTree(src).query(dst,k=K,workers=-1); w=np.clip((nsrc[k]*ndst[:,None]).sum(2),0,1)**3+1e-6; return (Msrc[k]*w[...,None]).sum(1)/w.sum(1)[:,None]
R=pool(p,M,p[sm],nn[sm],nn,150)
for _ in range(3): R=pool(p[sm],R,p[sm],nn[sm],nn[sm],24)
c=np.array([-.105,0,.49]); q=p[sm]; g0=np.stack([(q[:,0]-c[0])/.03,q[:,1]/.03,np.full(len(q),-1.)],1); far=ss(.47,.42,q[:,2]); g0[:,:2]*=(1-far)[:,None]*np.minimum(1,1/(np.linalg.norm(g0[:,:2],axis=1,keepdims=True)+1e-6))*1.6
def tan(a,n): a=a-n*(a*n).sum(1,keepdims=True); return a/(np.linalg.norm(a,axis=1,keepdims=True)+1e-9)
g=tan(g0,nn[sm]); T3=np.zeros((len(sm),3,3)); 
for k_,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))): T3[:,a,b]=R[:,k_]; T3[:,b,a]=R[:,k_]
tr=np.trace(T3,axis1=1,axis2=2)[:,None,None]; T3=T3/(tr+1e-9); lam=.30+.5*ss(.445,.475,q[:,2])[:,None,None]
T3+=lam*(np.eye(3)-g[:,:,None]*g[:,None,:])+3*nn[sm][:,:,None]*nn[sm][:,None,:]
_,vec=np.linalg.eigh(T3); D=vec[:,:,0]; D*=np.sign((D*g).sum(1,keepdims=True)+1e-9); print("align with prior",np.percentile((D*g).sum(1),[5,25,50]).round(2))
_,k=cKDTree(q).query(q,k=20,workers=-1)
for _ in range(3): w=np.clip((nn[sm][k]*nn[sm][:,None]).sum(2),0,1); D=tan((D[k]*w[...,None]).sum(1),nn[sm])
_,k=cKDTree(q).query(p,k=4,workers=-1); Df=tan(D[k].sum(1),nn)
np.savez("hf.npz",hi=hi,p=p,n=nn,D=Df,vis=V[hi],visall=V,vs=vs,Ns=Ns); print("done",round(time.time()-t0,1))
