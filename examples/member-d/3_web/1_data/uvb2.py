# 展开：按朝向分块投影、小块并进邻块、按形状紧凑摆放 → body_uv.npz（只含非垫层的面）
import numpy as np,cv2,time; from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
t0=time.time(); q=np.load("body_lo.npz"); P,F,hand=q["P"],q["F"][~q["gf"]],q["hand"]; n=len(F); c=P[F]; N=np.cross(c[:,1]-c[:,0],c[:,2]-c[:,0]); A=np.linalg.norm(N,axis=1)/2
E=np.sort(np.r_[F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]],1); fi=np.tile(np.arange(n),3); o=np.lexsort((E[:,1],E[:,0])); E,fi=E[o],fi[o]; s=(E[1:]==E[:-1]).all(1); a,b=fi[:-1][s],fi[1:][s]; L=np.linalg.norm(P[E[1:][s][:,0]]-P[E[1:][s][:,1]],axis=1); G=coo_matrix((np.r_[L,L],(np.r_[a,b],np.r_[b,a])),shape=(n,n)).tocsr()
S=N.copy()
for _ in range(5): S=S+.9*(coo_matrix((np.ones(len(a)*2),(np.r_[a,b],np.r_[b,a])),shape=(n,n)).tocsr()@S)/3
u=lambda v:v/(np.linalg.norm(v,axis=-1,keepdims=True)+1e-15); S=u(S); n0=u(N); D=u(np.array([[x,y,z] for x in(-1,0,1) for y in(-1,0,1) for z in(-1,0,1) if (x,y,z)!=(0,0,0)],float)); D=D[np.abs(D).max(1)>.6]; lab=(S@D.T).argmax(1); hf=hand[F].mean(1)>.5
def comps(): k=(lab[a]==lab[b])&(hf[a]==hf[b]); return connected_components(coo_matrix((np.ones(k.sum()),(a[k],b[k])),shape=(n,n)),directed=False)[1]
for it in range(14):
    C=comps(); m=C.max()+1; ar=np.bincount(C,A,m); nf=np.bincount(C,minlength=m); hc=np.bincount(C,hf,m)/nf>.5; small=(ar<np.where(hc,.00012,.0009))|(nf<14); k=C[a]!=C[b]; w=coo_matrix((np.r_[L[k],L[k]],(np.r_[C[a[k]],C[b[k]]],np.r_[C[b[k]],C[a[k]]])),shape=(m,m)).tocsr(); cl=np.zeros(m,int); cl[C]=lab; ch=0; new=lab.copy(); nh=hf.copy()
    nm=np.stack([np.bincount(C,(N[:,i]),m) for i in range(3)],1); nm=u(nm); order=np.argsort(ar); done=np.zeros(m,bool)
    for i in order:
        if not small[i]: break
        j=w.indices[w.indptr[i]:w.indptr[i+1]]; v=w.data[w.indptr[i]:w.indptr[i+1]].copy()
        if not len(j) or done[i]: continue
        v*=np.clip(np.einsum("ij,j->i",D[cl[j]],nm[i])+.15,.01,1); t=j[v.argmax()]; f=C==i; new[f]=cl[t]; nh[f]=hc[t]; done[t]=True; ch+=1
    lab,hf=new,nh
    if not ch: break
C=comps(); _,C=np.unique(C,return_inverse=True); m=C.max()+1; print("块",m,"轮",it,"背对",(A[(n0*D[lab]).sum(1)<.1].sum()/A.sum()).round(4),round(time.time()-t0,1))
uv=np.zeros((n,3,2)); sc=np.where(np.bincount(C,hf,m)/np.bincount(C)>.5,2.0,1.0)
for i in range(m):
    k=C==i; d=D[lab[k][0]]; x=np.cross([0,0,1.] if abs(d[2])<.9 else [1.,0,0],d); x/=np.linalg.norm(x); y=np.cross(d,x); p=np.stack([c[k]@x,c[k]@y],-1)*sc[i]; q_=p.reshape(-1,2); r=cv2.minAreaRect(q_.astype("f4")); th=np.radians(r[2]); R=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]]); p=p@R; e=np.ptp(p.reshape(-1,2),0); p=p[...,::-1]*np.array([1,-1]) if e[0]<e[1] else p; uv[k]=p-p.reshape(-1,2).min(0)
G_=768; pad=2
def pack(scale):
    occ=np.zeros((G_,G_),"f4"); pos=np.zeros((m,2)); size=[np.prod(np.ptp(uv[C==i].reshape(-1,2),0)) for i in range(m)]
    for i in np.argsort(size)[::-1]:
        p=uv[C==i]*scale*G_; h=np.ceil(p.reshape(-1,2).max(0)).astype(int)+2*pad+1
        if h.max()>=G_: return None
        M=np.zeros((h[1],h[0]),"u1"); [cv2.fillConvexPoly(M,np.round(t+pad).astype("i4"),1) for t in p]; M=cv2.dilate(M,np.ones((2*pad+1,)*2,"u1")).astype("f4"); r=cv2.filter2D(occ,-1,M,anchor=(0,0),borderType=cv2.BORDER_CONSTANT)[:G_-h[1]+1,:G_-h[0]+1] if h.min()<12 else cv2.matchTemplate(occ,M,cv2.TM_CCORR); r=r[:G_-h[1]+1,:G_-h[0]+1]; z=np.argwhere(r<.5)
        if not len(z): return None
        y,x=z[(z.sum(1)+z.max(1)).argmin()]; occ[y:y+h[1],x:x+h[0]]=np.maximum(occ[y:y+h[1],x:x+h[0]],M); pos[i]=(x+pad,y+pad)
    return pos,occ.mean()
sA=(A*sc[C]**2).sum(); s=np.sqrt(.80/sA)
while True:
    r=pack(s)
    if r: break
    s*=.96
pos,oc=r; uv=(uv*s*G_+pos[C][:,None])/G_; print("缩放",round(s,3),"一个单位",round(s*2048),"像素；占用",round(float(oc),2),"每像素",round(1330/(s*2048),2),"毫米",round(time.time()-t0,1)); np.savez("body_uv.npz",uv=uv.astype("f4"),C=C,hf=hf)
I=np.zeros((1200,1200,3),"u1"); rg=np.random.default_rng(1).integers(70,255,(m,3))
for t,i in zip((uv*1200).astype("i4"),C): cv2.fillConvexPoly(I,t,rg[i].tolist())
cv2.imwrite("k.png",I)
