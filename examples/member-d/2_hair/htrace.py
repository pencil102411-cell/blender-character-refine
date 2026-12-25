# htrace.py 根数 输出
from lib import *; from splat import *; from scipy.spatial import cKDTree; import sys,time; t0=time.time()
M=int(sys.argv[1]); OUT=sys.argv[2]; rng=np.random.default_rng(5)
f=np.load("hf.npz"); p,n,D,V=f["p"],f["n"],f["D"],f["vis"]; tr=cKDTree(p); w0=np.load("w.npz"); t=w0["t"]; hi=f["hi"]
ar=np.zeros(len(w0["v"])); a=np.linalg.norm(np.cross(w0["v"][t[:,1]]-w0["v"][t[:,0]],w0["v"][t[:,2]]-w0["v"][t[:,0]]),axis=1)/6
for k in range(3): ar+=np.bincount(t[:,k],a,len(ar))
wt=ar[hi]*ss(.15,.8,V); x,y,z=p.T
bang=ss(.452,.440,z)*ss(.050,.040,np.abs(y))*ss(-.085,-.072,x)*(z>.38); wt*=1+14*bang; wt*=1+1.2*ss(.05,.0,z)
s=rng.choice(len(p),M,p=wt/wt.sum()); ST=.0035
def march(P0,i0,sg,mx):
    X=[P0.copy()]; P=P0.copy(); act=np.ones(len(P),bool); ln=np.zeros(len(P),int); d=D[i0]*sg; nv=n[i0]
    for it in range(mx):
        q=np.where(act)[0]
        if len(q)<max(20,len(P)//3000): break
        a=P[q]+d[q]*ST; _,k=tr.query(a,k=3,workers=-1); k=k.astype(int); ok=(n[k]*nv[q][:,None]).sum(2); b=k[np.arange(len(q)),ok.argmax(1)]; nn=n[b]; h=((a-p[b])*nn).sum(1); a2=a-nn*h[:,None]*.8
        far=np.linalg.norm(a2-p[b],axis=1)>ST*1.3; dn=D[b]*sg; al=(dn*d[q]).sum(1); pr=((a2-P[q])*d[q]).sum(1)/ST
        stop=far|(al<.35)|(pr<.45)|((nn*nv[q]).sum(1)<.1)
        if sg<0: stop|=(np.abs(a2[:,1])<.0012)&(a2[:,2]>.462)
        g=~stop; act[q[stop]]=False; q=q[g]; P[q]=a2[g]; nd=d[q]*.45+dn[g]*.55; d[q]=nd/np.linalg.norm(nd,axis=1,keepdims=True); nv[q]=nn[g]; ln[q]+=1; X.append(P.copy())
    return np.stack(X,1),ln,d
dw,ld,dd=march(p[s],s,1,170); up,lu,du=march(p[s],s,-1,170); print("traced",dw.shape,up.shape,round(time.time()-t0,1))
K=44; O=np.zeros((M,K,3),"f4"); Ln=(ld+lu)*ST; tt=np.linspace(0,1,K)
pos=tt[None]*(ld+lu)[:,None]-lu[:,None]      # <0 往上，>0 往下
i0=np.floor(np.abs(pos)).astype(int); fr=np.abs(pos)-i0; r=np.arange(M)[:,None]
def take(A,L_): a=np.minimum(i0,L_[:,None]); b=np.minimum(i0+1,L_[:,None]); return A[r,a]*(1-fr[...,None])+A[r,b]*fr[...,None]
O=np.where((pos<0)[...,None],take(up,lu),take(dw,ld)); np.savez(OUT,X=O.astype("f4"),L=Ln.astype("f4"),s=s,ld=ld,lu=lu,dd=dd.astype("f4"))
print("len pct",np.percentile(Ln,[1,5,25,50,75,95,99]).round(3),"root z",np.percentile(O[:,0,2],[5,25,50,75]).round(3),round(time.time()-t0,1))
q=rng.permutation(M)[:14000]; Y=O[q]; u=np.linspace(0,K-1.001,420); a=u.astype(int); g=(u-a)[None,:,None]; Z=Y[:,a]*(1-g)+Y[:,a+1]*g; c=np.repeat((.25+.7*rng.random((len(q),1))),420,1)[...,None]*np.array([1,1,1.]); c=c*(1-.5*(np.linspace(0,1,420)[None,:,None]>.985)); Z=Z.reshape(-1,3); c=c.reshape(-1,3)
b=p; bc=np.tile([.25,.32,.45],(len(p),1)); Q=np.vstack([b,Z]); c=np.vstack([bc,c]); sheet([splat(Q,c,a,e,tt_,sc,800) for a,e,tt_,sc in((0,0,(0,0,.25),.55),(45,10,(0,0,.25),.55),(180,0,(0,0,.25),.55),(0,0,(0,0,.42),.18),(0,60,(-.1,0,.45),.2),(90,0,(-.1,0,.4),.24))],"v3.png",3)
