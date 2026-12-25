from lib import *; from splat import *; from scipy.spatial import cKDTree; import time; t0=time.time()
m=np.load("mc.npz"); P0,Q=m["P"].astype("f8"),m["Q"].astype("i8"); T=np.vstack([Q[:,[0,1,2]],Q[:,[0,2,3]]]+([m["T"].astype("i8")] if len(m["T"]) else [])); d=np.load("w.npz"); v=d["v"]; coat=np.load("coat2.npy"); hf=np.load("hf.npz"); hair=np.zeros(len(v),bool); hair[hf["hi"]]=1; f=np.load("fb.npz"); n=len(P0)
N=vnorm(P0,T); A=adj(n,T); Pa=avg(A); 
i=np.where(~hair&(v[:,2]>-.17)&(v[:,2]<.40))[0]; _,k=cKDTree(v[i]).query(P0,k=9,workers=-1); w=coat[i][k].mean(1); w=smooth(Pa,w,6); c=np.where(coat)[0]; dd,_=cKDTree(v[c]).query(P0,workers=-1); keep=(w>.5)&(dd<.020)
# 只留最大的外层连通块
j=np.where(keep)[0]; nc,cl=cg.connected_components(A[j][:,j],directed=False); cn=np.bincount(cl); print("comps",np.sort(cn)[::-1][:5]); keep[j[cn[cl]<cn.max()*.05]]=0
if (N*(P0-P0.mean(0))).sum(1).mean()<0: T=T[:,::-1]; N=-N; print("flip")
tk=T[keep[T].all(1)]; u,inv=np.unique(tk,return_inverse=True); P=P0[u]; T=inv.reshape(-1,3); n=len(u); A=adj(n,T); Pa=avg(A); P=smooth(Pa,P,6,.5); N=vnorm(P,T); N=smooth(Pa,N,4); N/=np.linalg.norm(N,axis=1,keepdims=True)
sm=np.random.default_rng(1).choice(c,200000,replace=False); _,k=cKDTree(f["vs"][sm]).query(P,k=24,workers=-1); D=f["D"][sm][k].astype("f8").mean(1); g=np.array([0,0,-1.]); D-=N*(D*N).sum(1,keepdims=True); D=smooth(Pa,D,25); D-=N*(D*N).sum(1,keepdims=True); D/=np.linalg.norm(D,axis=1,keepdims=True)+1e-9
big=smooth(Pa,P,260); rel=((P-big)*N).sum(1); print("rel",np.percentile(rel,[2,10,50,90,98]).round(4)); rs=smooth(Pa,rel,8); P=P+N*np.clip(rs*.9,-.008,.002)[:,None]; N=vnorm(P,T); N=smooth(Pa,N,4); N/=np.linalg.norm(N,axis=1,keepdims=True)
def vis(v,N,oc,res=900):
    o=np.zeros(len(v)); al=np.vstack([v,oc])
    for a in range(0,360,30):
        for e in(-15,20,55):
            A_,E_=np.radians(a),np.radians(e); D_=np.array([np.cos(A_)*np.cos(E_),np.sin(A_)*np.cos(E_),np.sin(E_)]); r=np.array([-np.sin(A_),np.cos(A_),0]); u=np.cross(D_,r); q=np.clip(((al@u+.6)/1.2*res).astype(int),0,res-1)*res+np.clip(((al@r+.6)/1.2*res).astype(int),0,res-1); z=al@D_; b=np.full(res*res,-9.); np.maximum.at(b,q,z); o+=(z[:len(v)]>b[q[:len(v)]]-.010)*np.clip(N@D_,0,1)
    return o
V=vis(P,N,v[~coat&~hair]); np.savez("shell0.npz",P=P,T=T,N=N,D=D,rel=rs,V=V); print("shell",n,len(T),"vis",(V>.2).mean().round(2),round(time.time()-t0,1))
sh=.35+.65*np.clip(N@np.array([.5,.3,.8]),0,1); body=v[~coat]; sheet([splat(np.vstack([P,body]),np.vstack([(D*.5+.5)*sh[:,None],np.full((len(body),3),.45)]),a,e,(0,0,.1),.55,800,np.vstack([N,d["N"][~coat]]),3) for a,e in((0,0),(60,0),(90,0),(180,0),(-90,0),(35,40))],"v6.png",3)
