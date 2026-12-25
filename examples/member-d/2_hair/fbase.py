# 皮草：区域、收回毛刺后的底面、毛流方向 → fb.npz
from lib import *; from splat import *; from scipy.spatial import cKDTree; import time; t0=time.time()
d=np.load("w.npz"); s0=np.load("s0.npz"); v,N,C,t=d["v"],d["N"],d["C"],d["t"]; n=len(v); hf=np.load("hf.npz"); hair=np.zeros(n,bool); hair[hf["hi"]]=1; x,y,z=v.T; A=adj(n,t); P=avg(A); rg=s0["rgs"]; L=s0["Ls"]
cand=s0["coat"]&~hair&(z>-.112)&(z<.335)
# 大尺度粗糙度：抽样池化
rng=np.random.default_rng(3); ci=np.where((z>-.13)&(z<.36)&~hair)[0]; sm=rng.choice(ci,60000,replace=False); tr=cKDTree(v[sm]); r0=np.linalg.norm(N[sm]-smooth(P,N,10)[sm],axis=1)
_,k=tr.query(v[sm],k=60,workers=-1); R=r0[k].mean(1); _,k=tr.query(v[ci],k=3,workers=-1); rough=np.zeros(n); rough[ci]=R[k].mean(1)
coat=np.load('coat2.npy') if __import__('os').path.exists('coat2.npy') else cand&(rough>.20); 
for _ in range(0): coat=smooth(P,coat.astype(float),25)>.5
coat&=~hair
i=np.where(coat)[0]; nc,cl=cg.connected_components(A[i][:,i],directed=False); cn=np.bincount(cl); coat[i[cn[cl]<3000]]=0; print("coat",coat.sum(),"comps",np.sort(cn)[::-1][:6],round(time.time()-t0,1))
i=np.where(coat)[0]; ring=np.where((smooth(P,coat.astype(float),1)>0)&~coat)[0]; sub=np.r_[i,ring]; Q=avg(A[sub][:,sub]).astype("f4").tocsr(); q=v[sub].astype("f4").copy(); fx=len(i); p0=q.copy()
for it in range(170): q=q*.35+(Q@q)*.65; q[fx:]=p0[fx:]
vs=v.copy(); vs[sub]=q; disp=np.zeros_like(v); disp[sub]=v[sub]-q; NB=vnorm(vs,t); NB=smooth(P,NB,25); NB/=np.linalg.norm(NB,axis=1,keepdims=True)+1e-9
ht=(disp*NB).sum(1); np.save('ht.npy',ht); print("spike h",np.percentile(ht[i],[5,25,50,75,95]).round(4),round(time.time()-t0,1))
dt=disp-NB*ht[:,None]; w=np.maximum(ht,0)+1e-5; s=rng.choice(i,50000,replace=False); tr=cKDTree(vs[i]); _,k=tr.query(vs[s],k=260,workers=-1); k=i[k]; nw=np.clip((NB[k]*NB[s][:,None]).sum(2),0,1)*w[k]; T=(dt[k]*nw[...,None]).sum(1)/nw.sum(1)[:,None]; H=(ht[k]*nw).sum(1)/nw.sum(1)
def tan(a,n): return a-n*(a*n).sum(1,keepdims=True)
def unit(a): return a/(np.linalg.norm(a,axis=1,keepdims=True)+1e-9)
g=np.tile([0,0,-1.],(len(s),1)); g=tan(g,NB[s]); m0=np.median(np.linalg.norm(T,axis=1)); al=(unit(T)*unit(g)).sum(1); print("align gravity",np.percentile(al,[5,25,50,75]).round(2),"mag",m0)
T=unit(T)*np.minimum(np.linalg.norm(T,axis=1,keepdims=True)/m0,1.5)*.8+g*.95
ts=cKDTree(vs[s]); _,k=ts.query(vs[s],k=26,workers=-1)
for _ in range(3): nw=np.clip((NB[s][k]*NB[s][:,None]).sum(2),0,1); T=tan((T[k]*nw[...,None]).sum(1)/26,NB[s])
_,k=ts.query(vs[i],k=4,workers=-1); D=np.zeros_like(v); D[i]=unit(tan(T[k].mean(1),NB[i])); hh=np.zeros(n); hh[i]=H[k].mean(1)
# 局部平面投影：彻底去掉毛刺；再把层间沟加深
from scipy.spatial import cKDTree as KT
Pm,Nm=vs[i],NB[i]
for K_,ns in((60,140000),(60,140000)):
    r=rng.choice(len(i),ns,replace=False); tq=KT(Pm[r]); _,k=tq.query(Pm[r],k=K_,workers=-1); w=np.clip((Nm[r][k]*Nm[r][:,None]).sum(2),0,1)**2+1e-4; mu=(Pm[r][k]*w[...,None]).sum(1)/w.sum(1)[:,None]; nu=unit((Nm[r][k]*w[...,None]).sum(1))
    _,k=tq.query(Pm,k=5,workers=-1); mu=mu[k].mean(1); nu=unit(nu[k].mean(1)); Pm=Pm-nu*((Pm-mu)*nu).sum(1,keepdims=True); Nm=nu
r=rng.choice(len(i),40000,replace=False); tq=KT(Pm[r]); _,k=tq.query(Pm[r],k=420,workers=-1); w=np.clip((Nm[r][k]*Nm[r][:,None]).sum(2),0,1); mu=(Pm[r][k]*w[...,None]).sum(1)/w.sum(1)[:,None]; rel=((Pm[r]-mu)*Nm[r]).sum(1); _,k=tq.query(Pm[r],k=16,workers=-1); rel=rel[k].mean(1); _,k=tq.query(Pm,k=4,workers=-1); rel=rel[k].mean(1); print("relief",np.percentile(rel,[2,10,25,50,75,95]).round(4))
rl=np.zeros(n); rl[i]=rel; Pm=Pm+Nm*np.clip((rel-np.median(rel))*1.1,-.007,.003)[:,None]; vs[i]=Pm; NB[i]=Nm
np.savez("fb.npz",rel=rl.astype("f4"),coat=coat,vs=vs.astype("f4"),NB=NB.astype("f4"),D=D.astype("f4"),h=hh.astype("f4"),ring=ring); col=np.where(coat[:,None],D*.5+.5,.35); sh=.5+.5*np.clip(NB@np.array([.4,.2,.8]),0,1)
sheet([splat(vs,col*sh[:,None],a,0,(0,0,.1),.55,800,NB,2) for a in(0,90,180,-90)],"v4.png"); print("done",round(time.time()-t0,1))
