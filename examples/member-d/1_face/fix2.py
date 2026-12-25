import sys,numpy as np
from scipy.sparse import coo_matrix,diags,identity
from scipy.sparse.linalg import splu
from scipy.sparse.csgraph import connected_components
from scipy.ndimage import median_filter,gaussian_filter,distance_transform_edt
s=sys.argv[1]; z=np.load(s+"/out/weld.npz"); P,F,inv=z["P"].copy(),z["F"],z["inv"]; C=np.load(s+"/out/col.npy")[z["first"]]; C=np.where(C<=.04045,C/12.92,((C+.055)/1.055)**2.4)
H=(P[:,2]>.28)&(P[:,0]>-.2); E=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]); E=E[H[E].any(1)]
A=coo_matrix((np.ones(len(E),np.float32),(E[:,0],E[:,1])),shape=(len(P),)*2).tocsr(); A=((A+A.T)>0).astype(np.float64)
def fill(q,name,rings=2,cut=None):
    for _ in range(rings): q=(A@q.astype(float)>0)|q
    i=np.where(q)[0]; W=A[i].tocoo()
    if cut is not None:
        up=P[:,2]>cut; keep=up[i[W.row]]==up[W.col]; W=coo_matrix((W.data*np.where(keep,1,1e-7),(W.row,W.col)),shape=W.shape)
    W=W.tocsr(); L=(diags(np.asarray(W.sum(1)).ravel())-W[:,i]).tocsc(); B=W[:,~q]@P[~q]; o=P[i].copy(); P[i]=splu(L+1e-12*identity(len(i))).solve(B)
    if cut is not None:
        x=A[i].tocoo(); cr=(up[i[x.row]]!=up[x.col])&q[x.col]; ring=np.zeros(len(P),bool); ring[i[x.row[cr]]]=1; ring[x.col[cr]]=1
        for side in(True,False):
            j=np.where(ring&(up==side))[0]; k,l=connected_components(A[j][:,j],directed=False)
            for h in range(k): P[j[l==h]]=P[j[l==h]].mean(0)
    print(name,len(i),"max move",np.linalg.norm(P[i]-o,axis=1).max().round(4)); return q
def seg(p,a,b,r):
    a,b=np.array(a),np.array(b); t=np.clip((p-a)@(b-a)/((b-a)@(b-a)),0,1); return np.linalg.norm(p-a-t[:,None]*(b-a),axis=1)<r
touched=np.zeros(len(P),bool)
for sy,xa,xb,y1,y2 in((-1,-.1163,-.1155,-.0445,-.0451),(1,-.119,-.118,.0442,.0442)):
    q=seg(P,(xa,y1,.3636),(xa,y1,.352),.0046)&(P[:,2]<.3638)|seg(P,(xa,y1,.3515),(xb,y2,.332),.0044); q|=seg(P,(xa+.001,sy*.0408,.3612),(xa+.001,sy*.0408,.351),.0036); q|=seg(P,(xa-.004,y1+sy*.0035,.3595),(xb-.004,y2+sy*.0035,.333),.0030)&(C.mean(1)>.36); touched|=fill(q,"earring",2,cut=.3606)
# 墨镜：相对头发下包络的凸起
c=np.array([-.15,0,.385]); cand=np.where((P[:,2]>.425)&(P[:,0]>-.16))[0]; d=P[cand]-c; r=np.linalg.norm(d,axis=1); a=np.degrees(np.arctan2(d[:,1],np.hypot(d[:,0],d[:,2]))); b=np.degrees(np.arctan2(d[:,2],d[:,0]))
ia=((a+90)/1.5).astype(int); ib=((b+180)/1.5).astype(int); g=np.full((121,241),np.nan)
k=ia*241+ib; o=np.lexsort((r,k)); ks,st,ct=np.unique(k[o],return_index=True,return_counts=True); g.ravel()[ks]=r[o][st+(ct*.08).astype(int)]
m=np.isnan(g); idx=distance_transform_edt(m,return_distances=False,return_indices=True); g=g[tuple(idx)]; g=np.minimum(g,median_filter(g,7)); g=gaussian_filter(g,1.2)
pro=r-g[ia,ib]; print("protrusion pct",np.percentile(pro,[5,50,90,95,99]).round(4))
rgb=C[cand]; red=rgb[:,0]>2.2*rgb[:,1]; p=P[cand]
arm=np.zeros(len(cand),bool)
for sy in(-1,1): arm|=seg(p,(-.082,sy*.0504,.4766),(-.1138,sy*.0608,.4332),.0046)
U=np.array([0,1.,0]); Wv=np.array([-.639,0,.739]); Wv/=np.linalg.norm(Wv); Nn=np.array([.758,0,.652]); Nn/=np.linalg.norm(Nn); e=p-np.array([-.0818,0,.4776]); eu,ew,en=e@U,e@Wv,e@Nn
top=(en>-.0115)&(en<.012)&(((abs(eu)-.0277)/.0262)**2+((ew+.001)/.0195)**2<1)|(abs(eu)<.012)&(abs(ew)<.013)&(en>-.010)&(en<.012)|(abs(abs(eu)-.0515)<.0075)&(abs(ew)<.012)&(en>-.017)&(en<.009)
q=np.zeros(len(P),bool); q[cand]=(top&((pro>.0012)|red))|(arm&((pro>.0002)|(rgb.mean(1)>.36))); print("glasses sel",q.sum(),"red",(red&top).sum()); touched|=fill(q,"glasses",3)
for _ in range(3): touched=(A@(touched&(P[:,2]>.44)).astype(float)>0)|touched
for _ in range(25):   # 填补处再抹平一圈
    t=np.where(touched&(P[:,2]>.44))[0]; P[t]=.5*P[t]+.5*(A[t]@P)/np.asarray(A[t].sum(1))
q=touched.copy()
for _ in range(3): q=(A@q.astype(float)>0)|q
i=np.where(q)[0]; bad=~q; La=(diags(np.asarray(A[i].sum(1)).ravel())-A[i][:,i]).tocsc(); col=C.copy(); col[i]=splu(La+1e-9*identity(len(i))).solve(A[i][:,bad]@C[bad]); K=q.astype(float)
for _ in range(4): t=np.where(A@K>0)[0]; K[t]=np.maximum(K[t]*.5+.5*(A[t]@K)/np.asarray(A[t].sum(1)).ravel(),0); 
K=np.clip(K*1.3,0,1)
n=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]); N=np.zeros_like(P)
for k in range(3):
    for j in range(3): N[:,j]+=np.bincount(F[:,k],n[:,j],len(P))
N/=np.linalg.norm(N,axis=1,keepdims=True)+1e-20
np.savez(s+"/out/fix2.npz",v=P[inv].astype(np.float32),n=N[inv].astype(np.float32),t=touched[inv].astype(np.float32),k=K[inv].astype(np.float32),kc=col[inv].astype(np.float32))
# 领口取样
ax=-.128; th=np.degrees(np.arctan2(P[:,1],P[:,0]-ax)); R=np.hypot(P[:,0]-ax,P[:,1]); dark=(C.max(1)<.05)&(P[:,2]>.283)&(P[:,2]<.324)&(P[:,0]>-.135)&(R<.034)&(abs(th)<92)
T=np.arange(-90,91,5.); Z=np.arange(.288,.3221,.002); G=np.full((len(T),len(Z)),np.nan)
for i,t in enumerate(T):
    for j,zz in enumerate(Z):
        w=dark&(abs(th-t)<3)&(abs(P[:,2]-zz)<.0012)
        if w.sum()>4: G[i,j]=np.percentile(R[w],80)
np.savez(s+"/out/collar.npz",T=T,Z=Z,G=G); np.set_printoptions(linewidth=220,precision=4); print(T[::3]); print(Z); print(G[::3])
