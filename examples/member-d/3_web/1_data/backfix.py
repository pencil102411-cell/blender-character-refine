# 头发盖住的后背，外套本来有个 V 形大洞（原模型头发和衣服连成一体）：补一块曲面、种上旁边的毛，并去掉洞口翘起的碎片 → backfix.npz
import numpy as np; from scipy.spatial import cKDTree; from scipy.sparse import lil_matrix,vstack,diags; from scipy.sparse.linalg import spsolve; from scipy.ndimage import gaussian_filter,distance_transform_edt
rng=np.random.default_rng(7); unit=lambda v:v/(np.linalg.norm(v,axis=-1,keepdims=True)+1e-12)
v=np.load("bodyvis.npz"); d=np.load("dec_out_b.npz"); L=d["co_liner"].astype(float); T=d["tri_liner"]; fu=np.load("h_皮草_外套.npz")["X"][:,0]; H=np.load("h_头发_长发.npz")["X"].reshape(-1,3).astype(float)
KD=cKDTree(fu); c=L[T]; fn=np.cross(c[:,1]-c[:,0],c[:,2]-c[:,0]); ar=np.linalg.norm(fn,axis=1); fn/=ar[:,None]+1e-15
# 洞口碎片：上半截后背、肩头上没长毛的面
cen=c.mean(1); far=np.minimum(KD.query(cen)[0],KD.query(c.reshape(-1,3))[0].reshape(-1,3).min(1)+.001)>.0024; zone=(cen[:,0]<-.085)&(np.abs(cen[:,1])<.118)&(cen[:,2]>.07); drop=(far&zone)|(zone&(fn[:,0]>-.05)&(cen[:,0]<-.16)&(np.abs(cen[:,1])<.10))   # 第二项：洞口往里翻的卷边
# 剩下的小岛也去掉
from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
k=T[~drop]; u,inv=np.unique(np.round(L/1e-6).astype("i8"),axis=0,return_inverse=True); inv=inv.ravel(); kk=inv[k]; n_,lab=connected_components(coo_matrix((np.ones(len(kk)*2),(np.r_[kk[:,0],kk[:,1]],np.r_[kk[:,1],kk[:,2]])),shape=(len(u),len(u))),directed=False); cnt=np.bincount(lab[kk[:,0]],minlength=n_); idx=np.where(~drop)[0]; drop[idx[cnt[lab[kk[:,0]]]<60]]=True
# 高度场 x(y,z)
S=.004; ys=np.arange(-.124,.1241,S); zs=np.arange(.03,.2981,S); ny,nz=len(ys),len(zs); q=rng.choice(len(c),500000,p=ar/ar.sum()); Q=np.einsum("ijk,ij->ik",c[q],rng.dirichlet((1,1,1),len(q))); ok=(fn[q][:,0]<-.35)&(~drop[q])&(Q[:,0]<-.15)&(KD.query(Q,workers=-1)[0]<.0035); Q=Q[ok]
def cell(P,f,least):
    i=np.round((P[:,1]-ys[0])/S).astype(int); j=np.round((P[:,2]-zs[0])/S).astype(int); m=(i>=0)&(i<ny)&(j>=0)&(j<nz); o=np.full((ny,nz),np.nan); key=i[m]*nz+j[m]; s=np.argsort(key); key=key[s]; x=P[m][s][:,0]; b=np.r_[0,np.where(np.diff(key))[0]+1,len(key)]
    for a,e in zip(b[:-1],b[1:]):
        if e-a>=least: o.flat[key[a]]=f(x[a:e])
    return o
X=cell(Q,lambda x:np.percentile(x,15),6); hin=cell(H[H[:,0]<-.13],lambda x:np.percentile(x,97),12); Y_,Z_=np.meshgrid(ys,zs,indexing="ij")
hole=np.isnan(X)&(Z_>.09); near=distance_transform_edt(~hole); X[(near<2.5)&(Z_>.10)&(np.abs(Y_)<.105)]=np.nan   # 洞边翘起的不可信
ci=np.clip(np.round((cen[:,1]-ys[0])/S).astype(int),0,ny-1); cj=np.clip(np.round((cen[:,2]-zs[0])/S).astype(int),0,nz-1); drop|=(near[ci,cj]<2.0)&(cen[:,0]<-.165)&(np.abs(cen[:,1])<.10)&(cen[:,2]>.09)&(cen[:,2]<.30)   # 洞边一圈交给补片
lim=np.where(np.isnan(hin),-9,hin+.0105); known=~np.isnan(X); w=np.where(known,1.,0.); x0=np.where(known,X,0.)
# 领口后侧往脖子收：顶上一排给目标
top=(Z_>zs[-1]-S*.5); tx=-.205-.006*np.cos(Y_/.05); w[top&~known]=.6; x0[top&~known]=tx[top&~known]
I=lambda i,j:i*nz+j; rows=[]; A=lil_matrix((2*ny*nz,ny*nz)); r=0
for i in range(ny):
    for j in range(nz):
        if 0<i<ny-1: A[r,I(i-1,j)]=1; A[r,I(i,j)]=-2; A[r,I(i+1,j)]=1
        r+=1
        if 0<j<nz-1: A[r,I(i,j-1)]=.6; A[r,I(i,j)]=-1.2; A[r,I(i,j+1)]=.6
        r+=1
A=A.tocsr(); M=(A.T@A)*3.0; xs=x0.copy(); push=np.zeros_like(w)
for it in range(12):   # 不许顶到头发里：越界的格子加约束再解
    W_=(w+push).ravel(); b=(w*x0+push*np.maximum(lim,-9)).ravel(); xs=spsolve((M+diags(W_+1e-9)).tocsc(),b).reshape(ny,nz); bad=xs<lim-1e-4; push=np.where(bad,np.maximum(push*2,2.),push)
    if not bad.any(): break
xs=np.maximum(xs,lim); xs=np.where(known,np.maximum(xs,X),xs); xs=gaussian_filter(xs,.7)
# 肩头：补片两侧顶上不超出肩膀的高度
fz=np.array([np.percentile(L[~np.isin(np.arange(len(L)),np.unique(T[drop]))][:,2][(np.abs(L[~np.isin(np.arange(len(L)),np.unique(T[drop]))][:,1]-y)<.008)&(L[~np.isin(np.arange(len(L)),np.unique(T[drop]))][:,0]<-.10)],99) if True else 0 for y in ys]); print("肩高",fz.round(3)[::6])
use=(hole|(near<4.5))&((np.abs(Y_)<.052)|(xs<-.150)); use&=(Z_<np.where(np.abs(Y_)>.05,fz[:,None]+.004,1)); inn=.0035*np.clip((near-2.)/2.,0,1)   # 压在原来的毛下面一点
G=np.stack([xs+inn,Y_,Z_],-1); ztop=.33; 
# 顶边往里卷，和脖子接上
roll=[]
P=G.reshape(-1,3); q4=[]; V=lambda i,j:i*nz+j
for i in range(ny-1):
    for j in range(nz-1):
        a=[(i,j),(i+1,j),(i+1,j+1),(i,j+1)]
        if all(use[p] for p in a): q4.append([V(*p) for p in a])
q4=np.array(q4); F=np.r_[q4[:,[0,2,1]],q4[:,[0,3,2]]]; cols=[i for i in range(ny) if use[i,nz-1] and abs(ys[i])<.046]; add=[]; base=len(P)
for m,(dx,dz) in enumerate(((.005,.002),(.010,.000),(.014,-.006),(.016,-.014))): add.append(np.c_[G[cols,-1,0]+dx,G[cols,-1,1]*(1-.05*(m+1)),G[cols,-1,2]+dz])
P=np.r_[P,np.concatenate(add)]; nc=len(cols); prev=np.array([V(i,nz-1) for i in cols])
for m in range(4): cur=base+m*nc+np.arange(nc); f=np.c_[prev[:-1],prev[1:],cur[1:],cur[:-1]]; F=np.r_[F,f[:,[0,2,1]],f[:,[0,3,2]]]; prev=cur
g=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]); 
if np.median(g[:,0])>0: F=F[:,::-1]; g=-g
N=np.zeros_like(P); [np.add.at(N,F[:,a],g) for a in range(3)]; N=unit(N); u=np.unique(F); mp=np.full(len(P),-1); mp[u]=np.arange(len(u)); P,N,F=P[u],N[u],mp[F]
# 种毛：密度和旁边一样，形状借自同高度附近没被头发挡光的毛
FX,FR,FC,FS,vf=[v[k].astype(float) for k in("FX","FR","FC","FS","vf")]; keep=~(((FX[:,0,0]<-.085)&(np.abs(FX[:,0,1])<.118)&(FX[:,0,2]>.07))&(cKDTree(L[np.unique(T[~drop])]).query(FX[:,0])[0]>.02)); print("去掉的面",drop.sum(),"悬空的毛",(~keep).sum())
c2=P[F]; a2=np.linalg.norm(np.cross(c2[:,1]-c2[:,0],c2[:,2]-c2[:,0]),axis=1)/2; hold=c[~drop]; dens=len(FX)/(np.linalg.norm(np.cross(hold[:,1]-hold[:,0],hold[:,2]-hold[:,0]),axis=1)/2).sum(); a2=a2*np.where((c2[:,:,2].max(1)>zs[-1]+.001)|(c2[:,:,0].mean(1)>-.150),.0,1.); n=int(a2.sum()*dens*.85); p=rng.choice(len(c2),n,p=a2/a2.sum()); bc=rng.dirichlet((1,1,1),n); R0=np.einsum("ijk,ij->ik",c2[p],bc); N0=unit(np.einsum("ijk,ij->ik",N[F[p]],bc))
LN=v["LN"]; src=np.where(keep&(FX[:,0,0]<-.21)&(np.abs(FX[:,0,1])<.13)&(FX[:,0,2]>.02)&(FX[:,0,2]<.30))[0]; sky=vf[src][:,3:,8].mean(1); src=src[sky>np.percentile(sky,45)]; SN=LN[cKDTree(L).query(FX[src,0])[1]]; zz=FX[src,0,2]; band=np.argsort(zz); pick=[]
for z in R0[:,2]: j=np.clip(np.searchsorted(zz[band],min(z,.24))+rng.integers(-160,160),0,len(band)-1); pick.append(band[j])
pick=np.array(pick); D=FX[src[pick]]-FX[src[pick],:1]; sn=SN[pick]; h=np.einsum("ijk,ik->ij",D,sn); tan=D-h[...,None]*sn[:,None]; ln=np.linalg.norm(D[:,-1],axis=1)
# 贴着面往下倒：法线方向的高度压低，别顶穿头发
tn=tan-np.einsum("ijk,ik->ij",tan,N0)[...,None]*N0[:,None]; X2=R0[:,None]+tn*1.05+(np.clip(h,0,None)*.62+.0004)[...,None]*N0[:,None]
hi=np.nan_to_num(np.where(np.isnan(hin),-9,hin)+.0012,nan=-9); ii=np.clip(np.round((X2[...,1]-ys[0])/S).astype(int),0,ny-1); jj=np.clip(np.round((X2[...,2]-zs[0])/S).astype(int),0,nz-1); X2[...,0]=np.maximum(X2[...,0],hi[ii,jj]); lit=vf[src[pick]]*.86
print("补片",len(P),"点",len(F),"面，补毛",n,"根；补片 x 与头发内侧间隙 mm 最小",round(float((xs-np.where(np.isnan(hin),-9,hin))[use].min()*1330),1))
lv=np.repeat(lit[:,1:3].mean((0,1))[None],len(P),0)
np.savez("backfix.npz",P=P,N=N,F=F,vl=lv,FX=X2.astype("f4"),FR=FR[src[pick]].astype("f4"),FC=FC[src[pick]].astype("f4"),FS=FS[src[pick]].astype("f4"),vf=lit.astype("f4"),drop=drop,keep=keep)
