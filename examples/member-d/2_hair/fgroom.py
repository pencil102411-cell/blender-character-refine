# fgroom.py 根数 头发npz 输出
from lib import *; from scipy.spatial import cKDTree; import sys,time; t0=time.time(); rng=np.random.default_rng(21); M=int(sys.argv[1])
d=np.load("w.npz"); t=d["t"]; f=np.load("shell.npz"); B,NB,D,V,t=f["P"],f["N"],f["D"],f["V"],f["T"]; coat=np.ones(len(B),bool); hf=np.load("hf.npz"); c0=np.load("coat2.npy"); hair=np.zeros(len(c0),bool); hair[hf["hi"]]=1; bv=d["v"][~c0&~hair]; bn=d["N"][~c0&~hair]
def unit(a): return a/(np.linalg.norm(a,axis=-1,keepdims=True)+1e-12)
tf=t[coat[t].all(1)]; ar=np.linalg.norm(np.cross(B[tf[:,1]]-B[tf[:,0]],B[tf[:,2]]-B[tf[:,0]]),axis=1)/2*ss(.02,.25,V[tf].mean(1)); print("area",ar.sum().round(4))
q=rng.choice(len(tf),M,p=ar/ar.sum()); a=np.sqrt(rng.random(M)); c=rng.random(M); bc=np.stack([1-a,a*(1-c),a*c],1); at=lambda F:(F[tf[q]]*bc[...,None]).sum(1); p=at(B); N0=unit(at(NB)); D0=unit(at(D)-N0*(at(D)*N0).sum(1,keepdims=True))
ci=np.where(coat)[0]; sm=ci; tr=cKDTree(B[sm]); Bs,Ns,Ds=B[sm],NB[sm],D[sm]
def noise(p,fr,seed):
    i=np.floor(p*fr+seed); u=p*fr+seed-i; u=u*u*(3-2*u); i=i.astype(np.int64); o=0
    for c in np.ndindex(2,2,2):
        k=i+np.array(c); h=(k[:,0]*374761393+k[:,1]*668265263+k[:,2]*1274126177+seed*977)&0xffffffff; h=((h^(h>>13))*1274126177)&0xffffffff; o=o+np.where(np.array(c),u,1-u).prod(1)*(((h^(h>>16))&0xffff)/65535.)
    return o*2-1
K=9; guard=rng.random(M)<.07; und=rng.random(M)<.30; re=at(f["rel"].astype("f8")[:,None])[:,0]; gv=ss(.0,-.0030,re); L=np.where(und,.018,.0285)*(1-.42*gv)*np.clip(rng.normal(1,.17,M),.5,1.5)*(1+.18*noise(p,38,3))*np.where(guard,1.25,1)*(1+.22*np.clip(noise(p,125,77),0,1))
tw=noise(p,42,5)*.34+noise(p,130,9)*.42+rng.normal(0,.12,M); BI=np.cross(N0,D0); d0=D0*np.cos(tw)[:,None]+BI*np.sin(tw)[:,None]; lift=np.radians(np.where(und,40,54)+rng.normal(0,11,M)+noise(p,120,15)*17+guard*6)
X=np.empty((M,K,3)); X[:,0]=p-N0*.0006; cur=unit(d0*np.cos(lift)[:,None]+N0*np.sin(lift)[:,None]); st=(L/(K-1))[:,None]
for i in range(1,K):
    s=(i-1)/(K-2); X[:,i]=X[:,i-1]+cur*st; _,k=tr.query(X[:,i],workers=-1); n_=Ns[k]; h=((X[:,i]-Bs[k])*n_).sum(1); hm=.0012+.0035*s; X[:,i]+=n_*np.clip(hm-h,0,.003)[:,None]
    dn=Ds[k]*np.cos(tw)[:,None]+np.cross(n_,Ds[k])*np.sin(tw)[:,None]; cur=unit(cur*.84+dn*.17-n_*(.02+.12*np.clip((h-.013)/.006,0,1))[:,None]+np.array([0,0,-.13])*(.3+s))
sg=np.linspace(0,1,K)[None]
for sp,cl in ((.0090,.46),(.0040,.52)):
    ck=int(ar.sum()/sp**2*1.3); cid=rng.choice(M,min(ck,M//4),replace=False); _,j=cKDTree(p[cid]).query(p,workers=-1); j=cid[j]; w=cl*np.clip(1+.6*noise(p,90,31),.35,1.45).clip(0,.93/cl)*(1-.75*guard); X+=(X[j]-X)*(w[:,None]*sg**1.5)[...,None]
for i in range(1,K):
    _,k=tr.query(X[:,i],workers=-1); h=((X[:,i]-Bs[k])*Ns[k]).sum(1); X[:,i]+=Ns[k]*np.clip(.0010+.0025*(i/(K-1))-h,0,.004)[:,None]
# 避开头发、手、裙子、毛衣
g=np.load(sys.argv[2]); hx=g["X"][:,8:44:3].reshape(-1,3); th=cKDTree(hx[rng.choice(len(hx),min(900000,len(hx)),replace=False)]); bad=np.zeros(M,bool)
hid=np.zeros(M,bool)
for i in(3,5,8): dd,_=th.query(X[:,i],distance_upper_bound=.0024,workers=-1); hid|=np.isfinite(dd)
# 压在头发下面的毛不剔除，改成贴底的短绒，免得交界处露出光秃的内衬
X[hid]=X[hid][:,:1]+(X[hid]-X[hid][:,:1])*rng.uniform(.28,.45,hid.sum())[:,None,None]; print("under hair",hid.mean().round(3))
wd_=np.zeros(M,bool)   # 手表表盘前面不留毛
for i in range(2,K): wd_|=(np.hypot(X[:,i,1]-.0806,X[:,i,2]-.0246)<.0135)&(X[:,i,0]>-.05)
bad|=wd_; print("on dial",wd_.sum())
to=cKDTree(bv); No=bn
for i in(2,5,8): dd,k=to.query(X[:,i],distance_upper_bound=.012,workers=-1); ok=np.isfinite(dd); k=np.where(ok,k,0); bad|=ok&(((X[:,i]-bv[k])*No[k]).sum(1)<.0003)
print("culled",bad.mean().round(3)); X,L,p,guard,und=X[~bad],L[~bad],p[~bad],guard[~bad],und[~bad]; M=len(X)
R=.000066*np.where(guard,1.15,np.where(und,.8,1))[:,None]*np.clip(rng.normal(1,.15,M),.6,1.5)[:,None]*(1-.80*sg**1.8)
tone=(1+.45*noise(p,60,41)+.25*noise(p,200,43))[:,None]; C=np.array([.0060,.0050,.0069])*np.clip(tone*(1-.55*gv[~bad][:,None]),.25,2); lt=rng.random(M)<.05+.05*noise(p,55,47); C=np.where(lt[:,None],C*4.2+.028,C)
np.savez(sys.argv[3],X=X.astype("f4"),R=R.astype("f4"),C=C.astype("f4"),S=rng.random(M).astype("f4")); print("fur",X.shape,round(time.time()-t0,1))
