# hgroom.py 输入 输出
from lib import *; from scipy.spatial import cKDTree; import sys,time; t0=time.time(); rng=np.random.default_rng(11)
f=np.load("hf.npz"); p,n=f["p"],f["n"]; g=np.load(sys.argv[1]); X=g["X"].astype("f8"); L=g["L"]; dd=g["dd"].astype("f8"); M,K,_=X.shape; tt=np.linspace(0,1,K)
k=L>.035; X,L,dd=X[k],L[k],dd[k]; M=len(X)
E=X[:,-1]; S0=X[:,0]
ban=(E[:,2]>.383)&(E[:,2]<.440)&(np.abs(E[:,1])<.047)&(E[:,0]>-.078)
# 刘海：分成细缕，稀疏一些，长短不齐
def n1(a,s): i=np.floor(a).astype(int); u=a-i; u=u*u*(3-2*u); h=lambda q:np.modf(np.abs(np.sin((q+s*57)*127.1)*43758.5453))[0]; return h(i)*(1-u)+h(i+1)*u
wis=.6*n1(E[:,1]*330,1)+.4*n1(E[:,1]*900,2); keep=np.ones(M,bool); nb=ban.sum(); target=float(sys.argv[3]) if len(sys.argv)>3 else 9000; pr=np.clip(ss(.30,.70,wis)*1.6+.08,0,1); pr*=target/pr[ban].sum(); keep[ban]=rng.random(nb)<pr[ban]
T_=np.gradient(X,axis=1); T_/=np.linalg.norm(T_,axis=2,keepdims=True)+1e-9; odd=((np.abs(T_[:,:,1])>.80)&(np.abs(X[:,:,1])<.014)&(X[:,:,2]>.448)&(X[:,:,0]>-.090)).any(1); print("odd",odd.sum()); keep&=~odd
X,L,dd,ban,wis=X[keep],L[keep],dd[keep],ban[keep],wis[keep]
# 长发下段加密：相邻两根之间插一根
lg=np.where((X[:,-1,2]<.17)&~ban)[0]; pick=rng.choice(lg,int(len(lg)*.55),replace=False); mi=X[:,30].copy(); _,nn_=cKDTree(mi[lg]).query(mi[pick],k=7,workers=-1); nn_=lg[nn_[np.arange(len(pick)),rng.integers(1,7,len(pick))]]; gap=np.linalg.norm(X[pick]-X[nn_],axis=2).max(1); okk=gap<.010; wq=rng.uniform(.3,.7,okk.sum())[:,None,None]; XA=X[pick][okk]*wq+X[nn_][okk]*(1-wq); print("densify",len(lg),okk.sum())
X=np.concatenate([X,XA]); L=np.r_[L,np.linalg.norm(np.diff(XA,axis=1),axis=2).sum(1)]; dd=np.r_[dd,dd[pick][okk]]; ban=np.r_[ban,np.zeros(okk.sum(),bool)]; wis=np.r_[wis,rng.random(okk.sum())]; M=len(X)
# 分缝前端往前落的短发，把中缝填满
th=lambda P:np.degrees(np.arctan2(P[...,2]-.40,P[...,0]+.12)); rr_=lambda P:np.hypot(P[...,0]+.12,P[...,2]-.40); pt=X.reshape(-1,3); a_=th(pt); r_=rr_(pt); s_=(np.abs(pt[:,1])>.003)&(np.abs(pt[:,1])<.011)&(pt[:,0]>-.13)&(pt[:,2]>.385); tb=np.arange(-8,104,3.); rb=np.array([np.percentile(r_[s_&(np.abs(a_-c)<2)],70) if (s_&(np.abs(a_-c)<2)).sum()>20 else np.nan for c in tb]); g_=~np.isnan(rb); rb=np.interp(tb,tb[g_],rb[g_]); rb=np.convolve(np.pad(rb,2,mode="edge"),[.1,.2,.4,.2,.1],"valid"); print("center r",rb.round(4)[::4])
G=2300; ye=np.where(rng.random(G)<.75,rng.uniform(-.029,.029,G),rng.normal(0,.009,G)); y0=ye; t0_=rng.uniform(62,98,G); t1_=np.where(rng.random(G)<.22,rng.uniform(8,30,G),rng.uniform(-5,9,G)-5*(np.abs(ye)/.03)**2); u_=tt[None]; TH=t0_[:,None]*(1-u_)+t1_[:,None]*u_; prog=(t0_[:,None]-TH)/70; Y_=y0[:,None]*(.10+.90*np.clip(prog,0,1.2)**.75)+rng.normal(0,.0012,G)[:,None]*u_; Rr=np.interp(TH,tb,rb)-.0005; XS=np.stack([-.12+Rr*np.cos(np.radians(TH)),Y_,.40+Rr*np.sin(np.radians(TH))],2)
bw=np.load("brow.npz")["P"].reshape(140,220,3); bt=cKDTree(bw[...,1:].reshape(-1,2)); q_=lambda yy,zz:bw[...,0].ravel()[bt.query(np.stack([yy.ravel(),np.clip(zz.ravel(),.389,.452)],1),workers=-1)[1]].reshape(yy.shape)
dr=np.maximum(q_(XS[:,:,1]*0,XS[:,:,2])-q_(XS[:,:,1],XS[:,:,2]),0); XS[:,:,0]-=dr*.92; low=XS[:,:,2]<.440; XS[:,:,0]=np.where(low,np.maximum(XS[:,:,0],q_(XS[:,:,1],XS[:,:,2])+.0022),XS[:,:,0]); XS[:,:,0]=__import__("scipy.ndimage",fromlist=["x"]).gaussian_filter1d(XS[:,:,0],2,axis=1,mode="nearest")
LS=np.linalg.norm(np.diff(XS,axis=1),axis=2).sum(1); X=np.concatenate([X,XS]); L=np.r_[L,LS]; dd=np.r_[dd,XS[:,-1]-XS[:,-2]]; ban=np.r_[ban,np.ones(G,bool)]; wis=np.r_[wis,rng.random(G)]; M=len(X); print("strands",M,"bangs",nb,"->",ban.sum())
def resamp(X,a,b):
    pos=(a[:,None]+(b-a)[:,None]*tt[None])*(K-1); i=np.clip(np.floor(pos).astype(int),0,K-2); fr=(pos-i)[...,None]; r=np.arange(len(X))[:,None]; return X[r,i]*(1-fr)+X[r,i+1]*fr
new=np.zeros(M,bool); new[-G:]=1
end=np.where(new,1-rng.random(M)**2*.16,np.where(ban,np.where(rng.random(M)<.10+.22*wis,1-rng.random(M)*.06,1-rng.random(M)**.75*.56),1-rng.random(M)**2*.10*ss(.1,.3,L))); 
cv=np.load("w.npz")["v"][np.load("coat2.npy")]; cd_,_=cKDTree(cv[::4]).query(X[:,-1],workers=-1); sh=(~ban)&(cd_<.012)&(X[:,-1,2]>.19)&(X[:,-1,2]<.37); cut=np.clip(rng.random(M)**.8*.030/np.maximum(L,.05),0,.25); end=np.where(sh,end-cut,end); print("shoulder ends",sh.sum()); X=resamp(X,np.zeros(M),end); L=L*end
# 左耳上方那撮断头发：并进旁边往下走的长发
cE=np.array([-.088,.048,.378]); tipd=np.linalg.norm(X[:,-1]-cE,axis=1); E_=np.where((tipd<.019)&~ban)[0]; near_=np.linalg.norm(X-cE,axis=2).min(1); NN=np.where((near_<.020)&(X[:,-1,2]<.30)&~ban)[0]; print("ear lock",len(E_),"guides",len(NN))
def bylen(P,n=K):
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; return s
stay=rng.random(len(E_))<.62; Es=E_[stay]; fs_=np.ones(M); fs_[Es]=1-rng.random(len(Es))**1.4*.30; X=resamp(X,np.zeros(M),fs_); L=L*fs_
for e_ in E_[~stay]:
    c=NN[rng.integers(0,len(NN),24)]; c=c[np.argmin(np.linalg.norm(X[c][:,int(K*.12)]-X[e_][int(K*.35)],axis=1))]; G_=X[c]; sg_=bylen(G_); se_=bylen(X[e_]); u_=np.minimum(sg_/se_[-1],1); Ee=np.stack([np.interp(np.minimum(sg_,se_[-1]),se_,X[e_][:,a]) for a in range(3)],1); w_=ss(.80,.30,u_)[:,None]; X[e_]=Ee*w_+(G_+rng.normal(0,.0012,3))*(1-w_); L[e_]=sg_[-1]
# 法线
kt=cKDTree(p); kk=np.arange(0,K,3); kk=np.unique(np.r_[kk,K-1]); _,j=kt.query(X[:,kk].reshape(-1,3),workers=-1); Nk=n[j].reshape(M,len(kk),3); NX=np.empty_like(X)
for a in range(3): 
    ii=np.clip(np.searchsorted(kk,np.arange(K),side="right")-1,0,len(kk)-2); fr=(np.arange(K)-kk[ii])/(kk[ii+1]-kk[ii]); NX[:,:,a]=Nk[:,ii,a]*(1-fr)+Nk[:,ii+1,a]*fr
NX/=np.linalg.norm(NX,axis=2,keepdims=True)+1e-9
# 分缝：发根拉到中线，缝里不留空
top=(X[:,0,2]>.452)&(np.abs(X[:,0,1])<.016); al0=tt[None]*L[:,None]; fo=np.exp(-(al0/.010)**1.3)*top[:,None]; X[:,:,1]+=(np.sign(X[:,0,1])*rng.uniform(.0001,.0010,M)-X[:,0,1])[:,None]*fo; X[:,:,2]+=.0010*np.exp(-((al0-.006)/.006)**2)*top[:,None]
pz=np.load("part.npz"); th=np.degrees(np.arctan2(X[:,:,2]-.40,X[:,:,0]+.12)); rr=np.hypot(X[:,:,0]+.12,X[:,:,2]-.40); ay=np.abs(X[:,:,1]); rt=np.interp(th,pz["tb"],pz["rb"])-.0016*np.clip(1-ay/.010,0,1); k_=1+ss(.013,.007,ay)*ss(.446,.456,X[:,:,2])*np.maximum(rt/rr-1,0); X[:,:,0]=-.12+(X[:,:,0]+.12)*k_; X[:,:,2]=.40+(X[:,:,2]-.40)*k_
# 成束
def clump(X,G,c,maxd):
    gi=rng.choice(M,G,replace=False); mid=X[:,int(K*.62)]; _,o=cKDTree(mid[gi]).query(mid,workers=-1); o=gi[o]; out=X.copy()
    for s in range(0,M,6000):
        a=X[s:s+6000]; b=X[o[s:s+6000]]; D=((a[:,:,None]-b[:,None])**2).sum(3) if False else (a**2).sum(2)[:,:,None]+(b**2).sum(2)[:,None]-2*np.einsum("mka,mla->mkl",a,b); q=D.argmin(2); tg=b[np.arange(len(a))[:,None],q]; e=tg-a; ds=np.linalg.norm(e,axis=2,keepdims=True)
        T=np.gradient(a,axis=1); T/=np.linalg.norm(T,axis=2,keepdims=True)+1e-9; e-=T*(e*T).sum(2,keepdims=True); out[s:s+6000]=a+e*np.where(ds<maxd,1,np.exp(-(ds/maxd-1)*2))*c[s:s+6000][...,None]
    return out
rv=rng.random(M); c1=(.04+.24*tt[None]**1.6)*(.5+rv[:,None])*np.where(ban,1.9,1)[:,None]; c2=(.08+.34*tt[None]**1.2)*(.5+rng.random(M)[:,None])
X=clump(X,max(300,M//95),c1,.007); X=clump(X,max(1500,M//14),c2,.003); print("clump",round(time.time()-t0,1))
# 厚度、起伏、碎发
h=np.where(ban,rng.uniform(-.0045,.0004,M),rng.uniform(-.0024,.0012,M)); ev=ss(0,.05,tt)[None]; X+=NX*((h[:,None]*ev)-.0016*(1-ev))[...,None]
BX=np.cross(NX,np.gradient(X,axis=1)); BX/=np.linalg.norm(BX,axis=2,keepdims=True)+1e-9; s=tt[None]*L[:,None]
ph=rng.random((M,4))*6.283; fly=(rng.random(M)<.022); am=np.where(fly,rng.uniform(.0012,.0038,M),rng.uniform(.0001,.0005,M))[:,None]*ss(.08,.5,tt)[None]
X+=BX*(am*(np.sin(s*rng.uniform(18,45,M)[:,None]+ph[:,:1])+.35*np.sin(s*130+ph[:,1:2])))[...,None]+NX*(am*.7*np.sin(s*rng.uniform(15,40,M)[:,None]+ph[:,2:3])+np.where(fly,.0022,0)[:,None]*ss(.1,.6,tt)[None])[...,None]
# 背后发尾：不越过中线打结，顺成一个尖
bk=(X[:,-1,0]<-.12)&(X[:,-1,2]<.16); sgn=np.sign(X[:,int(K*.55),1]); q0=X[:,:,1]*sgn[:,None]; wz=ss(.13,.05,X[:,:,2])*bk[:,None]; lo=rng.uniform(.0002,.0045,M)[:,None]; q1=np.sqrt(np.maximum(q0-lo,0)**2+1e-7)+lo; X[:,:,1]=sgn[:,None]*(q0*(1-wz)+q1*wz)
sm_=__import__("scipy.ndimage",fromlist=["x"]).gaussian_filter1d(X[bk],4,axis=1,mode="nearest"); wt_=ss(.5,.8,tt)[None,:,None]; X[bk]=X[bk]*(1-wt_)+sm_*wt_; print("back",bk.sum())
# 发梢：顺着去向延长一点并收细
ex=np.where(ban,rng.uniform(.001,.009,M),np.where(L>.15,rng.uniform(.002,.016,M),rng.uniform(.001,.008,M))); d1_,_=cKDTree(cv[::4]).query(X[:,-1],workers=-1); into=(~ban)&(d1_<.020)&(X[:,-1,2]>.19)&(X[:,-1,2]<.37); ex=np.where(into,rng.uniform(.010,.038,M),ex); d0=X[:,-1]-X[:,-4]; d0/=np.linalg.norm(d0,axis=1,keepdims=True)+1e-9; m=8; u=np.linspace(0,1,m+1)[1:]
gx=np.array([0,0,-1.]); TP=X[:,-1][:,None]+(d0[:,None]*u[None,:,None]+gx*(u**2*.35)[None,:,None]+rng.normal(0,.10,(M,1,3))*(u**2)[None,:,None])*ex[:,None,None]
X=np.concatenate([X,TP],1); K2=K+m; al=np.r_[tt*.93,.93+.07*u]
R=np.where(ban,.000052,.000060)[:,None]*np.clip(rng.normal(1,.14,M),.65,1.5)[:,None]*(1-.75*ss(.70,1,al)[None])*np.where(fly,.8,1)[:,None]
lock=n1(X[:,20,1]*140+X[:,20,0]*90,7)*.6+n1(X[:,20,1]*420+X[:,20,0]*300,8)*.4
# 硬折角：反复平滑，仍有折角的剔除
from scipy.ndimage import gaussian_filter1d as g1
def kink(X): T=np.diff(X,axis=1); T/=np.linalg.norm(T,axis=2,keepdims=True)+1e-9; return (T[:,1:]*T[:,:-1]).sum(2).min(1)
for q_ in range(4):
    bad_=np.where(kink(X)<.80)[0]
    if len(bad_)==0: break
    X[bad_]=np.concatenate([X[bad_][:,:1],g1(X[bad_],2.5+q_,axis=1,mode="nearest")[:,1:]],1)
rest=kink(X)<.60; print("kinks left",rest.sum())
# 头顶：贴着平滑曲面走，去掉折边和立起来的乱发
from scipy.interpolate import RegularGridInterpolator as RG
cw_=np.load("crown.npz"); cr=RG((cw_["gt"],cw_["gy"]),cw_["H"],bounds_error=False,fill_value=None); tX=np.degrees(np.arctan2(X[:,:,2]-.40,X[:,:,0]+.12)); rX=np.hypot(X[:,:,0]+.12,X[:,:,2]-.40); wc=ss(44,56,tX)*ss(148,134,tX)*ss(.052,.040,np.abs(X[:,:,1]))*(X[:,:,2]>.425); rc=cr(np.stack([np.clip(tX,30,150).ravel(),np.clip(X[:,:,1],-.06,.06).ravel()],1)).reshape(tX.shape); of=rng.uniform(-.0008,.0010,M)[:,None]; r2=rc+of+np.clip(rX-rc,-.0006,.0008); k2=1+wc*(r2/np.maximum(rX,1e-6)-1); X[:,:,0]=-.12+(X[:,:,0]+.12)*k2; X[:,:,2]=.40+(X[:,:,2]-.40)*k2
# 所有发丝都浮在底模外面
bs=np.load("base.npz"); hv=np.where((bs["hw"]>.3)&(bs["fh"]<.05))[0]; bt_=cKDTree(bs["B"][hv]); nb_=bs["NB"][hv]; pv=bs["B"][hv]; f_=X[:,::2].reshape(-1,3).astype("f4"); dd_,kk_=bt_.query(f_,distance_upper_bound=.006,workers=-1); ok_=np.isfinite(dd_); kk_=np.where(ok_,kk_,0); h_=((f_-pv[kk_])*nb_[kk_]).sum(1); mv_=np.where(ok_,np.clip(.0006-h_,0,.0045),0)[:,None]*nb_[kk_]; mv_=mv_.reshape(M,-1,3); mv_=__import__("scipy.ndimage",fromlist=["x"]).gaussian_filter1d(mv_,1.2,axis=1,mode="nearest"); full=np.empty_like(X); full[:,::2]=mv_; full[:,1:-1:2]=(mv_[:,:-1]+mv_[:,1:])/2 if K2%2 else (mv_[:,:-1]+mv_[:,1:])/2
if K2%2==0: full[:,-1]=mv_[:,-1]
print("lifted",(np.linalg.norm(mv_,axis=2)>.0003).mean().round(3)); X=X+full
# 胸前发尾：每缕往中心收成尖，外侧的短、中心的长
from scipy.cluster.vq import kmeans2
for sd_ in(-1,1):
    fs=np.where((X[:,-1,0]>-.135)&(X[:,-1,2]<.17)&~ban&(np.sign(X[:,24,1])==sd_))[0]; e_=X[fs,-10]; ya=np.abs(e_[:,1]); _,lb=kmeans2(np.stack([ya,ya*0],1),np.array([[np.percentile(ya,8),0],[np.percentile(ya,92),0]]),minit="matrix"); print("lock y",sd_,[(round(float(np.median(e_[lb==q,1])),3),round(float(np.median(e_[lb==q,2])),3)) for q in(0,1)])
    for c_ in range(2):
        g_=fs[lb==c_]
        if len(g_)<200: continue
        P_=X[g_]; zt=np.percentile(P_[:,-1,2],3); zb=np.arange(zt-.004,zt+.080,.004); fl=P_.reshape(-1,3); cz=np.array([np.median(fl[np.abs(fl[:,2]-q_)<.004][:,:2],axis=0) if (np.abs(fl[:,2]-q_)<.004).sum()>60 else [np.nan]*2 for q_ in zb]); ok_=~np.isnan(cz[:,0]); cz=np.stack([g1(np.interp(zb,zb[ok_],cz[ok_,k_]),2.0,mode="nearest") for k_ in(0,1)],1)
        ctr=np.stack([np.interp(P_[:,:,2],zb,cz[:,k_]) for k_ in(0,1)],2); dv=P_[:,:,:2]-ctr; rad=np.linalg.norm(dv[:,-10],axis=1); rk=np.argsort(np.argsort(rad))/len(g_); w_=ss(zt+.062,zt+.002,P_[:,:,2]); P_[:,:,:2]=ctr+dv*(1-.90*w_)[...,None]
        # 外侧的发丝提前收尾
        cutz=zt+.048*rk**1.3*rng.uniform(.5,1,len(g_)); ln=np.array([np.argmax(p[:,2]<c) if (p[:,2]<c).any() else K2-1 for p,c in zip(P_,cutz)]); ln=np.clip(ln,20,K2-1); pos=np.linspace(0,1,K2)[None]*ln[:,None]; i_=np.clip(np.floor(pos).astype(int),0,K2-2); fr=(pos-i_)[...,None]; rr_i=np.arange(len(g_))[:,None]; X[g_]=P_[rr_i,i_]*(1-fr)+P_[rr_i,i_+1]*fr; print("lock",sd_,c_,len(g_),"tip z",zt.round(3))
keep_=~rest; X=X[keep_]; R=R[keep_]; ban=ban[keep_]; L=L[keep_]; M=len(X); lock=lock[keep_]
S_=rng.random(M); col=np.array([.205,.183,.199])*(1+.44*(lock-.5)+.22*(S_-.5))[:,None]
cen=ss(.045,.012,np.abs(X[:,K0,1])) if False else np.exp(-(X[:,18,1]/.040)**2)*(X[:,18,0]>-.12); dk=np.where((X[:,0,2]>.45),(.016+(.030+.048*cen)*ss(-.175,-.150,X[:,0,0]))/np.maximum(L,.05),.0); print('root len frac',np.percentile(dk,[5,50,95]).round(3))
# 眼前的碎发剪到眉眼之间，和原图一样露出眼睛
u_=np.abs(X[...,1])/.00015; v_=(.375-X[...,2])/.00015+500; er_=rng.uniform(384,402,M)[:,None]; hit=(X[...,0]>-.088)&(u_>42)&(u_<228-.35*np.maximum(v_-400,0))&(v_>er_)&(v_<520); hc_=hit.any(1); k0=np.where(hc_,hit.argmax(1),51); fr=np.clip(k0/51,.15,1); q_=fr[hc_][:,None]*np.arange(52)[None]; q0=np.minimum(q_.astype(int),50); qf=(q_-q0)[...,None]; Xh=X[hc_]; r_=np.arange(len(Xh))[:,None]; X[hc_]=Xh[r_,q0]*(1-qf)+Xh[r_,q0+1]*qf; print("eye trims",hc_.sum(),"ban",(hc_&ban).sum())
np.savez(sys.argv[2],X=X.astype("f4"),R=R.astype("f4"),C=col.astype("f4"),S=S_.astype("f4"),ban=ban,dk=dk.astype('f4')); print("out",X.shape,round(time.time()-t0,1))
