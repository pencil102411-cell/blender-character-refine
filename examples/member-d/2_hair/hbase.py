# 底模：刘海块收成额头，头发块内收抹平；输出 base.npz（焊接点）
from lib import *; from scipy.spatial import cKDTree; import time; t0=time.time()
d=np.load("w.npz"); v,N,C,t=d["v"],d["N"],d["C"],d["t"]; f=np.load("hf.npz"); hi=f["hi"]; n=len(v); hair=np.zeros(n,bool); hair[hi]=1; A=adj(n,t); P=avg(A); x,y,z=v.T
rng=np.random.default_rng(2); Ns=f["Ns"]
hw=smooth(P,hair.astype(float),10); hw=ss(.5,.95,hw)*hair
# 厚度：沿 -n 方向最近的反向面
sm=rng.choice(hi,45000,replace=False); tr=cKDTree(v[sm]); dd,k=tr.query(v[hi],k=48,distance_upper_bound=.016,workers=-1); ok=k<len(sm); k=np.where(ok,k,0); e=v[sm][k]-v[hi][:,None]; inn=-(e*Ns[hi][:,None]).sum(2); opp=(Ns[sm][k]*Ns[hi][:,None]).sum(2)<-.3; th=np.where(ok&opp&(inn>0),inn,.016).min(1)
push=np.zeros(n); push[hi]=np.minimum(.0030,th*.30); push=smooth(P,push,12)*hw
vs=v.copy(); sub=hi; Q=avg(A[sub][:,sub]); vs[sub]=smooth(Q,v[sub],45,.6); B=v+(vs-v)*hw[:,None]-Ns*push[:,None]
# 额头：从眉骨处真实皮肤的剖面往上接
from scipy.ndimage import gaussian_filter1d as gf1
yb=np.linspace(-.056,.056,113); fv=f["visall"]; sk=(~hair)&(N[:,0]>.15)&(x>-.10)&(np.abs(y)<.058)&(z>.375)&(z<.41); hh=hair&(N[:,0]>.15)&(x>-.10)&(np.abs(y)<.058)&(z>.375)&(z<.43)
def front(ms,yy,zz,r=.0011):   # 该处最靠前的点的 x
    tr=cKDTree(np.stack([y[ms],z[ms]],1)); xs=x[ms]; o=np.full(len(yy),np.nan)
    for i,k in enumerate(tr.query_ball_point(np.stack([yy,zz],1),r)):
        if len(k)>3: o[i]=np.percentile(xs[k],85)
    return o
zz_=np.arange(.3860,.4080,.0004); YY,ZZ=np.meshgrid(yb,zz_,indexing="ij"); Fs=front(sk,YY.ravel(),ZZ.ravel()).reshape(YY.shape); Fh=front(hh,YY.ravel(),ZZ.ravel()).reshape(YY.shape)
free=~np.isnan(Fs)&(np.isnan(Fh)|(Fh<Fs+.0006)); top=np.array([zz_[np.argmin(fr)-1] if (~fr).any() and fr[0] else (zz_[-1] if fr.all() else np.nan) for fr in free]); print("skin top",top[::8].round(4))
zt=np.where(np.isnan(top),.392,np.clip(top-.0012,.3872,.3985)); zt=np.where(np.abs(yb)>.034,np.maximum(zt,.392),zt); zt=np.minimum(gf1(zt,2.5),np.where(np.abs(yb)<.034,zt+.0006,9)); ZB=lambda yy:np.interp(yy,yb,zt)
x0=np.full(len(yb),np.nan); s0_=x0.copy()
for i in range(len(yb)):
    dz=np.arange(-.0036,.0001,.0004); fx_=front(sk,np.full(len(dz),yb[i]),zt[i]+dz); g_=~np.isnan(fx_)
    if g_.sum()>=6 and abs(yb[i])<.050: c_=np.polyfit(dz[g_],fx_[g_],1); x0[i]=c_[1]; s0_[i]=c_[0]
g_=~np.isnan(x0); print("anchor cols",g_.sum(),"of",len(yb)); x0=np.interp(yb,yb[g_],x0[g_]); s0_=gf1(np.clip(np.interp(yb,yb[g_],s0_[g_]),-.3,.7),4); x0=gf1(x0,1.0)
sym=(x0+x0[::-1])/2; pr=gf1(sym,7,mode="nearest"); pr=pr-.0*yb; dp=np.gradient(pr,yb); up=lambda yy,zz:np.maximum(zz-ZB(yy),0)
def FX(yy,zz):
    u=up(yy,zz); a=np.exp(-(u/.010)**2); s_=np.interp(yy,yb,s0_); return np.interp(yy,yb,x0)*a+(np.interp(yy,yb,pr)+.0012)*(1-a)+s_*.004*(1-np.exp(-u/.004))-4.4*np.maximum(zz-.398,0)**2
xf=FX(np.clip(y,-.056,.056),z)
near=smooth(P,hair.astype(float),6)>.02; b=ss(.055,.046,np.abs(y))*ss(.466,.450,z)*ss(.0009,.0026,z-ZB(y))*(x>-.10)*(near|(z>ZB(y)+.0002)); m=(B[:,0]>xf)
back=(N[:,0]<-.05)|(f["visall"]<.05); tgt=xf-.0050; mv=(b>0)&(B[:,0]>xf-.0050); B[:,0]=np.where(mv,B[:,0]*(1-b)+tgt*b,B[:,0]); fh=np.where(mv,b,0)
# 接缝处只在 x 方向抹平
band=(z>.382)&(z<.402)&(np.abs(y)<.056)&(x>-.10)&(N[:,0]>-.05); w_=(ss(-.0035,-.0008,z-ZB(y))*ss(.402,.396,z)*band*ss(.056,.050,np.abs(y)))*.0
for _ in range(60): B[:,0]+=((P@B[:,0])-B[:,0])*.6*w_
# 分缝前端：把塌下去的缝补平到两侧发面的高度
c0=np.array([-.12,0,.40]); R_=lambda p:np.hypot(p[:,0]+.12,p[:,2]-.40); TH=lambda p:np.degrees(np.arctan2(p[:,2]-.40,p[:,0]+.12)); th_=TH(v); r_=R_(v); sd=hair&(np.abs(y)>.009)&(np.abs(y)<.015)&(f["visall"]>.5)&(z>.44); tb=np.arange(38,150,4.); rb=np.array([np.median(r_[sd&(np.abs(th_-c)<3)]) if (sd&(np.abs(th_-c)<3)).sum()>5 else np.nan for c in tb]); g_=~np.isnan(rb); rb=np.interp(tb,tb[g_],rb[g_]); rb=np.convolve(np.pad(rb,2,mode="edge"),np.ones(5)/5,"valid"); print("ridge r",rb.round(4)[::3])
wp=hair*ss(.013,.006,np.abs(y))*ss(.446,.456,z)*(f["visall"]>.02); rt=np.interp(TH(B),tb,rb)-.0040; rr=R_(B); k_=1+wp*np.maximum(rt/rr-1,0); B[:,0]=-.12+(B[:,0]+.12)*k_; B[:,2]=.40+(B[:,2]-.40)*k_
# 头顶平滑曲面：雕刻里压眼镜留下的折边不要
from scipy.ndimage import gaussian_filter as gf2
gt=np.arange(30,152,2.); gyy=np.arange(-.060,.0601,.002); th0=TH(v); r0_=R_(v); cs=hair&(f["visall"]>.3)&(z>.43)&(np.abs(y)<.062); it=np.clip(np.round((th0[cs]-30)/2).astype(int),0,len(gt)-1); iy=np.clip(np.round((y[cs]+.060)/.002).astype(int),0,len(gyy)-1); H_=np.full((len(gt),len(gyy)),np.nan); od=np.argsort(it*1000+iy); key=(it*1000+iy)[od]; rs_=r0_[cs][od]; uq,st=np.unique(key,return_index=True)
for k_,a_,b_ in zip(uq,st,np.r_[st[1:],len(key)]):
    if b_-a_>8: H_[k_//1000,k_%1000]=np.percentile(rs_[a_:b_],70)
ok=~np.isnan(H_); wgt=gf2(ok.astype(float),(3,2)); Hs=gf2(np.where(ok,H_,0),(3,2))/np.maximum(wgt,1e-6); d_=np.where(ok,H_-Hs,0); print("crown bumps",np.percentile(d_[ok],[2,50,98]).round(4)); np.savez("crown.npz",gt=gt,gy=gyy,H=Hs,ok=wgt>.25)
from scipy.interpolate import RegularGridInterpolator as RG
cr=RG((gt,gyy),Hs,bounds_error=False,fill_value=None); tB=TH(B); wc=hair*ss(44,54,tB)*ss(146,134,tB)*ss(.050,.040,np.abs(B[:,1]))*(B[:,2]>.43); rc=cr(np.stack([np.clip(tB,30,150),np.clip(B[:,1],-.06,.06)],1))-.0022; rB=R_(B); k2=1+wc*(np.minimum(rc,rB)/np.maximum(rB,1e-6)-1); B[:,0]=-.12+(B[:,0]+.12)*k2; B[:,2]=.40+(B[:,2]-.40)*k2
fc_=np.load("coat2.npy") if __import__("os").path.exists("coat2.npy") else None
fb=np.load("fb.npz"); cw=smooth(P,fc_.astype(float),8); cw=ss(.5,.95,cw)*fc_
# 零星误判的小块不算外套，免得挖出洞
j=np.where(cw>0)[0]; nc,cl=cg.connected_components(A[j][:,j],directed=False); cn=np.bincount(cl); sm_=cn[cl]<4000; print("coat comps",np.sort(cn)[::-1][:8],"small verts",sm_.sum()); cw[j[sm_]]=0; fc_=fc_.copy(); fc_[j[sm_]]=0; B=np.where(fc_[:,None],v+(fb["vs"]-fb["NB"]*.0060-v)*ss(.0,.3,cw)[:,None],B)
nf=np.stack([np.ones(n),-np.interp(y,yb,dp),8.8*np.maximum(z-.398,0)],1); nf/=np.linalg.norm(nf,axis=1,keepdims=True)
NB=vnorm(B,t); NB=smooth(P,NB,3); w=(ss(.5,.95,fh)*ss(.388,.396,z))[:,None]; NB=NB*(1-w)+nf*w; NB=np.where(cw[:,None]>.5,fb['NB'],NB); NB/=np.linalg.norm(NB,axis=1,keepdims=True)+1e-9
# 耳前残留的小滴：抹平
r0=np.linalg.norm(v-np.array([-.0880,.0445,.3745]),axis=1); si=np.where((r0<.020)&~hair)[0]; Ps=avg(A[si][:,si]); wd=ss(.0135,.0085,r0[si])[:,None]; bb=B[si].copy()
for _ in range(500): bb+=((Ps@bb)-bb)*.7*wd
print("drip moved",np.linalg.norm(bb-B[si],axis=1).max().round(4)); B[si]=bb
# 左耳前上方：把翘起的薄片连同周围融成一块光滑皮肤
r1=np.linalg.norm(v-np.array([-.0880,.0470,.3795]),axis=1); q1=np.where(r1<.028)[0]; Pq=avg(A[q1][:,q1]); wq=ss(.0230,.0165,r1[q1])[:,None]; bq=B[q1].copy()
for _ in range(2500): bq+=((Pq@bq)-bq)*.8*wq
B[q1]=bq; pw=np.zeros(n); pw[q1]=wq[:,0]; print("patch",len(q1),(wq>.5).sum())
# 独立的额头曲面
gy=np.linspace(-.0545,.0545,220); gu=np.linspace(0,1,140)**1.4; GY,GU=np.meshgrid(gy,gu); GZ=(ZB(GY)-.0050)*(1-GU)+.4680*GU; dn=np.minimum(GZ-ZB(GY),0); lx=FX(GY,GZ)+np.interp(GY,yb,s0_)*dn; lowm=dn<0; rx=np.full(GY.shape,np.nan); rx[lowm]=front(sk,GY[lowm],GZ[lowm],.0009); er=np.where(np.isnan(rx),0,np.clip(rx-lx,-.003,.003)); er=gf1(gf1(er,1.2,axis=0),1.5,axis=1); print('low fit',np.abs(er[lowm]).max().round(4)); gx=lx+er*ss(0,-.0008,dn)+.00025-.004*ss(.049,.0545,np.abs(GY)); hq=hair&(N[:,0]>-.1)&(z>.396)&(z<.475)&(np.abs(y)<.060)&(f["visall"]>.02)
hf_=front(hq,GY.ravel(),GZ.ravel(),.0022); bad=np.isnan(hf_); from scipy.interpolate import griddata as gd
nn=cKDTree(np.stack([GY.ravel()[~bad],GZ.ravel()[~bad]],1)); dd_,kk_=nn.query(np.stack([GY.ravel(),GZ.ravel()],1)); hf_=np.where(bad,hf_[~bad][kk_]-dd_*2.5,hf_).reshape(GY.shape); hf_=gf1(gf1(hf_,2,axis=0),2,axis=1)
lim=hf_-.0045; cl=ss(.404,.420,GZ); over=np.maximum(gx-lim,0); print("clamp",(over*cl).max().round(4)); gx=gx-over*cl; gp=np.stack([gx,GY,GZ],2).reshape(-1,3); q0=np.arange(139)[:,None]*220+np.arange(219)[None]; q0=q0.ravel(); gf=np.stack([q0,q0+1,q0+221,q0+220],1); so=hair&(z>.40)&(z<.48)&(x>-.17); zr=np.arange(.400,.4761,.002); wy=np.array([np.percentile(np.abs(y[so&(np.abs(z-c)<.0015)]),97) for c in zr]); print("silh",wy.round(3)[::6]); inn=np.abs(gp[:,1])<np.where(gp[:,2]>.415,np.interp(gp[:,2],zr,wy)-.010,9); gf=gf[inn[gf].all(1)]
np.savez("brow.npz",P=gp,F=gf,fade=ss(-.0047,-.0018,GZ-ZB(GY)).ravel())
np.savez("part.npz",tb=tb,rb=rb)
# 要删的底模点：外套毛刺、头发薄片；再清掉剩下的碎块
hb=hw>.3; dele=(cw>.03)|(hb&(push<ss(.10,.22,z)*-.0010+.0024)&(z<.37))|(hb&(push<.0022)&(z<.412)&(z>.355)&(np.abs(y)>.032)&(x>-.105))
nk=hb&(np.abs(y)<.048)&(z>.318)&(z<.372)&(x<-.088)&(x>-.16); dele&=~nk; dele|=hb&(push<.0029)&(np.abs(y)>.042)&(z<.25)&(x<-.13)
for _ in range(2): dele=dele|((P@dele.astype(float))>.6)&hb
dele&=~(pw>.02); kf=t[~dele[t].any(1)]; A2=adj(n,kf); nc,cl=cg.connected_components(A2,directed=False); cn=np.bincount(cl); main=cn[cl]>=6000; print("body comps",(cn>=6000).sum(),"crumbs",((cn<6000)&(cn>=3)).sum(),"verts",(~main&~dele).sum()); dele|=~main; kf=t[~dele[t].any(1)]; us=np.zeros(n,bool); us[kf.ravel()]=1; dele|=~us; print("deleted",dele.sum())
nq=vnorm(B,t)[q1]; nq[(nq@np.array([.6,.75,0]))<0]*=0
for _ in range(400): nq+=((Pq@nq)-nq)*.8*wq
nq/=np.linalg.norm(nq,axis=1,keepdims=True)+1e-9; wn=ss(.0,.35,wq); NB[q1]=NB[q1]*(1-wn)+nq*wn; NB[q1]/=np.linalg.norm(NB[q1],axis=1,keepdims=True)+1e-9
ph_=np.clip(smooth(Pq,(hair[q1]).astype(float),14)*1.6,0,1)*wq[:,0]; u_=np.array([.819,.574,0]); e1=B[q1]-np.array([-.0790,.0502,.3725]); rl=np.linalg.norm(e1-(e1@u_)[:,None]*u_,axis=1); ph_=np.maximum(ph_,ss(.0085,.0010,rl)*.75*wq[:,0]); pw[:]=0; pw[q1]=ph_; patch=np.zeros(n); patch[q1]=wq[:,0]
np.savez("base.npz",patch=patch,pw=pw,dele=dele,B=B,NB=NB,fh=fh,hw=hw,push=push,cw=cw); print("push",np.percentile(push[hi],[5,50,95]).round(4),"forehead",(fh>.5).sum(),"maxmove",np.linalg.norm(B-v,axis=1).max(),round(time.time()-t0,1))
