# 脖子露出、旧耳垂收平、重做下半只耳朵；base_h.npz → base.npz、ear.npz、collar.npz
from lib import *; import scipy.sparse.linalg as sl, time; from scipy.spatial import cKDTree; from scipy.ndimage import gaussian_filter1d as gf1, gaussian_filter as gf; t0=time.time()
b=dict(np.load("base_h.npz")); w=np.load("w.npz"); t=w["t"]; C=w["C"]; B=b["B"].copy(); NB=b["NB"].copy(); hw=b["hw"]; dele=b["dele"].copy(); n=len(B)
lum=C@np.array([.3,.6,.1])
def harm(idx,X,keep):   # idx 内点，keep=允许参与平均的点；其余邻点忽略（自由边）
    pos=np.full(n,-1); pos[idx]=np.arange(len(idx)); A=AD[idx]; co=A.tocoo(); g=keep[co.col]; r,c=co.row[g],co.col[g]; deg=np.bincount(r,minlength=len(idx)).astype(float); iso=deg<.5
    inn=pos[c]>=0; L=sp.diags(deg+iso)-sp.coo_matrix((np.ones(inn.sum()),(r[inn],pos[c[inn]])),shape=(len(idx),)*2); X=np.atleast_2d(X.T).T
    R=np.stack([np.bincount(r[~inn],X[c[~inn],k],len(idx)) for k in range(X.shape[1])],1); R[iso]=X[idx[iso]]; return sl.splu(L.tocsc()).solve(R)
bx=(B[:,0]>-.16)&(B[:,0]<-.085)&(np.abs(B[:,1])<.075)&(B[:,2]>.27)&(B[:,2]<.40); tb=t[bx[t].any(1)]; AD=adj(n,tb)
# ---------------- 脸型：脸颊补饱满、下巴收圆（u、v 是原图对齐坐标，1 = 0.00015）
fb_=((hw<.3)|~dele)&(B[:,0]>-.125)&(np.abs(B[:,1])<.062)&(B[:,2]>.312)&(B[:,2]<.392); fi=np.where(fb_)[0]; tf=t[fb_[t].any(1)]; Af=adj(n,tf); Pf=avg(Af[fi][:,fi]); Nf=vnorm(B,t[fb_[t].any(1)])[fi]; Nf=smooth(Pf,Nf,60); Nf/=np.linalg.norm(Nf,axis=1,keepdims=True)+1e-9
u=B[fi,1]/.00015+500; v_=(.375-B[fi,2])/.00015+500; xf=B[fi,0]; G=lambda cu,cv,su,sv:np.exp(-.5*((u-cu)/su)**2-.5*((v_-cv)/sv)**2)
wx=ss(-.121,-.106,xf); wj=ss(-.100,-.090,xf); dn=np.zeros(len(fi)); dv_=np.zeros((len(fi),3)); K=1e-3
for sg in(-1,1):
    dn+=K*wx*((1.35 if sg>0 else 1.05)*G(500+sg*234,628,60,52)+1.05*G(500+sg*165,676,52,50)); dn+=K*wj*.60*G(500+sg*112,775,40,34)
dv_[:,0]+=K*wj*.45*G(500,850,55,22)
lip=ss(.6,1.3,np.hypot((u-500)/105,(v_-725)/62)); D_=(Nf*dn[:,None]+dv_)*lip[:,None]
for _ in range(12): D_+=((Pf@D_)-D_)*.5
# 下颌线按原图轮廓逐角度贴合：量模型轮廓 → 差多少推多少 → 再量
from scipy.signal import medfilt; import cont as K_; tr_=t[(B[t][:,:,0].min(1)>-.19)&(np.abs(B[t][:,:,1]).max(1)<.075)&(B[t][:,:,2].min(1)>.29)&(B[t][:,:,2].max(1)<.40)]; okc=(hw<.3)|~dele; print('edge verts',(fb_&(hw>=.3)).sum()); W_=B.copy()
for it in range(7):
    W_[fi]=B[fi]+D_; rm=K_.cont_model(K_.model(W_,tr_,okc)); g_=~np.isnan(rm)&(K_.AN>=K_.LO)&(K_.AN<=K_.HI); df=K_.RORIG(K_.AN)-rm; dfi=np.interp(K_.AN,K_.AN[g_],df[g_]); bad=np.abs(dfi-medfilt(np.pad(dfi,4,mode='edge'),9)[4:-4])>3.5; g_&=~bad; rm=np.where(bad,np.nan,rm); print("jaw",it,"mean|d|",np.abs(df[g_]).mean().round(2),"max",np.abs(df[g_]).max().round(1),"n",g_.sum()); 
    if it==0: d0=df.copy(); rm0=rm.copy()
    if it==6: break
    dg=gf1(np.interp(K_.AN,K_.AN[g_],np.clip(df[g_],-12,12)),1.0); rmg=gf1(np.interp(K_.AN,K_.AN[g_],rm[g_]),1.0); uu,vv=W_[fi,1]/.00015+500-K_.C[0],(.375-W_[fi,2])/.00015+500-K_.C[1]; an=np.degrees(np.arctan2(vv,uu)); an=np.where(an<-90,an+360,an); rh=np.hypot(uu,vv)+1e-6; R1=np.interp(an,K_.AN,rmg)
    lo_=np.interp(np.abs(an-90),[0,25,65],[-.101,-.108,-.121]); wd=ss(R1-80,R1-10,rh)*ss(lo_,lo_+.011,xf)*ss(-24,-13,an)*ss(204,193,an); q=(np.interp(an,K_.AN,dg)*wd*.00015)[:,None]*np.stack([np.zeros(len(uu)),uu/rh,-vv/rh],1)
    for _ in range(6): q+=((Pf@q)-q)*.5
    D_+=q*1.05
print("原轮廓差",dict(zip(K_.AN[::6].astype(int),d0[::6].round(1)))); print("现轮廓差",dict(zip(K_.AN[::6].astype(int),df[::6].round(1)))); G_=K_.model(W_,tr_,okc); ar_=np.radians(K_.AN); rq=np.interp(K_.AN,K_.AN[g_],rm[g_])-7; xj=G_[((K_.C[1]+rq*np.sin(ar_))/2).astype(int),((K_.C[0]+rq*np.cos(ar_))/2).astype(int)]; xj=gf1(np.where(xj<-.2,np.nanmedian(xj),xj),2.5); print("jaw depth",xj[::12].round(3)); np.savez("jawfit.npz",an=K_.AN,rm=rm,rm0=rm0,xj=xj)
b["face_d"]=np.zeros(n); b["face_d"][fi]=np.linalg.norm(D_,axis=1); B[fi]+=D_; Nn_=smooth(Pf,vnorm(B,tf)[fi],3); Nn_/=np.linalg.norm(Nn_,axis=1,keepdims=True)+1e-9; wn=ss(1e-5,8e-5,b["face_d"][fi])[:,None]; NB[fi]=NB[fi]*(1-wn)+Nn_*wn; NBf=NB.copy(); Bf=B.copy(); print("face moved",(b["face_d"]>2e-4).sum(),"max",b["face_d"].max().round(5))
# ---------------- 脖子
X0=-.128; T=np.degrees(np.arctan2(B[:,1],B[:,0]-X0)); r=np.hypot(B[:,0]-X0,B[:,1]); z=B[:,2]; skin=(hw<.3)&bx; skn=bx&((hw<.3)|((np.abs(T)<80)&(r<.0325)&(z<.326)))
col=np.arange(-96,97,3.); zc=np.full(len(col),np.nan)
for i,c in enumerate(col):
    m=skin&(np.abs(T-c)<4)&(r<.031)&(z>.312)&(z<.334)&(lum>.30)
    if m.sum()>8: zc[i]=np.percentile(z[m],6)
print("zc",dict(zip(col[::4].astype(int),zc[::4].round(4)))); g=~np.isnan(zc); zc=gf1(np.interp(col,col[g],zc[g]),1.5)+.0008; ZC=lambda a:np.interp(a,col,zc)
om=skn&(np.abs(T)<100)&(r<.0345)&(z<ZC(T))&(z>.2885)&~((z>.318)&(r<.012)); 
lab=cg.connected_components(AD[om][:,om],directed=False)[1]; ix=np.where(om)[0]; cn=np.bincount(lab); ix=ix[lab==cn.argmax()]; om[:]=0; om[ix]=1; print("neck verts",len(ix),np.sort(cn)[::-1][:4])
keep=skn.copy(); ed=(AD[ix].T@np.ones(len(ix)))>0; hx=ed&(hw>=.3)&~skn; eg=((AD@hx.astype(float))>0)&om; ii_=ix[~eg[ix]]; T_=np.where(eg,np.sign(T)*np.maximum(np.abs(T),62),T); z_=z.copy(); xy=np.stack([T_,z_],1); xy[ii_]=harm(ii_,xy,keep); Tn,zn=xy[ix].T
rc=np.full(len(col),np.nan); sr=rc.copy(); rs=rc.copy()
for i,c in enumerate(col):   # 每列皮肤在接缝上方的半径和斜率；以及毛衣处的半径
    m=skin&~om&(np.abs(T-c)<4.5)&(z>zc[i]-.0004)&(z<zc[i]+.0045)&(r<.031)&(lum>.25)
    if m.sum()>9: p=np.polyfit(z[m]-zc[i],r[m],1); rc[i]=p[1]; sr[i]=p[0]
    m=skin&~om&(np.abs(T-c)<2.5)&(z>.2868)&(z<.2886)&(r<.034)
    if m.sum()>3: rs[i]=np.median(r[m])
for a in(rc,sr,rs): g=~np.isnan(a); a[:]=gf1(np.interp(col,col[g],a[g]),1.2)
sr=np.clip(sr,-.1,.60); print("rc",rc[::8].round(4),"slope",sr[::8].round(2),"shirt",rs[::8].round(4))
def RN(a,zz): u=np.maximum(np.interp(a,col,zc)-zz,0); k=np.interp(a,col,sr); return np.interp(a,col,rc)-k*.0045*(1-np.exp(-u/.0045))
def RB(a,zz): f=ss(.303,.2905,zz); return RN(a,zz)*(1-f)+np.interp(a,col,rs)*f-.0010*np.sin(np.pi*np.clip((zz-.2885)/.02,0,1))
d_=np.zeros(n); near=skn&~om&(np.abs(T)<112)&(r<.05); d_[near]=np.clip(r[near]-np.where(z[near]>.30,RN(T[near],np.minimum(z[near],ZC(T[near])))+np.interp(T[near],col,sr)*np.maximum(z[near]-ZC(T[near]),0),np.interp(T[near],col,rs)),-.002,.002)
dl=harm(ix,d_,keep)[:,0]; rn=RB(Tn,zn)+dl*ss(.296,.300,zn); a=np.radians(Tn); B[ix]=np.stack([X0+rn*np.cos(a),rn*np.sin(a),zn],1)
P0_=avg(AD); dele|=hx; dele[ix]=0; sb=np.where(skin&(np.abs(T)<100)&(B[:,2]>.3115)&(z<ZC(T)+.0080)&(r<.034))[0]; Ps=avg(AD[sb][:,sb]); ws=(ss(.0075,.0035,z[sb]-ZC(T[sb]))*ss(.3120,.3135,B[sb,2]))[:,None]*.7; fr_=((AD@(hx|~skin).astype(float))>0).astype(float); 
for _ in range(5): fr_=np.maximum(fr_,(P0_@fr_)) if _ else fr_
ws*=(1-np.clip(smooth(P0_,fr_,6)*2.5,0,1))[sb][:,None]; q_=B[sb].copy()
for _ in range(260): q_+=((Ps@q_)-q_)*ws
B[sb]=q_; print("hair ring removed",hx.sum())
nk=np.zeros(n); nk[ix]=ss(.2985,.3005,zn); P=avg(AD); b["nk"]=np.maximum(nk,np.clip(smooth(P,nk,70)*4,0,1)*ss(.0095,.0060,z-ZC(T))*(skin&(r<.038)))
ZT=lambda a_:np.interp(np.abs(a_),[0,15,35,50,62,75,86,104],[.3151,.3153,.3166,.3190,.3220,.3260,.3284,.3294])
th=np.arange(-104,104.1,1.); np.savez("collar_n.npz",th=th,zt=gf1(ZT(th),4),rn=np.array([RN(q,z_) for q,z_ in zip(th,ZT(th))]),rs=gf1(np.interp(th,col,rs),4),zb=gf1(np.interp(np.abs(th),[0,20,45,70,104],[.2868,.2874,.2893,.2908,.2914]),4))
# ---------------- 耳朵
def poly(s,zz,PT):
    PT=np.array(PT)*1e-3; dd=np.full(s.shape,9.); ins=np.zeros(s.shape,bool)
    for (x1,y1),(x2,y2) in zip(PT,np.roll(PT,-1,0)):
        ex,ey=x2-x1,y2-y1; k=np.clip(((s-x1)*ex+(zz-y1)*ey)/(ex*ex+ey*ey),0,1); dd=np.minimum(dd,np.hypot(s-x1-k*ex,zz-y1-k*ey)); c=((y1>zz)!=(y2>zz)); ins^=c&(s<(x2-x1)*(zz-y1)/np.where(c,(y2-y1),1)+x1)
    return np.where(ins,-dd,dd)
OUT=[(-9,6.0),(-6.4,2.9),(-3.9,1.0),(-1.6,.15),(.5,0),(2.5,.5),(4.6,1.9),(7.2,4.6),(9.4,7.8),(10.4,12),(10.4,17),(9,21),(-9,21)]
def nets(F,o,h):   # 等值面（naive surface nets）
    s=F<0; cor=np.array([[i,j,k] for i in(0,1) for j in(0,1) for k in(0,1)]); sh=np.array(F.shape)-1; sl_=lambda c:tuple(slice(c[q],c[q]+sh[q]) for q in range(3)); cnt=np.zeros(sh); acc=np.zeros((*sh,3))
    for a_ in range(8):
        for b_ in range(a_+1,8):
            if np.abs(cor[a_]-cor[b_]).sum()!=1: continue
            f0,f1=F[sl_(cor[a_])],F[sl_(cor[b_])]; x_=(f0<0)!=(f1<0); k=np.where(x_,f0/np.where(x_,f0-f1,1),0); cnt+=x_
            for q in range(3): acc[...,q]+=x_*(cor[a_][q]+k*(cor[b_][q]-cor[a_][q]))
    ac=cnt>0; id_=np.full(sh,-1); id_[ac]=np.arange(ac.sum()); G=np.argwhere(ac); V=o+h*(G+acc[ac]/cnt[ac][:,None]); Q=[]
    for q in range(3):
        u,v_=(q+1)%3,(q+2)%3; e=[0,0,0]; e[q]=1; I=np.argwhere(s[tuple(slice(0,F.shape[k]-e[k]) for k in range(3))]!=s[tuple(slice(e[k],None) for k in range(3))]); I=I[(I[:,u]>0)&(I[:,v_]>0)&(I<sh).all(1)]; fl=s[tuple(I.T)]
        def at(du,dv): J=I.copy(); J[:,u]-=du; J[:,v_]-=dv; return id_[tuple(J.T)]
        c4=np.stack([at(1,1),at(0,1),at(0,0),at(1,0)],1); c4[~fl]=c4[~fl][:,::-1]; Q.append(c4)
    return V,np.vstack(Q)
ph=np.radians(36); out={}
for tag,sg,O in(("左",1,np.array([-.1186,.0452,.3624])),("右",-1,np.array([-.1172,-.0453,.3622]))):
    x,y,z=B[:,0],B[:,1]*sg,B[:,2]; box=skin&(x>-.130)&(x<-.100)&(z>.352)&(z<.384)&(y>.028)&(y<.058)
    fit=box&(z<.3635)&(y<.047); F_=lambda q:np.stack([np.ones(len(q)),q[:,0]+.115,q[:,2]-.365,(q[:,0]+.115)**2,(q[:,0]+.115)*(q[:,2]-.365)],1); M=F_(B); cf=np.linalg.lstsq(M[fit],y[fit],rcond=None)[0]
    for _ in range(4): e=y-M@cf; g=box&(np.abs(e)<.0007)&(z<.374); cf=np.linalg.lstsq(M[g],y[g],rcond=None)[0]
    e=y-M@cf; ear=box&(e>.0009)&(x<-.1085)&(z>.3635); ear=ear|((AD@ear.astype(float)>0)&box); ear&=box&(z<.3835); ie=np.where(ear)[0]; lb=cg.connected_components(AD[ie][:,ie],directed=False)[1]; cn=np.bincount(lb); ie=ie[lb==cn.argmax()]; ear[:]=0; ear[ie]=1; print(tag,"fit",g.sum(),cf.round(3),"old ear",len(ie),B[ie].min(0).round(4),B[ie].max(0).round(4))
    fx=skin&~ear&(np.abs(y-M@cf)<.0016); hr=((AD[ie].T@np.ones(len(ie)))>0)&~fx&~ear; kp=fx|ear; new=harm(ie,B,kp); B[ie]=new; dele[ie]=0; dele|=hr&(hw>=.3); print("  film",new.min(0).round(4),new.max(0).round(4),"hair ring",(hr&(hw>=.3)).sum())
    # 头面：局部高度场
    from scipy.interpolate import LinearNDInterpolator as LN
    m=skin&(B[:,0]>-.131)&(B[:,0]<-.099)&(z>.350)&(B[:,2]<.386)&(np.abs(B[:,1]*sg-F_(B)@cf)<.0016)&~dele; Gx=LN(B[m][:,[0,2]],B[m][:,1]*sg-F_(B[m])@cf); h=.00026
    lo=np.array([-.1335,.030,.3585]); N_=np.array([112,112,100]); g1=[lo[k]+h*np.arange(N_[k]) for k in range(3)]; gxz=np.stack(np.meshgrid(g1[0],g1[2],indexing="ij"),-1).reshape(-1,2); dv=Gx(gxz); nn=np.isnan(dv); dv[nn]=0; dv=gf(dv.reshape(N_[0],N_[2]),.6); q=np.c_[gxz[:,0],gxz[:,0]*0,gxz[:,1]]; Hy=(F_(q)@cf).reshape(N_[0],N_[2])+dv
    XX,YY,ZZ=np.meshgrid(*g1,indexing="ij"); head=(YY-Hy[:,None,:])*.87
    Oy=O[1]*sg; zz=ZZ-O[2]; dx,dy=XX-O[0],YY-Oy-.06*zz; s=-np.cos(ph)*dx+np.sin(ph)*dy; nn_=np.sin(ph)*dx+np.cos(ph)*dy
    d2=gf(poly(s[:,:,:].ravel(),zz.ravel(),OUT).reshape(s.shape),2.2); 
    bend=.0016*ss(.004,.013,s)-.0010*ss(.005,.0,zz)*0; nn2=nn_-bend*1.0
    hc=np.exp(-(((s-.0005)/.0046)**2+((zz-.0130)/.0048)**2)**1.6)            # 耳甲腔凹进去
    ht=.0015+.0005*np.exp(-((zz-.0040)/.0035)**2-((s-.0008)/.004)**2)+.0007*np.exp(-((d2+.0016)/.0011)**2)*ss(.0055,.010,zz)   # 耳垂略鼓、上面有耳轮边
    rd=.0016; f2=np.abs(nn2+.0002)-ht; ed_=np.maximum(d2+rd,0); fz=np.where(nn2>0,f2+.0034*hc,f2); E=np.hypot(ed_,np.maximum(fz+rd,0))-rd; E=np.where((ed_<=0)&(fz<=-rd),np.maximum(fz,d2),E); E=gf(E,1.0)
    k_=.0017; hh=np.maximum(k_-np.abs(E-head),0)/k_; F=np.minimum(E,head)-hh*hh*k_/4
    V,Q=nets(F,lo,h); from scipy.ndimage import map_coordinates as mc; smp=lambda G_,p:mc(G_,((p-lo)/h).T,order=1,mode="nearest"); gr=np.stack(np.gradient(F,h),-1); Nn=np.stack([smp(gr[...,k],V) for k in range(3)],1); Nn/=np.linalg.norm(Nn,axis=1,keepdims=True); V=V-Nn*smp(F,V)[:,None]
    dif=smp(E,V)-smp(head,V); fade=ss(k_*.98,k_*.35,dif); us=dif<k_*1.02; bd=(V>lo+h*2).all(1)&(V<lo+h*(N_-4)).all(1); Q=Q[(us&bd)[Q].all(1)]; u=np.unique(Q); mp=np.full(len(V),-1); mp[u]=np.arange(len(u)); V=V[u]; Nn=Nn[u]; fade=fade[u]; Q=mp[Q]
    sv=smp(s,V); zv=smp(zz,V); nv=smp(nn2,V); hv=smp(hc,V); dz=smp(d2,V)
    if sg<0: V=V*[1,-1,1]; Q=Q[:,::-1]
    out.update({f"V{tag}":V,f"Q{tag}":Q,f"f{tag}":fade,f"m{tag}":np.stack([sv,zv,nv,hv,dz],1)}); wo=lambda s_,z_,n_:np.array([O[0]-np.cos(ph)*s_+np.sin(ph)*n_,(Oy+np.sin(ph)*s_+np.cos(ph)*n_+.06*z_)*sg,O[2]+z_]); out[f"R{tag}"]=np.array([wo(0,.0010,0),wo(0,.0010,1)-wo(0,.0010,0)]); print("  ear",len(V),len(Q),V.min(0).round(4),V.max(0).round(4),"min z lobe",round(V[:,2].min(),4))
np.savez("ear.npz",**out)
# ---------------- 脖子侧面：剪掉翘向头发的皮肤，补一段连续曲面（宽度按原图，左右各约 .0255）
T=np.degrees(np.arctan2(B[:,1],B[:,0]-X0)); r=np.hypot(B[:,0]-X0,B[:,1]); z=B[:,2]; zs=np.arange(.300,.3477,.0008); zx=np.arange(.300,.3590,.0008); ta=np.arange(58,127,2.); gP,gF,gS,gA=[],[],[],[]; cn=dict(np.load("collar_n.npz")); RS={}
for sg in(-1,1):
    rr=[]
    for a0 in(60,72):
        q=np.full(len(zs),np.nan)
        for i,z0 in enumerate(zs):
            m=(hw<.3)&~dele&(np.abs(T*sg-a0)<3.5)&(np.abs(z-z0)<.0014)&(r<(.0335 if z0>.341 else .0285)); 
            if m.sum()>2: q[i]=np.median(r[m])
        g_=~np.isnan(q); rr.append(gf1(np.interp(zs,zs[g_],q[g_]),2.5))
    def rad(A,Z,rr=rr): r1,r2=np.interp(Z,zs,rr[0]),np.interp(Z,zs,rr[1]); y=r1+(r2-r1)*np.clip((A-60)/12,0,1); hi=ss(.340,.346,Z); tg=.0255*(1-hi)+np.maximum(r2,.0255)*hi; return y+(tg-r2)*ss(70,90,A)
    # 高处（下颌角到耳下）改为贴着原皮肤的实测半径走，再往后保持同一半径
    tc=np.arange(58,83,2.); zc=np.arange(.3255,.3605,.0015); G=np.full((len(tc),len(zc)),np.nan); ok=(hw<.3)&~dele&(r<.047)
    for i,a0 in enumerate(tc):
        for j,z0 in enumerate(zc):
            m=ok&(np.abs(T*sg-a0)<2.5)&(np.abs(z-z0)<.0017)
            if m.sum()>1: G[i,j]=np.median(r[m])
        g_=~np.isnan(G[i]); G[i]=np.interp(zc,zc[g_],G[i][g_])
    G=np.concatenate([G,np.repeat(G[-2:].mean(0)[None],24,0)]); tg_=np.arange(len(G))*2+58.; G=gf1(gf1(G,1.2,axis=1),1.0,axis=0)
    def rad2(A,Z,G=G,tg_=tg_,lo=rad):
        x=np.clip((A-58)/2,0,len(tg_)-1.001); y=np.clip((Z-zc[0])/.0015,0,len(zc)-1.001); i=x.astype(int); j=y.astype(int); fx=x-i; fy=y-j
        g=(G[i,j]*(1-fx)+G[i+1,j]*fx)*(1-fy)+(G[i,j+1]*(1-fx)+G[i+1,j+1]*fx)*fy; w=ss(.331,.336,Z); return lo(A,Z)*(1-w)+g*w
    RS[sg]=rad; A,Z=np.meshgrid(ta,zx,indexing="ij"); hz_=ss(.333,.341,Z); Rr=rad2(A,Z)+.00010+.00020*hz_; gA.append((ss(61+3*hz_,72+10*hz_,A)*np.maximum(ss(.3570,.3450,Z),ss(84,92,A))).ravel()); a=np.radians(A*sg); b0=sum(map(len,gP)); gP.append(np.stack([X0+Rr*np.cos(a),Rr*np.sin(a),Z],-1).reshape(-1,3)); a=np.radians(np.minimum(A,63)*sg); Zs=np.minimum(Z,.327); Rs=rad(np.minimum(A,63),Zs); gS.append(np.stack([X0+Rs*np.cos(a),Rs*np.sin(a),Zs],-1).reshape(-1,3))
    k=len(zx); f=np.array([(i*k+j,(i+1)*k+j,(i+1)*k+j+1,i*k+j+1) for i in range(len(ta)-1) for j in range(k-1)])+b0; gF.append(f if sg>0 else f[:,::-1])
    ts=T*sg; mv=(hw<.3)&(z>.300)&(z<.338)&(ts>60)&(ts<82); q_=rad2(np.clip(ts[mv],58,126),z[mv]); k_=ss(60,70,ts[mv])*(np.abs(r[mv]-q_)<.004); r2_=r[mv]+(q_-r[mv])*k_; a_=np.radians(T[mv]); B[mv,0]=X0+r2_*np.cos(a_); B[mv,1]=r2_*np.sin(a_); r[mv]=r2_   # 接头处的皮肤先贴到补面上
    zin=(z>.300)&(z<.3468); Rb=rad2(np.clip(ts,58,126),np.clip(z,.300,.3590)); cut=zin&(ts>np.where(z<.336,78,84))&(ts<135)&(((hw<.3)&(r<.0375)&(z<.337))|(r<Rb+.0040)); cut|=zin&(z<.336)&(ts>66)&(ts<=78)&(r>Rb+.0012)&(r<.0375)&(hw<.3); cut|=zin&(z<.336)&(ts>66)&(ts<=78)&(hw>=.3)&(r<Rb+.0045); dele|=cut
    m=cn["th"]*sg>50; w_=ss(52,70,cn["th"][m]*sg); cn["rn"][m]=cn["rn"][m]*(1-w_)+(rad(np.clip(cn["th"][m]*sg,58,126),cn["zt"][m])+.0001)*w_; print("neck side",sg,"cut",cut.sum(),"r60",rr[0][::10].round(4),"r72",rr[1][::10].round(4))
np.savez("neckside.npz",P=np.concatenate(gP),F=np.concatenate(gF),S=np.concatenate(gS),A=np.concatenate(gA)); np.savez("collar_n.npz",**cn)
dele[np.linalg.norm(B-np.array([-.0827,-.0098,.0202]),axis=1)<.0035]=0   # 腰部误删的一小块
ch=np.linalg.norm(B-Bf,axis=1)>1e-7; N2=vnorm(B,t[bx[t].any(1)]); g=ch|((AD@ch.astype(float))>0); NB[g]=N2[g]; kf_=t[~dele[t].any(1)]; us_=np.zeros(n,bool); us_[kf_.ravel()]=1; dele|=~us_; b.update(B=B,NB=NB,dele=dele); swt=((lum<.2)&(hw<.3)&(b['cw']<.05)&(np.abs(B[:,1])<.075)&(B[:,0]>-.150)).astype(float); swt=np.where((B[:,2]>.045)&(B[:,2]<.300),swt,0); rr_=np.hypot(B[:,0]+.128,B[:,1]); swt=np.where((rr_<.0350)&(B[:,2]>.258)&(B[:,2]<.302)&(B[:,0]>-.150),1.,swt); Tn_=np.abs(np.degrees(np.arctan2(B[:,1],B[:,0]+.128))); swt=np.where((rr_<.0455)&(Tn_>50)&(Tn_<125)&(B[:,2]>.258)&(B[:,2]<.303),1.,swt); swt=np.maximum(swt,ss(.012,.009,np.linalg.norm(B-np.array([-.1475,.066,.3355]),axis=1))); b['swt']=swt*ss(.050,.065,B[:,2])*(1-b['nk']); np.savez("base.npz",**b); print("moved",ch.sum(),round(time.time()-t0,1))
