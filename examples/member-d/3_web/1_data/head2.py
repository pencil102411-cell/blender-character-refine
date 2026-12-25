# 头部网页模型：眼周布线 + 缝合 + 贴图图集 + 眼皮转角 + 表情 → head.npz, atlas.png
import numpy as np,cv2; from eyegeo import *; from scipy.spatial import cKDTree; from scipy.ndimage import gaussian_filter
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
unit=lambda v:v/(np.linalg.norm(v,axis=-1,keepdims=True)+1e-12)
uv_of=lambda p:(p[:,1]/.00015+500,(.375-p[:,2])/.00015+500)
Pm=np.load("map_F_pos.npy"); DM=np.where(Pm[...,3]>.5,Pm[...,0],-.2).astype("f4")
def samp(M,u,v):
    x=(1600+3*(np.asarray(u,float)-500)).astype("f4"); y=(1800+3*(np.asarray(v,float)-500)).astype("f4"); return cv2.remap(M,x.reshape(-1,1)-.5,y.reshape(-1,1)-.5,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(*np.shape(u),-1).squeeze()
bp=np.load("m_额头.npz"); bq=bp["co"]; bn=unit(bp["no"]); bf=bp["a_渐隐"]; bt=cKDTree(bq)
def onto(P):   # 把点往额头那块的表面靠，返回新位置、靠过去的比例、那里的法线
    d,i=bt.query(P,k=6,workers=-1); w=1/(d+2e-4); w/=w.sum(1,keepdims=True); n=unit((bn[i]*w[...,None]).sum(1)); c=(bq[i]*w[...,None]).sum(1); f=(bf[i]*w).sum(1)*ss(.0075,.0045,d[:,0]); q=P-n*((P-c)*n).sum(1)[:,None]; return P*(1-f[:,None])+q*f[:,None],f,n
R_=.0102; NT=40; T=np.array([0,.05,.11,.18,.27,.38,.5,.64,.8,1.]); eyes=[]; rings=[]; webs=[]
for k,e in enumerate(EYES):
    iu,iv,ir=e["iris"]; cy,cz=U2(iu,iv); apex=-.0593; C=np.array([apex-R_,cy,cz]); eyes.append(dict(center=C,r=R_,iris=ir*.00015))
    a=resample(e["up"],NT+1); b=resample(e["lo"],NT+1); loop=np.vstack([a[:-1],b[::-1][:-1]]); cu,cv,ru,rv=e["out"]; ru,rv=ru*.95,rv*.95   # 上缘外→内，下缘内→外
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(np.vstack([loop,loop[:1]]),axis=0),axis=1))]; n=len(loop)
    ang=np.unwrap(np.arctan2((loop[:,1]-cv)/rv,(loop[:,0]-cu)/ru)); lin=ang[0]+np.sign(ang[-1]-ang[0])*2*np.pi*s[:-1]/s[-1]; an=.5*ang+.5*lin
    O=np.stack([cu+ru*np.cos(an),cv+rv*np.sin(an)],1)
    q=loop[None]*(1-T[:,None,None])+O[None]*T[:,None,None]; Do=samp(DM,q[...,0],q[...,1]); y,z=(q[...,0]-500)*.00015,.375-(q[...,1]-500)*.00015; Q0=np.stack([Do,y,z],-1).reshape(-1,3); Do=onto(Q0)[0][:,0].reshape(Do.shape); Do[4:]=gaussian_filter(Do[4:],(0,1.2),mode='wrap')
    sph=C[0]+np.sqrt(np.maximum(R_**2-(y-cy)**2-(z-cz)**2,1e-8)); lid=Do[0].copy()
    for _ in range(6): lid=(np.roll(lid,1)+lid*2+np.roll(lid,-1))/4
    lid=np.maximum(lid,sph[0]+.0008); w=ss(.12,.5,T)[:,None]; soft=lid[None]*(1-T[:,None]/.5)+Do[6][None]*(T[:,None]/.5); X=np.where(T[:,None]>=.5,Do,soft*(1-w)+Do*w); X=np.maximum(X,np.where(T[:,None]<.4,sph+.0008,-1))
    P=np.stack([X,y,z],-1)
    # 眼睑内沿：往后收到眼球表面
    ctr=np.array([cu*0+loop[:,0].mean(),loop[:,1].mean()]); inn=loop+(ctr-loop)/np.linalg.norm(ctr-loop,axis=1,keepdims=True)*np.minimum(2.2,.35*np.linalg.norm(ctr-loop,axis=1,keepdims=True)); iy,iz=(inn[:,0]-500)*.00015,.375-(inn[:,1]-500)*.00015; isx=C[0]+np.sqrt(np.maximum(R_**2-(iy-cy)**2-(iz-cz)**2,1e-8))
    ea,eb=P[0,:NT+1],P[0][np.r_[NT,np.arange(n-1,NT,-1),0]]; sv=np.linspace(0,1,9)[:,None,None]; web=ea[None]*(1-sv)+eb[None]*sv; web[...,0]-=.0007+.0006*np.sin(np.pi*sv[...,0]); rw=np.hypot(web[...,1]-cy,web[...,2]-cz); sw=C[0]+np.sqrt(np.maximum(R_**2-rw**2,1e-8)); web[...,0]=np.minimum(web[...,0],sw-.0004+.012*ss(.0076,.0096,rw)); webs.append(web)
    r1=np.stack([P[0,:,0]*.45+isx*.55,P[0,:,1]*.5+iy*.5,P[0,:,2]*.5+iz*.5],-1); r2=np.stack([isx-.0002,iy,iz],-1); P=np.concatenate([r2[None],r1[None],P]); kr=np.where(np.arange(n)>=NT-7,1.,0.)[:,None]; kr[:3]=1; kr[-2:]=1; quv=np.concatenate([(loop*(1-kr)+inn*kr)[None],(loop*(1-kr)+(loop*.5+inn*.5)*kr)[None],q]); TT=np.r_[0,0,T]
    # 闭眼转角：绕过眼球中心的左右轴，上缘转到下缘
    el=lambda p:np.arctan2(p[...,2]-cz,p[...,0]-C[0]); lo3=P[2,NT:]; o=np.argsort(lo3[:,1]); lo_el=np.interp(P[2,:NT+1,1],lo3[o,1],el(lo3)[o]); full=np.maximum(el(P[2,:NT+1])-lo_el,0)
    up_=P[2,:NT+1]; o2=np.argsort(up_[:,1]); fl=np.interp(lo3[:,1],up_[o2,1],full[o2])
    A=np.zeros(P.shape[:2]); A[:,:NT+1]=full[None]*(1-ss(.22,.86,TT))[:,None]; Lw=np.zeros(P.shape[:2]); Lw[:,NT:]=fl[None]*(1-ss(.1,.7,TT))[:,None]
    tt=np.zeros(P.shape[:2]); tt[:,:NT+1]=((1-ss(.22,.86,TT))[:,None]*ss(.02,.12,full)[None]); rings.append(dict(t=tt,P=P,A=A,L=Lw,q=quv)); print(k,"最大闭合角",np.degrees(full.max()).round(1),"眼皮离眼球",(P[2,:,0]-sph[0]).min().round(5))
d=np.load("dec_out.npz"); co,tri=d["co_face"].astype(float),d["tri_face"]; c_=co[tri].mean(1); wy=np.interp(c_[:,2],[.29,.33,.345,.37,.40,.412,.416],[.033,.034,.038,.0475,.0495,.051,.2]); cut=(c_[:,2]<.415)&((np.abs(c_[:,1])>wy)|(c_[:,0]<-.152)|((c_[:,2]<.30))|((c_[:,0]<-.127)&(c_[:,2]<.375)&(np.abs(c_[:,1])>.027))); tri=tri[~cut]; u_,iv_=np.unique(tri,return_inverse=True); tri=iv_.reshape(-1,3); co=co[u_]; print("切掉旧发壳",cut.sum()); hz=ss(-.085,-.11,co[:,0])*ss(.395,.41,co[:,2]); hz=np.maximum(hz,ss(.455,.475,co[:,2])); gn=np.zeros_like(co); fnn=np.cross(co[tri[:,1]]-co[tri[:,0]],co[tri[:,2]]-co[tri[:,0]]); [np.add.at(gn,tri[:,c],fnn) for c in range(3)]; co=co-unit(gn)*(.0055*hz)[:,None]; q,f,nn_=onto(co); near_=co[:,0]>-.15; co=np.where(near_[:,None],q-nn_*(.0012*ss(.3,1,f))[:,None],co); bodyf=np.where(near_,f,0)
def loops(t):
    E=np.vstack([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]); S_=set(map(tuple,E)); nx={}
    for a,b in E:
        if (b,a) not in S_: nx.setdefault(a,[]).append(b)
    out=[]; 
    while nx:
        s=next(iter(nx)); L=[s]; 
        while True:
            c=nx.get(L[-1]); 
            if not c: break
            b=c.pop(); 
            if not nx[L[-1]]: del nx[L[-1]]
            if b==s: break
            L.append(b)
        out.append(L)
    return out
Ls=loops(tri); V=[co]; F=[tri]; lidA=[np.zeros(len(co))]; lidL=[np.zeros(len(co))]; eid=[np.zeros(len(co))]; ring=[np.zeros(len(co))]; base=len(co)
for k,(e,r) in enumerate(zip(EYES,rings)):
    cu,cv,_,_=e["out"]; best=None
    for L in Ls:
        u,v=uv_of(co[L]); 
        if len(L)>20 and abs(u.mean()-cu)<25 and abs(v.mean()-cv)<20 and co[L][:,0].min()>-.1: best=L if best is None or len(L)>len(best) else best
    P=r["P"]; m,n,_=P.shape; idx=base+np.arange(m*n).reshape(m,n); a,b=idx[:-1],idx[1:]; f=np.stack([a,np.roll(a,-1,1),np.roll(b,-1,1),b],-1).reshape(-1,4); f=np.vstack([f[:,[0,1,2]],f[:,[0,2,3]]])
    allP=np.vstack(V+[P.reshape(-1,3)]); nn=np.cross(allP[f[:,1]]-allP[f[:,0]],allP[f[:,2]]-allP[f[:,0]])
    if nn[:,0].sum()<0: f=f[:,::-1]
    # 拉链缝合
    ph=lambda p:np.arctan2(uv_of(p)[1]-cv,uv_of(p)[0]-cu); A_=np.array(best); B_=idx[-1].copy()
    def order(L):   # 保持原来的首尾相接顺序，只调方向和起点
        p=np.unwrap(ph(allP[L])); L=L if p[-1]>p[0] else L[::-1]; p=np.unwrap(ph(allP[L])); L=np.roll(L,-int(np.argmin((p+np.pi)%(2*np.pi)))); p=np.unwrap(ph(allP[L])); return L,p-round((p[0]+np.pi)/(2*np.pi))*2*np.pi
    A_,pa=order(A_); B_,pb=order(B_); i=j=0; z=[]; na_,nb_=len(A_),len(B_); pa=np.r_[pa,pa[0]+2*np.pi]; pb=np.r_[pb,pb[0]+2*np.pi]
    while i<na_ or j<nb_:
        ai,bj=A_[i%na_],B_[j%nb_]
        if j>=nb_ or (i<na_ and pa[i+1]<=pb[j+1]): z.append((ai,A_[(i+1)%na_],bj)); i+=1
        else: z.append((ai,B_[(j+1)%nb_],bj)); j+=1
    z=np.array(z); nn=np.cross(allP[z[:,1]]-allP[z[:,0]],allP[z[:,2]]-allP[z[:,0]]); z[nn[:,0]<0]=z[nn[:,0]<0][:,::-1]
    V.append(P.reshape(-1,3)); F+=[f,z]; lidA.append(r["A"].ravel()); lidL.append(r["L"].ravel()); eid.append(np.full(m*n,k+1)); ring.append(np.ones(m*n)); base+=m*n; print("缝合",k,len(A_),len(B_),len(z))
V=np.vstack(V).astype("f4"); F=np.vstack(F); part=np.zeros(len(V),int); fade=np.ones(len(V)); lidA,lidL,eid,ring=map(np.concatenate,(lidA,lidL,eid,ring)); FP=np.zeros(len(F),int)
hm=np.load("m_成员D_修脸.npz")
zz=np.linspace(.25,.384,28); cp=lambda *v:np.interp(zz,[.25,.293,.33,.345,.365,.39,.418,.436],v); cx_,rx_,ry_=[gaussian_filter(v,1.) for v in (cp(-.153,-.151,-.145,-.148,-.149,-.144,-.142,-.143),cp(.016,.018,.032,.036,.048,.056,.052,.022),cp(.015,.017,.027,.030,.040,.049,.047,.020))]; ex_=np.interp(zz,[.35,.385],[1.,.68])[:,None]; an=np.arange(48)*2*np.pi/48; pw=lambda t:np.sign(t)*np.abs(t)**ex_; core=np.stack([cx_[:,None]+rx_[:,None]*pw(np.cos(an)[None]),ry_[:,None]*pw(np.sin(an)[None]),np.repeat(zz[:,None],48,1)],-1).reshape(-1,3); g_=np.arange(26*48).reshape(26,48); a_,b_=g_[:-1],g_[1:]; q4=np.stack([a_,np.roll(a_,-1,1),np.roll(b_,-1,1),b_],-1).reshape(-1,4); coret=np.vstack([q4[:,[0,1,2]],q4[:,[0,2,3]]])
b=len(V); V=np.vstack([V,core]); F=np.vstack([F,coret+b]); FP=np.r_[FP,np.full(len(coret),6)]; part=np.r_[part,np.full(len(core),6)]; fade=np.r_[fade,np.ones(len(core))]; lidA,lidL,eid,ring=[np.r_[x,np.zeros(len(core))] for x in (lidA,lidL,eid,ring)]
for j,(k,src) in enumerate((("brow","额头"),("neck","脖子_侧面"),("earL","耳朵_左"),("earR","耳朵_右"),("collar","高领领口")),1):
    c,t=d["co_"+k],d["tri_"+k]; b=len(V); s=np.load(f"m_{src}.npz"); i=cKDTree(s["co"]).query(c)[1]; gg=np.cross(c[t[:,1]]-c[t[:,0]],c[t[:,2]]-c[t[:,0]]); fl=(gg*s["no"][i][t[:,0]]).sum(); out_=(gg*(c[t[:,0]]-[-.128,0,.38])).sum(); print(k,'朝向',np.sign(fl),np.sign(out_)); t=t[:,::-1] if fl<0 else t; fd=s["a_渐隐"][i] if "a_渐隐" in s.files else np.ones(len(c)); fd=fd*ss(.4655,.4555,c[:,2])*ss(.0535,.0500,np.abs(c[:,1])) if k=='brow' else fd; V=np.vstack([V,c]); F=np.vstack([F,t+b]); FP=np.r_[FP,np.full(len(t),j)]; part=np.r_[part,np.full(len(c),j)]; fade=np.r_[fade,fd]; lidA,lidL,eid,ring=[np.r_[x,np.zeros(len(c))] for x in(lidA,lidL,eid,ring)]
kt=cKDTree(hm["co"]); cF=V[F].mean(1); iF=kt.query(cF)[1]; skin=np.maximum(hm["a_sk"],hm["a_wf"])[iF]; hw=np.interp(cF[:,2],[.29,.33,.35,.38,.41],[.034,.036,.043,.0475,.0465])
bad=(FP==0)&~ring[F].any(1)&(cF[:,2]>.30)&((np.abs(cF[:,1])>hw)|(cF[:,0]<-.122)|(cF[:,2]>.404)|((skin<.5)&(cF[:,0]<-.088)&(cF[:,2]>.35)))
F=F[~bad]; FP=FP[~bad]
from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
f0=F[FP==0]; lab=connected_components(coo_matrix((np.ones(len(f0)*2),(np.r_[f0[:,0],f0[:,1]],np.r_[f0[:,1],f0[:,2]])),shape=(len(V),len(V))),directed=False)[1]; big=np.bincount(lab[f0[:,0]]).argmax(); drop=(FP==0)&(lab[F[:,0]]!=big); F=F[~drop]; FP=FP[~drop]; print("去掉旧发壳碎片",bad.sum(),"零碎小片",drop.sum())
hx=np.concatenate([np.load(f"h_头发_{k}.npz")["X"][:,::4].reshape(-1,3) for k in("长发","刘海")]); C0=np.array([-.138,0,.400]); NA,NR=112,44; th=np.radians(np.linspace(-42,90,NR))
def sph(p): d=p-C0; R=np.linalg.norm(d,axis=1); return np.arctan2(d[:,1],d[:,0]),np.arcsin(d[:,2]/R),R
def inner(p,pc):   # 每个方向上最靠里的距离
    a,t,R=sph(p); k=t>th[0]; i=((a[k]+np.pi)/(2*np.pi)*NA).astype(int)%NA; j=np.clip(np.round((t[k]-th[0])/(th[-1]-th[0])*(NR-1)).astype(int),0,NR-1); b=j*NA+i; o=np.lexsort((R[k],b)); b,Rk=b[o],R[k][o]; u,s0,n_=np.unique(b,return_index=True,return_counts=True); out=np.full(NR*NA,np.nan); out[u]=Rk[s0+(n_*pc).astype(int)]; return out.reshape(NR,NA)
rh=inner(hx[hx[:,2]>.33],.03)-.0008; fk=np.where((np.isin(FP,[0,1,3,4]))&~ring[F].any(1))[0]; rr_=np.random.default_rng(2).dirichlet((1,1,1),(8,len(fk))); fp_=np.einsum("sfk,fkc->sfc",rr_,V[F[fk]]).reshape(-1,3); fw=np.repeat(np.where(FP[fk]==1,.0055,.0022)[None],8,0).ravel(); fp_=fp_-(fp_-C0)/np.linalg.norm(fp_-C0,axis=1,keepdims=True)*fw[:,None]; rf=inner(fp_[fp_[:,2]>.33],.02)
rc=np.fmin(rh,rf); 
for _ in range(60):   # 没有数据的方向用邻居补
    m_=np.isnan(rc); 
    if not m_.any(): break
    q_=np.stack([np.roll(rc,1,1),np.roll(rc,-1,1),np.vstack([rc[:1],rc[:-1]]),np.vstack([rc[1:],rc[-1:]])]); rc[m_]=np.nanmean(np.where(np.isnan(q_),np.nan,q_),0)[m_] if np.isfinite(q_).any() else rc[m_]
from scipy.ndimage import minimum_filter
rm=minimum_filter(rc,3,mode=("nearest","wrap")); rm[-1]=rm[-1].min(); rm=gaussian_filter(rm,(1.2,1.6),mode=("nearest","wrap")); rm=np.minimum(rm,np.where(np.isnan(rf),9,rf+.0004)); rm=np.minimum(rm,.075)
az=(np.arange(NA)+.5)/NA*2*np.pi-np.pi; D_=np.stack([np.cos(th)[:,None]*np.cos(az),np.cos(th)[:,None]*np.sin(az),np.repeat(np.sin(th)[:,None],NA,1)],-1); capv=(C0+D_*rm[...,None]).reshape(-1,3); g_=np.arange(NR*NA).reshape(NR,NA); a_,b_=g_[:-1],g_[1:]; q4=np.stack([a_,np.roll(a_,-1,1),np.roll(b_,-1,1),b_],-1).reshape(-1,4); capt=np.vstack([q4[:,[0,1,2]],q4[:,[0,2,3]]]); b=len(V); V=np.vstack([V,capv]); F=np.vstack([F,capt+b]); FP=np.r_[FP,np.full(len(capt),6)]; part=np.r_[part,np.full(len(capv),6)]; fade=np.r_[fade,np.ones(len(capv))]; lidA,lidL,eid,ring=[np.r_[x,np.zeros(len(capv))] for x in(lidA,lidL,eid,ring)]; cap=np.zeros(len(V),bool); cap[b:]=True; cap[part==6]=True; print("内帽半径",rm.min().round(3),rm.max().round(3))
# 法线：几何法线 + 从高模取
def vn(P,F): f=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]); N=np.zeros_like(P,float); [np.add.at(N,F[:,c],f) for c in range(3)]; return unit(N)
Ng=vn(V,F); N=Ng.copy(); src=[hm]+[np.load(f"m_{s}.npz") for s in("额头","脖子_侧面","耳朵_左","耳朵_右","高领领口")]
for j,s in enumerate(src):
    q=np.where((part==j)&(ring==0))[0]; dist,c=cKDTree(s["co"]).query(V[q],k=16,workers=-1); sn=unit(s["no"][c]); ag=np.einsum("ijk,ik->ij",sn,Ng[q]); w=np.exp(-(dist/.0006)**2)*(ag>.5)+1e-9*(ag>.5); Nq=unit((sn*w[...,None]).sum(1)); bad=(w.sum(1)<1e-12)|((Nq*Ng[q]).sum(1)<.4); Nq[bad]=Ng[q][bad]; N[q]=Nq; print(j,len(q),"改用几何法线",bad.sum())
b0=len(co)
for q_ in rings:
    m_,n_=q_['P'].shape[:2]; N[b0:b0+2*n_]=np.tile(N[b0+2*n_:b0+3*n_],(2,1)); b0+=m_*n_
# 眼角、唇缝：几何太尖，法线改用周围大范围的平均，免得出黑点和亮线
base_=(part==0)&(ring==0); 
def calm(sel,w,rad):
    q=np.where(sel)[0]; src_=np.where(base_&(V[:,0]>-.12)&(N[:,0]>.45))[0]; d_,i_=cKDTree(V[src_]).query(V[q],k=60); ww=np.exp(-(d_/rad)**2)+1e-9; m_=unit((N[src_[i_]]*ww[...,None]).sum(1)); N[q]=unit(N[q]*(1-w[q])[:,None]+m_*w[q][:,None])
cdw=np.zeros(len(V))
for e in EYES:
    for p in (min(e['up']),max(e['up'])): cdw=np.maximum(cdw,np.exp(-((V[:,1]-(p[0]-500)*.00015)**2+(V[:,2]-(.375-(p[1]-500)*.00015))**2)/.0016**2)*(V[:,0]>-.1))
calm(cdw>.02,np.clip(cdw*1.6,0,1),.003)
lowr=np.zeros(len(V)); b0=len(co)
for q_ in rings: m_,n_=q_['P'].shape[:2]; w=np.zeros((m_,n_)); w[:,NT+1:n_]=ss(.55,.12,np.r_[0,0,T])[:,None]; lowr[b0:b0+m_*n_]=w.ravel(); b0+=m_*n_
calm(lowr>.02,lowr,.0035)
mouth=base_&(np.abs(V[:,1])<.0165)&(V[:,2]>.3375)&(V[:,2]<.3475)&(V[:,0]>-.1); lipd=np.where(mouth,ss(.62,.35,Ng[:,0]),0); lipd[mouth]=np.maximum(lipd[mouth],0); calm(lipd>.02,lipd,.003); lipd=np.maximum(lipd,np.where(mouth&(Ng[:,2]>.25)&(V[:,2]<.3445),.55*ss(.90,.70,Ng[:,0]),0)); print('唇缝点',(lipd>.3).sum())
# 脸颊上翻面的小三角：把那几个点拉回周围平面，法线用周围平均
q=np.where(base_&(V[:,0]>-.112)&(V[:,2]>.29)&(V[:,2]<.395)&(np.abs(V[:,1])>.020))[0]; T_=cKDTree(V[q]); gr=T_.query_ball_point(V[q],.004); eyed=np.min([np.hypot(V[q][:,1]-e['center'][1],V[q][:,2]-e['center'][2]) for e in eyes],0)
mN=unit(np.array([N[q[g]].mean(0) for g in gr])); fold=((N[q]*mN).sum(1)<.6)&(eyed>.019); w_f=np.where(fold)[0]
for i in w_f: g=q[gr[i]]; pl=((V[g]-V[q[i]])@mN[i]); V[q[i]]+=mN[i]*np.clip(np.median(pl),-.0008,.0008); N[q[i]]=mN[i]
print('脸颊翻面点',len(w_f),V[q[w_f]].round(3).tolist()[:12])
bf_=onto(V[part==0].astype(float)); k0=np.where(part==0)[0]; f0=np.maximum(bf_[1],0)[:,None]; N[k0]=unit(N[k0]*(1-f0)+bf_[2]*f0)
uu,vv=uv_of(V)
inr=np.zeros(len(V)); b0=len(co)
for q_ in rings: m_,n_=q_['P'].shape[:2]; inr[b0:b0+NT+1]=.62; inr[b0+n_:b0+n_+NT+1]=.50; inr[b0+NT+1:b0+n_]=.30; inr[b0+n_+NT+1:b0+2*n_]=.22; inr[b0+2*n_+NT+1:b0+3*n_-1]=.12; b0+=m_*n_
for e in EYES: cu,cv,ru,rv=e['out']; fade=np.where((part==1),fade*ss(.92,1.12,np.sqrt(((uu-cu)/ru)**2+((vv-cv)/rv)**2)),fade)
# 图集
def view(az,el,t): a,e=np.radians(az),np.radians(el); D=np.array([np.cos(a)*np.cos(e),np.sin(a)*np.cos(e),np.sin(e)]); R=np.array([-np.sin(a),np.cos(a),0]); return D,R,np.cross(D,R),np.array(t)
VW={"F":(view(0,0,(-.09,0,.385)),.16,(-.0565,.0565,-.082,.080),.00009,(0,0)),"L":(view(68,0,(-.10,0,.385)),.18,(-.060,.070,-.085,.075),.00017,(1262,0)),"R":(view(-68,0,(-.10,0,.385)),.18,(-.070,.060,-.085,.075),.00017,(1262,950)),"U":(view(0,-58,(-.09,0,.345)),.14,(-.045,.045,-.045,.030),.00032,(0,1806))}
AT=np.zeros((2048,2048,3),"f4"); TN=np.ones((2048,2048,3),"f4"); uvs={}; score={}
cen=V[F].mean(1); fn=unit(N[F].sum(1))
for k,((D,R,U,t),ext,(r0,r1,u0,u1),sc,(ox,oy)) in VW.items():
    c=np.load(f"map_{k}_col.npy").astype("f4"); tn=np.load(f"map_{k}_tone.npy").astype("f4")[...,:3]; pm=np.load(f"map_{k}_pos.npy"); px=c.shape[0]; al=c[...,3:]; m=(al[...,0]>.5).astype("u1")
    inv=cv2.distanceTransformWithLabels(1-m,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)[1]; ys,xs=np.nonzero(m); lut=np.zeros(inv.max()+1,int); lut[inv[ys,xs]]=np.arange(len(ys)); g=lut[inv]; col=np.where(m[...,None],c[...,:3]/np.maximum(al,.5),c[ys[g],xs[g],:3]); tn=np.where(m[...,None],tn,tn[ys[g],xs[g]])
    w,h=int(round((r1-r0)/sc)),int(round((u1-u0)/sc)); X=((r0+(np.arange(w)+.5)*sc)/ext+.5)*px; Y=(.5-(u1-(np.arange(h)+.5)*sc)/ext)*px; mx,my=np.meshgrid(X.astype("f4")-.5,Y.astype("f4")-.5); f=sc/(ext/px)
    bl=lambda a:cv2.remap(cv2.GaussianBlur(a.astype("f4"),(0,0),max(.01,.35*f)) if f>1.2 else a.astype("f4"),mx,my,cv2.INTER_CUBIC)
    AT[oy:oy+h,ox:ox+w]=bl(col); TN[oy:oy+h,ox:ox+w]=bl(tn); rel=V-t; r,u=rel@R,rel@U; uvs[k]=np.stack([(ox+(r-r0)/sc)/2048,(oy+(u1-u)/sc)/2048],1)
    rc=cen-t; r,u=rc@R,rc@U; ix=np.clip(((r/ext+.5)*px).astype(int),0,px-1); iy=np.clip(((.5-u/ext)*px).astype(int),0,px-1); vis=(np.abs(((pm[iy,ix,:3]-cen)@D))<.0035)&(r>r0+.001)&(r<r1-.001)&(u>u0+.001)&(u<u1-.001); score[k]=np.where(vis|((FP>=1)&(FP<=4)&(r>r0+.001)&(r<r1-.001)&(u>u0+.001)&(u<u1-.001)),fn@D,-1)
ch=np.full(len(F),4); s3=np.stack([score[k] for k in "LRU"],1); s3[:,2]=-1; b=s3.argmax(1); ok=(s3.max(1)>.2)|((s3.max(1)>.02)&(cen[:,0]>-.12)&(cen[:,2]<.36)&(fn[:,2]<-.3)); ch[ok]=b[ok]+1; ch[(score["F"]>.36)|((score["F"]>.1)&~ok)]=0; rt=ring[F].all(1); ch[rt]=0; print("图块面数",np.bincount(ch))
ns_=np.load("m_脖子_侧面.npz"); dn=cKDTree(ns_["co"]).query(V)[0]; jaw=V[:,2]<np.interp(np.abs(V[:,1]),[0,.03,.05,.06],[.331,.336,.346,.352]); neck=(part==2)|((part==0)&(ring==0)&(jaw&(V[:,0]>-.2)&(V[:,0]<-.096)&(np.abs(V[:,1])<.052)|(dn<.003)))
W_=np.full(3,.4); cw=np.zeros(len(V)); cc=np.zeros((len(V),3))
for k in "FLR":
    D=VW[k][0][0]; pm=np.load(f"map_{k}_pos.npy"); ext=VW[k][1]; px=pm.shape[0]; rel=V-VW[k][0][3]; iy=np.clip(((.5-rel@VW[k][0][2]/ext)*px).astype(int),0,px-1); ix_=np.clip(((rel@VW[k][0][1]/ext+.5)*px).astype(int),0,px-1); see=np.abs((pm[iy,ix_,:3]-V)@D)<.003; w=np.maximum(N@D,0)**2*see; t=(uvs[k]*2048).astype(int).clip(0,2047); a=cv2.GaussianBlur(AT*TN,(0,0),3)[t[:,1],t[:,0]]; ok_=a.max(1)>.09; w=w*ok_; cw+=w; cc+=a*w[:,None]
ok_=(cw>.02)&neck; cc[ok_]/=cw[ok_][:,None]; nn_i=cKDTree(V[ok_]).query(V[neck],k=12)[1]; cn=cc[ok_][nn_i].mean(1); cc[neck]=cn; tr=cKDTree(V[neck]); di,ii=tr.query(V[neck],k=24); cc[neck]=(cn[ii]*np.exp(-(di/.004)**2)[...,None]).sum(1)/np.exp(-(di/.004)**2).sum(1)[:,None]
nf=neck[F].all(1)|(FP==2); rF=cen-VW['F'][0][3]; inF=(np.abs(rF[:,1])<.054)&(rF[:,2]>-.079)&(rF[:,2]<.077); hid=inF&(ch==4)&(FP==0)&(cen[:,0]>-.108)&(fn[:,0]>-.5); ch[hid]=0; ch[nf]=6; print("脖子面",nf.sum(),"补色面",hid.sum(),"脖子色",cc[neck].mean(0).round(3)); AT[1830:1870,520:560]=W_; uvs["W"]=np.tile([540/2048,1850/2048],(len(V),1))
kc=np.where(cap)[0]; sk_=np.where(np.isin(part,[2,3,4])|((part==0)&(ring==0)&(V[:,0]<-.09)&(V[:,2]<.40)))[0]; dk_=cKDTree(V[sk_]).query(V[kc])[0]; w_=(ss(.018,.007,dk_)*ss(.408,.392,V[kc][:,2])*ss(-.158,-.138,V[kc][:,0]))[:,None]; cc[kc]=np.array([.165,.149,.159])*(1+1.1*ss(.455,.425,V[kc][:,2])*ss(-.15,-.19,V[kc][:,0]))[:,None]*(1-w_)+np.array([.235,.125,.098])*w_; neck[kc]=True; ch[cap[F].all(1)]=6
B_=cv2.GaussianBlur(AT*TN,(0,0),1.5); fc=np.zeros((len(F),3))
for k,q in (("F",0),("L",1),("R",2)):
    j=np.where(ch==q)[0]; t=(uvs[k][F[j]]*2048).astype(int).clip(0,2047); fc[j]=B_[t[...,1],t[...,0]].min(1)
odd=(ch<3)&((fc[:,0]<.13)|(fc[:,0]<1.3*fc[:,2])); bare=((ch==4)&np.isin(FP,[0,3,4]))|(odd&np.isin(FP,[3,4])); side=(FP==0)&~rt&(cen[:,0]<-.080)&(np.abs(cen[:,1])>.036)&(cen[:,2]>.366); gone=(bare&(FP==0)&(cen[:,0]<-.09)&(cen[:,2]>.352))|(side&odd); vb=np.unique(F[bare]); lum=np.zeros(len(V)); tq=np.zeros((len(V),3)); wq=np.zeros(len(V))
for k,q in (("F",0),("L",1),("R",2)):
    j=np.unique(F[ch==q]); t=(uvs[k][j]*2048).astype(int).clip(0,2047); a=cv2.GaussianBlur(AT*TN,(0,0),2)[t[:,1],t[:,0]]; g=a[:,0]>.16; tq[j[g]]+=a[g]; wq[j[g]]+=1
for grp in ([3],[4],[0]):
    j=vb[np.isin(part[vb],grp)]; g=np.where((wq>0)&np.isin(part,grp)&(V[:,0]<-.08))[0]
    if len(j) and len(g): d_,i_=cKDTree(V[g]).query(V[j],k=16); w=np.exp(-(d_/.004)**2)+1e-6; cc[j]=((tq[g]/wq[g][:,None])[i_]*w[...,None]).sum(1)/w.sum(1,keepdims=True)
lipz=vb[(np.abs(V[vb][:,1])<.0175)&(V[vb][:,2]>.334)&(V[vb][:,2]<.350)&(V[vb][:,0]>-.10)]; cc[lipz]=(.050,.009,.010); ch[bare]=6; print("改肤色的面",bare.sum(),"去掉",gone.sum()); keepf=~gone; F,FP,ch=F[keepf],FP[keepf],ch[keepf]
AT[1830:1870,400:440]=(.105,.097,.104); AT[1830:1870,460:500]=(.0062,.0062,.007); uvs["S"]=np.tile([420/2048,1850/2048],(len(V),1)); uvs["K"]=np.tile([480/2048,1850/2048],(len(V),1)); ch[FP==5]=5; ch[(FP==6)&~cap[F].all(1)]=4; keys=["F","L","R","U","S","K","W"]
key=F*7+ch[:,None]; uq,ix=np.unique(key,return_inverse=True); vi,ci=uq//7,uq%7; F2=ix.reshape(-1,3); UV=np.stack([uvs[k] for k in keys],0)[ci,vi]
# 眼睑内沿两排用轮廓处的颜色
tone=np.ones((len(vi),3)); 
ty,tx=np.clip((UV[:,1]*2048).astype(int),0,2047),np.clip((UV[:,0]*2048).astype(int),0,2047); tone=TN[ty,tx]; tone[ci>=4]=1; tone[ci==6]=cc[vi[ci==6]]/.4; tone*=(1-.72*lipd[vi])[:,None]; tone*=(1-inr[vi])[:,None]; hw_=((part[vi]==1)*np.maximum(ss(.030,.044,np.abs(V[vi][:,1]))*ss(.402,.418,V[vi][:,2]),ss(.436,.452,V[vi][:,2])))[:,None]; tone*=1-hw_*np.array([.62,.52,.46])
# 表情：在脸的投影平面上推，前后位置沿平滑后的脸面走
Ds=gaussian_filter(np.where(DM<-.13,-.13,DM)[::3,::3],10); smp=lambda u,v:cv2.remap(Ds.astype("f4"),((1600+3*(u-500))/3).astype("f4").reshape(-1,1),((1800+3*(v-500))/3).astype("f4").reshape(-1,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).ravel()
u,v=uv_of(V); mask=ss(-.125,-.105,V[:,0])*ss(880,840,v)*(part!=5); G=lambda a,b,ru,rv:np.exp(-((u-a)/ru)**2-((v-b)/rv)**2)
def field(L):
    du=np.zeros(len(V)); dv=du.copy(); dx=du.copy()
    for a,b,ru,rv,mu,mv,mx in L: g=G(a,b,ru,rv)*mask; du+=g*mu; dv+=g*mv; dx+=g*mx
    sl=smp(u+du,v+dv)-smp(u,v); lim=.45*np.hypot(du,dv)*.00015; return np.stack([np.clip(sl,-lim,lim)+dx*.00015,du*.00015,-dv*.00015],1)
M={"browUp":[(430,340,75,55,0,-15,0),(570,340,75,55,0,-15,0)],"browDown":[(452,352,48,42,7,11,2),(548,352,48,42,-7,11,2)],"browOuter":[(655,330,70,50,0,-19,0),(600,345,50,45,0,-7,0)],
   "smileL":[(399,719,44,38,-10,-13,-3),(362,628,62,52,-2,-7,7),(440,722,40,30,-4,-3,0)],"smileR":[(585,719,44,38,10,-13,-3),(622,628,62,52,2,-7,7),(545,722,40,30,4,-3,0)],"frown":[(399,722,40,36,2,12,1),(585,722,40,36,-2,12,1),(492,800,60,40,0,-4,4),(492,745,45,25,0,-3,3)]}
mo=[]; mn=[]; N0=vn(V,F)
for k,L in M.items(): dl=field(L); mo.append(dl); mn.append(vn(V+dl,F)-N0); print(k,(np.linalg.norm(dl,axis=1).max()/.00015).round(1))
lt=np.concatenate([np.concatenate([np.zeros(len(co))]+[q_["t"].ravel() for q_ in rings]),np.zeros(len(V)-len(co)-sum(q_["t"].size for q_ in rings))]); np.savez("head.npz",webs=np.stack(webs),cap=cap[vi],lt=lt[vi],cdw=cdw[vi],lipd=lipd[vi],P=V[vi],N=N[vi],F=F2,UV=UV,part=part[vi],fpart=FP,fade=fade[vi],tone=tone,A=lidA[vi],L=lidL[vi],eid=np.where(cap[vi],-1,eid[vi]),mo=np.stack(mo)[:,vi],mn=np.stack(mn)[:,vi],names=np.array(list(M)),ec=np.array([e["center"] for e in eyes]),er=R_,ir=np.array([e["iris"] for e in eyes]))
EW,EH=192,96; ET=np.zeros((EH*2,EW,3),'f4'); c=np.load('map_F_col.npy').astype('f4')[...,:3]*np.load('map_F_tone.npy').astype('f4')[...,:3]; box=[]
for k,e in enumerate(EYES):
    iu,iv,ir=e['iris']; uu,vv=np.meshgrid(iu-78+(np.arange(EW)+.5)*156/EW,iv-24+(np.arange(EH)+.5)*78/EH); a=np.stack([samp(c[...,j].copy(),uu,vv) for j in range(3)],-1); hole=np.hypot(uu-iu,vv-iv)<ir*1.13; hole&=vv>np.interp(uu,*[np.array(sorted(e['up'])).T[j] for j in(0,1)])-1; b=a.copy(); b[hole]=a[~hole].mean(0)
    for _ in range(1500): n_=(np.roll(b,1,0)+np.roll(b,-1,0)+np.roll(b,1,1)+np.roll(b,-1,1))/4; b[hole]=n_[hole]
    up_=np.array(sorted(e['up'])).T; lo_=np.array(sorted(e['lo'])).T; du_=vv-np.interp(uu,up_[0],up_[1]); dl_=np.interp(uu,lo_[0],lo_[1])-vv; oc=(up_[:,0] if iu<500 else up_[:,-1]); dc=np.abs(uu-oc[0]); sh_=(.30+.70*ss(-1,17,du_))*(.35+.65*ss(2,40,dc))*(.72+.28*ss(0,7,dl_)); ET[k*EH:(k+1)*EH]=cv2.GaussianBlur(b,(0,0),1.0)*cv2.GaussianBlur(sh_.astype('f4'),(0,0),1.5)[...,None]; print('眼白亮度',np.percentile(b.mean(-1)[(vv>iv)&(vv<iv+25)&(np.abs(uu-iu)<45)],[50,95]).round(3))
srgb=lambda x:(np.clip(np.where(x<.0031308,x*12.92,1.055*np.clip(x,1e-9,None)**(1/2.4)-.055),0,1)*255+.5).astype("u1"); cv2.imwrite("sclera.png",srgb(ET)[...,::-1]); cv2.imwrite("atlas.png",srgb(AT)[...,::-1]); print(len(vi),"点",len(F2),"面")
