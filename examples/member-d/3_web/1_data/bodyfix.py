# 按三维位置修身体贴图：手指旁粉印、拇指黑边、灰斑、指甲、表盘；另出金属和丝袜遮罩 → bfix.npz
import numpy as np,cv2; from scipy.spatial import cKDTree; from scipy.interpolate import griddata; from scipy.ndimage import gaussian_filter
ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((np.asarray(x,float)-a)/(b-a),0,1)); unit=lambda v:v/(np.linalg.norm(v,axis=-1,keepdims=True)+1e-12)
T=np.load("bt.npz"); X,N,VN,col,ro=T["X"].astype(float),unit(T["N"].astype(float)),T["VNx"].astype(float),T["col"].astype(float).copy(),T["rough"].astype(float).copy(); me=np.zeros(len(X)); lum=lambda c:c@np.array([.3,.55,.15])
WC,WB=np.array([-.032,.077,.015]),np.array([.022,.026,.028]); box=(np.abs(X-WC)<WB).all(1); skinc=lambda c:(c[:,0]>.22)&(c[:,0]-c[:,2]>.05)&(c[:,0]>1.2*c[:,2]); sk=skinc(col)
R=(X[:,0]>-.075)&(X[:,0]<.085)&(np.abs(X[:,1])<.115)&(X[:,2]>-.06)&(X[:,2]<.055); print("手附近",R.sum(),"肤色",(sk&R).sum())
# 手表：白灰、低饱和、偏亮
wt=box&(col.max(1)-col.min(1)<.12)&(lum(col)>.14); wt&=cKDTree(X[wt]).query(X,k=12)[0].max(1)<.0016
# 腿和裙子的高度面：用离肤色 4 毫米以外、朝上的布料点，插到手底下
sT=cKDTree(X[sk&R][::5]); ds=np.full(len(X),9.); ds[R]=sT.query(X[R])[0]; b=R&~sk&~wt&(VN[:,2]>.35)&(ds>.0032)&~box; q=X[b][::7]; gx,gy=np.meshgrid(np.linspace(-.08,.09,171),np.linspace(-.12,.12,241),indexing="ij"); cx=np.round((q[:,0]+.08)/.001).astype(int).clip(0,170); cy=np.round((q[:,1]+.12)/.001).astype(int).clip(0,240); H=np.full(gx.shape,-9.); np.maximum.at(H,(cx,cy),q[:,2]); k=H>-8; L=griddata(np.c_[gx[k],gy[k]],H[k],(gx,gy),method="linear"); Ln=griddata(np.c_[gx[k],gy[k]],H[k],(gx,gy),method="nearest"); L=gaussian_filter(np.where(np.isnan(L),Ln,L),2.0)
from scipy.ndimage import map_coordinates
lap=np.full(len(X),-9.); lap[R]=map_coordinates(L,[(X[R,0]+.08)/.001,(X[R,1]+.12)/.001],order=1); up=X[:,2]-lap
hand=R&~wt&(((up>.0024)&(ds<.007))|((up>.0008)&(ds<.0025)&sk&(VN[:,2]<.5)))&(X[:,2]>-.055); f=np.array([hand[R][i].mean() for i in np.array_split(cKDTree(X[R]).query(X[R],k=1)[1][:0],1)]) if 0 else None
# 去零碎：三维近邻多数表决
Ri=np.where(R)[0]; t=cKDTree(X[Ri][::3]); hv=hand[Ri][::3].astype(float); hand[Ri]=hv[t.query(X[Ri],k=30)[1]].mean(1)>.5; 
from scipy.sparse.csgraph import connected_components   # 只留两只手的主体，零碎的归布料
hs_=np.where(hand)[0][::4]; tr=cKDTree(X[hs_]); l=connected_components(tr.sparse_distance_matrix(tr,.0014),directed=False)[1]; bc=np.bincount(l); ok=bc>.08*len(hs_); hand[np.where(hand)[0]]=ok[l[tr.query(X[hand])[1]]]; print("手的连通块",np.sort(bc)[::-1][:6])
def fill(dst,src,sig,k=48,step=6):
    s=np.where(src)[0][::step]; d,i=cKDTree(np.c_[X[s],.004*VN[s]]).query(np.c_[X[dst],.004*VN[dst]],k=k); w=np.exp(-(d/sig)**2)+1e-9; w/=w.sum(1,keepdims=True); return (col[s[i]]*w[...,None]).sum(1),(ro[s[i]]*w).sum(1)
good=hand&sk&(up>.004); g0=np.where(good)[0][::9]; m_=np.median(col[g0],0); print("手",hand.sum(),"好皮肤",good.sum(),"中位色",m_.round(3))
bad=hand&~sk; lo,_=fill(np.where(hand)[0],good,.0045); hi=np.where(hand)[0]; dev=lum(col[hi])/lum(lo)-1; sat=(col[hi,0]-col[hi,2])/(col[hi].max(1)+1e-6)-(lo[:,0]-lo[:,2])/lo.max(1); w=np.maximum(ss(-.05,-.16,dev),ss(-.03,-.09,sat)); w=np.where(bad[hi],1,w); w=np.maximum(w,ss(.0045,.002,up[hi])*.8); col[hi]=col[hi]*(1-w[:,None])+lo*np.clip(1+.35*np.clip(dev,-.3,.1),.85,1.05)[:,None]*w[:,None]; ro[hi]=.5
lo,_=fill(hi,good,.0050); a=lum(col[hi])/lum(lo); col[hi]=.25*col[hi]+.75*lo*(1+.55*np.clip(a-1,-.35,.15))[:,None]; print("补色的手部点",(w>.5).sum())
pink=R&~hand&~wt&(ds<.012)&((col[:,0]-col[:,2]>.030)&(col[:,0]>.10)|sk)&~(box&(up>.004)); cl=R&~hand&~wt&~pink&(ds>.0015); pi=np.where(pink)[0]
if len(pi): col[pi],ro[pi]=fill(pi,cl,.004)
q_=np.where(R&~hand&~wt&(ds<.010))[0]; N[q_]=unit(N[q_]*.35+VN[q_]*.65); print("布料上的粉印",len(pi))
# 指甲：正面俯 45° 图上的指尖和指根像素 → 三维
d=np.array([np.cos(np.pi/4),0,np.sin(np.pi/4)]); Up=np.array([-d[2],0,d[0]]); hs=np.where(hand)[0]; pu,pv,pd=X[hs,1],X[hs]@Up,X[hs]@d
def pick(px,py): u,v=(px-550)*.24/750,(375-py)*.24/750; r=np.hypot(pu-u,pv-v); k=r<.0009; k=k if k.any() else r<r.min()+.0006; j=np.where(k)[0]; j=j[pd[j]>pd[j].max()-.002]; return X[hs[j]].mean(0)
F_={"右小":((407,517),(388,462)),"右无名":((463,551),(437,497)),"右中":((491,553),(467,494)),"右食":((510,534),(497,475)),"左食":((577,523),(590,464)),"左中":((592,551),(613,495)),"左无名":((617,549),(641,497)),"左小":((673,520),(702,462))}; nail=[]
for nm,(a,b_) in F_.items():
    t3,b3=pick(*a),pick(*b_); e1=unit(t3-b3); C=t3-e1*.0036; k=hs[np.linalg.norm(X[hs]-C,axis=1)<.0032]; e3=unit(VN[k].mean(0)); e3=unit(e3-e1*(e3@e1)*.7); e2=np.cross(e3,e1); e2/=np.linalg.norm(e2); near=hs[np.linalg.norm(X[hs]-C,axis=1)<.008]; r=X[near]-C; x=(r@e1)/.0040; y=(r@e2)/.0031; z=r@e3; s=(np.abs(x)**2.5+np.abs(y)**2.5)**(1/2.5); w=ss(1.03,.95,s)*(VN[near]@e3>.05)*(z>-.0035); nail.append(int((w>.5).sum())); ring=ss(.80,.98,s)*w
    c=np.array([.60,.285,.290])*(1+.10*ss(.2,.9,x))[:,None]*np.where(x>.72,1.06,1)[:,None]*(1-.28*ring[:,None]*(x[:,None]<.6)); col[near]=col[near]*(1-w[:,None])+c*w[:,None]; ro[near]=ro[near]*(1-w)+.20*w; n=unit(e3+e2*np.clip(y,-1,1)[:,None]*.75+e1*(.12*x)[:,None]); N[near]=unit(N[near]*(1-.85*w[:,None])+n*.85*w[:,None]); cut=ss(1.18,1.04,s)*ss(.96,1.04,s)*(x<.7)*(VN[near]@e3>.0); col[near]*=(1-.16*cut[:,None])
print("指甲像素",dict(zip(F_,nail)))
# 手表：盘面、外圈、表链
wi=np.where(wt)[0]; nn=VN[wi]; best=max((unit(v) for v in nn[::200]),key=lambda v:(nn@v>.97).sum()); pl=wi[nn@best>.93]; nd=unit(VN[pl].mean(0)); h=X[pl]@nd; pl=pl[np.abs(h-np.median(h))<.0022]; c0=X[pl].mean(0); u0=Up*0+np.array([0,1.,0]); u0=unit(u0-nd*(u0@nd)); v0=np.cross(nd,u0)
q2=np.c_[(X[pl]-c0)@u0,(X[pl]-c0)@v0]; (cx_,cy_),rad=cv2.minEnclosingCircle(q2[(np.abs(q2-np.median(q2,0))<.02).all(1)].astype("f4")); C=c0+u0*cx_+v0*cy_; print("表盘 中心",C.round(4),"半径毫米",round(rad*1330,1),"朝向",nd.round(2))
r3=X[wi]-C; hgt=r3@nd; px=np.c_[r3@u0,r3@v0]; rr=np.linalg.norm(px,axis=1)/rad; me[wi]=.85; ro[wi]=.30; g=lum(col[wi]); g=.42+.35*np.clip((g-np.percentile(g,10))/(np.percentile(g,90)-np.percentile(g,10)+1e-6),0,1); col[wi]=np.c_[g,g*.985,g*.96]
band=unit(np.array([0,.62,0])+Up*-.55); band=unit(band-nd*(band@nd)); t12=band; t3=np.cross(t12,nd); a=np.degrees(np.arctan2(r3@t3,r3@t12))%360; top=(np.abs(hgt)<.004)&(rr<1.05); D=.79
dial=top&(rr<D); bez=top&~dial; j=wi[bez]; e=rr[bez]; col[j]=np.array([.74,.735,.72])*(1-.35*ss(.84,.80,e)-.25*np.exp(-((e-.90)/.02)**2))[:,None]; ro[j]=.18; me[j]=1; rad_=unit(px[bez]@np.stack([u0,v0])); N[j]=unit(nd+rad_*(np.clip((e-.90)/.10,-1,1)*.75)[:,None])
j=wi[dial]; e=rr[dial]/D; aa=a[dial]; mm=e*D*rad*1330; base=np.array([.60,.605,.615])*(1-.12*e**2)[:,None]; ink=np.zeros(len(j))
def tick(n,r0,r1,wd): da=(aa+180/n)%(360/n)-180/n; return ss(wd+.05,wd-.03,np.abs(np.radians(da))*mm)*ss(r0-.012,r0+.005,e)*ss(r1+.012,r1-.005,e)
def hand_(deg,l0,l1,wd): da=np.radians((aa-deg+180)%360-180); x=mm*np.cos(da); y=mm*np.sin(da); L=D*rad*1330; return ss(wd+.06,wd-.04,np.abs(y))*ss(l0*L-.1,l0*L+.1,x)*ss(l1*L+.15,l1*L-.1,x)
ink=np.maximum.reduce([tick(60,.90,.95,.09)*.75,tick(12,.70,.86,.24)*.9,hand_(304,-.10,.50,.34),hand_(56,-.12,.74,.26),hand_(200,-.2,.80,.08)*.8,ss(.75,.6,mm)]); col[j]=base*(1-ink[:,None])+np.array([.035,.035,.04])*ink[:,None]; ro[j]=.32; me[j]=0; N[j]=nd; print("表盘像素",len(j))
# 毛衣胸前残留的旧头发颜色
k=(np.abs(X[:,1])<.075)&(X[:,2]>.10)&(X[:,2]<.32)&(X[:,0]>-.13); b=k&(lum(col)>.018); col[b]=np.median(col[k],0); ro[b]=np.median(ro[k]); N[b]=unit(N[b]*.3+VN[b]*.7); print("毛衣脏点",b.sum())
# 丝袜遮罩：裙边到靴口之间偏棕的面
legs=~hand&~wt&(X[:,2]<.03)&(X[:,2]>-.24)&(col[:,0]>.03)&(col[:,0]-col[:,2]>.004)&(lum(col)>.026)&(lum(col)<.25)
# 手压着裙子的那条缝：贴得越近越暗，免得缝里露一条亮肤色
hi=np.where(hand)[0]; w=ss(.0050,.0012,up[hi])*ss(.45,.05,VN[hi,2]); col[hi]*=(1-.80*w)[:,None]; ro[hi]=ro[hi]*(1-w)+.9*w; print("手下接触阴影",int((w>.3).sum()))
# 裙口里面（大腿外侧和裙子内壁之间）：网格有破洞、受光也不匀，按位置涂成和黑色内芯一样的黑
P_,vb=np.load("body_lo.npz")["P"],np.load("bodyvis.npz")["vb"][:,8]; z=(X[:,0]>-.17)&(X[:,0]<.02)&(X[:,2]>-.135)&(X[:,2]<-.03)&(np.abs(X[:,1])>.06)&~hand&~wt&(col[:,0]<.045); zi=np.where(z)[0]; d_,i_=cKDTree(P_).query(X[zi],k=6); sky=vb[i_].mean(1); w=ss(.24,.15,sky); col[zi]=col[zi]*(1-w[:,None])+np.array([.006,.005,.006])*w[:,None]; ro[zi]=ro[zi]*(1-w)+.95*w; N[zi]=unit(N[zi]*(1-w[:,None])+VN[zi]*w[:,None]); print("裙口里面涂黑",int((w>.5).sum()))
# 右小指的黑划痕、左无名指的褐斑：用周围一圈皮肤色盖掉
for c_,r_ in(((.039,-.056,-.005),.0026),((.045,.036,-.006),.0052)):
    e_=np.linalg.norm(X-np.array(c_),axis=1); s_=np.where((e_<r_*1.35)&(hand|(r_<.003)))[0]; g_=np.where((e_>r_*1.35)&(e_<r_*2.3)&hand&(lum(col)>.18))[0]; g_=g_[::max(1,len(g_)//4000)]; d_,i_=cKDTree(X[g_]).query(X[s_],k=64); w_=1/(d_**2+1e-7); t_=(col[g_][i_]*w_[...,None]).sum(1)/w_.sum(1)[:,None]; m_=ss(r_*1.35,r_*.9,e_[s_])[:,None]; col[s_]=col[s_]*(1-m_)+t_*m_; N[s_]=unit(N[s_]*(1-m_)+VN[s_]*m_); print("盖斑",len(s_),len(g_))
np.savez("bfix.npz",col=col.astype("f4"),rough=ro.astype("f4"),N=N.astype("f4"),metal=me.astype("f4"),legs=legs.astype("f4"),hand=hand,wt=wt)
