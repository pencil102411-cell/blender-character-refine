# 导演椅（低靠背，扶手内宽 0.61 米）+ 地面影子：建模、逐点烘 8 方位遮光和天光 → chair.npz；地面的影子和接触阴影 → web/memberd_floor.webp
# 坐标同全身：x 前、y 左右、z 上，1 单位 = 1.33 米，鞋底 z = -.4906。kind：6 木头 7 帆布 3 黄铜
import numpy as np,time,cv2; from concurrent.futures import ThreadPoolExecutor; from scipy.ndimage import map_coordinates,gaussian_filter
t0=time.time(); say=lambda *a:print(f"{time.time()-t0:5.1f}s",*a,flush=True); rng=np.random.default_rng(7); unit=lambda v:v/(np.linalg.norm(v,axis=-1,keepdims=True)+1e-12)
FLOOR=-.4906; V=[];N=[];U=[];K=[];T=[]
def add(P,Nr,Uv,F,k):
    at=sum(map(len,V)); P=np.asarray(P,float); f=np.asarray(F); c=np.cross(P[f[:,1]]-P[f[:,0]],P[f[:,2]]-P[f[:,0]]); bad=(c*np.asarray(Nr)[f].mean(1)).sum(1)<0; f[bad]=f[bad][:,::-1]   # 正面一律朝外
    V.append(P);N.append(unit(np.asarray(Nr,float)));U.append(np.asarray(Uv,float));K.append(np.full(len(P),k));T.append(f+at)
def bar(a,b,w,h,side,r=.0035,k=6,arc=3,step=.03):
    """从 a 到 b 的方木条：side 是宽的方向，w 宽 h 厚，四角倒圆"""
    a,b=np.array(a,float),np.array(b,float); L=np.linalg.norm(b-a); d=(b-a)/L; s=np.array(side,float); s=unit(s-d*(s@d)); u=np.cross(d,s); ring=[];nr=[]
    for cx,cy,o in((1,1,0),(-1,1,1),(-1,-1,2),(1,-1,3)):
        for i in range(arc+1): t=np.pi/2*(o+i/arc); n=np.array([np.cos(t),np.sin(t)]); ring.append([cx*(w/2-r)+r*n[0],cy*(h/2-r)+r*n[1]]); nr.append(n)
    ring,nr=np.array(ring),np.array(nr); m=len(ring); e=np.r_[0,r,np.linspace(r,L-r,max(2,int(L/step)+1))[1:-1],L-r,L]; per=np.r_[0,np.cumsum(np.linalg.norm(np.diff(ring,axis=0),axis=1))]
    P=[];Nn=[];Uv=[]
    for i,x in enumerate(e):
        g=ring*(1-2*r*(1-np.sqrt(.5))/np.array([w,h])) if i in(0,len(e)-1) else ring; end=(-d if i==0 else d if i==len(e)-1 else 0*d)
        P.append(a+d*x+g[:,:1]*s+g[:,1:]*u); Nn.append(nr[:,:1]*s+nr[:,1:]*u+end*.9); Uv.append(np.c_[np.full(m,x),per])
    F=[[i*m+j,i*m+(j+1)%m,(i+1)*m+(j+1)%m] for i in range(len(e)-1) for j in range(m)]+[[i*m+j,(i+1)*m+(j+1)%m,(i+1)*m+j] for i in range(len(e)-1) for j in range(m)]
    add(np.vstack(P),np.vstack(Nn),np.vstack(Uv),F,k)
    for x,n in((0,-d),(L,d)): q=a+d*x+ring[:,:1]*(1-2*r*.3/w)*s+ring[:,1:]*(1-2*r*.3/h)*u; add(np.vstack([q,q.mean(0)]),np.tile(n,(m+1,1)),np.vstack([ring+.02,[.02,.02]]),[[j,(j+1)%m,m] for j in range(m)],k)
def cloth(f,nu,nv,th=.0022,k=7):
    """f(u,v) 给出中面；做成两面加四边"""
    u,v=np.meshgrid(np.linspace(0,1,nu),np.linspace(0,1,nv),indexing="ij"); P=f(u,v); n=unit(np.cross(np.gradient(P,axis=0),np.gradient(P,axis=1))); lu=np.linalg.norm(np.diff(P,axis=0),axis=2).sum(0).max(); lv=np.linalg.norm(np.diff(P,axis=1),axis=2).sum(1).max(); uv=np.stack([u*lu,v*lv],-1).reshape(-1,2); I=np.arange(nu*nv).reshape(nu,nv); q=np.stack([I[:-1,:-1],I[1:,:-1],I[1:,1:],I[:-1,1:]],-1).reshape(-1,4); F=np.vstack([q[:,[0,1,2]],q[:,[0,2,3]]])
    for s in(1,-1): add((P+n*th*s).reshape(-1,3),(n*s).reshape(-1,3),uv,F.copy(),k)
    for A,B in((P[0],n[0]),(P[-1],n[-1]),(P[:,0],n[:,0]),(P[:,-1],n[:,-1])):
        c=P.reshape(-1,3).mean(0); m=len(A); o=unit(np.cross(np.gradient(A,axis=0),B)); o*=np.sign((o*(A-c)).sum(1,keepdims=True)); add(np.vstack([A+B*th,A-B*th]),np.vstack([o,o]),np.r_[np.c_[np.linspace(0,.4,m),np.zeros(m)],np.c_[np.linspace(0,.4,m),np.full(m,.004)]],[[i,i+1,m+i] for i in range(m-1)]+[[i+1,m+i+1,m+i] for i in range(m-1)],k)
def bolt(c,d,r=.0065,h=.004,n=14):
    c,d=np.array(c,float),np.array(d,float); s=unit(np.cross(d,[.3,.5,.8])); u=np.cross(d,s); t=np.arange(n)*2*np.pi/n; o=np.cos(t)[:,None]*s+np.sin(t)[:,None]*u; P=np.vstack([c+o*r,c+o*r+d*h*.6,c+o*r*.72+d*h,[c+d*h*1.05]]); Nr=np.vstack([o,unit(o+d*.6),unit(o*.35+d),[d]]); F=[]
    for a in range(2): F+=[[a*n+j,a*n+(j+1)%n,(a+1)*n+(j+1)%n] for j in range(n)]+[[a*n+j,(a+1)*n+(j+1)%n,(a+1)*n+j] for j in range(n)]
    F+=[[2*n+j,2*n+(j+1)%n,3*n] for j in range(n)]; add(P,Nr,np.full((len(P),2),.01),F,3)
Y=.236; RT=-.113; XF,XB=.047,-.283
for s in(1,-1):
    bar([XB-.022,s*Y,RT],[XF+.024,s*Y,RT],.020,.024,[0,1,0]); bar([XB-.034,s*.230,FLOOR+.0115],[XF+.034,s*.230,FLOOR+.0115],.024,.023,[0,1,0],r=.005)     # 座框、落地横木
    bar([XF-.018,s*(Y+.0175),RT-.012],[XF-.018,s*(Y+.0175),.004],.015,.022,[0,1,0]); bar([-.326,s*(Y+.0175),RT-.02],[-.326,s*(Y+.0175),.020],.015,.022,[0,1,0])   # 扶手前后立柱
    bar([-.316,s*(Y+.0175),RT-.004],[XB-.01,s*(Y+.0175),RT-.004],.015,.02,[0,1,0])
    bar([-.318,s*.2505,.0095],[XF+.030,s*.2505,.0095],.044,.013,[0,1,0],r=.005)                # 扶手
    for x in(XF,XB): bolt([x,s*(Y+.025),RT],[0,s,0])
for x,e in((XF,1),(XB,-1)):
    for s in(1,-1): o=.0075*s*e; bar([x+o,-s*.222,FLOOR+.020],[x+o,s*.226,RT-.008],.020,.013,[0,0,1])     # 交叉腿，前后错开
    zc=(FLOOR+.020+RT-.008)/2; bolt([x+.014*e,.002,zc],[e,0,0],.0075); bolt([x-.014*e,.002,zc],[-e,0,0],.0075)
seat=lambda u,v:np.stack([XB-.012+u*(XF-XB+.026),(v*2-1)*.238,-.1375+.0365*np.abs(v*2-1)**2.2-.006*np.sin(np.pi*np.clip((u-.62)/.38,0,1)/2)**2],-1)      # 座布，中间被坐得往下坠
cloth(seat,18,26); back=lambda u,v:np.stack([-.3345-.010*(1-np.abs(v*2-1)**2),(v*2-1)*.256,-.078+u*.088],-1); cloth(back,8,26)
for s in(1,-1): cloth(lambda u,v,s=s:np.stack([-.326+.0125*np.sin(np.pi*(v-.5)*1.0)*1.0-.0,s*(Y+.0175)+s*.0125*np.cos(np.pi*(v-.5)),-.078+u*.088],-1),8,9)      # 靠背布包住立柱的那一圈
P,Nr,Uv,Kd,F=np.vstack(V),np.vstack(N),np.vstack(U),np.concatenate(K),np.vstack(T); say("椅子 点",len(P),"面",len(F),P.min(0).round(3),P.max(0).round(3))
# —— 全身加椅子的体素
Vx=.0040; lo=np.array([-.40,-.30,-.53]); hi=np.array([.36,.30,.52]); dim=np.ceil((hi-lo)/Vx).astype(int)
def splat(X,R,g): mid=(X[:,1:]+X[:,:-1])/2; ar=np.linalg.norm(np.diff(X,axis=1),axis=2)*(R[:,1:]+R[:,:-1]); i=((mid-lo)/Vx).astype(int).reshape(-1,3); ok=((i>=0)&(i<dim)).all(1); return np.bincount(np.ravel_multi_index(i[ok].T,dim),ar.ravel()[ok],int(dim.prod())).reshape(dim).astype("f4")/Vx**3*g
def shell(co,tri):
    s=np.zeros(dim,bool); c=co[tri].astype(float); a=np.linalg.norm(np.cross(c[:,1]-c[:,0],c[:,2]-c[:,0]),axis=1)/2; p=rng.choice(len(c),int(a.sum()/Vx**2*14),p=a/a.sum()); q=np.einsum("ijk,ij->ik",c[p],rng.dirichlet((1,1,1),len(p))); i=((q-lo)/Vx).astype(int); i=i[((i>=0)&(i<dim)).all(1)]; s[tuple(i.T)]=True; return s
hl=np.load("h_头发_长发.npz"); fu=np.load("h_皮草_外套.npz"); q=np.load("body_lo.npz"); d=np.load("dec_out_b.npz"); hd=np.load("head.npz")
sh=shell(q["P"],q["F"])|shell(d["co_liner"],d["tri_liner"])|shell(hd["P"],hd["F"][np.isin(hd["fpart"],[0,5])]); ch=shell(P,F); sigma=gaussian_filter(np.where(sh|ch,260.,splat(hl["X"],hl["R"],.42)+splat(fu["X"],fu["R"],.5)),.55).astype("f4"); say("体素",dim)
def thr(Q,d,STEP):
    at=np.cumsum(STEP)-STEP*.5+.004; tau=np.zeros(len(Q),"f4")
    for t,s in zip(at,STEP): tau+=map_coordinates(sigma,((Q+d*t-lo)/Vx-.5).T,order=1,mode="constant")*s
    return np.exp(-tau)
S1=.0045*1.27**np.arange(17); EL=np.radians(26); ring=[[unit(np.array([np.cos(a)*np.cos(EL),np.sin(a)*np.cos(EL),np.sin(EL)])+rng.normal(0,.13,3)) for _ in range(4)] for a in np.arange(8)*np.pi/4]; k=np.arange(24)+.5; sky=[np.array([np.cos(a)*np.sqrt(1-b*b),np.sin(a)*np.sqrt(1-b*b),b]) for a,b in zip(np.pi*(1+5**.5)*k,1-2*k/24*.62)]
with ThreadPoolExecutor(8) as ex: Tm=np.array(list(ex.map(lambda e:thr(P+Nr*.0062,e,S1),[x for r in ring for x in r]+sky)))
vb=Tm[:32].reshape(8,4,-1).mean(1).T; sk=Tm[32:].mean(0); sk*=np.clip((P[:,2]-FLOOR)/.10,.25,1)**.35   # 贴着地面的地方少一半天光
np.savez("chair.npz",P=P,N=Nr,U=Uv,K=Kd,F=F,v=vb,sky=sk); say("椅子遮光",vb.mean().round(3),sk.mean().round(3))
# —— 地面：8 个方位的影子，存在“沿着光往外”的坐标里：along −.45…2.05、across ±.55；接触阴影 ±.9
W,H=160,64; al=(np.arange(W)+.5)/W*2.5-.45; ac=((np.arange(H)+.5)/H*2-1)*.55; E2=np.radians(30); S2=np.full(150,.0125); tiles=[]
def shadow(a):
    h=np.array([np.cos(a),np.sin(a)]); per=np.array([-h[1],h[0]]); A,C=np.meshgrid(al,ac); Q=np.stack([-A*h[0]+C*per[0],-A*h[1]+C*per[1],np.full(A.shape,FLOOR+.001)],-1).reshape(-1,3); L=np.array([h[0]*np.cos(E2),h[1]*np.cos(E2),np.sin(E2)]); r=np.random.default_rng(3); s=0
    for _ in range(26): e=unit(L+r.normal(0,.055,3)); s=s+thr(Q,e,S2)
    return (s/26).reshape(H,W)
with ThreadPoolExecutor(8) as ex: tiles=list(ex.map(shadow,np.arange(8)*np.pi/4))
A2=128; g=((np.arange(A2)+.5)/A2*2-1)*.9; X,Yy=np.meshgrid(g,g); Q=np.stack([X,Yy,np.full(X.shape,FLOOR+.001)],-1).reshape(-1,3); k=np.arange(64)+.5; hemi=[np.array([np.cos(a)*np.sqrt(1-b),np.sin(a)*np.sqrt(1-b),np.sqrt(b)]) for a,b in zip(np.pi*(1+5**.5)*k,1-k/64)]
with ThreadPoolExecutor(8) as ex: ao=np.mean(list(ex.map(lambda e:thr(Q,e,.006*1.16**np.arange(26)),hemi)),0).reshape(A2,A2)
im=np.zeros((8*H,W+A2)); im[:,:W]=np.vstack(tiles); im[:A2,W:]=ao; im=np.round(np.clip(im,0,1)*255).astype("u1"); cv2.imwrite("web/memberd_floor.webp",cv2.merge([im]*3),[cv2.IMWRITE_WEBP_QUALITY,92]); import os; say("地面",im.shape,os.path.getsize("web/memberd_floor.webp")//1024,"KB"); cv2.imwrite("floor.png",im)
