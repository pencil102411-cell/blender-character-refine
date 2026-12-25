# 量化打包：d.bin/b.bin/guide.bin → memberd-base.bin（影厅）、memberd-full.bin（特写补充）。每个分量单独一段，存和上一个的差，16 位高低字节分开（同导演羊）
import numpy as np,json,io,struct,gzip,zlib,cv2,os,sys; VER=2; OUT=sys.argv[1] if len(sys.argv)>1 else "web"
def rd(n):
    m=json.load(open(f"web/{n}.json")); b=open(f"web/{n}.bin","rb").read(); return m,lambda k,w:np.frombuffer(b,m[k][2],m[k][1],m[k][0]).reshape(-1,w)
D,A=rd("d"); B_,B=rd("b"); G=np.fromfile("web/guide.bin","f4")
class Bin:
    def __init__(s): s.b=io.BytesIO(); s.n={}
    def put(s,a,wide=False,tag=None):
        a=np.asarray(a).reshape(len(a),-1).astype("i8"); at=s.b.tell(); bits=16 if wide else 8
        for c in a.T:
            d=np.diff(c,prepend=0)&((1<<bits)-1)
            if wide: s.b.write((d>>8).astype("u1").tobytes())
            s.b.write((d&255).astype("u1").tobytes())
        s.n[tag]=s.n.get(tag,0)+len(gzip.compress(s.b.getvalue()[at:],6)); return [at,len(a),a.shape[1],bits]
    def save(s,name,meta):
        h=json.dumps(meta,separators=(",",":")).encode(); h+=b" "*(-len(h)%4); body_=s.b.getvalue(); raw=b"MEMD"+struct.pack("<III",VER,len(h),16+len(h)+len(body_))+h+body_; open(f"{OUT}/{name}","wb").write(raw); print(name,len(raw)//1024,"KB，gzip 后",len(gzip.compress(raw,9))//1024,"KB",{k:v//1024 for k,v in s.n.items()}); return zlib.crc32(raw)
base,full=Bin(),Bin()
def morton(p,c=.004):
    q=((p-p.min(0))/c).astype("i8"); o=np.zeros(len(p),"i8")
    for b in range(10):
        for a in range(3): o|=((q[:,a]>>b)&1)<<(3*b+a)
    return o
q8=lambda x,g=1.:np.round(np.clip(x,0,1)**g*255).astype("i8"); vis=lambda x:np.round(np.clip(x,0,1)**.5*63).astype("i8")*4
def order(I,P,segs):   # 三角形按位置排，点按出现先后重编号
    J=[]
    for a,n in segs:
        if not n: continue
        f=I[a//3:(a+n)//3]; J.append(f[np.argsort(morton(P[f].mean(1)),kind="stable")])
    J=np.vstack(J); u,first=np.unique(J,return_index=True); o=u[np.argsort(first)]; inv=np.full(len(P),-1); inv[o]=np.arange(len(o)); return inv[J],o,inv
SM,SB,SH=1e-5,2e-5,4e-5
# —— 头
P=A("pos",3); I=A("idx",3).astype("i8"); idx,o,inv=order(I,P,[g[:2] for g in D["groups"]]); lo=P.min(0)-1e-4; pos=np.round((P[o]-lo)/SM).astype("i8"); assert pos.max()<65536; T=A("tone",4)[o]; tl,th=T.min(0),T.max(0); L=A("lid",4)[o]; ll,lh=L.min(0),L.max(0); N=A("nor",3)[o]
w=D["morph_"]; M=A("morph",4).reshape(12,w["rows"]*w["w"],4)[:,:len(P),:3][:,o]; nz=np.where((np.abs(M).max(2)>1e-6).any(0))[0]; mp=np.round(M[0::2][:,nz]/2e-6).astype("i8"); mn=np.round(M[1::2][:,nz]*1000).astype("i8"); assert np.abs(mp).max()<32768; mv=np.concatenate([mp,mn],0).transpose(1,0,2).reshape(len(nz),-1)
head=dict(lo=lo.tolist(),step=SM,pos=base.put(pos,1,"头"),idx=base.put(idx,1,"头"),nor=base.put(np.round(N*1000),1,"头"),uv=base.put(np.round(A("uv",2)[o]*65535),1,"头"),tone=base.put(np.round((T-tl)/(th-tl+1e-9)*255),0,"头"),toneR=[tl.tolist(),(th-tl).tolist()],lid=base.put(np.round((L-ll)/(lh-ll+1e-9)*65535),1,"头"),lidR=[ll.tolist(),(lh-ll).tolist()],v0=base.put(vis(A("v0",4)[o]),0,"头"),v1=base.put(vis(A("v1",4)[o]),0,"头"),groups=D["groups"],eyes=D["eyes"],er=D["er"],web=D["web"],webs=[base.put(np.round((A(f"web{k}",3)+.05)/SM/.2),1,"头") for k in(0,1)],names=w["names"])
# —— 身体：影厅用低面版，特写换高面版
from scipy.spatial import cKDTree
def mesh(w,P,I,nl,Nr,Uv,Kd,Sk,V0,V1):
    ni=I.size; idx,o,inv=order(I,P,[(0,ni-nl),(ni-nl,nl)]); lo=P.min(0)-1e-4; pos=np.round((P[o]-lo)/SB).astype("i8"); assert pos.max()<65536 and len(o)<65536
    return dict(lo=lo.tolist(),step=SB,lens=int(nl),pos=w.put(pos,1,"身体"),idx=w.put(idx,1,"身体"),nor=w.put(np.round(Nr[o]*127),0,"身体"),uv=w.put(np.round(np.clip(Uv[o],0,1)*65535),1,"身体"),kind=w.put(Kd[o],0,"身体"),sky=w.put(vis(Sk[o]),0,"身体"),v0=w.put(vis(V0[o]),0,"身体"),v1=w.put(vis(V1[o]),0,"身体"))
Pf,Nf,Kf=B("pos",3),B("nor",3),B("kind",2); bodyF=mesh(full,Pf,B("idx",3).astype("i8"),B_["lens"],Nf,B("uv",2),Kf[:,:1],Kf[:,1:],B("v0",4),B("v1",4))
z=np.load("lod_out.npz"); a_=[[] for _ in range(8)]; at=0
for k in range(6):
    if f"P{k}" not in z: continue
    P,F,U=z[f"P{k}"],z[f"F{k}"],z[f"U{k}"]; key=np.c_[F.ravel(),np.round(U*8191)].astype("i8"); u,ix,iv=np.unique(key,axis=0,return_index=True,return_inverse=True); v=F.ravel()[ix]; p=P[v]; m=np.where(np.round(Kf[:,0])==k)[0]; j=m[cKDTree(Pf[m]).query(p)[1]]
    for l,x in zip(a_,(p,iv.reshape(-1,3)+at,Nf[j],U[ix],np.full((len(p),1),k),Kf[j,1:],B("v0",4)[j],B("v1",4)[j])): l.append(x)
    at+=len(p); nl=F.size
P,I,Nr,Uv,Kd,Sk,V0,V1=[np.concatenate(x) for x in a_]; body=mesh(base,P,I.astype("i8"),nl,Nr,Uv,Kd,Sk,V0,V1); print("低面身体 点",len(P),"面",len(I))
# —— 导演椅（chair.py），坐标换成网页的
z=np.load("chair.npz"); w3=lambda x:x[:,[1,2,0]]; chair=mesh(base,w3(z["P"]),z["F"].astype("i8"),0,w3(z["N"]),z["U"],z["K"][:,None],z["sky"][:,None],z["v"][:,:4],z["v"][:,4:])
# —— 毛：按档分开，档内按发根位置排
def pts(t,lo,st): x=np.stack([t[...,0]&65535,t[...,0]>>16,t[...,1]&65535],-1).astype(float)*st+lo; b=lambda v:np.stack([(v>>s)&255 for s in(0,8,16,24)],-1); return x,np.concatenate([b(t[...,2]),b(t[...,3]),((t[...,1]>>16)&255)[...,None]],-1).astype(float)/255
def coat(X,V,C,R,Bd,tiers,keys,nb,tag):
    n,K=X.shape[:2]; e=np.round(np.array(tiers)*n).astype(int); s=np.r_[0,e]; o=np.concatenate([a+np.argsort(morton(X[a:b,0],.006),kind="stable") for a,b in zip(s,e)]); X,V,C,R=X[o],V[o],C[o],R[o]; lo=X.reshape(-1,3).min(0)-1e-4; q=np.round((X-lo)/SH).astype("i8"); assert q.max()<65536
    d1=np.diff(q,axis=1); d2=np.concatenate([d1[:,:1],np.diff(d1,axis=1)],1); rr=R[:,0].max(),R[:,1].max(); cm=C[:,:3].max(0); part=[]
    for w,(a,b) in((base,(0,e[nb-1])),(full,(e[nb-1],n))):
        if b<=a: continue
        m=dict(root=w.put(q[a:b,0],1,tag+"位置"),bend=w.put(d2[a:b].reshape(b-a,-1),1,tag+"位置"),vis=w.put(np.round(V[a:b][:,keys]*63).reshape(b-a,-1)*4,0,tag+"受光"),col=w.put(np.c_[np.round(C[a:b,:3]/cm*255),np.round(C[a:b,3:4]*255)],0,tag+"颜色"),rad=w.put(np.round(R[a:b,:2]/np.array(rr)*255),0,tag+"颜色"))
        if Bd is not None: z=Bd[o][a:b]; j=np.round(z[:,0]).astype(int); m["bind"]=w.put(np.c_[j%1000,j//1000,np.round(z[:,1]),np.round(z[:,2:]*255)],0,tag+"绑定")
        part.append(m)
    return dict(n=n,K=K,lo=lo.tolist(),step=SH,tiers=e.tolist(),keys=keys,cm=cm.tolist(),rm=[float(x) for x in rr],base=part[0]),(part[1] if len(part)>1 else None)
h=D["hair"]; t=A("pts",4).reshape(-1,h["K"],4)[:h["n"]]; X,V=pts(t,np.array(h["lo"]),h["step"]); C,R=A("hcol",4),A("hrad",4); gn,gk=int(G[0]),int(G[1]); gr=G[3:3+gn*gk*3].reshape(-1,3); Bd=G[3+gn*gk*3:].reshape(-1,4); n1=h["long"]; KH=[0,2,5,9,13]
long,lf=coat(X[:n1],V[:n1],C[:n1],R[:n1],Bd[:n1],[.12,.25,.5,1],KH,1,"长发"); bang,bf=coat(X[n1:],V[n1:],C[n1:],R[n1:],Bd[n1:],[.5,1],KH,1,"刘海")
f=B_["fur"]; t=B("fpts",4).reshape(-1,f["K"],4)[:f["n"]]; X,V=pts(t,np.array(f["lo"]),f["step"]); fur,ff=coat(X,V,B("fcol",4),B("frad",4),None,[.17,.35,.65,1],[0,4],1,"皮草")
gl=gr.min(0)-1e-4; guide=dict(n=gn,k=gk,extra=float(G[2]),lo=gl.tolist(),step=2e-5,rest=base.put(np.round((gr-gl)/2e-5),1,"绑定"))
# 解码后毛发点写进整数贴图的起点和步长：按实际范围算，写进文件头，模型改了也不会越界
hx=pts(A("pts",4).reshape(-1,h["K"],4)[:h["n"]],np.array(h["lo"]),h["step"])[0].reshape(-1,3); hl=hx.min(0)-1e-3; gpu=dict(lo=hl.tolist(),step=float((hx.max(0)-hl+1e-3).max()/65500),fur=float((np.ptp(X.reshape(-1,3),0).max()+1e-3)/65500))
bid=base.save("memberd-base.bin",dict(gpu=gpu,head=head,body=body,chair=chair,long=long,bang=bang,fur=fur,guide=guide)); full.save("memberd-full.bin",dict(pair=bid,body=bodyF,morph=[full.put(nz,1,"表情"),full.put(mv,1,"表情")],long=lf,bang=bf,fur=ff))
for a,b,q in(("atlas","face",88),("bcol","col",84),("bnrm","nrm",88),("brgh","rgh",80)):
    im=cv2.imread(f"web/{a}.webp"); cv2.imwrite(f"{OUT}/memberd_{b}_s.webp",cv2.resize(im,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA),[cv2.IMWRITE_WEBP_QUALITY,q])
print("小贴图",{b:os.path.getsize(f"{OUT}/memberd_{b}_s.webp")//1024 for b in("face","col","nrm","rgh")})
