import numpy as np,json,cv2
W=lambda a:np.asarray(a)[...,[1,2,0]]; q=np.load("body_lo.npz"); v=np.load("bodyvis.npz"); U=np.load("body_uv.npz"); T=np.load("bt.npz"); import os; fx=np.load("bfix.npz") if os.path.exists("bfix.npz") else None; d=np.load("dec_out_b.npz"); out=[]; meta={}; at=0
def put(k,a,t):
    global at; a=np.ascontiguousarray(np.asarray(a).astype(t)); b=a.tobytes(); b+=b"\0"*(-len(b)%16); meta[k]=[at,a.size,t]; out.append(b); at+=len(b)
F=q["F"]; gf=q["gf"]; f=F[~gf]; key=np.c_[f.ravel(),np.round(U["uv"].reshape(-1,2)*65535)].astype(np.int64); u,ix,inv=np.unique(key[:,0]*(1<<34)+key[:,1]*(1<<17)+key[:,2],return_index=True,return_inverse=True); src=f.ravel()[ix]; uv=U["uv"].reshape(-1,2)[ix]; idx=inv.reshape(-1,3)
# 贴图坐标落在空白处的细三角（手上会显出黑短线）：整个三角改用一个角的颜色
M_=T["M"]; R_=len(M_); hit=lambda c:M_[np.clip((c[:,1]*R_).astype(int),0,R_-1),np.clip((c[:,0]*R_).astype(int),0,R_-1)]; tu=uv[idx]; bad=~(hit(tu.mean(1))&hit((tu[:,0]+tu[:,1])/2)&hit((tu[:,1]+tu[:,2])/2)&hit((tu[:,2]+tu[:,0])/2))&q["hand"][src][idx].all(1); hm_=q["hand"][src][idx].all(1); wm_=np.load("bfix.npz")["wt"]; ID_=T["ID"]
# 只动又细又小的三角：正常大小的三角照常贴图，不然手背会变成一块块单色
x_=q["P"][src][idx].astype(float); ar_=np.linalg.norm(np.cross(x_[:,1]-x_[:,0],x_[:,2]-x_[:,0]),axis=1)/2; ln_=np.linalg.norm(x_-np.roll(x_,1,1),axis=2).max(1); bad&=hm_&((ar_/ln_**2<.06)|(ln_<.0015))
j_=np.where(bad)[0]; c0=np.array([next((k for k in range(3) if hit(tu[f,k:k+1])[0]),0) for f in j_],int); src=np.r_[src,src[idx[j_]].ravel()]; uv=np.r_[uv,np.repeat(tu[j_,c0],3,0)]; idx=idx.copy(); idx[j_]=len(src)-3*len(j_)+np.arange(3*len(j_)).reshape(-1,3); print("改单色的细三角",len(j_))
def add(P,N,uv,vi,F_,kind):
    global base; pos.append(P); nor.append(N); uvs.append(uv); vis.append(vi); kd.append(np.full(len(P),kind)); tri.append(F_+base); base+=len(P)
pos,nor,uvs,vis,kd,tri,base=[],[],[],[],[],[],0; add(q["P"][src],v["N"][src],uv,v["vb"][src],idx,0); bk=np.load("backfix.npz"); add(d["co_liner"].astype(float),v["LN"],np.zeros((len(v["LN"]),2)),v["vl"],d["tri_liner"][~bk["drop"]],2); add(bk["P"],bk["N"],np.zeros((len(bk["P"]),2)),bk["vl"],bk["F"],2)   # 内衬去掉洞口碎片，补上后背
# 身体网格上的小破洞（指缝、裙边那些几毫米的缺口）补上：每个洞口往中心拉一圈三角，颜色取洞边一点
def patch():
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    Pp=q["P"][src].astype(float); u_,w=np.unique(np.round(Pp/1e-6).astype("i8"),axis=0,return_inverse=True); w=w.ravel(); f_=w[idx]; e=np.r_[f_[:,[0,1]],f_[:,[1,2]],f_[:,[2,0]]]; e0=np.r_[idx[:,[0,1]],idx[:,[1,2]],idx[:,[2,0]]]; _,ix_,c_=np.unique(np.sort(e,1),axis=0,return_index=True,return_counts=True); k=ix_[c_==1]; e,e0=e[k],e0[k]; l=connected_components(coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(len(u_),len(u_))),directed=False)[1][e[:,0]]; o=[[] for _ in range(5)]; n=0; s_=np.argsort(l); cut=np.r_[0,np.where(np.diff(l[s_]))[0]+1,len(l)]; cnt=0
    for a,b in zip(cut[:-1],cut[1:]):
        g=e0[s_[a:b]]; x=Pp[g.ravel()]
        if b-a<3 or b-a>40 or np.ptp(x,0).max()>.009: continue
        m=len(g); cnt+=1; NN=v["N"][src][g.ravel()]; vv=v["vb"][src][g.ravel()]; o[0].append(np.r_[x,x.mean(0)[None]]); o[1].append(np.r_[NN,NN.mean(0)[None]]); o[2].append(np.repeat(uv[g[0,:1]],2*m+1,0)); o[3].append(np.r_[vv,vv.mean(0)[None]]*.6); o[4].append(np.c_[2*np.arange(m)+1,2*np.arange(m),np.full(m,2*m)]+n); n+=2*m+1
    print("补小洞",cnt); return [np.concatenate(z) for z in o]
o_=patch(); add(o_[0],o_[1],o_[2],o_[3],o_[4],0)
# kind 1 现在是黑色内芯（旧发壳垫层早已不放：它不会跟着头发动）
from scipy.spatial import cKDTree
# 衣摆和裙腰之间没封口，侧面能看穿：腰里塞一个黑色内芯
a_=np.linspace(0,2*np.pi,24,endpoint=False); pl=np.stack([np.c_[cx+dx*np.cos(a_),dy*np.sin(a_),np.full(24,z_)] for z_,cx,dx,dy in((-.065,-.136,.086,.092),(-.022,-.138,.083,.092),(-.011,-.142,.082,.092),(.04,-.165,.070,.082),(.07,-.160,.050,.080),(.24,-.152,.030,.066),(.275,-.150,.024,.038),(.300,-.152,.022,.028))]).reshape(-1,3); k_=np.arange(24); k2=(k_+1)%24; pt=np.concatenate([np.r_[np.c_[k_,k2,k2+24],np.c_[k_,k2+24,k_+24]]+24*j for j in range(7)]); add(pl,np.tile(np.c_[np.cos(a_),np.sin(a_),0*a_],(8,1)),np.zeros((len(pl),2)),np.full((len(pl),9),.12),pt,1)
for f_,kk in (("墨镜_镜框",3),("墨镜_镜腿鼻梁",3),("墨镜_鼻托",4),("耳环金扣_左",3),("耳环金扣_右",3),("耳环钩_左",3),("耳环钩_右",3),("耳环链_左",3),("耳环链_右",3),("耳环珍珠_左",4),("耳环珍珠_右",4),("墨镜_镜片",5)):
    m=np.load(f"m_{f_}.npz"); P_=m["co"].astype(float); add(P_,m["no"],np.zeros((len(P_),2)),np.load("smallvis.npz")[f_],m["tri"],kk)
meta["lens"]=int(tri[-1].size)
vi=np.vstack(vis); put("pos",W(np.vstack(pos)),"f4"); put("nor",W(np.vstack(nor)),"f4"); put("uv",np.vstack(uvs),"f4"); put("kind",np.c_[np.concatenate(kd),vi[:,8]],"f4"); put("v0",vi[:,:4],"f4"); put("v1",vi[:,4:8],"f4"); put("idx",np.vstack(tri),"u4"); print("身体点",len(vi),"面",len(np.vstack(tri)))
v=dict(v); sh_=np.random.default_rng(3).permutation(int(bk["keep"].sum())+len(bk["FX"])); [v.__setitem__(k,np.concatenate([v[k][bk["keep"]],bk[k]])[sh_]) for k in("FX","FR","FC","FS","vf")]; X=W(v["FX"]); n,K=X.shape[:2]; lo=X.reshape(-1,3).min(0)-1e-4; step=float(np.ptp(X.reshape(-1,3),0).max()/65500); t=np.round((X-lo)/step).astype("u4"); assert t.max()<65536; a=np.clip(np.round(np.clip(v["vf"],0,1)**.5*255),0,255).astype("u4"); t=np.stack([t[...,0]|t[...,1]<<16,t[...,2]|a[...,8]<<16,a[...,0]|a[...,1]<<8|a[...,2]<<16|a[...,3]<<24,a[...,4]|a[...,5]<<8|a[...,6]<<16|a[...,7]<<24],-1); per=256; rows=-(-n//per); Z=np.zeros((rows*per,K,4),"u4"); Z[:n]=t; put("fpts",Z,"u4"); put("fcol",np.c_[v["FC"],v["FS"]],"f4"); put("frad",np.c_[v["FR"].mean(1)*float(v["ratio"])**.72,np.full(n,.02),np.zeros(n),np.full(n,.03)],"f4"); meta["fur"]=dict(n=n,K=K,per=per,rows=rows,lo=lo.tolist(),step=step)
M=T["M"]; R=len(M); g=lambda x:np.clip(np.where(x<.0031308,x*12.92,1.055*np.clip(x,1e-9,None)**(1/2.4)-.055),0,1)*255; col,rough,N=(fx[k] if fx is not None else T[k] for k in("col","rough","N")); C=np.zeros((R,R,6),"f4"); z0=np.zeros(len(col)); C[M]=np.c_[g(col),np.clip(rough,0,1)*255,(fx["metal"] if fx is not None else z0)*255,(fx["legs"] if fx is not None else z0)*255]; dn=W(N)-W(T["VNx"]); J=np.zeros((R,R,3),"f4")+127.5; J[M]=127.5+np.clip(dn,-1,1)*127.5
def grow(I,n=6):   # 往外扩边，免得缩小时漏黑
    m=M.astype("f4"); I=I.copy(); 
    for _ in range(n): k=np.ones((3,3),"f4"); w=cv2.filter2D(m,-1,k,borderType=cv2.BORDER_CONSTANT); S=cv2.filter2D(I*m[...,None],-1,k,borderType=cv2.BORDER_CONSTANT); e=(m==0)&(w>0); I[e]=S[e]/w[e][:,None]; m[e]=1
    # 再远的空白填最近的颜色：细三角采到空白处也不会变成黑线
    from scipy.ndimage import distance_transform_edt as edt
    e=m==0; ij=edt(e,return_distances=False,return_indices=True); I[e]=I[ij[0][e],ij[1][e]]; return I
C=grow(C); J=grow(J); cv2.imwrite("web/bcol.webp",C[...,:3][...,::-1].round().astype("u1"),[cv2.IMWRITE_WEBP_QUALITY,90]); cv2.imwrite("web/brgh.webp",cv2.resize(C[...,[5,4,3]],(1024,1024),interpolation=cv2.INTER_AREA).round().astype("u1"),[cv2.IMWRITE_WEBP_QUALITY,85]); cv2.imwrite("web/bnrm.webp",J[...,::-1].round().astype("u1"),[cv2.IMWRITE_WEBP_QUALITY,92]); open("web/b.bin","wb").write(b"".join(out)); json.dump(meta,open("web/b.json","w")); print(at//1024,"KB",[(f,os.path.getsize("web/"+f)//1024) for f in("bcol.webp","brgh.webp","bnrm.webp")])
