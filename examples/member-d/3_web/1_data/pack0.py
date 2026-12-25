import numpy as np,json,cv2,shutil
W=lambda a:np.asarray(a)[...,[1,2,0]]   # 模型坐标 → 网页 x右 y上 z朝前
h=np.load("headfix.npz"); hv=h["hv"]; r=np.load("hair.npz"); out=[]; meta={}; at=0
def put(k,a,t):
    global at; a=np.ascontiguousarray(np.asarray(a).astype(t)); b=a.tobytes(); b+=b"\0"*(-len(b)%16); meta[k]=[at,a.size,t]; out.append(b); at+=len(b)
put("pos",W(h["P"]),"f4"); put("nor",W(h["N"]),"f4"); put("uv",h["UV"],"f4"); put("tone",np.c_[h["tone"],h["fade"]],"f4"); put("lid",np.c_[h["A"],h["L"],h["eid"]+.5*h["lt"],hv[:,8]],"f4"); put("v0",hv[:,:4],"f4"); put("v1",hv[:,4:8],"f4")
fp=h["fpart"]; order=[0,6,5,1,2,3,4]; idx=[]; groups=[]
for p in order: f=h["F"][fp==p]; groups.append([sum(len(x) for x in idx)*3,len(f)*3,p]); idx.append(f)
put("idx",np.vstack(idx),"u4"); meta["groups"]=groups; mo,mn=W(h["mo"]),W(h["mn"]); n=mo.shape[1]; w=1024; rows=-(-n//w); M=len(mo); T=np.zeros((rows*2*M,w,4),"f4")
for i in range(M):
    for j,a in enumerate((mo[i],mn[i])): q=np.zeros((rows*w,4)); q[:n,:3]=a; T[(2*i+j)*rows:(2*i+j+1)*rows]=q.reshape(rows,w,4)
wb=W(h["webs"]); [put(f"web{k}",wb[k]-W(h["ec"])[k],"f4") for k in(0,1)]; meta["web"]=list(wb.shape[1:3]); put("morph",T,"f4"); meta["morph_"]=dict(w=w,rows=rows,names=[str(x) for x in h["names"]]); meta["eyes"]=[dict(c=W(c).tolist(),iris=float(i)) for c,i in zip(h["ec"],h["ir"])]; meta["er"]=float(h["er"])
r=dict(r); X_=r["X"].astype(float)
for _ in range(6):   # 折得太急的游丝拉顺（头顶贴着头皮的那段不动，不然会露头皮）
    d_=np.diff(X_,axis=1); d_/=np.linalg.norm(d_,axis=2,keepdims=True)+1e-9; b_=(d_[:,1:]*d_[:,:-1]).sum(2)<np.cos(np.radians(16)); b_&=X_[:,1:-1,2]<.36; X_[:,1:-1]=np.where(b_[...,None],.5*X_[:,1:-1]+.25*(X_[:,2:]+X_[:,:-2]),X_[:,1:-1])
# 耳坠周围的头发让到珍珠后面，免得穿进珠子
s1_=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
for sg_ in(1,-1): y_,z_=X_[...,1]*sg_,X_[...,2]; w_=s1_(.0105,.0060,np.abs(y_-.0453))*s1_(.305,.322,z_)*s1_(.410,.392,z_)*(X_[...,0]>-.1245)*(X_[...,0]<-.108); X_[...,0]+=w_*(-.1245-X_[...,0])
# 落到肩头又往外撇的几撮：正对主灯会亮成白刺
d_=np.diff(X_,axis=1); d_/=np.linalg.norm(d_,axis=2,keepdims=True)+1e-9; c_=(X_[:,1:]+X_[:,:-1])/2; fl_=((np.abs(np.abs(c_[...,1])-.092)<.016)&(np.abs(c_[...,2]-.325)<.022)&(d_[...,1]*np.sign(c_[...,1])>.38)).any(1); print("肩头外撇",fl_.sum())
r["X"]=X_.astype("f4")
# 半空接出来的短发束（肩后往外翘的那撮）：受光压暗、收细，逆光时不再是一把白刺
t_=r["X"][:,-1]; sh_=np.where(~r["ban"].astype(bool)&(t_[:,0]<-.13)&(t_[:,2]>.17)&(t_[:,2]<.31),np.clip((np.abs(t_[:,1])-.098)/.014,0,1),0.); lo_=~r["ban"].astype(bool)&(r["X"][:,0,2]<.36)&(r["X"][:,0,2]>.30)&(np.abs(r["X"][:,0,1])>.055); print("肩头半空的发丝",lo_.sum()); lo_|=fl_; sh_=np.maximum(sh_,lo_*.85)
print("外翘的发丝",(sh_>.5).sum()); R_=r["R"].copy(); R_*=(1-.45*sh_[:,None]*np.linspace(0,1,R_.shape[1])); r["R"]=R_
X=W(r["X"]); K=X.shape[1]; lo=np.array([-.24,-.02,-.36]); step=8e-6; q=np.round((X-lo)/step).astype("i8"); assert q.min()>=0 and q.max()<65536; 
# 烘的可见度逐根有抖动，和旁边 6 毫米内的发丝取平均，免得一根亮一根暗
import os; from scipy.spatial import cKDTree
if not os.path.exists("vsm.npy") or os.path.getmtime("vsm.npy")<os.path.getmtime("hair.npz"):
    Q=r["X"].reshape(-1,3).astype("f4"); V_=r["vis"].reshape(-1,9).astype("f4"); d,i=cKDTree(Q).query(Q,k=20,workers=8,distance_upper_bound=.0055); w=np.where(i<len(Q),np.exp(-(d/.0032)**2),0)[...,None]; i=np.minimum(i,len(Q)-1); np.save("vsm.npy",((V_[i]*w).sum(1)/w.sum(1)).reshape(r["vis"].shape).astype("f4"))
vs_=np.load("vsm.npy"); vs_*=1-.80*sh_[:,None,None]*np.where(lo_[:,None],1.,np.linspace(0,1,vs_.shape[1])[None,:]**.7)[...,None]; v=np.clip(np.round(np.clip(vs_,0,1)**.5*255),0,255).astype("u4"); nl=int((~r["ban"].astype(bool)).sum()); g_=np.random.default_rng(1); o=np.r_[g_.permutation(nl),nl+g_.permutation(len(X)-nl)]; q,v=q[o].astype("u4"),v[o]
t=np.stack([q[...,0]|q[...,1]<<16,q[...,2]|v[...,8]<<16,v[...,0]|v[...,1]<<8|v[...,2]<<16|v[...,3]<<24,v[...,4]|v[...,5]<<8|v[...,6]<<16|v[...,7]<<24],-1); per=128; rows=-(-len(X)//per); T=np.zeros((rows*per,K,4),"u4"); T[:len(X)]=t; put("pts",T.reshape(rows,per*K,4),"u4"); meta["hair"]=dict(n=len(X),long=nl,K=K,per=per,rows=rows,lo=lo.tolist(),step=step)
put("hcol",np.c_[r["C"][o]*np.where(r["ban"][o].astype(bool),1.42,1.)[:,None],r["S"][o]],"f4"); rr=r["R"].mean(1)*np.where(r["ban"],(3784/r["ban"].sum())**.9,(117344/(~r["ban"]).sum())**.9); put("hrad",np.c_[rr[o],np.maximum(r["dk"][o],.02)*np.where(r["ban"][o].astype(bool),1.12,1.),r["ban"][o],r["len"][o]],"f4")
open("web/d.bin","wb").write(b"".join(out)); json.dump(meta,open("web/d.json","w")); cv2.imwrite("web/atlas.webp",cv2.imread("atlas.png"),[cv2.IMWRITE_WEBP_QUALITY,92]); shutil.copy("sclera.png","web/sclera.png"); print(at//1024,"KB",len(X),"根")
