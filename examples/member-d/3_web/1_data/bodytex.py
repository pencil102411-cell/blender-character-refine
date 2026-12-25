# 新贴图每个像素 → 三维位置 → 高模最近的面 → 从 v3 烘好的图里取色 → bt.npz（线性颜色、粗糙度、金属度、法线、位置、面号）
import numpy as np,cv2,time; from scipy.spatial import cKDTree; from concurrent.futures import ThreadPoolExecutor
t0=time.time(); R=2048; q=np.load("body_lo.npz"); P,F=q["P"],q["F"][~q["gf"]]; U=np.load("body_uv.npz"); uv=U["uv"].astype(float)*R-.5; n=len(F)
fc=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]); VN=np.zeros_like(P); [np.add.at(VN,F[:,c],fc) for c in range(3)]; VN/=np.linalg.norm(VN,axis=1,keepdims=True)+1e-15
ID=np.full((R,R),-1,"i4"); BC=np.zeros((R,R,2),"f4")
def rast(grow):
    for f in range(n):
        t=uv[f]; lo=np.floor(t.min(0)-grow).astype(int).clip(0,R-1); hi=np.ceil(t.max(0)+grow).astype(int).clip(0,R-1); x,y=np.meshgrid(np.arange(lo[0],hi[0]+1),np.arange(lo[1],hi[1]+1)); d=(t[1,0]-t[0,0])*(t[2,1]-t[0,1])-(t[2,0]-t[0,0])*(t[1,1]-t[0,1])
        if abs(d)<1e-9: continue
        b=((x-t[0,0])*(t[2,1]-t[0,1])-(t[2,0]-t[0,0])*(y-t[0,1]))/d; c=((t[1,0]-t[0,0])*(y-t[0,1])-(x-t[0,0])*(t[1,1]-t[0,1]))/d; e=1e-4 if not grow else 0; k=(b>=-e)&(c>=-e)&(b+c<=1+e)
        s=ID[lo[1]:hi[1]+1,lo[0]:hi[0]+1]; k&=s<0; s[k]=f; BC[lo[1]:hi[1]+1,lo[0]:hi[0]+1][k]=np.stack([b,c],-1)[k]
rast(0); M=ID>=0; print("覆盖",M.mean().round(3),round(time.time()-t0,1))
f=ID[M]; b=BC[M].astype(float); w=np.c_[1-b.sum(1),b]; X=np.einsum("ij,ijk->ik",w,P[F[f]]); VNx=np.einsum("ij,ijk->ik",w,VN[F[f]]); VNx/=np.linalg.norm(VNx,axis=1,keepdims=True)
m=np.load("m_成员D_修脸.npz"); co=m["co"].astype(float); tri=m["tri"]; huv=m["uv_UVMap"]; k=(co[tri][:,:,2].max(1)<.303)&(np.load("bvis.npy")[tri].max(1)>0); tri,huv=tri[k],huv[k]; T=co[tri]; hn=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); hn/=np.linalg.norm(hn,axis=1,keepdims=True)+1e-15; tree=cKDTree(T.mean(1)); print("高模面",len(tri),round(time.time()-t0,1))
def near(i):
    x,nn=X[i],VNx[i]; c=tree.query(x,k=10)[1]; A,B,C=T[c][:,:,0],T[c][:,:,1],T[c][:,:,2]; e0,e1,e2=B-A,C-A,x[:,None]-A; d00=(e0*e0).sum(2); d01=(e0*e1).sum(2); d11=(e1*e1).sum(2); d20=(e2*e0).sum(2); d21=(e2*e1).sum(2); de=d00*d11-d01*d01+1e-30; v=(d11*d20-d01*d21)/de; u=(d00*d21-d01*d20)/de
    v=np.clip(v,0,1); u=np.clip(u,0,1); s=np.maximum(u+v,1); v/=s; u/=s; H=A+e0*v[...,None]+e1*u[...,None]; D=np.linalg.norm(H-x[:,None],axis=2)+.004*np.clip(.5-(hn[c]*nn[:,None]).sum(2),0,1.5); j=D.argmin(1); r=np.arange(len(x)); cj=c[r,j]; return cj,np.stack([1-u[r,j]-v[r,j],v[r,j],u[r,j]],1),D[r,j]
with ThreadPoolExecutor(8) as ex: o=list(ex.map(near,np.array_split(np.arange(len(X)),64)))
cj=np.concatenate([x[0] for x in o]); bw=np.concatenate([x[1] for x in o]); D=np.concatenate([x[2] for x in o]); tuv=np.einsum("ij,ijk->ik",bw,huv[cj]); print("距离 中位 %.2f 九九分位 %.2f 毫米"%tuple(np.percentile(D,[50,99])*1330),round(time.time()-t0,1))
S=4096; mx=(tuv[:,0]*S-.5).astype("f4").reshape(-1,1); my=(tuv[:,1]*S-.5).astype("f4").reshape(-1,1); out={}
def samp(a): N=len(mx); r=int(np.ceil(N/30000)); z=lambda v:np.pad(v[:,0],(0,r*30000-N)).reshape(r,30000); return np.concatenate([cv2.remap(a,z(mx)[i:i+1000],z(my)[i:i+1000],cv2.INTER_LINEAR) for i in range(0,r,1000)]).reshape(-1,3)[:N]
for k_ in("col","orm","nor"): out[k_]=samp(np.load(f"bk_{k_}.npy").astype("f4"))
nr=out["nor"]*2-1; nr/=np.linalg.norm(nr,axis=1,keepdims=True)+1e-9; np.savez("bt.npz",M=M,ID=ID,col=out["col"].astype("f4"),rough=out["orm"][:,1],metal=out["orm"][:,2],N=nr.astype("f4"),VNx=VNx.astype("f4"),X=X.astype("f4"),D=D.astype("f4"),VN=VN.astype("f4")); print("法线夹角中位",np.degrees(np.arccos(np.clip((nr*VNx).sum(1),-1,1))).mean().round(1),round(time.time()-t0,1))
g=lambda x:np.clip(np.where(x<.0031308,x*12.92,1.055*np.clip(x,1e-9,None)**(1/2.4)-.055),0,1)*255
I=np.zeros((R,R,3),"f4"); I[M]=g(out["col"]); J=np.zeros((R,R,3),"f4"); J[M]=(nr*.5+.5)*255; cv2.imwrite("k.png",cv2.resize(np.hstack([I,J])[...,::-1],(2000,1000),interpolation=cv2.INTER_AREA))
