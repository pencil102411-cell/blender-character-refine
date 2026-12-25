# 头部修补：唇缝受光和法线抹顺、去掉脱离主体的小碎片、耳朵提亮 → headfix.npz（pack0 用它）
import numpy as np; from scipy.spatial import cKDTree; from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
unit=lambda v:v/(np.linalg.norm(v,axis=-1,keepdims=True)+1e-12); h=dict(np.load("head.npz")); H=np.load("headvis.npy").astype(float); P,N=h["P"].astype(float),h["N"].astype(float); part=h["part"]; F,fp=h["F"],h["fpart"]
# 唇缝：受光从旁边没压暗的皮肤取，唇线的深色底色贴图里已经有了
m=(part==0)&(np.abs(P[:,1])<.0185)&(P[:,2]>.3355)&(P[:,2]<.3495)&(P[:,0]>-.1); L=h["lipd"]; q=np.where(m)[0]; s_=np.where(m&(L>.3))[0]; c=np.polyfit(P[s_,1],P[s_,2],6); y0,y1=np.percentile(P[s_,1],[2,98]); dz=P[:,2]-np.polyval(c,np.clip(P[:,1],y0,y1)); tip=np.clip((np.maximum(P[:,1]-y1,y0-P[:,1])+.0015)/.0015,0,1)   # tip：出了嘴角就不管
good=np.where((part==0)&(np.abs(P[:,1])<.024)&(P[:,2]>.331)&(P[:,2]<.354)&(P[:,0]>-.1)&(L<.02)&(np.abs(dz)>.0022)&(N[:,0]>.3))[0]; d,i=cKDTree(P[good][:,1:]).query(P[q][:,1:],k=40); w=np.exp(-(d/.0022)**2)+1e-9; w/=w.sum(1,keepdims=True); a=np.exp(-(dz[q]/.0020)**4)[:,None]; sm=(H[good][i]*w[...,None]).sum(1); H[q]=H[q]*(1-a)+sm*(1-.22*(1-tip[q])*np.exp(-(dz[q]/.0006)**2))[:,None]*a
# 法线：缝边 1.5 毫米内按左右方向大范围平均，上下唇各算各的
for side in(1,-1):
    k=np.where(m&(np.sign(dz+1e-9)==side)&(np.abs(dz)<.0034))[0]; g=np.where(m&(np.sign(dz+1e-9)==side)&(np.abs(dz)<(.0050 if side>0 else .0066))&(np.abs(dz)>(.0009 if side>0 else .0026))&(N[:,0]>.35))[0]
    if len(k) and len(g): A=np.c_[P[:,1],dz*1.6]; d,i=cKDTree(A[g]).query(A[k],k=min(48,len(g))); w=np.exp(-((d-d[:,:1])/.0016)**2); t=unit((N[g][i]*w[...,None]).sum(1)); b=(np.exp(-(dz[k]/(.0014 if side>0 else .0021))**4)*(1-.6*tip[k]))[:,None]; N[k]=unit(N[k]*(1-b)+t*b); h["mn"][:,k]=h["mn"][:,k]*(1-b)+(h["mn"][:,g][:,i]*w[...,None]).sum(2)/w.sum(1)[:,None]*b
print("唇缝点",len(q),len(s_))
# 脱离主体的小碎片
keep=np.ones(len(F),bool); u,inv=np.unique(np.round(P/2e-6).astype("i8"),axis=0,return_inverse=True); inv=inv.ravel()
for p in np.unique(fp):
    f=np.where(fp==p)[0]; k=inv[F[f]]; n,lab=connected_components(coo_matrix((np.ones(2*len(k)),(np.r_[k[:,0],k[:,1]],np.r_[k[:,1],k[:,2]])),shape=(len(u),len(u))),directed=False); cnt=np.bincount(lab[k[:,0]],minlength=n); bad=cnt[lab[k[:,0]]]<max(40,.004*len(f)); keep[f[bad]]=False
    if bad.any(): print("部件",p,"共",len(f),"面，去掉",bad.sum(),"在",P[F[f[bad]]].mean((0,1)).round(3).tolist())
h["F"],h["fpart"]=F[keep],fp[keep]
# 耳朵：v3 比网页亮，受光补回来
for p,g in((3,1.50),(4,1.58)): k=part==p; H[k]=np.clip(H[k]*1.12+.05,0,1); h["tone"][k]=h["tone"][k]*g/1.2
h["N"]=N; h["hv"]=H.astype("f4"); np.savez("headfix.npz",**h)
