from lib import *; from splat import *; from scipy.spatial import cKDTree
d=np.load("w.npz"); f=dict(np.load("fb.npz")); v,t,C,N=d["v"],d["t"],d["C"],d["N"]; n=len(v); x,y,z=v.T; vs=f["vs"].astype("f8"); s0=np.load("s0.npz"); hf=np.load("hf.npz"); hair=np.zeros(n,bool); hair[hf["hi"]]=1; A=adj(n,t); P=avg(A)
E=A.tocoo(); el=np.bincount(E.row,np.linalg.norm(v[E.row]-v[E.col],axis=1),n)/np.maximum(np.bincount(E.row,minlength=n),1); el=smooth(P,el,25)
for nm,q in dict(sweater=(np.abs(y)<.02)&(z>.12)&(z<.25)&(x>-.12)&~hair,skirt=(z<-.09)&(z>-.11)&(np.abs(y)>.08)&(x<-.08),sleeve=(np.abs(y)>.14)&(z>0),hem=(np.abs(y)<.08)&(x<-.2)&(z<-.02)&(z>-.06)).items(): q.sum() and print(nm,q.sum(),np.percentile(el[q]*1e4,[5,25,50,75,95]).round(2))
np.save("el.npy",el)
sk=(s0["rgs"]>1.25)&(s0["Ls"]>.33)
c0=(el<9.3e-4)&(smooth(P,f["coat"].astype(float),20)>.05)&~hair&~sk&(z>-.112)&(z<.335)&(x<.0)&(C.mean(1)<.5); c1=smooth(P,c0.astype(float),30)>.5; c1&=~hair&~(smooth(P,sk.astype(float),3)>.6)
i=np.where(c1)[0]; nc,cl=cg.connected_components(A[i][:,i],directed=False); cn=np.bincount(cl); c1[i[cn[cl]<20000]]=0
j=np.where(~c1)[0]; nc,cl=cg.connected_components(A[j][:,j],directed=False); cn=np.bincount(cl); fill=j[(cn[cl]<6000)]; c1[fill[~hair[fill]]]=1; print("coat2",c1.sum(),"filled",len(fill))
np.save("coat2.npy",c1); c=np.tile([.3,.3,.3],(n,1)); c[c1]=[.8,.3,.3]; c[hair]=[.3,.6,.4]; sh=.5+.5*np.clip(N@np.array([.4,.2,.8]),0,1)
sheet([splat(v,c*sh[:,None],a,e,(0,0,tz),s_,800,N,3) for a,e,tz,s_ in((0,0,0,.45),(60,-10,0,.45),(90,-25,0,.45),(-90,0,0,.45),(0,0,.25,.35),(180,0,.1,.6))],"v5.png",3)
