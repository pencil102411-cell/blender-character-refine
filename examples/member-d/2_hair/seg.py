from lib import *; from splat import *; import time; t0=time.time()
d=np.load("w.npz"); v,C,N,t=d["v"],d["C"],d["N"],d["t"]; n=len(v); L=C.mean(1); rg=C[:,0]/(C[:,1]+1e-4)
A=adj(n,t); P=avg(A); x,y,z=v.T; Ls=smooth(P,L,6); rgs=smooth(P,rg,6)
rough=np.sqrt(((N-smooth(P,N,10))**2).sum(1)); rough=smooth(P,rough,40)
h=(z>-.03)&(x<-.03)&((Ls>.27)&(rgs<1.22)); h&=~((z<.06)&(x>-.10)&(z<.02)); h=smooth(P,h.astype(float),12)>.5
nc,cl=cg.connected_components(A[np.where(h)[0]][:,np.where(h)[0]],directed=False); cn=np.bincount(cl); hi=np.where(h)[0]; big=np.argsort(-cn)[:12]; print("hair comps",[(int(cn[b]),v[hi[cl==b]].mean(0).round(3).tolist()) for b in big])
hair=np.zeros(n,bool); hair[hi[cn[cl]>400]]=1; hair&=~((np.linalg.norm(v-np.array([0,-0,0]),axis=1)<0))
skin=(rgs>1.25)&(Ls>.35)
coat=(~hair)&(~skin)&(Ls<.30)&(z>-.115)&(z<.33)&(x<.0)
np.savez("s0.npz",hair=hair,skin=skin,coat=coat,rough=rough,Ls=Ls,rgs=rgs); print("hair",hair.sum(),"coat",coat.sum(),time.time()-t0)
print("rough pct sweater/coat",np.percentile(rough[coat&(np.abs(y)<.02)&(x>-.11)&(z>.05)],[5,50,95]).round(3),np.percentile(rough[coat&(np.abs(y)>.12)],[5,50,95]).round(3),"skirt",np.percentile(rough[(z<-.08)&(z>-.11)&(x<-.1)&(np.abs(y)<.08)],[5,50,95]).round(3))
col=np.zeros((n,3))+.3; col[hair]=[.2,.8,.3]; col[skin]=[.9,.6,.5]; col[coat]=np.stack([np.clip(rough[coat]*4,0,1)]*3,1)*[1,.4,.4]; 
sh=.55+.45*np.clip(N@np.array([.4,.2,.8]),0,1); sheet([splat(v,col*sh[:,None],a,0,(0,0,.18),.72,700,N,2) for a in(0,90,180,-90)],"v2.png")
for yy in(0,.02,-.02,.035):
    q=(np.abs(y-yy)<.0012)&(z>.37)&(x>-.12); print("y",yy); 
    for z0 in np.arange(.375,.485,.008): r=q&(np.abs(z-z0)<.0015); s=np.where(r)[0]; print(" z%.3f"%z0,"xmax %.4f"%(x[s].max() if len(s) else 0),"hair" if len(s) and hair[s[x[s].argmax()]] else "skin/other",end=";")
    print()
