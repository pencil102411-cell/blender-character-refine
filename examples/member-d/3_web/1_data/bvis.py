# 身体哪些点从外面看得见：56 个方向点云深度图，皮草内衬、长发内层算遮挡；看不见的面后面直接去掉
import numpy as np; from scipy.ndimage import grey_erosion
m=np.load("m_成员D_修脸.npz"); co,no,tri=m["co"].astype(float),m["no"],m["tri"]; ln=np.load("m_皮草_内衬.npz")["co"].astype(float); hd=np.load("h_头发_长发.npz")["X"][::3,::2].reshape(-1,3).astype(float)
k=np.arange(64)+.5; z=1-2*k/64; a=np.pi*(1+5**.5)*k; dirs=np.c_[np.cos(a)*np.sqrt(1-z*z),np.sin(a)*np.sqrt(1-z*z),z]; dirs=dirs[dirs[:,2]>-.75]; vis=np.zeros(len(co),int); px=.0016
def dep(P,u,v,d,n,rad):
    i=((P@u+.75)/px).astype(int); j=((P@v+.75)/px).astype(int); D=np.full(n*n,-9.); np.maximum.at(D,i*n+j,P@d); D=D.reshape(n,n); return i*n+j,-grey_erosion(-D,size=rad) if 0 else D
from scipy.ndimage import maximum_filter
for d in dirs:
    u=np.cross(d,[0,0,1.]); u/=np.linalg.norm(u); v=np.cross(d,u); n=940; ix,D=dep(co,u,v,d,n,3); _,L=dep(ln,u,v,d,n,3); D=np.maximum(maximum_filter(D,3),maximum_filter(L,5)); vis+=(co@d>D.ravel()[ix]-.004)&(no@d>.05)
print("方向",len(dirs),"看得见",(vis>0).mean().round(3),(vis>2).mean().round(3)); np.save("bvis.npy",vis)
for z0,z1 in((-.5,-.3),(-.3,-.1),(-.1,.05),(.05,.2),(.2,.3),(.3,.5)): q=(co[:,2]>z0)&(co[:,2]<=z1); print(z0,z1,q.sum(),(vis[q]>1).mean().round(3))
