import numpy as np, scipy.sparse as sp, scipy.sparse.csgraph as cg
def load(p='skin.npz'):
    d=np.load(p);return d['co'].astype('f8'),d['tri'],d['uv'],d['base'].astype('f4')/255
def sample(base,uv):
    h,w=base.shape[:2];x=np.clip((uv[...,0]%1)*w,0,w-1).astype(int);y=np.clip((uv[...,1]%1)*h,0,h-1).astype(int);return base[y,x]
def vcol(n,tri,uv,base):
    c=sample(base,uv).reshape(-1,3);i=tri.reshape(-1);s=np.bincount(i,minlength=n);return np.stack([np.bincount(i,c[:,k],n)/np.maximum(s,1) for k in range(3)],1)
def adj(n,tri):
    e=np.vstack([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]);A=sp.coo_matrix((np.ones(len(e)*2),(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),shape=(n,n)).tocsr();A.data[:]=1;return A
def avg(A):
    d=np.asarray(A.sum(1)).ravel();return sp.diags(1/np.maximum(d,1))@A
def smooth(P,x,k,w=.5):
    for _ in range(k): x=x*(1-w)+(P@x)*w
    return x
def vnorm(co,tri):
    f=np.cross(co[tri[:,1]]-co[tri[:,0]],co[tri[:,2]]-co[tri[:,0]]);n=np.zeros_like(co)
    for k in range(3): 
        for a in range(3): n[:,a]+=np.bincount(tri[:,k],f[:,a],len(co))
    return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)
def ss(a,b,x):
    t=np.clip((x-a)/(b-a),0,1);return t*t*(3-2*t)
