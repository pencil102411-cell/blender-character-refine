import numpy as np; from scipy.spatial import cKDTree
W=lambda a:np.asarray(a)[...,[1,2,0]]; r=np.load("hair.npz"); X=W(r["X"]).astype(float); ban=r["ban"].astype(bool); nl=int((~r["ban"].astype(bool)).sum()); g_=np.random.default_rng(1); o=np.r_[g_.permutation(nl),nl+g_.permutation(len(X)-nl)]; X=X[o]; ban=ban[o]; N,K=X.shape[:2]
f=X[:,[2,5,8,11,13]].reshape(N,-1); G=[]
for m,n in ((~ban,172),(ban,20)):   # 最远点抽样；长发、刘海分开
    q=np.where(m)[0]; g=f[q]; c=[int(np.argmin(np.linalg.norm(g-g.mean(0),axis=1)))]; d=np.linalg.norm(g-g[c[0]],axis=1)
    # 去掉个别散毛：先分块取中心
    from scipy.cluster.vq import kmeans2
    cen=kmeans2(g.astype(np.float64),n,minit="++",seed=3,iter=12)[0]; G.append(q[np.unique(cKDTree(g).query(cen)[1])])
gb=np.r_[np.zeros(len(G[0]),bool),np.ones(len(G[1]),bool)]; G=np.concatenate(G); n=len(G); idx=np.zeros((N,3),int); wt=np.zeros((N,3))
for b in (False,True):
    m=np.where(ban==b)[0]; gi=np.where(gb==b)[0]; D,I=cKDTree(f[G[gi]]).query(f[m],k=3); w=1/(D**2+1e-6); idx[m]=gi[I]; wt[m]=w/w.sum(1,keepdims=True)
np.savez("guide.npz",rest=X[G],idx=idx,wt=wt); rest=X[G].astype("f4"); open("web/guide.bin","wb").write(np.r_[np.array([n,K,(~gb).sum()],"f4"),rest.ravel(),np.c_[idx[:,0]+1000*idx[:,1],idx[:,2],wt[:,0],wt[:,1]].astype("f4").ravel()].astype("f4").tobytes()); print(n,"根引导发",N,"根绑定; 到最近引导发中位距离",np.median(np.linalg.norm(f-f[G[idx[:,0]]],axis=1)/5**.5).round(4))
