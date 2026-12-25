import numpy as np,time; from scipy import ndimage as nd
t0=time.time(); d=np.load("sdf.npz"); a=d["a"].astype("f4"); V=float(d["V"]); re=.0050/V
E=nd.distance_transform_edt(a<0).astype("f4"); core=E>re; D=nd.distance_transform_edt(~core).astype("f4")-re; D=np.clip(D,-6,6); D=nd.gaussian_filter(D,1.7); np.savez("opn.npz",f=(D+.0018/V).astype("f4"),lo=d["lo"],V=V); print("opened",(D<0).mean(),round(time.time()-t0,1))
