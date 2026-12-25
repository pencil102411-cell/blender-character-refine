import openvdb as vdb,numpy as np
d=np.load("opn.npz"); g=vdb.FloatGrid(6.0); g.copyFromArray(d["f"]); P,T,Q=g.convertToPolygons(isovalue=0.0,adaptivity=0.0); np.savez("mc.npz",P=P*float(d["V"])+d["lo"],T=T,Q=Q); print("mc",P.shape,T.shape,Q.shape)
