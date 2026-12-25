import sys,numpy as np
from scipy.sparse import coo_matrix,diags,identity
from scipy.sparse.linalg import splu
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import maximum_filter,gaussian_filter,map_coordinates
from PIL import Image,ImageDraw
s=sys.argv[1]; z=np.load(s+"/out/g.npz"); v,f=z["v"].astype(np.float64),z["f"]
_,first,inv=np.unique(np.round(v*1e5).astype(np.int32),axis=0,return_index=True,return_inverse=True); inv=inv.ravel()
P=v[first].copy(); F=inv[f]
def fr(p): return np.stack([800+p[:,1]/.15*1600, 800-(p[:,2]-.375)/.15*1600],1)
def poly(pts,xy,blur=0):
    im=Image.new("L",(1600,1600),0); ImageDraw.Draw(im).polygon([tuple(q) for q in pts],fill=255); a=np.asarray(im,np.float32)/255
    if blur: a=gaussian_filter(a,blur)
    return map_coordinates(a,[xy[:,1],xy[:,0]],order=1,cval=0)
# 限定在头部前方
head=np.where((P[:,2]>.28)&(P[:,0]>-.15)&(abs(P[:,1])<.075))[0]; X=fr(P[head])
print("head verts",len(head),"x range",P[head,0].min(),P[head,0].max())
E=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]); 
isH=np.zeros(len(P),bool); isH[head]=1; E=E[isH[E].any(1)]
A=coo_matrix((np.ones(len(E),np.float32),(E[:,0],E[:,1])),shape=(len(P),)*2).tocsr(); A=((A+A.T)>0).astype(np.float64)
def fill(region,name):
    q=np.zeros(len(P),bool); q[region]=1; i=np.where(q)[0]; L=(diags(np.asarray(A[i].sum(1)).ravel())-A[i][:,i]).tocsc(); B=A[i][:,~q]@P[~q]
    d=P[i].copy(); P[i]=splu(L+1e-9*identity(len(i))).solve(B); print(name,len(i),"max move",np.abs(P[i]-d).max().round(4))
fx=P[head,0]
def reg(pts,dmin): return head[(poly(pts,X)>.5)&(fx>dmin)]
# 眼部附近脸面深度
for nm,(a,b) in {"Reye":(555,700),"Leye":(1030,700),"nose":(798,960),"mouth":(798,1150),"Rlash":(420,662),"Llash":(1180,662),"Rtemple":(400,800)}.items():
    q=(abs(X[:,0]-a)<6)&(abs(X[:,1]-b)<6); print(nm,np.sort(np.round(fx[q],4))[::-1][:3],np.sort(np.round(fx[q],4))[:3])
if len(sys.argv)>2:
    fill(reg([(375,640),(480,636),(560,634),(640,668),(668,705),(660,716),(628,694),(590,676),(550,674),(500,676),(478,690),(375,684)],-.105),"lashR")
    fill(reg([(1215,640),(1110,634),(1035,634),(960,664),(905,708),(912,724),(960,700),(990,680),(1030,674),(1090,676),(1118,692),(1215,684)],-.105),"lashL")
    fill(reg([(760,1004),(836,1004),(836,1044),(760,1044)],-.105),"septum")
    B2A=np.array([[660,722,658,730],[554,690,554,690],[555,728,555,726],[550,664,550,650],[480,712,462,705],[400,662,392,655],
     [915,725,905,718],[1030,722,1008,712],[1035,664,1010,645],[1200,662,1175,650],[1110,715,1095,700],
     [697,985,687,965],[908,985,890,955],[798,1012,790,1012],[798,960,795,945],
     [630,1162,638,1152],[962,1160,938,1145],[752,1106,745,1097],[848,1108,822,1097],[798,1113,786,1105],[798,1157,787,1148],[797,1240,790,1235],
     [797,1415,790,1393],[345,900,370,900],[1250,900,1228,900],[366,1000,403,1000],[1230,1000,1195,1000],[405,1100,443,1100],[1190,1100,1150,1100],
     [485,1200,505,1200],[1115,1200,1085,1200],[590,1300,605,1296],[1000,1300,960,1296]],float)
    ring=[(x,y) for x in range(100,1501,200) for y in (350,1600)]+[(x,y) for x in (100,1500) for y in range(350,1601,200)]+[(250,800),(1350,800),(230,1050),(1370,1050),(800,520),(550,500),(1050,500)]
    src=np.concatenate([B2A[:,:2],np.array(ring,float)]); dst=np.concatenate([B2A[:,2:],np.array(ring,float)])
    X=fr(P[head]); r=RBFInterpolator(src/1600,(dst-src)/1600,kernel="thin_plate_spline",smoothing=1e-5,neighbors=None)
    d=np.concatenate([r(c/1600) for c in np.array_split(X,40)])*1600
    t=np.clip((P[head,0]+.135)/.03,0,1); t=t*t*(3-2*t); t*=(X[:,0]>100)*(X[:,0]<1500)*(X[:,1]>350)*(X[:,1]<1600); d*=t[:,None]
    print("warp px median/max",np.median(np.hypot(*d.T)).round(1),np.hypot(*d.T).max().round(1))
    P[head,1]+=d[:,0]/1600*.15; P[head,2]-=d[:,1]/1600*.15
    # 法线
    n=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]); N=np.zeros_like(P)
    for k in range(3):
        for c in range(3): N[:,c]+=np.bincount(F[:,k],n[:,c],len(P))
    N/=np.linalg.norm(N,axis=1,keepdims=True)+1e-20
    # 正面可见性
    X=fr(P[head]); g=np.full((400,400),-9.); ij=np.clip((X/4).astype(int),0,399); np.maximum.at(g,(ij[:,1],ij[:,0]),P[head,0]); g=maximum_filter(g,3)
    vis=1/(1+np.exp((g[ij[:,1],ij[:,0]]-P[head,0]-.0045)/.0006))
    ss=lambda a,b,t:(lambda u:u*u*(3-2*u))(np.clip((t-a)/(b-a),0,1))
    nx=N[head,0]
    face=[(372,560),(1215,560),(1222,900),(1185,1000),(1140,1100),(1070,1205),(945,1300),(870,1360),(790,1384),(705,1360),(615,1300),(515,1205),(455,1100),(412,1000),(380,900),(365,760)]
    wf=np.zeros(len(P)); wm=np.zeros(len(P))
    wf[head]=poly(face,X,9)*vis*ss(.38,.72,nx); eye=np.maximum(poly([(384,596),(672,596),(690,742),(430,772),(384,725)],X,8),poly([(912,742),(930,592),(1206,592),(1206,722),(1150,772)],X,8)); wf[head]=np.maximum(wf[head],eye*vis*ss(-.05,.12,nx)); wm[head]=poly(face,X,14)*ss(-.02,.02,P[head,0]+.115)
    hair=[(140,330),(1460,330),(1480,760),(1230,760),(1200,620),(1000,640),(600,640),(400,620),(360,760),(120,760)]
    wh=np.zeros(len(P)); wh[head]=poly(hair,X,30)*ss(380,620,X[:,1])*vis*ss(.3,.7,nx)
    np.savez(s+"/out/fix.npz",v=P[inv].astype(np.float32),n=N[inv].astype(np.float32),wf=wf[inv].astype(np.float32),wm=wm[inv].astype(np.float32),wh=wh[inv].astype(np.float32)); print("saved")
