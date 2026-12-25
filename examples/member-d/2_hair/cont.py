# 下颌轮廓：从脸中心向外每 2° 一条射线。原图按边缘找，模型按深度断层找
import numpy as np; from PIL import Image,ImageDraw; from scipy.ndimage import gaussian_filter as gf, gaussian_filter1d as g1, map_coordinates as mc
C=(500.,690.); AN=np.arange(-24,205,2.)   # 0=她的左(图右) 90=正下
def model(V,F,ok,step=2):
    f=F[ok[F].all(1)]; P=V[f]; G=np.full((500,500),-9.); w=np.array([(i,j,6-i-j) for i in range(7) for j in range(7-i)])/6.
    Q=np.einsum("kc,ncd->nkd",w,P).reshape(-1,3); u=((Q[:,1]/.00015+500)/step).astype(int); v=(((.375-Q[:,2])/.00015+500)/step).astype(int); m=(u>=0)&(u<500)&(v>=0)&(v<500); np.maximum.at(G,(v[m],u[m]),Q[m,0]); return G
def cont_model(G,step=2,jump=.0032):
    out=[]
    for a in np.radians(AN):
        r=np.arange(60,330,1.); u=(C[0]+r*np.cos(a))/step; v=(C[1]+r*np.sin(a))/step; d=mc(G,[v,u],order=0); R0=RORIG(np.degrees(a)); dr=np.clip(d[:-3]-d[3:],0,.03); dr[np.abs(r[:-3]+1.5-R0)>18]=0; mx=dr.max(); j=np.where((dr>jump)&(dr>=.6*mx))[0]; out.append(r[j[-1]]+1. if len(j) else np.nan)
    return np.array(out)

JAW=np.array([(227,560),(234,582),(241,615),(250,640),(260,667),(277,700),(300,732),(317,755),(332,772),(350,789),(375,807),(400,827),(425,846),(450,860),(475,867),(500,869.5),(522,867),(540,861),(555,854),(575,840),(600,820),(625,796),(650,772),(672,752),(700,720),(725,685),(740,657),(750,627),(759,605),(766,560)],float)   # 原图下颌线
COL=np.array([(331,800),(345,832),(375,863),(400,880),(450,896),(500,900),(530,898),(575,888),(600,880),(640,858),(663,835),(669,800)],float)   # 原图领口上沿
def polar(P): d=P-np.array(C); a=np.degrees(np.arctan2(d[:,1],d[:,0])); a=np.where(a<-90,a+360,a); return a,np.hypot(*d.T)
_a,_r=polar(JAW); _s=np.argsort(_a); LO,HI=_a.min(),_a.max(); RO=g1(np.interp(np.arange(-40,221,1.),_a[_s],_r[_s]),2.); RORIG=lambda a:np.interp(a,np.arange(-40,221,1.),RO)+1.
