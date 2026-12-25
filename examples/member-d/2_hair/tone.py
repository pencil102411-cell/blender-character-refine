# 脸部整体明暗/肤色：原图 ÷ 模型 的低频比值 → tone.npz（只含大面积过渡，不搬细节）
import numpy as np,sys; from PIL import Image,ImageDraw; from scipy.ndimage import gaussian_filter as gf
lin=lambda p:(lambda a:np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4))(np.asarray(Image.open(p).convert("RGB"),float)/255)
O,M=lin("orig_fp.png"),lin(sys.argv[1]); prev=np.load("tone.npz")["R"] if len(sys.argv)>2 else 1.
def pm(P,s): i=Image.new("L",(1000,1000)); ImageDraw.Draw(i).polygon([tuple(p) for p in P],fill=255); return gf(np.asarray(i,float)/255,s)
face=[(252,470),(330,468),(410,440),(450,395),(550,395),(590,440),(670,468),(745,470),(752,560),(738,630),(718,680),(690,718),(650,762),(612,800),(570,832),(530,852),(500,857),(470,854),(435,842),(400,816),(365,788),(335,758),(306,722),(282,684),(260,640),(245,580)]
import cont as K_; jf=np.load('jawfit.npz'); g_=~np.isnan(jf['rm']); RJ=lambda a:np.interp(a,jf['an'][g_],jf['rm'][g_]); yy,xx=np.mgrid[0:1000,0:1000]; an_=np.degrees(np.arctan2(yy-K_.C[1],xx-K_.C[0])); an_=np.where(an_<-90,an_+360,an_); rh_=np.hypot(yy-K_.C[1],xx-K_.C[0]); JR=np.maximum(RJ(an_),K_.RORIG(an_)); colv=np.interp(xx,K_.COL[:,0],K_.COL[:,1]); NK=(rh_>JR+1.5)&(yy<colv-4)&(xx>335)&(xx<664)&(yy>772); FJ=(rh_<np.minimum(RJ(an_),K_.RORIG(an_))-1.5)|(yy<600)
w=((pm(face,0)>.5)&FJ).astype(float); 
for P in([(395,722),(450,678),(500,688),(550,678),(592,716),(550,765),(500,775),(450,768)],[(440,610),(560,610),(550,645),(450,648)]): w*=1-np.clip(pm(P,3),0,1)   # 唇和鼻孔不算进去
def ratio(w,s): W=gf(w,s)+1e-5; return np.stack([(gf(O[...,k]*w,s)/W+.004)/(gf(M[...,k]*w,s)/W+.004) for k in range(3)],-1),W
r1,W1=ratio(w,10); r2,W2=ratio(w,60); a=np.clip(W1*3,0,1)[...,None]; R=r1*a+r2*(1-a)
Yo,Ym=O@[.21,.72,.07],M@[.21,.72,.07]; wn=(NK&(Ym>.06)&(Yo>.02)).astype(float); print('neck px',int(wn.sum())); rn1,Wn=ratio(wn,9); rn2,_=ratio(wn,45); an=np.clip(Wn*4,0,1)[...,None]; rn=rn1*an+rn2*(1-an); print("face ratio",np.percentile(R[w>.5],[3,50,97],axis=0).round(2).tolist(),"neck",np.percentile(rn[wn>.5],[3,50,97],axis=0).round(2).tolist())
for P in([(262,420),(330,392),(405,430),(405,462),(340,474),(272,452)],[(570,440),(640,392),(722,410),(712,450),(640,472),(572,462)],[(395,722),(450,678),(500,688),(550,678),(592,716),(550,765),(500,775),(450,768)]):   # 眼睛、嘴唇按更细的尺度校
    wf_=(pm(P,0)>.5).astype(float); rf,_=ratio(wf_,5); m_=pm(P,5)[...,None]; R=R*(1-m_)+rf*m_
R=np.clip(R,.30,1.5)**.95; far,_=ratio(wn,60); rn=far
for s_ in(34,15,8): r_,W_=ratio(wn,s_); a_=np.clip(gf(wn,s_)*3,0,1)[...,None]; rn=r_*a_+rn*(1-a_)
rn=np.clip(rn,.40,1.15)
pN=np.load("tone.npz")["N"] if len(sys.argv)>2 else 1.
np.savez("tone.npz",R=np.clip(R*prev,.36,1.6).astype("f4"),N=np.clip(rn*pN,.38,1.15).astype("f4"))
