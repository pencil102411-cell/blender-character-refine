# 左脸颊靠头发的灰印：在纯底色图（alb.py，az=50）里按周围干净肤色补，写成乘数
import numpy as np; from PIL import Image,ImageDraw; from scipy.ndimage import gaussian_filter as gf, binary_dilation as bd
a=np.load("alb.npy").astype(float); P=[(478,352),(520,335),(640,338),(700,395),(760,445),(805,470),(795,560),(745,645),(665,625),(600,545),(535,495),(478,425)]
im=Image.new("L",(1000,1000)); ImageDraw.Draw(im).polygon(P,fill=255); m=np.array(im)>0; M=np.clip(gf(m.astype(float),11)*1.0,0,1); M=np.clip((M-.12)/.6,0,1)
s=a.sum(-1); sat=(a[...,0]-a[...,1])/np.maximum(a[...,0],1e-4); ok=(~bd(m,iterations=6))&(s>.75)&(sat>.42)&(sat<.62); yy,xx=np.mgrid[:1000,:1000]; ok&=(yy>360)|(xx>640)
T=np.zeros_like(a); W=np.zeros((1000,1000))
for sg,w in((18,1.),(40,.05),(90,.002)):
    d=gf(ok.astype(float),sg); T+=w*np.stack([gf(a[...,c]*ok,sg) for c in range(3)],-1); W+=w*d
T=np.nan_to_num(T/np.maximum(W,1e-9)[...,None]); T=np.stack([gf(T[...,c],9) for c in range(3)],-1); A=np.stack([gf(a[...,c],1.0) for c in range(3)],-1); F=np.clip(T/np.maximum(A,.02),.5,3.2); F=1+(F-1)*M[...,None]; np.savez("stainfix.npz",F=F.astype("f4")); print("factor",F[m].min(0).round(2),np.median(F[m],0).round(2),F[m].max(0).round(2))
r=a*F; f=lambda a:(np.clip(np.where(a<.0031,a*12.92,1.055*np.maximum(a,1e-6)**(1/2.4)-.055),0,1)*255).astype("u1"); Image.fromarray(np.hstack([f(a),f(r)])[250:750]).save("stf.png")
