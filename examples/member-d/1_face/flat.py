import sys,numpy as np; from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter as G
s=sys.argv[1]; a=np.asarray(Image.open(s+"/out/A.png").convert("RGB"),np.float64)/255
lin=np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4); Y=lin@[.2126,.7152,.0722]
def pm(ps,b=0):
    i=Image.new("L",(1600,1600)); d=ImageDraw.Draw(i)
    for p in ps: d.polygon(p,fill=255)
    m=np.asarray(i,float)/255; return G(m,b) if b else m
face=pm([[(385,600),(1205,600),(1215,900),(1180,1000),(1135,1100),(1060,1205),(940,1295),(865,1352),(790,1374),(710,1352),(622,1290),(525,1205),(465,1100),(425,1000),(392,900),(375,760)]])
feat=pm([[(360,630),(450,600),(600,610),(690,740),(600,770),(430,770)],[(870,740),(960,610),(1110,590),(1210,640),(1160,730),(1080,770),(930,770)],
 [(615,1155),(740,1080),(830,1080),(960,1140),(860,1225),(790,1250),(710,1230)],[(700,970),(870,960),(860,1010),(715,1015)],[(400,520),(1200,520),(1200,600),(400,600)]],4)
w=face*(1-np.clip(feat*1.3,0,1)); lg=np.log(Y+1e-4)
low=lambda sg:G(lg*w,sg)/(G(w,sg)+1e-6)
L=.5*low(28)+.5*low(70); tgt=np.average(lg,weights=w)
soft=pm([[(395,640),(1195,640),(1205,900),(1170,1000),(1125,1100),(1050,1205),(930,1290),(790,1365),(720,1345),(630,1285),(535,1205),(475,1100),(435,1000),(402,900),(385,760)]],22)
ok=np.clip(G(w,45)*6,0,1); corr=(tgt-L)*.78*soft*ok
# 头发低频压平
hw=1-face; Lh=G(lg*hw,80)/(G(hw,80)+1e-6); th=np.log(.27); corr+=np.clip(th-Lh,-.9,1.1)*.75*(1-pm([[(385,600),(1205,600),(1215,900),(1060,1205),(790,1374),(525,1205),(375,760)]],25))
o=lin*np.exp(corr)[...,None]; print("face mean lin",np.average(lin,axis=(0,1),weights=w),np.average(o,axis=(0,1),weights=w))
o*=float(sys.argv[2]); yy=o@[.2126,.7152,.0722]; cap=np.where(yy>.36,.36+(yy-.36)*.18,yy)/np.maximum(yy,1e-6); hm=1-pm([[(385,600),(1205,600),(1215,900),(1060,1205),(790,1374),(525,1205),(375,760)]],12); o*=(1-hm+hm*cap)[...,None]; o=np.clip(o,0,1); o=np.where(o<=.0031308,o*12.92,1.055*o**(1/2.4)-.055); Image.fromarray((o*255+.5).astype("uint8")).save(s+"/out/A_flat.png")
