# 头发/皮草着色对 v3 参考图做最小二乘；fith.py hair|fur [起点json]
import sys,json,base64,io,time,threading,functools,http.server,numpy as np,cv2; from playwright.sync_api import sync_playwright; from PIL import Image; from scipy.optimize import least_squares
what=sys.argv[1]
class H(http.server.SimpleHTTPRequestHandler):
    def log_message(self,*a): pass
srv=http.server.ThreadingHTTPServer(("127.0.0.1",0),functools.partial(H,directory="web")); threading.Thread(target=srv.serve_forever,daemon=True).start()
NM=["环境","漫射","表光","透光","体积","天幂","高光影","色幂","轮廓","宽倍","移一","透方","宽一","宽二","主灯","补灯","后右","后左","柔光"]
if what=="hair": wh=(400,400); V=[(dict(az=a,el=e,ext=.28,t=[0,.40,-.10]),f"rt{a}_{e}.png") for a,e in((0,0),(0,50),(180,35),(90,20))]+[(dict(az=a,ext=.6,t=[0,.20,-.05]),f"rc{a}.png") for a in(0,-90,180)]; [Image.open(f"rb{a}.png").convert("RGB").crop((58,35,582,559)).save(f"rc{a}.png") for a in(0,-90,180)]; ks=["uHK","uHP","uHQ","uHS","uHG"]; x0=[1.0,.4,.8,20,3,.4,1.,.85,.3,1.1,-.1,5,.184,.07,1,.6,1.3,1.3,.4]
else: wh=(480,720); V=[(dict(az=a,ext=1.1,t=[0,-.01,-.05]),f"rb{a}.png") for a in(0,35,-90,180)]; ks=["uFK","uFP","uFQ","uFS","uFG"]; x0=[1.,2.,.8,2,.6,.5,.7,1.,.1,1,.0,2,.19,.3,1,.6,1.4,1.4,.5]
if len(sys.argv)>2: x0=json.loads(sys.argv[2])
e=1e-6; lo=np.array([0,0,0,0,.0,.0,0,.6,0,.3,-.3,.3,x0[12]-e,.03,1-e,.2,.2,.2,.2]); hi=np.array([8,8,20,60,4,1.6,4,1.4,4,1.6,.3,8,x0[12]+e,4,1+e,8,8,8,8]); sc=np.array([.4,.4,.8,4,.15,.15,.15,.1,.3,.4,.08,.8,.03,.2,.3,.3,.4,.4,.3])
def U(x): x=[float(v) for v in x]; return {ks[0]:x[:4],ks[1]:x[4:8],ks[2]:[1,.3,x[9],x[8]],ks[3]:x[10:14],ks[4]:x[14:19],"uMode":12}
ref=[np.asarray(Image.open(f).convert("RGB").resize(wh,Image.LANCZOS)).astype("f4") for _,f in V]
def feat(a,m): b=cv2.GaussianBlur(a,(0,0),3); g=a.mean(2); s=np.sqrt(np.maximum(cv2.GaussianBlur((g-cv2.GaussianBlur(g,(0,0),3))**2,(0,0),5),0)+1); return np.r_[b[::6,::6][m].ravel(),1.0*s[::6,::6][m]]
with sync_playwright() as p:
    b=p.chromium.launch(headless=True,args=["--use-angle=d3d11","--enable-gpu","--ignore-gpu-blocklist"]); g=b.new_page(viewport={"width":1000,"height":1200}); g.on("console",lambda m:print("con",m.text[:600]) if m.type=="error" else None); g.goto(f"http://127.0.0.1:{srv.server_port}/t0.html?body&w={wh[0]}&h={wh[1]}"); [g.wait_for_timeout(100) for _ in range(150) if not g.evaluate("()=>!!window.__ready")]
    n=[0]
    def snap(v,x): n[0]+=1; g.evaluate("o=>shot(o)",dict(v,u=U(x))); return np.asarray(Image.open(io.BytesIO(base64.b64decode(g.evaluate("()=>document.querySelector('canvas').toDataURL()").split(",")[1]))).convert("RGB")).astype("f4")
    M=[]
    for (v,_),r in zip(V,ref):
        z=snap(v,np.r_[0,0,0,0,x0[4:]]); y=snap(v,np.r_[120 if what=='fur' else 8,0,0,0,x0[4:]]); m=cv2.erode((cv2.GaussianBlur(np.abs(y-z).max(2),(0,0),1.2)>25).astype("u1"),np.ones((5,5)))>0; bg=np.abs(r-r[2,2]).max(2)>8; m&=cv2.erode(bg.astype("u1"),np.ones((9,9)))>0; M.append(m[::6,::6])
    R=[feat(r,m) for r,m in zip(ref,M)]; print("取样格",[int(m.sum()) for m in M]); t=time.time()
    f=lambda x:np.concatenate([(feat(snap(v,x),m)-r)/np.sqrt(len(r)) for (v,_),m,r in zip(V,M,R)])
    q=least_squares(f,x0,bounds=(lo,hi),x_scale=sc,diff_step=.06,loss="soft_l1",f_scale=.5,max_nfev=14); x=q.x
    I=[snap(v,x) for v,_ in V]; J=[snap(v,x0) for v,_ in V]
    def rep(I): return [[round(float(np.abs(feat(i,m)-r).mean()),1),round(float(np.corrcoef(i.mean(2)[::6,::6][m],k.mean(2)[::6,::6][m])[0,1]),2),round(float(cv2.GaussianBlur(i,(0,0),3).mean(2)[::6,::6][m].std()),1),round(float(cv2.GaussianBlur(k,(0,0),3).mean(2)[::6,::6][m].std()),1)] for i,m,r,k in zip(I,M,R,ref)]
    print("误差/相关/反差/v3反差 前",rep(J)); print("后",rep(I)); print(dict(zip(NM,x.round(3).tolist()))); print(json.dumps([round(float(v),3) for v in x]),n[0],"次",round(time.time()-t),"秒"); b.close()
o=Image.new("RGB",(wh[0]*len(V),wh[1]*2)); [(o.paste(Image.fromarray(ref[i].astype("u1")),(i*wh[0],0)),o.paste(Image.fromarray(I[i].astype("u1")),(i*wh[0],wh[1]))) for i in range(len(V))]; o.save(f"k_{what}.png")
