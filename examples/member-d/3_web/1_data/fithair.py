# 头发（或皮草）着色参数对 v3 参考图拟合：分块均值 + 分块起伏；用法 fithair.py hair|fur
import sys,json,base64,io,time,threading,functools,http.server,numpy as np; from playwright.sync_api import sync_playwright; from PIL import Image; from scipy.optimize import minimize
what=sys.argv[1] if len(sys.argv)>1 else "hair"
class H(http.server.SimpleHTTPRequestHandler):
    def log_message(self,*a): pass
srv=http.server.ThreadingHTTPServer(("127.0.0.1",0),functools.partial(H,directory="web")); threading.Thread(target=srv.serve_forever,daemon=True).start(); S=400
if what=="hair": V=[(dict(az=0,el=0),"rt0_0.png"),(dict(az=0,el=50),"rt0_50.png"),(dict(az=180,el=35),"rt180_35.png"),(dict(az=90,el=20),"rt90_20.png")]; V=[(dict(v,ext=.28,t=[0,.40,-.10]),f) for v,f in V]; kH,kP,kQ="uHK","uHP","uHQ"; x0=[1.35,1.1,2.4,8,.62,.55,.22,1.,.7,2.]; box=None; wh=(S,S); qs="body&"
else: V=[(dict(az=a,ext=1.1,t=[0,-.01,-.05]),f"rb{a}.png") for a in(0,35,-90,180)]; kH,kP,kQ="uFK","uFP","uFQ"; x0=[3.5,3.0,.8,6,.62,.55,.22,1.,.7,2.]; wh=(640,960); qs="body&"
ref=[np.asarray(Image.open(f).convert("RGB").resize(wh,Image.LANCZOS)).astype(float) for _,f in V]
def blk(a,n=10): h,w=a.shape[:2]; a=a[:h//n*n,:w//n*n].reshape(h//n,n,w//n,n,-1); return a.mean((1,3)),a.mean(-1).std((1,3))
with sync_playwright() as p:
    b=p.chromium.launch(headless=True,args=["--use-angle=d3d11","--enable-gpu","--ignore-gpu-blocklist"]); g=b.new_page(viewport={"width":1000,"height":1200}); g.goto(f"http://127.0.0.1:{srv.server_port}/t0.html?{qs}w={wh[0]}&h={wh[1]}"); [g.wait_for_timeout(100) for _ in range(150) if not g.evaluate("()=>!!window.__ready")]
    def snap(v,u): g.evaluate("o=>shot(o)",dict(v,u=u)); return np.asarray(Image.open(io.BytesIO(base64.b64decode(g.evaluate("()=>document.querySelector('canvas').toDataURL()").split(",")[1]))).convert("RGB")).astype(float)
    M=[]; 
    for v,_ in V:
        a=snap(v,{kH:x0[:4],kP:x0[4:8]}); z=snap(v,{kH:[0,0,0,0],kP:x0[4:8]}); m=(np.abs(a-z).max(2)>14)&(z.max(2)<40); M.append(blk(m[...,None].astype(float))[0][...,0]>.93)
    if what=="hair":   # 墨镜、耳坠附近不算
        for k,(v,_) in enumerate(V):
            y=lambda a:int(a*S/10/.28)
            if v["el"]==0: M[k][:y(.075),y(.07):y(.21)]=False
    print("格子",[int(m.sum()) for m in M]); R=[blk(r) for r in ref]; n=[0]
    def loss(x,full=False):
        x=np.asarray(x); u={kH:np.abs(x[:4]).tolist(),kP:np.clip(np.abs(x[4:8]),.05,2).tolist(),kQ:[float(np.clip(abs(x[8]),0,1.2)),.3,float(np.clip(abs(x[9]),.6,6)),0]}; L=[]; I=[]
        for (v,_),m,(rm,rs) in zip(V,M,R): a=snap(v,u); I.append(a); am,s=blk(a); L.append((np.abs(am-rm)[m].mean(),np.abs(s-rs)[m].mean(),(am-rm)[m].mean(),(s-rs)[m].mean()))
        L=np.array(L); n[0]+=1; f=L[:,0].mean()+.6*L[:,1].mean()+.3*L[:,0].max(); return (L.round(1).tolist(),I) if full else f
    print("前",loss(x0,1)[0]); t=time.time(); s0=np.vstack([x0]+[np.array(x0)*(1+np.eye(10)[i]*(.35 if i<4 else .3)) for i in range(10)]); r=minimize(loss,x0,method="Nelder-Mead",options=dict(maxfev=330,initial_simplex=s0,xatol=.01,fatol=.02)); L,I=loss(r.x,1); print("后",L,"参数",np.abs(r.x).round(3).tolist(),"次数",n[0],round(time.time()-t),"秒"); b.close()
o=Image.new("RGB",(wh[0]*4,wh[1]*2)); [(o.paste(Image.fromarray(ref[i].astype("u1")),(i*wh[0],0)),o.paste(Image.fromarray(I[i].astype("u1")),(i*wh[0],wh[1]))) for i in range(4)]; o.save("k.png")
