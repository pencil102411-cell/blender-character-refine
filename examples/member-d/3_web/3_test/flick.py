# 按固定步长甩她：flick.py 输出名 角速度(度/秒) 拖多久 zoom 起始角 '拍照时刻列表'
import sys,json,time; from playwright.sync_api import sync_playwright; from PIL import Image
out,spd,dur,zoom,start,ts=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5]),json.loads(sys.argv[6]); W,H=800,1000
with sync_playwright() as p:
    b=p.chromium.launch(headless=True,args=["--use-angle=d3d11","--enable-gpu","--ignore-gpu-blocklist"]); g=b.new_context(viewport={"width":W,"height":H}).new_page()
    g.on("console",lambda m:print("con",m.type,m.text[:900]) if m.type in("error","warning") else None); g.on("pageerror",lambda e:print("err",str(e)[:900]))
    g.goto("http://localhost:5173/?intro=0&debug=1&view=studio"); g.wait_for_function("window.__app&&window.__app.studio.member.level==='full'&&window.__app.studio.front>.985",timeout=60000)
    g.evaluate("""([z,a])=>{const o=window.__app.studio;window.S=o;window.up=o.update.bind(o);o.update=()=>{};o.turn=o.goalTurn=a*Math.PI/180;o.speed=0;o.mode='idle';o.zoom=o.goalZoom=z;o.member.blinkIn=99;window.T=0;for(let i=0;i<90;i++)up(1/60)}""",[zoom,start])
    ims=[]; last=0
    for t in ts:
        r=g.evaluate("""([t,spd,dur])=>{const S=window.S,k=S.radiansPerPixel(),m=S.member;let mx=0;while(T<t-1e-6){const now=1000+T*1000;if(T===0)S.grab(now,true);if(T<dur)S.drag(spd*Math.PI/180/60/k,0,now);else if(!window.rel){window.rel=1;S.release(now,false)}up(1/60);T+=1/60}
          const d=m.sim.shift;for(let i=0;i<d.length;i+=4)mx=Math.max(mx,Math.hypot(d[i],d[i+1],d[i+2]));return [T.toFixed(2),(S.turn*57.3).toFixed(0),(S.speed*57.3).toFixed(0),mx.toFixed(3),m.uniforms.uSwing.value.toFixed(3),m.uniforms.uEar.value.map(v=>(2*57.3*Math.acos(Math.min(1,v.w))).toFixed(0)).join('/'),m.uniforms.uBlink.value.x.toFixed(2)].join(' ')}""",[t,spd,dur]); print(r)
        g.wait_for_timeout(120); g.screenshot(path=f"s2/{out}.png"); ims.append(Image.open(f"s2/{out}.png").convert("RGB"))
    b.close()
w=1800//min(4,len(ims)); h=w*H//W; o=Image.new("RGB",(w*min(4,len(ims)),h*((len(ims)+3)//4))); [o.paste(i.resize((w,h),3),(w*(k%4),h*(k//4))) for k,i in enumerate(ims)]; o.save(f"s2/{out}.png")
