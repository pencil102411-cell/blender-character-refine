# 在真网站里进摄影棚拍图：site.py 输出名 'json 步骤' [宽 高] ；每步 {turn(度),tilt,zoom,wait,key,shot,js,freeze}
import sys,json,time; from playwright.sync_api import sync_playwright
out=sys.argv[1]; steps=json.loads(sys.argv[2]); w,h=(int(sys.argv[3]),int(sys.argv[4])) if len(sys.argv)>4 else (1440,900); base=sys.argv[5] if len(sys.argv)>5 else "http://localhost:5173/"
with sync_playwright() as p:
    b=p.chromium.launch(headless=True,args=["--use-angle=d3d11","--enable-gpu","--ignore-gpu-blocklist","--autoplay-policy=no-user-gesture-required"]); g=b.new_context(viewport={"width":w,"height":h}).new_page()
    g.on("console",lambda m:print("con",m.type,m.text[:1500]) if m.type in("error","warning") else None); g.on("pageerror",lambda e:print("err",str(e)[:1500])); g.on("response",lambda r:print(r.status,r.url) if r.status>=400 else None)
    g.goto(base+"?intro=0&debug=1&view=studio"); g.wait_for_function("window.__app&&window.__app.studio.active",timeout=60000); t=time.time(); g.wait_for_function("window.__app.studio.member.level==='full'&&window.__app.studio.front>.985",timeout=60000); print("到齐亮灯用时",round(time.time()-t,1),"秒")
    for i,s in enumerate(steps):
        g.evaluate("""(s)=>{const o=window.__app.studio;if('turn' in s){o.turn=o.goalTurn=s.turn*Math.PI/180;o.mode='idle';o.speed=0}if('tilt' in s)o.tilt=o.goalTilt=s.tilt*Math.PI/180;if('zoom' in s)o.zoom=o.goalZoom=s.zoom}""",s)
        if "js" in s: print(g.evaluate(s["js"]))
        if "key" in s: g.keyboard.press(s["key"])
        time.sleep(s.get("wait",.6))
        if s.get("shot",1): g.screenshot(path=f"s2/{out}_{i}.png")
    b.close()
