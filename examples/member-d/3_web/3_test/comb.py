# 鼠标划过头发：划到一半拍、停下后拍；再拍手机
from playwright.sync_api import sync_playwright; from PIL import Image
with sync_playwright() as p:
    b=p.chromium.launch(headless=True,args=["--use-angle=d3d11","--enable-gpu","--ignore-gpu-blocklist"]); g=b.new_context(viewport={"width":1000,"height":900}).new_page()
    g.on("console",lambda m:print("con",m.type,m.text[:1500]) if m.type in("error","warning") else None); g.on("pageerror",lambda e:print("err",str(e)[:1500]))
    g.goto("http://localhost:5173/?intro=0&debug=1&view=studio"); g.wait_for_function("window.__app&&window.__app.studio.member.level==='full'&&window.__app.studio.front>.985",timeout=60000)
    g.evaluate("()=>{const S=window.__app.studio;S.zoom=S.goalZoom=.72;S.turn=S.goalTurn=0;S.member.blinkAt=99}"); g.wait_for_timeout(800); im=[]
    def snap(): g.screenshot(path="s2/_.png"); im.append(Image.open("s2/_.png").convert("RGB"))
    def info(t): print(t,g.evaluate("()=>{const m=window.__app.studio.member,u=m.uniforms.uComb.value;return [u.x,u.y,u.z,u.w].map(v=>+v.toFixed(3)).concat([+(m.sim.reach).toFixed(4)])}"))
    snap()
    for x0,x1,y0,y1 in((735,655,430,520),(270,330,560,640),(430,560,250,260)):
        g.mouse.move(x0,y0); g.wait_for_timeout(900)
        for i in range(1,16): g.mouse.move(x0+(x1-x0)*i/15,y0+(y1-y0)*i/15); g.wait_for_timeout(16)
        info("划"); snap(); 
    g.wait_for_timeout(700); info("停 .7 秒"); snap(); g.wait_for_timeout(3500); info("停 4 秒"); snap()
    o=Image.new("RGB",(3000,1800)); [o.paste(i,(1000*(k%3),900*(k//3))) for k,i in enumerate(im)]; o.save("s2/z_comb.png"); b.close()
