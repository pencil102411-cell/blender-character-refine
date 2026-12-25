# 点她进棚：悬停、点击、转场中、棚里、退出、回座位，每步截图并打印状态
from playwright.sync_api import sync_playwright; from PIL import Image
with sync_playwright() as p:
    b=p.chromium.launch(headless=True,args=["--use-angle=d3d11","--enable-gpu","--ignore-gpu-blocklist"]); g=b.new_context(viewport={"width":1200,"height":675}).new_page()
    g.on("console",lambda m:print("con",m.type,m.text[:1500]) if m.type in("error","warning") else None); g.on("pageerror",lambda e:print("err",str(e)[:1500]))
    g.goto("http://localhost:5173/?intro=0&debug=1"); g.wait_for_function("window.__app&&window.__ready&&window.__app.seat.ready",timeout=70000); g.wait_for_timeout(1800); im=[]
    def snap(): g.screenshot(path="s2/_.png"); im.append(Image.open("s2/_.png").convert("RGB"))
    S="()=>{const a=window.__app,m=a.studio.member;return {level:m.level,state:m.state,seat:a.seat.ready,studio:a.studio.active,busy:a.rig.busy,near:+a.rig.near.u.toFixed(2),cur:document.querySelector('.cursor')?.innerText}}"
    x,y=g.evaluate("()=>{const v=window.__app.seat.face.clone().project(window.__app.rig.camera);return [(v.x+1)/2*innerWidth,(1-v.y)/2*innerHeight]}")
    g.mouse.move(x-60,y); g.mouse.move(x,y+4); g.wait_for_timeout(600); print("悬停",g.evaluate(S)); snap()
    g.mouse.down(); g.mouse.up(); g.wait_for_timeout(420); snap(); g.wait_for_timeout(330); snap()
    g.wait_for_timeout(3000); print("棚里",g.evaluate(S)); snap()
    g.keyboard.press("Escape"); g.wait_for_timeout(900); print("退出",g.evaluate(S)); snap(); g.wait_for_timeout(2600); print("回座",g.evaluate(S)); snap()
    o=Image.new("RGB",(3600,1350)); [o.paste(i,(1200*(k%3),675*(k//3))) for k,i in enumerate(im)]; o.resize((1800,675)).save("s2/z.png"); b.close()
