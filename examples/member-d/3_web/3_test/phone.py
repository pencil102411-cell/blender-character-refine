# 手机：phone.py chromium|webkit 竖屏、横屏，点她进棚、按两颗按钮、点脸
import sys; from playwright.sync_api import sync_playwright; from PIL import Image
eng=sys.argv[1]; port=sys.argv[2] if len(sys.argv)>2 else "5173"
with sync_playwright() as p:
    if eng=="webkit": b=p.webkit.launch(headless=True)
    else: b=p.chromium.launch(headless=True,args=["--use-angle=d3d11","--enable-gpu","--ignore-gpu-blocklist"])
    im=[]
    for W,H in((390,844),(844,390)):
        c=b.new_context(viewport={"width":W,"height":H},device_scale_factor=2,is_mobile=eng!="webkit" or None,has_touch=True) if eng!="webkit" else b.new_context(viewport={"width":W,"height":H},device_scale_factor=2,has_touch=True)
        g=c.new_page(); net=[]
        g.on("console",lambda m:print("con",m.type,m.text[:900]) if m.type in("error","warning") else None); g.on("pageerror",lambda e:print("err",str(e)[:900])); g.on("request",lambda r:net.append(r.url.split("/")[-1]) if "memberd" in r.url and ".ts" not in r.url else None)
        g.goto(f"http://localhost:{port}/?intro=0&debug=1"); g.wait_for_function("window.__app&&window.__ready&&window.__app.seat.ready",timeout=90000); g.wait_for_timeout(1500)
        def snap(n): g.screenshot(path=f"s2/_{eng}.png"); im.append(Image.open(f"s2/_{eng}.png").convert("RGB")); im[-1].save(f"s2/p_{eng}_{W}_{n}.png")
        print(eng,W,"影厅下载",sorted(set(net)))
        xy=g.evaluate("()=>{const v=window.__app.seat.face.clone().project(window.__app.rig.camera);return [(v.x+1)/2*innerWidth,(1-v.y)/2*innerHeight]}"); print("她在屏幕",[round(v) for v in xy]); snap(0)
        if 0<xy[0]<W and 0<xy[1]<H: g.touchscreen.tap(xy[0],xy[1]+4)
        else: g.evaluate("()=>window.__app.enterStudio()")
        g.wait_for_function("window.__app.studio.front>.9",timeout=60000); snap(1)
        for act in("shades","mood"): g.tap(f'[data-act="{act}"]'); g.wait_for_timeout(1700)
        g.wait_for_timeout(700); snap(2); print("状态",g.evaluate("()=>{const m=window.__app.studio.member;return {on:m.shades.on,at:m.shades.at,mood:m.mood,zoom:+window.__app.studio.zoom.toFixed(2),active:window.__app.studio.active,txt:document.querySelector('.studio-acts').innerText}}"))
        c.close()
    b.close()
    R=[im[0],im[1],im[2]]; o=Image.new("RGB",(780*3+1688,1688),(40,40,40)); [o.paste(i,(780*k,0)) for k,i in enumerate(im[:3])]; [o.paste(i.resize((1125,520)),(2340,560*k)) for k,i in enumerate(im[3:])]; o.resize((o.width//2,o.height//2)).save(f"s2/phone_{eng}.png")
