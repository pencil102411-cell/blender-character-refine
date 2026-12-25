# 真实操作：从影厅用键盘进、拖、滚轮、键盘、改窗口、Esc 出来、展厅还好用、再进
import sys,json,time; from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b=p.chromium.launch(headless=True,args=["--use-angle=d3d11","--enable-gpu","--ignore-gpu-blocklist"]); g=b.new_context(viewport={"width":1280,"height":800}).new_page(); t0=time.time()
    g.on("console",lambda m:print("con",m.type,m.text[:900]) if m.type in("error","warning") else None); g.on("pageerror",lambda e:print("err",str(e)[:900])); g.on("request",lambda r:print(f"  {time.time()-t0:.1f}s 下载",r.url.split('/')[-1]) if "memberd" in r.url and "/models/" in r.url else None)
    g.goto("http://localhost:5173/?intro=0&debug=1"); g.wait_for_function("window.__app&&document.querySelector('.wall-keys button')",timeout=60000); print("影厅就绪",round(time.time()-t0,1))
    st=lambda:g.evaluate("()=>{const a=window.__app,S=a.studio;return {space:S.active?'studio':a.rotunda.active?'rotunda':null,turn:+(S.turn*57.3).toFixed(1),speed:+(S.speed*57.3).toFixed(1),tilt:+(S.tilt*57.3).toFixed(1),zoom:+S.zoom.toFixed(2),level:S.member.level,body:document.body.className,fov:+window.__hall.camera.fov.toFixed(2),near:window.__hall.camera.near,trans:+a.post.transition.value.toFixed(2),focus:document.activeElement.textContent.trim().slice(0,12)}}")
    print("墙上的按钮",g.evaluate("()=>[...document.querySelectorAll('.wall-keys button')].map(b=>b.textContent)"))
    fov0=st()["fov"],st()["near"]
    g.evaluate("()=>[...document.querySelectorAll('.wall-keys button')].at(-1).focus()"); (g.keyboard.press("Shift+Tab"),g.keyboard.press("Tab"),g.wait_for_timeout(1500),g.screenshot(path="s2/key.png")); g.keyboard.press("Enter"); g.wait_for_function("window.__app.studio.active&&window.__app.post.transition.value===0"); print("进来",st())
    g.wait_for_function("window.__app.studio.front>.98",timeout=40000); print("亮灯",round(time.time()-t0,1),st())
    g.mouse.move(640,400); g.mouse.down(); [ (g.mouse.move(640+i*22,400+i*4),time.sleep(.012)) for i in range(1,14)]; g.mouse.up(); time.sleep(.1); print("拖甩后",st()); time.sleep(2.5); print("停下",st())
    g.mouse.wheel(0,-600); time.sleep(1); print("滚轮拉近",st()); g.mouse.wheel(0,-3000); time.sleep(1); a=st(); g.set_viewport_size({"width":900,"height":1000}); time.sleep(.6); c=st(); print("到底",a["zoom"],"改窗口前后",a["turn"],c["turn"],c["zoom"],c["fov"]); g.screenshot(path="s2/rs.png")
    for k in ("ArrowLeft","ArrowUp","-","0"): g.keyboard.press(k); time.sleep(1.6); s=st(); print(k,s["turn"],s["tilt"],s["zoom"])
    g.set_viewport_size({"width":1280,"height":800}); g.keyboard.press("Escape"); g.wait_for_function("!window.__app.studio.active&&window.__app.post.transition.value===0"); s=st(); print("出来",s,"原视角",fov0); g.screenshot(path="s2/back.png")
    # 展厅
    g.evaluate("()=>{const e=window.__app.walls.exhibits.find(e=>e.gallery);window.__hall.enterRotunda(e)}"); time.sleep(2); print("展厅",st()["space"])
    i0=g.evaluate("()=>window.__app.rotunda.angle??window.__app.rotunda.yaw??0"); g.keyboard.press("ArrowRight"); time.sleep(1); g.mouse.move(640,400); time.sleep(.3); g.mouse.click(640,400); time.sleep(1.2); g.screenshot(path="s2/rot.png"); g.keyboard.press("Escape"); time.sleep(.6); print("先退出放大",st()["space"]); g.keyboard.press("Escape"); time.sleep(2); print("再离开",st()["space"],st()["body"])
    b.close()
