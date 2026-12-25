# 边界情况：edge.py nofull|nobase|noworker|slow|phone|still|webkit|firefox
import sys,time; from playwright.sync_api import sync_playwright
c=sys.argv[1]; t0=time.time(); L=lambda *a:print(c,f"{time.time()-t0:.1f}s",*a)
with sync_playwright() as p:
    args=["--use-angle=d3d11","--enable-gpu","--ignore-gpu-blocklist"]
    b=p.webkit.launch() if c=="webkit" else p.firefox.launch() if c=="firefox" else p.chromium.launch(headless=True,args=args)
    k=dict(p.devices["iPhone 13"]) if c=="phone" else {"viewport":{"width":1100,"height":750}}; k.pop("default_browser_type",None)
    if c=="still": k["reduced_motion"]="reduce"
    g=b.new_context(**k).new_page(); g.on("console",lambda m:L("con",m.type,m.text[:300]) if m.type in("error","warning") else None); g.on("pageerror",lambda e:L("err",str(e)[:500]))
    ok={"v":0}
    if c in("nofull","nobase"):
        def h(r): (r.continue_() if ok["v"] else r.abort())
        g.route("**/memberd-full.bin*" if c=="nofull" else "**/memberd-base.bin*",h)
    if c=="noworker": g.add_init_script("window.Worker=class{constructor(){throw new Error('no worker')}}")
    if c=="slow": g.route("**/memberd-full.bin*",lambda r:None)   # 永远不回
    g.goto("http://localhost:5173/?intro=0&debug=1&view=studio"); g.wait_for_function("window.__app&&window.__app.studio.active",timeout=50000); L("进棚")
    st=lambda:g.evaluate("()=>{const S=window.__app.studio;return [S.member.level,S.member.state,S.state,+S.front.toFixed(2),+S.rim.toFixed(2),+(S.turn*57.3).toFixed(1),document.querySelector('.studio-note').hidden?'':document.querySelector('.studio-note').textContent,+window.__app.renderer.getPixelRatio().toFixed(2)]}")
    for i,w in enumerate((.8,2.2,5)): g.wait_for_timeout(1000*(w)); L(st()); g.screenshot(path=f"s2/e_{c}_{i}.png")
    if c=="nobase":
        ok["v"]=1; g.keyboard.press("Escape"); g.wait_for_timeout(1000*(1.6)); g.evaluate("()=>[...document.querySelectorAll('.wall-keys button')].at(-1).click()"); g.wait_for_timeout(1000*(5)); L("再进",st())
    if c=="phone":
        g.evaluate("()=>{const S=window.__app.studio;S.zoom=S.goalZoom=1}"); g.wait_for_timeout(1000*(.8)); g.screenshot(path="s2/e_phone_3.png")
        cd=g.context.new_cdp_session(g)
        pt=lambda x,y,i=0:{"x":x,"y":y,"id":i}
        cd.send("Input.dispatchTouchEvent",{"type":"touchStart","touchPoints":[pt(100,300)]}); [ (cd.send("Input.dispatchTouchEvent",{"type":"touchMove","touchPoints":[pt(100+i*12,300)]}),g.wait_for_timeout(1000*(.012))) for i in range(1,14)]; cd.send("Input.dispatchTouchEvent",{"type":"touchEnd","touchPoints":[]}); g.wait_for_timeout(1000*(.5)); L("触摸拖",st())
        cd.send("Input.dispatchTouchEvent",{"type":"touchStart","touchPoints":[pt(100,300),pt(300,300,1)]}); [ (cd.send("Input.dispatchTouchEvent",{"type":"touchMove","touchPoints":[pt(100+i*6,300),pt(300-i*6,300,1)]}),g.wait_for_timeout(1000*(.012))) for i in range(1,12)]; cd.send("Input.dispatchTouchEvent",{"type":"touchEnd","touchPoints":[]}); g.wait_for_timeout(1000*(.6)); L("双指捏",g.evaluate("()=>window.__app.studio.zoom"))
    b.close()
