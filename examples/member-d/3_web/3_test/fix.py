# 审核修复的回归：按住方向键、拖动中按键、松手那一帧、降毛量、显卡上下文丢失后恢复
import time; from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b=p.chromium.launch(headless=True,args=["--use-angle=d3d11","--enable-gpu","--ignore-gpu-blocklist"]); g=b.new_context(viewport={"width":1100,"height":750}).new_page(); warn=[]
    g.on("console",lambda m:warn.append(m.text[:160]) if m.type in("error","warning") else None); g.on("pageerror",lambda e:print("err",str(e)[:500]))
    g.goto("http://localhost:5173/?intro=0&debug=1&view=studio"); g.wait_for_function("window.__app&&window.__app.studio.member.level==='full'&&window.__app.studio.front>.985",timeout=60000)
    st=lambda:g.evaluate("()=>{const S=window.__app.studio;return [+(S.turn*57.3).toFixed(1),+(S.speed*57.3).toFixed(0),S.mode]}"); w=g.wait_for_timeout
    top=0
    for i in range(45): g.evaluate("()=>window.dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowRight',repeat:true,bubbles:true}))"); w(33); top=max(top,abs(st()[1]))
    a=st(); w(2500); print("按住 1.5 秒",a,"最快",top,"停在",st())
    s0=st()[0]; g.mouse.move(400,350); g.mouse.down(); [g.mouse.move(400+i*10,350) for i in range(1,11)]; w(60); s1=st(); g.keyboard.press("ArrowLeft"); g.keyboard.press("0"); [g.mouse.move(500+i*10,350) for i in range(1,11)]; w(60); s2=st(); g.mouse.up(); print("拖",s0,s1,"按键后接着拖",s2)
    w(1500); r=g.evaluate("()=>{const S=window.__app.studio,k=S.radiansPerPixel(),t=S.turn;S.mode='idle';S.speed=0;S.grab(0,true);S.drag(80,0,8);S.release(400,false);S.update(1/60);return [(S.turn-t)/k]}"); print("松手那一帧 80 像素算进去",[round(x) for x in r])
    print("降毛量",g.evaluate("()=>{const S=window.__app.studio,m=S.member,o=[];const n=()=>[m.model.long.geometry.instanceCount,m.model.fur.geometry.instanceCount];o.push(n());for(let i=0;i<5;i++)o.push([m.degrade(),...n()]);m.reset();S.update(1/60);o.push(n());return JSON.stringify(o)}"))
    warn.clear(); g.evaluate("()=>{const e=window.__app.renderer.getContext().getExtension('WEBGL_lose_context');window.__e=e;e.loseContext()}"); w(700); n0=len(warn); g.evaluate("()=>window.__e.restoreContext()"); w(4000); print("恢复后警告",len(warn)-n0,set(warn[n0:]),st()); g.screenshot(path="s2/ctx.png")
    b.close()
