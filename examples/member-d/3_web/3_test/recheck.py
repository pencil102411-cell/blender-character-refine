# 审核 7 条的回归：python recheck.py desk|phone
import sys; from playwright.sync_api import sync_playwright
S="window.__app.studio"
AT="""(y)=>{const m=window.__app.studio.member.group,v=window.__app.seat.face.clone().set(0,y,-.05);m.updateWorldMatrix(true,false);v.applyMatrix4(m.matrixWorld).project(window.__app.studio.camera);return[(v.x+1)/2*innerWidth,(1-v.y)/2*innerHeight]}"""
READY="window.__app&&window.__app.studio.member.level==='full'&&window.__app.studio.front>.98"
with sync_playwright() as p:
    b=p.chromium.launch(headless=True,args=["--use-angle=d3d11","--enable-gpu","--ignore-gpu-blocklist"])
    def page(**k):
        g=b.new_context(**k).new_page(); g.on("pageerror",lambda e:print("err",str(e)[:600])); g.on("console",lambda m:print("con",m.text[:300]) if m.type=="error" else None); return g
    if sys.argv[1]=="desk":
        g=page(viewport={"width":1440,"height":900}); g.goto("http://localhost:5173/?intro=0&debug=1&view=studio"); g.wait_for_function(READY,timeout=60000)
        g.evaluate(f"()=>{{{S}.goalZoom=.6}}"); g.wait_for_timeout(1500)
        for sgn in(1,-1,1):
            g.mouse.move(720-sgn*200,560); g.mouse.down()
            for i in range(6): g.mouse.move(720-sgn*200+sgn*(i+1)*70,560)
            g.mouse.up()
            r=g.evaluate(f"""()=>new Promise(d=>{{const o=[];const t0=performance.now();let mt=0,lt={S}.turn;const f=()=>{{const s={S};o.push(s.member.uniforms.uComb.value.w);mt=Math.max(mt,Math.abs(s.turn-lt));lt=s.turn;performance.now()-t0<1500?requestAnimationFrame(f):d([Math.max(...o),o.length,mt*60])}};f()}})""")
            print("甩完光标不动：拨发最大 %.3f，%d 帧，转速 %.1f 弧度/秒"%tuple(r)); g.wait_for_timeout(900)
        # 滚轮拉近时光标不动
        g.evaluate(f"()=>{{{S}.goalTurn=0;{S}.goalZoom=.2}}"); g.wait_for_timeout(1500); g.mouse.move(600,500); g.wait_for_timeout(2500); g.mouse.wheel(0,-500)
        print("滚轮拉近：拨发",g.evaluate(f"""()=>new Promise(d=>{{let m=0,n=0;const f=()=>{{m=Math.max(m,{S}.member.uniforms.uComb.value.w);++n<60?requestAnimationFrame(f):d(m)}};f()}})"""))
        # 真的划
        g.evaluate(f"()=>{{{S}.goalZoom=.62}}"); g.wait_for_timeout(1500); x,y=g.evaluate(AT,.25); m=0
        for i in range(24): g.mouse.move(x+260-i*9,y); g.wait_for_timeout(16); m=max(m,g.evaluate(f"()=>{S}.member.uniforms.uComb.value.w"))
        print("真划：拨发 %.2f"%m)
        # 脸的范围
        g.mouse.move(5,5); g.evaluate(f"()=>{{{S}.goalZoom=.7;{S}.goalTurn=0}}"); g.wait_for_timeout(1500)
        grid=g.evaluate(f"""()=>{{const out=[];for(let y=.27;y<.47;y+=.01){{const v=window.__app.seat.face.clone().set(0,y,-.05);{S}.member.group.updateWorldMatrix(true,false);v.applyMatrix4({S}.member.group.matrixWorld).project({S}.camera);out.push([+y.toFixed(2),{S}.touch((v.x+1)/2*innerWidth,(1-v.y)/2*innerHeight)])}}return out}}"""); print("正中一列",[k for k in grid if k[1]])
        # 退出朝向
        g.close()
        for w,h in((1366,768),(1200,720)):
            g=page(viewport={"width":w,"height":h}); g.goto("http://localhost:5173/?intro=0&debug=1"); g.wait_for_function("window.__app&&window.__ready&&window.__app.seat.ready&&window.__app.seat.spot>.95",timeout=60000)
            y0=g.evaluate("()=>window.__app.rig.look.yaw"); g.mouse.click(*g.evaluate(AT,.2)); g.wait_for_function(READY,timeout=30000); g.wait_for_timeout(500); g.keyboard.press("Escape"); g.wait_for_timeout(2600)
            print(w,h,"朝向",round(y0,3),"→",g.evaluate("()=>[window.__app.rig.look.yaw,window.__app.rig.look.pitch,window.__app.rig.near.u,window.__app.seat.ready]")); g.screenshot(path=f"s2/rc_{w}.png"); g.close()
    else:
        for w,h in((390,844),(360,640),(320,568),(844,390)):
            g=page(viewport={"width":w,"height":h},device_scale_factor=2,is_mobile=True,has_touch=True); g.goto("http://localhost:5173/?intro=0&debug=1&view=studio"); g.wait_for_function(READY,timeout=60000); g.wait_for_timeout(800)
            hit=g.evaluate(f"""()=>{{const v=window.__app.seat.face.clone().set(0,.42,-.05);{S}.member.group.updateWorldMatrix(true,false);v.applyMatrix4({S}.member.group.matrixWorld).project({S}.camera);const cx=Math.round((v.x+1)/2*innerWidth),cy=Math.round((1-v.y)/2*innerHeight);const box={{}};for(let x=cx-80;x<cx+80;x+=2)for(let y=cy-90;y<cy+110;y+=2){{const t={S}.touch(x,y);if(!t)continue;const b=box[t]??=[x,y,x,y];b[0]=Math.min(b[0],x);b[1]=Math.min(b[1],y);b[2]=Math.max(b[2],x);b[3]=Math.max(b[3],y)}}return Object.fromEntries(Object.entries(box).map(([k,b])=>[k,(b[2]-b[0]+2)+'x'+(b[3]-b[1]+2)]))}}""")
            for _ in range(4): g.locator('[data-act="mood"]').click(); g.wait_for_timeout(60)
            pad=g.evaluate("""()=>[...document.querySelectorAll('.studio-acts button')].map(e=>{const r=e.getBoundingClientRect(),q=document.createRange();q.selectNodeContents(e);const c=q.getBoundingClientRect();return [e.innerText.replace(/\\s+/g,' '),Math.round(r.left),Math.round(r.right),'左右留白',Math.round(c.left-r.left),Math.round(r.right-c.right)]})""")
            print(w,h,"全身可点",hit,pad); g.wait_for_timeout(1300); g.screenshot(path=f"s2/rc_m{w}.png")
            g.locator('[data-act="shades"]').click(); g.wait_for_timeout(1800); g.evaluate(f"()=>{{{S}.goalZoom=0}}"); g.wait_for_timeout(1200)
            print("   戴上后全身：脸和墨镜",g.evaluate(f"""()=>{{const n={{}};for(let x=0;x<innerWidth;x+=2)for(let y=0;y<innerHeight*.6;y+=2){{const t={S}.touch(x,y);if(t)n[t]=(n[t]||0)+4}}return n}}"""),"平方像素"); g.close()
        g=page(viewport={"width":390,"height":844},device_scale_factor=2,is_mobile=True,has_touch=True); g.goto("http://localhost:5173/?intro=0&debug=1"); g.wait_for_function("window.__app&&window.__ready&&window.__app.seat.ready&&window.__app.seat.spot>.95",timeout=60000)
        g.touchscreen.tap(*g.evaluate(AT,.2)); g.wait_for_function(READY,timeout=30000); g.wait_for_timeout(500); g.locator('.studio-close').click(); g.wait_for_timeout(2600); print("手机退出朝向",g.evaluate("()=>window.__app.rig.look.yaw")); g.screenshot(path="s2/rc_mback.png")
    b.close()
