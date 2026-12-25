# 真实网站里的帧时间：每个机位连画 40 帧，用 gl.finish 量显卡，减去空画
import sys,json,time; from playwright.sync_api import sync_playwright
W,H=(int(sys.argv[1]),int(sys.argv[2])) if len(sys.argv)>2 else (1920,1080)
with sync_playwright() as p:
    b=p.chromium.launch(headless=True,args=["--use-angle=d3d11","--enable-gpu","--ignore-gpu-blocklist"]); g=b.new_context(viewport={"width":W,"height":H}).new_page(); g.on("pageerror",lambda e:print("err",str(e)[:900]))
    g.goto("http://localhost:5173/?intro=0&debug=1&view=studio"); g.wait_for_function("window.__app&&window.__app.studio.member.level==='full'&&window.__app.studio.front>.985",timeout=60000)
    for n,z,t in (("脸",1,0),("头肩",.6,0),("半身",.35,40),("背面半身",.35,180),("全身",0,0)):
        print(n,g.evaluate("""async([z,t])=>{const a=window.__app,S=a.studio,gl=a.renderer.getContext(),px=new Uint8Array(4);S.zoom=S.goalZoom=z;S.turn=S.goalTurn=t*Math.PI/180;S.mode='idle';S.speed=0;await new Promise(r=>setTimeout(r,500));
          const run=(n)=>{const s=performance.now();for(let i=0;i<n;i++){S.speed=3;S.turn+=.001;S.update(1/60);a.post.render(1/60)}gl.readPixels(0,0,1,1,gl.RGBA,gl.UNSIGNED_BYTE,px);return (performance.now()-s)/n};run(8);const all=run(40);const c0=performance.now();for(let i=0;i<60;i++)S.update(1/60);const cpu=(performance.now()-c0)/60;const m=S.member.model;return {一帧毫秒:+all.toFixed(2),其中CPU:+cpu.toFixed(2),长发:m.long.geometry.instanceCount,皮草:m.fur.geometry.instanceCount,像素比:a.renderer.getPixelRatio(),三角形万:Math.round(a.renderer.info.render.triangles/1e4)}}""",[z,t]))
    b.close()
