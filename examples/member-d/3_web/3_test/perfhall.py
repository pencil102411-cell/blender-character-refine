# 影厅帧时间：她在台上 / 不画她 / 连木板光斑也关
import sys; from playwright.sync_api import sync_playwright
W,H=(int(sys.argv[1]),int(sys.argv[2])) if len(sys.argv)>2 else (1920,1080)
with sync_playwright() as p:
    b=p.chromium.launch(headless=True,args=["--use-angle=d3d11","--enable-gpu","--ignore-gpu-blocklist"]); g=b.new_context(viewport={"width":W,"height":H}).new_page(); g.on("pageerror",lambda e:print("err",str(e)[:900]))
    for q in("","&view=memberd"):
        g.goto("http://localhost:5173/?intro=0&debug=1"+q); g.wait_for_function("window.__app&&window.__ready&&window.__app.seat.ready&&window.__app.seat.spot>.95",timeout=60000); g.wait_for_timeout(1500)
        print(q or "座位",g.evaluate("""async()=>{const a=window.__app,m=a.seat.member.group,k=a.seat.group,gl=a.renderer.getContext(),px=new Uint8Array(4),cam=a.rig.camera;
          const run=(n)=>{const s=performance.now();for(let i=0;i<n;i++)a.post.render(1/60);gl.readPixels(0,0,1,1,gl.RGBA,gl.UNSIGNED_BYTE,px);return (performance.now()-s)/n};const out={有她:[],没她:[]};run(10);
          for(let r=0;r<6;r++){k.visible=true;run(3);out.有她.push(run(25));k.visible=false;run(3);out.没她.push(run(25))}k.visible=true;const med=x=>+x.sort((p,q)=>p-q)[3].toFixed(2);
          const c0=performance.now();for(let i=0;i<200;i++)a.seat.update(1/60,cam,1080,{hovered:false,spot:true,ray:null});const cpu=(performance.now()-c0)/200;const d=a.seat.member.model;
          return {有她:med(out.有她),没她:med(out.没她),更新CPU:+cpu.toFixed(3),长发:d.long.geometry.instanceCount,皮草:d.fur.geometry.instanceCount}}"""))
    b.close()
