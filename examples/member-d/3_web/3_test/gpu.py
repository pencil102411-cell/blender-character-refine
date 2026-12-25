# 显卡帧时间（毫秒，取 40 次的中位数和九成五）：gpu.py 目录 页面参数 'json 机位列表'
import sys,json,time,threading,functools,http.server; from playwright.sync_api import sync_playwright
class H(http.server.SimpleHTTPRequestHandler):
    def log_message(self,*a): pass
srv=http.server.ThreadingHTTPServer(("127.0.0.1",0),functools.partial(H,directory=sys.argv[1])); threading.Thread(target=srv.serve_forever,daemon=True).start()
JS="""async (o)=>{const gl=document.querySelector('canvas').getContext('webgl2'),x=gl.getExtension('EXT_disjoint_timer_query_webgl2');if(!x)return null;const r=[];let tri=0;for(let i=0;i<48;i++){const q=gl.createQuery();gl.beginQuery(x.TIME_ELAPSED_EXT,q);tri=shot(o);gl.endQuery(x.TIME_ELAPSED_EXT);gl.flush();let n=0;while(!gl.getQueryParameter(q,gl.QUERY_RESULT_AVAILABLE)&&n++<400)await new Promise(f=>setTimeout(f,1));if(i>7&&!gl.getParameter(x.GPU_DISJOINT_EXT))r.push(gl.getQueryParameter(q,gl.QUERY_RESULT)/1e6)}r.sort((a,b)=>a-b);return [r.length,r[r.length>>1],r[Math.floor(r.length*.95)],tri]}"""
with sync_playwright() as p:
    b=p.chromium.launch(headless=True,args=["--use-angle=d3d11","--enable-gpu","--ignore-gpu-blocklist"]); g=b.new_page(viewport={"width":1920,"height":1080}); bad=[]; g.on("pageerror",lambda e:(bad.append(1),print("err",str(e)[:400]))); g.goto(f"http://127.0.0.1:{srv.server_port}/t0.html?{sys.argv[2]}")
    for _ in range(300):
        if bad or g.evaluate("()=>!!window.__ready"): break
        g.wait_for_timeout(100)
    for o in json.loads(sys.argv[3]): r=g.evaluate(JS,o); print(sys.argv[1],sys.argv[2],{k:o[k] for k in o if k!="t"},"次数%d 中位 %.2f 九成五 %.2f 毫秒，三角形 %d 万"%(r[0],r[1],r[2],r[3]/1e4) if r else "没有计时扩展")
    b.close()
