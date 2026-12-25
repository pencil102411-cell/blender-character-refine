# 影厅截图：hall.py 输出名 '网址参数' [宽 高] [等几毫秒]
import sys; from playwright.sync_api import sync_playwright
out,q=sys.argv[1:3]; W,H=[int(x) for x in sys.argv[3:5]] if len(sys.argv)>4 else (1600,900); js=sys.argv[5] if len(sys.argv)>5 else None
with sync_playwright() as p:
    b=p.chromium.launch(headless=True,args=["--use-angle=d3d11","--enable-gpu","--ignore-gpu-blocklist"]); g=b.new_context(viewport={"width":W,"height":H}).new_page()
    g.on("console",lambda m:print("con",m.type,m.text[:1800]) if m.type in("error","warning") else None); g.on("pageerror",lambda e:print("err",str(e)[:1500]))
    g.goto("http://localhost:5173/?intro=0&debug=1&"+q); g.wait_for_function("window.__app&&window.__ready&&window.__app.seat.ready",timeout=70000); g.wait_for_timeout(2500)
    if js: g.evaluate(js); g.wait_for_timeout(2500)
    g.screenshot(path="s2/%s.png"%out); b.close()
