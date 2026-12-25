"""上网站第 3 步：在真浏览器里拍一圈、甩一甩、量帧时间，拼成一张检查图。
python web_check.py 网址 输出.png [--size 1920x1080] [--phone] [--flick 600] [--perf]

页面要在 window.__view 上挂：ready、failed、level、set({turn, tilt, zoom})、tick(秒, 每秒转几度)、finish()、stats()、paused（模板 viewer.js 里已经有）。
默认拍：全身每 45° 一张、脸 0/±35/±90、甩头中的几帧。--perf 报每个景别一帧几毫秒（含等显卡画完）。
没有显卡的机器上数字偏慢很多，看相对变化。同一时间别跑两份，会互相拖慢。
"""
import argparse, io, math, time
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

a = argparse.ArgumentParser()
a.add_argument("url"); a.add_argument("out")
a.add_argument("--size", default="900x1100"); a.add_argument("--phone", action="store_true")
a.add_argument("--flick", type=float, default=600); a.add_argument("--perf", action="store_true")
a.add_argument("--views", help='只拍这些：[[转,仰,拉近],…]')
o = a.parse_args()
W, H = map(int, o.size.split("x"))
import json
views = json.loads(o.views) if o.views else [[t, 0, 0] for t in range(0, 360, 45)] + [[t, 0, 1] for t in (0, 35, -35, 90, -90)] + [[30, 20, .5], [180, 0, .5], [0, -12, .5]]
errors, shots = [], []
with sync_playwright() as p:
    b = p.chromium.launch(headless=True, args=["--use-angle=d3d11", "--enable-gpu", "--ignore-gpu-blocklist"] if __import__("os").name == "nt" else ["--enable-gpu", "--ignore-gpu-blocklist"])
    c = b.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True, has_touch=True) if o.phone else b.new_context(viewport={"width": W, "height": H})
    g = c.new_page()
    g.on("pageerror", lambda e: errors.append(str(e)[:600]))
    g.on("console", lambda m: errors.append(m.text[:600]) if m.type in ("error", "warning") else None)
    g.on("response", lambda r: errors.append(f"{r.status} {r.url}") if r.status >= 400 else None)
    t0 = time.time()
    try:
        g.goto(o.url, timeout=30000)
        g.wait_for_function("window.__view && (window.__view.ready || window.__view.failed)", timeout=45000)
        why, level = g.evaluate("()=>[__view.failed || '', __view.level || 'full']")
    except Exception as e:            # 着色器、three.js 没放好也走这里
        why, level = f"网址打不开，或等了 45 秒还没好：{str(e).splitlines()[0]}", "none"
    if why:
        errors.append(why)
        try:
            shown = g.evaluate("()=>document.body.innerText").strip()
        except Exception:
            shown = ""
        print("没加载完整：", why, "页面上写着：", shown or "（空的）", "报错：", *errors[:-1], sep="\n  ")
        if level == "none":
            b.close()
            raise SystemExit(1)
        print("只有小的那份，接着用它拍")
    print("到齐用时", round(time.time() - t0, 1), "秒；显卡：", g.evaluate("()=>{const x=document.createElement('canvas').getContext('webgl2'),e=x.getExtension('WEBGL_debug_renderer_info');return e?x.getParameter(e.UNMASKED_RENDERER_WEBGL):'未知'}"))
    g.evaluate("()=>{__view.paused=true}")

    def snap(label):
        shots.append((label, Image.open(io.BytesIO(g.screenshot())).convert("RGB")))

    draw = "requestAnimationFrame(()=>{__view.tick(0);d()})"      # 画和截图要落在同一帧，不然截到上一张
    for t, e, z in views:
        g.evaluate(f"()=>new Promise(d=>{{__view.set({{turn:{t},tilt:{e},zoom:{z}}});{draw}}})")
        snap(f"{t}° 仰{e} 近{z}")
    if o.flick:
        g.evaluate("()=>__view.set({turn:0,tilt:0,zoom:.45})")
        for k, (sec, spin) in enumerate(((.12, o.flick), (.14, o.flick), (.12, -o.flick * 1.5), (.2, 0))):
            g.evaluate(f"()=>new Promise(d=>{{for(let i=0;i<{round(sec * 60)};i++)__view.tick(1/60,{spin});{draw}}})")
            snap(f"甩 {k + 1}：{spin:.0f}°/秒")
            print("甩", k + 1, g.evaluate("()=>__view.stats()"))
        rest = g.evaluate("()=>{for(let i=0;i<360;i++)__view.tick(1/60,0);return __view.stats()}")
        print("停 6 秒后", rest)
        if rest.get("发梢最远", 0) > .001:
            errors.append(f"头发没回到原位：{rest}")
    if o.perf:
        for name, z, t in (("全身", 0, 0), ("半身", .45, 40), ("背面半身", .45, 180), ("脸", 1, 0)):
            ms = g.evaluate(f"""async()=>{{__view.set({{turn:{t},tilt:0,zoom:{z}}});const run=n=>{{const s=performance.now();for(let i=0;i<n;i++)__view.tick(1/60,40);__view.finish();return(performance.now()-s)/n}};run(10);const r=[];for(let i=0;i<5;i++)r.push(run(20));return r.sort((a,b)=>a-b)[2]}}""")
            print(name, round(ms, 2), "毫秒一帧", g.evaluate("()=>__view.stats()"))
    b.close()
cols = min(6, len(shots))
w = 2400 // cols
h = round(w * shots[0][1].height / shots[0][1].width)
sheet = Image.new("RGB", (w * cols, h * math.ceil(len(shots) / cols)), (30, 30, 30))
d = ImageDraw.Draw(sheet)
from pathlib import Path
from PIL import ImageFont
font = next((ImageFont.truetype(f, 20) for f in ("C:/Windows/Fonts/msyh.ttc", "/System/Library/Fonts/PingFang.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc") if Path(f).exists()), ImageFont.load_default())
for i, (label, im) in enumerate(shots):
    x, y = i % cols * w, i // cols * h
    sheet.paste(im.resize((w, h), Image.LANCZOS), (x, y))
    d.text((x + 8, y + 6), label, fill=(255, 220, 120), font=font)
sheet.save(o.out)
print("检查图", o.out, sheet.size)
print("报错", errors or "没有")
raise SystemExit(1 if errors else 0)
