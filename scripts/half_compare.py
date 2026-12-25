"""一眼看出哪里不像：原图 | 模型 | 左原右模 | 左模右原，带刻度线，可叠轮廓线。
python half_compare.py 对齐后的原图.png 渲染.png 输出.png [--crop x0,y0,x1,y1] [--lines ref.json] [--zoom 2]
--lines：ref.json 里的每条线（[[x,y],…]，渲染图像素坐标）都画到四格上，例如原图下颌线、领口线
"""
import sys, json
from PIL import Image, ImageDraw

a = sys.argv[1:]
opt = {"--crop": None, "--lines": None, "--zoom": "2"}
for k in list(opt):
    if k in a:
        i = a.index(k)
        opt[k] = a[i + 1]
        del a[i:i + 2]
A, M = [Image.open(p).convert("RGB") for p in a[:2]]
if A.size != M.size:
    raise SystemExit(f"两张图尺寸不同 {A.size} {M.size}，先跑 photo_align.py")
z = float(opt["--zoom"])
x0, y0, x1, y1 = [int(float(v)) for v in opt["--crop"].split(",")] if opt["--crop"] else (0, 0, *A.size)
w, h = round((x1 - x0) * z), round((y1 - y0) * z)
A, M = [im.crop((x0, y0, x1, y1)).resize((w, h), Image.LANCZOS) for im in (A, M)]
c1, c2 = M.copy(), A.copy()
half = (0, 0, w // 2, h)
c1.paste(A.crop(half), (0, 0))
c2.paste(M.crop(half), (0, 0))
o = Image.new("RGB", (w * 4 + 18, h), (20, 20, 20))
for i, im in enumerate((A, M, c1, c2)):
    o.paste(im, (i * (w + 6), 0))
d = ImageDraw.Draw(o)
step = 20 if h / z < 500 else 50
for y in range((y0 // step + 1) * step, y1, step):
    Y = (y - y0) * z
    d.line([(0, Y), (o.width, Y)], fill=(70, 150, 150) if y % (step * 5) else (0, 230, 230))
    if y % (step * 5) == 0:
        d.text((3, Y + 1), str(y), fill=(0, 255, 255))
if opt["--lines"]:
    col = [(0, 255, 60), (255, 220, 0), (255, 80, 220), (80, 160, 255)]
    L = {k: v for k, v in json.load(open(opt["--lines"], encoding="utf-8")).items() if isinstance(v, list) and v and isinstance(v[0], list)}
    for j, (n, P) in enumerate(L.items()):
        for i in range(4):
            d.line([((x - x0) * z + i * (w + 6), (y - y0) * z) for x, y in P], fill=col[j % 4], width=2)
        d.text((60 + 110 * j, 3), n, fill=col[j % 4], font=None if n.isascii() else __import__("PIL.ImageFont", fromlist=["x"]).truetype("msyh.ttc", 16))
o.save(a[2])
print(a[2], o.size)
