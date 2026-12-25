"""拼对比图，给用户验收用。
python contact_sheet.py 输出.png 列数 每格高度 "标签=图.png" "标签=图.png#x0,y0,x1,y1" …
#x0,y0,x1,y1 是裁切范围（原图像素）。比例要对齐：同一行的头要一样大，否则用户会以为脸型变了。
"""
import sys, re, os
from PIL import Image, ImageDraw, ImageFont

out, cols, H = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
cells = []
for t in sys.argv[4:]:
    n, p = t.split("=", 1)
    m = re.match(r"(.*)#([\d.,-]+)$", p)
    im = Image.open(m[1] if m else p).convert("RGB")
    if m:
        im = im.crop(tuple(int(float(v)) for v in m[2].split(",")))
    cells.append((n, im.resize((round(im.width * H / im.height), H), Image.LANCZOS)))
W, g, T = max(c.width for _, c in cells), 12, 50
rows = -(-len(cells) // cols)
o = Image.new("RGB", (cols * (W + g) + g, rows * (H + T + g) + g), (28, 28, 30))
f = next((ImageFont.truetype(p, 28) for p in ("C:/Windows/Fonts/msyh.ttc", "/System/Library/Fonts/PingFang.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc") if os.path.exists(p)), None)
d = ImageDraw.Draw(o)
for i, (n, c) in enumerate(cells):
    x, y = g + i % cols * (W + g), g + i // cols * (H + T + g)
    d.text((x + 4, y + 6), n, font=f, fill=(235, 235, 235))
    o.paste(c, (x + (W - c.width) // 2, y + T))
o.save(out)
print(out, o.size)
