"""把正面参考图对齐到模型的正面渲染图：只做等比缩放加平移，不变形，所以对齐后剩下的差别就是模型的差别。
python photo_align.py 原图.png 渲染front.png points.json 输出前缀
points.json：{"参考图": [[x,y],…], "渲染图": [[x,y],…]}  两边同名点按同样顺序，至少 3 个。
  优先用瞳孔中心、内外眼角、鼻尖、嘴角这类不会因为脸型不对而移动的点；不要用下巴和脸颊（那正是要检查的地方）。
输出：前缀_orig.png（和渲染图同尺寸、已对齐的原图）、前缀.json（k、ox、oy：渲染像素 → 原图像素）
"""
import sys, json
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter as gf, map_coordinates as mc
from scipy.optimize import minimize

src, ren, pts, out = sys.argv[1:5]
O, M = Image.open(src).convert("RGB"), Image.open(ren).convert("RGB")
W, H = M.size
p = json.load(open(pts, encoding="utf-8"))
a, b = np.array(p["参考图"], float), np.array(p["渲染图"], float)
if len(a) != len(b) or len(a) < 3:
    raise SystemExit("两边的点数要相同，至少 3 个")
A = np.zeros((2 * len(b), 3))
A[0::2, 0], A[0::2, 1], A[1::2, 0], A[1::2, 2] = b[:, 0], 1, b[:, 1], 1
k, ox, oy = np.linalg.lstsq(A, a.ravel(), rcond=None)[0]
res = np.hypot(*(b * k + [ox, oy] - a).T) / k
print("手点对齐：每个点差多少渲染像素", res.round(1).tolist())

# 用五官的边缘再精修一次。只看五官那一块，轮廓和头发不参与
lum = lambda im: np.asarray(im.convert("L"), float) / 255
lo, hi = b.min(0), b.max(0)
mg = (hi - lo).max() * .18
x0, y0, x1, y1 = [int(v) for v in np.clip([lo[0] - mg, lo[1] - mg, hi[0] + mg, hi[1] + mg], 0, [W - 1, H - 1, W - 1, H - 1])]
st = max(1, (x1 - x0) // 260)
yy, xx = np.mgrid[y0:y1:st, x0:x1:st].astype(float)


def edge(im, s):
    g = np.log(gf(im, s) + .03)
    return np.hypot(*np.gradient(g))


s0 = 2.5
Em = mc(edge(lum(M), s0), [yy, xx], order=1)
Eo = edge(lum(O), s0 * k)
nz = lambda e: (e - e.mean()) / (e.std() + 1e-9)


def cost(q):
    kk, tx, ty = k * np.exp(q[0]), ox + q[1] * k, oy + q[2] * k
    e = mc(Eo, [yy * kk + ty, xx * kk + tx], order=1, mode="nearest")
    return -(nz(e) * nz(Em)).mean()


c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
best = min((minimize(lambda q: cost([q[0], q[1] - c[0] * (np.exp(q[0]) - 1), q[2] - c[1] * (np.exp(q[0]) - 1)]), [0, dx, dy], method="Nelder-Mead",
                     options={"initial_simplex": [[0, dx, dy], [.015, dx, dy], [0, dx + 4, dy], [0, dx, dy + 4]], "xatol": 1e-4, "fatol": 1e-6}) for dx in (-3, 3) for dy in (-3, 3)), key=lambda r: r.fun)
q = best.x
sh = np.hypot(q[1], q[2])
print(f"相关度：手点 {-cost([0, 0, 0]):.3f} → 精修 {-best.fun:.3f}；缩放 {np.exp(q[0]):.4f} 倍，平移 {q[1]:.1f}, {q[2]:.1f} 像素")
if abs(q[0]) < .06 and sh < 25 and -best.fun > -cost([0, 0, 0]):
    k2 = k * np.exp(q[0])
    ox, oy, k = ox + (q[1] - c[0] * (np.exp(q[0]) - 1)) * k, oy + (q[2] - c[1] * (np.exp(q[0]) - 1)) * k, k2
else:
    print("精修跑偏了，保留手点结果；检查点得准不准")
O.transform((W, H), Image.AFFINE, (k, 0, ox, 0, k, oy), Image.BICUBIC).save(out + "_orig.png")
json.dump({"k": k, "ox": ox, "oy": oy, "size": [W, H], "原图": src}, open(out + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("已写", out + "_orig.png")
