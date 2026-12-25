"""大面积的明暗和肤色差多少：原图 ÷ 模型渲染 的低频比值。只含大过渡，不搬细节。
python tone_ratio.py 对齐后的原图.png 渲染.png masks.json 输出前缀 [--sigma 10,60] [--clip 0.36,1.6]
masks.json：{"用": [[[x,y],…]], "不用": [[[x,y],…]]}  “用”圈脸或脖子的皮肤，“不用”圈眼睛、嘴唇、鼻孔、碎发。脸和脖子分两次跑，不要一起算。
输出：前缀.npy（H×W×3 的乘数，线性空间）、前缀.png（原图 | 模型 | 校过的模型）
"""
import sys, json
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter as gf

a = sys.argv[1:]
opt = {"--sigma": "10,60", "--clip": "0.36,1.6"}
for k in list(opt):
    if k in a:
        i = a.index(k)
        opt[k] = a[i + 1]
        del a[i:i + 2]
s1, s2 = map(float, opt["--sigma"].split(","))
c0, c1 = map(float, opt["--clip"].split(","))
lin = lambda x: np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)
srgb = lambda x: np.where(x <= .0031308, x * 12.92, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055)
O, M = [lin(np.asarray(Image.open(p).convert("RGB"), float) / 255) for p in a[:2]]
if O.shape != M.shape:
    raise SystemExit("两张图尺寸不同，先跑 photo_align.py")
mk = json.load(open(a[2], encoding="utf-8"))


def poly(P, s=0):
    i = Image.new("L", (O.shape[1], O.shape[0]))
    g = ImageDraw.Draw(i)
    for q in P:
        g.polygon([tuple(v) for v in q], fill=255)
    v = np.asarray(i, float) / 255
    return gf(v, s) if s else v


w = poly(mk["用"]) * (1 - np.clip(poly(mk.get("不用", []), 3), 0, 1))


def ratio(s):
    W = gf(w, s) + 1e-5
    return np.stack([(gf(O[..., k] * w, s) / W + .004) / (gf(M[..., k] * w, s) / W + .004) for k in range(3)], -1), W


r1, W1 = ratio(s1)
r2, _ = ratio(s2)
t = np.clip(W1 * 3, 0, 1)[..., None]
raw = r1 * t + r2 * (1 - t)
R = np.clip(raw, c0, c1)
q = w > .5
Y = lambda im: im[q] @ [.2126, .7152, .0722]
print("比值 3% / 中位 / 97%：", np.percentile(R[q], [3, 50, 97], axis=0).round(2).tolist())
hit = float(((raw < c0) | (raw > c1)).any(-1)[q].mean())
if hit > .01:
    print(f"注意：{hit:.0%} 的像素撞到上下限，多半是灯光或底色差太多，先调那边再校")
soft = np.clip(gf(w, 6), 0, 1)[..., None]
F = M * (1 + (R - 1) * soft)
print(f"亮度平均差（0–255）：校前 {np.abs(srgb(Y(O)) - srgb(Y(M))).mean() * 255:.1f} → 校后 {np.abs(srgb(Y(O)) - srgb(Y(F))).mean() * 255:.1f}")
np.save(a[3] + ".npy", R.astype("f4"))
Image.fromarray((np.hstack([srgb(np.clip(x, 0, 1)) for x in (O, M, F)]) * 255 + .5).astype("u1")).save(a[3] + ".png")
