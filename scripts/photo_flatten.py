"""贴脸之前先把参考图里“打上去的光”压平，不然到了 Blender 里再打一次灯，就是双重阴影，侧面会露馅。
只压大面积明暗，五官、皮肤纹理、妆面不动。
python photo_flatten.py 对齐后的原图.png masks.json 输出.png [--strength 0.78] [--gain 1.0]
masks.json 和 tone_ratio.py 用同一份：“用”圈脸部皮肤，“不用”圈眼、眉、唇、鼻孔。
"""
import sys, json
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter as gf

a = sys.argv[1:]
opt = {"--strength": .78, "--gain": 1.}
for k in list(opt):
    if k in a:
        i = a.index(k)
        opt[k] = float(a[i + 1])
        del a[i:i + 2]
I = np.asarray(Image.open(a[0]).convert("RGB"), float) / 255
H, W = I.shape[:2]
lin = np.where(I <= .04045, I / 12.92, ((I + .055) / 1.055) ** 2.4)
Y = lin @ [.2126, .7152, .0722]
mk = json.load(open(a[1], encoding="utf-8"))


def poly(P, s=0):
    i = Image.new("L", (W, H))
    g = ImageDraw.Draw(i)
    for q in P:
        g.polygon([tuple(v) for v in q], fill=255)
    v = np.asarray(i, float) / 255
    return gf(v, s) if s else v


face = poly(mk["用"])
xs = np.where(face.any(0))[0]
k = (xs.max() - xs.min()) / 840  # 原参数按脸宽 840 像素调的
w = face * (1 - np.clip(poly(mk.get("不用", []), 4 * k) * 1.3, 0, 1))
lg = np.log(Y + 1e-4)
low = lambda s: gf(lg * w, s * k) / (gf(w, s * k) + 1e-6)
L, tgt = .5 * low(28) + .5 * low(70), np.average(lg, weights=w)
soft = poly(mk["用"], 22 * k) * np.clip(gf(w, 45 * k) * 6, 0, 1)
o = lin * np.exp((tgt - L) * opt["--strength"] * soft)[..., None] * opt["--gain"]
y = o @ [.2126, .7152, .0722]
hi = 1.77 * np.exp(tgt)  # 比这张脸的平均亮度高出七成多才算高光，深浅肤色都适用
cap = np.where(y > hi, hi + (y - hi) * .18, y) / np.maximum(y, 1e-6)  # 皮肤上的高光点压掉八成，交给 Blender 的灯去打
e = poly(mk.get("不用", []), 4 * k)  # 眼睛里的高光点留着，眼神靠它
o = np.clip(o * (1 + (cap - 1) * soft * (1 - e))[..., None], 0, 1)
sd = lambda im: np.sqrt(np.average((gf(np.log(im @ [.2126, .7152, .0722] + 1e-4) * w, 28 * k) / (gf(w, 28 * k) + 1e-6) - tgt) ** 2, weights=w))
print(f"大面积明暗起伏（对数）：{sd(lin):.3f} → {sd(o):.3f}")
Image.fromarray((np.where(o <= .0031308, o * 12.92, 1.055 * np.maximum(o, 1e-9) ** (1 / 2.4) - .055) * 255 + .5).astype("u1")).save(a[2])
