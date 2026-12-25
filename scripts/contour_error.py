"""量脸型轮廓差几个像素：从脸中心向外每隔几度打一条射线，模型按深度断层找边，和原图上读出来的轮廓线比。
python contour_error.py front_depth.npy ref.json 输出.png [底图.png] [--jump 14.5] [--window 18] [--step 2]
ref.json：{"中心": [x,y], "下颌": [[x,y],…]}  坐标是对齐后的渲染像素；下颌点沿轮廓从一侧耳下点到另一侧，20 个以上，放大原图读。
--jump   往外走 3 像素，深度变远超过这么多像素才算边（深度图的单位也是像素）
--window 只在原图轮廓内外这么多像素里找
正数 = 模型比原图宽/长（多出来的肉），负数 = 不够。
输出 .json 里有每个角度的差值，可以直接拿去推顶点。
"""
import sys, json
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates as mc, gaussian_filter1d as g1
from scipy.signal import medfilt

a = sys.argv[1:]
opt = {"--jump": 14.5, "--window": 18., "--step": 2.}
for k in list(opt):
    if k in a:
        i = a.index(k)
        opt[k] = float(a[i + 1])
        del a[i:i + 2]
D = np.load(a[0]).astype(float)
R = json.load(open(a[1], encoding="utf-8"))
C, J = np.array(R["中心"], float), np.array(R["下颌"], float)
far = np.nanmax(D[np.isfinite(D)]) + 2000
D[~np.isfinite(D)] = far
d = J - C
ang = np.degrees(np.arctan2(d[:, 1], d[:, 0]))  # 图上 0=右 90=正下
ang = np.where(ang < -90, ang + 360, ang)
rad = np.hypot(*d.T)
o = np.argsort(ang)
ang, rad = ang[o], rad[o]
AN = np.arange(np.ceil(ang[0]), ang[-1] + .01, opt["--step"])
ref = g1(np.interp(AN, ang, rad), 1.)
got = np.full(len(AN), np.nan)
w = opt["--window"]
for i, t in enumerate(np.radians(AN)):
    r = np.arange(ref[i] - w - 3, ref[i] + w + 3, .5)
    z = mc(D, [C[1] + r * np.sin(t) - .5, C[0] + r * np.cos(t) - .5], order=0, mode="nearest")
    dr = np.clip(z[6:] - z[:-6], 0, 136)  # 往外走突然变远 = 出了脸的边
    j = np.where((dr > opt["--jump"]) & (dr >= .6 * dr.max()))[0]
    if len(j):
        got[i] = r[j[-1]] + .25  # 取最外面的大断层；取第一个会停在脸颊的陡坡上
df = got - ref
ok = ~np.isnan(df)
if ok.sum() < 5:
    raise SystemExit("找到的边太少：检查深度图、中心点和 --jump")
fill = np.interp(AN, AN[ok], df[ok])
bad = np.abs(fill - medfilt(np.pad(fill, 4, mode="edge"), 9)[4:-4]) > 3.5  # 单条射线误读（碎发、耳环）会推出一个坑，剔掉
use = ok & ~bad
e = df[use]
print(f"射线 {len(AN)} 条，有效 {use.sum()}，剔除误读 {int((ok & bad).sum())}")
print(f"平均误差 {np.abs(e).mean():.2f} 像素，最大 {np.abs(e).max():.1f}（{AN[use][np.abs(e).argmax()]:.0f}°），整体偏 {e.mean():+.2f}")
for n, lo, hi in (("图右脸颊", -90, 35), ("图右下颌", 35, 75), ("下巴", 75, 105), ("图左下颌", 105, 145), ("图左脸颊", 145, 270)):
    q = use & (AN >= lo) & (AN < hi)
    if q.any():
        print(f"  {n}：平均 {df[q].mean():+.1f}，最大 {df[q][np.abs(df[q]).argmax()]:+.1f}")
json.dump({"角度": AN.tolist(), "原图半径": ref.tolist(), "模型半径": [None if np.isnan(v) else float(v) for v in np.where(use, got, np.nan)], "差": [None if not u else float(v) for u, v in zip(use, df)]}, open(a[2].rsplit(".", 1)[0] + ".json", "w", encoding="utf-8"), ensure_ascii=False)
if len(a) > 3:
    im = Image.open(a[3]).convert("RGB")
else:
    n = D < far - 1000
    v = np.where(n, 1 - (D - D[n].min()) / (np.percentile(D[n], 90) - D[n].min() + 1e-9), 0).clip(0, 1)
    im = Image.fromarray((v * 200 + 20).astype("u1")).convert("RGB")
g = ImageDraw.Draw(im)
P = lambda rr, q: [(C[0] + x * np.cos(t), C[1] + x * np.sin(t)) for x, t in zip(rr[q], np.radians(AN[q]))]
g.line(P(ref, use | True), fill=(0, 255, 60), width=2)
g.line(P(got, use), fill=(255, 60, 60), width=2)
g.text((8, 8), "green=reference  red=model", fill=(255, 255, 255))
im.save(a[2])
