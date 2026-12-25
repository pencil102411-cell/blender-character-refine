"""下颌和脸颊轮廓自动贴合参考图：量差值 → 推顶点 → 再量，来回几次。多出来的收，不够的补，五官不动。
python fit_contour.py mesh.npz ref.json views.json 视角名 输出.npz [选项]
  --iters 7        来回次数
  --band 80        只动轮廓内侧这么宽的一条（像素）
  --depth 450      从轮廓往后多深开始渐隐（像素，约等于头深的四成），别带动后脑
  --skip hair      mesh.npz 里的布尔数组名：这些点不参与量也不会被推。头发挡在脸前面时才需要；头发在脸后面不用
  --window 18      只在原图轮廓内外这么多像素里找边
  --limit 15       开头差值超过这么多像素的角度不推，只报出来：多半量到了耳朵、头发，或者对位错了；一个点总共也不会推过这个距离
  --keep "x,y,r"   这个圆里不动，可写多次；嘴一定要护，例如 --keep "500,697,70"
ref.json、中心和下颌点的写法见 contour_error.py；坐标是 render_views.py 那个视角的像素。
结果用 mesh_io.py write 写回，再重新出图和量一次，以重新渲染的结果为准。
"""
import sys, json, os
sys.dont_write_bytecode = True
import numpy as np
from scipy.ndimage import map_coordinates as mc, gaussian_filter1d as g1, grey_closing
from scipy.signal import medfilt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mesh_lib as m
from views import load_views, basis, wh

a = sys.argv[1:]
opt, keep = {"--iters": 7, "--band": 80., "--depth": 450., "--skip": None, "--jump": 14.5, "--window": 18., "--limit": 15.}, []
i = 0
pos = []
while i < len(a):
    if a[i] == "--keep":
        keep.append([float(q) for q in a[i + 1].split(",")])
        i += 2
    elif a[i] in opt:
        opt[a[i]] = a[i + 1] if a[i] == "--skip" else type(opt[a[i]])(float(a[i + 1]))
        i += 2
    else:
        pos.append(a[i])
        i += 1
src, refp, views, vn, out = pos
d = dict(np.load(src))
cfg, VV = load_views(views)
v_ = VV[vn]
W, H = wh(v_)
D, R, U = basis(cfg.get("front", "-Y"), v_["az"], v_["el"])
px, T = v_["size"] / H, np.array(v_["t"], float)
ref = json.load(open(refp, encoding="utf-8"))
C, J = np.array(ref["中心"], float), np.array(ref["下颌"], float)
q = J - C
ang = np.degrees(np.arctan2(q[:, 1], q[:, 0]))
ang = np.where(ang < -90, ang + 360, ang)
o = np.argsort(ang)
AN = np.arange(np.ceil(ang.min()), ang.max() + .01, 2.)
RO = g1(np.interp(AN, ang[o], np.hypot(*q.T)[o]), 1.)

V, F, inv = m.weld(d["v"], d["t"])
skip = np.zeros(len(V), bool)
if opt["--skip"]:
    np.logical_or.at(skip, inv, d[opt["--skip"]].astype(bool))
P2 = lambda X: np.stack([(X - T) @ R / px + W / 2, H / 2 - (X - T) @ U / px], 1)
xy = P2(V)
rmax = RO.max() + opt["--window"] + 30
near = (np.hypot(*(xy - C).T) < rmax) & ((V - T) @ D > -.5 * cfg["head"]["size"] * 1.5)
f = F[near[F].all(1) & ~skip[F].any(1)]
used = np.unique(F[near[F].any(1)])  # 只在脸附近建邻接，几百万点的模型也不慢
mp = np.full(len(V), -1)
mp[used] = np.arange(len(used))
sub = F[(mp[F] >= 0).all(1)]
P = m.avg(m.adj(len(used), mp[sub]))
el = np.linalg.norm(V[f[:, 0]] - V[f[:, 1]], axis=1) / px
if len(el) and np.median(el) > 3.5:
    print(f"注意：脸附近的面太大（边长中位数 {np.median(el):.1f} 像素），贴不准；先用 mesh_io.py subdivide 加密")
print(f"{len(V)} 点，脸附近 {len(used)} 点；1 像素 = {px:.6f} 单位")
bw = np.array([(i, j, 6 - i - j) for i in range(7) for j in range(7 - i)]) / 6.


VOID = -1e9


def depth_map(X, st=1):
    """每个三角面撒 28 个点取最靠前的，等于一张深度图，不用开 Blender"""
    G = np.full((H // st + 1, W // st + 1), VOID)
    Q = np.einsum("kc,ncd->nkd", bw, X[f]).reshape(-1, 3)
    p = (P2(Q) / st).astype(int)
    ok = (p >= 0).all(1) & (p[:, 0] < G.shape[1]) & (p[:, 1] < G.shape[0])
    np.maximum.at(G, (p[ok, 1], p[ok, 0]), ((Q - T) @ D)[ok] / px)
    return grey_closing(G, size=(5, 5))  # 大三角面撒点有漏，补上小洞，不然会被当成脸的边；这个操作不会让边缘变胖


def measure(X, st=1):
    G = depth_map(X, st)
    r_ = np.full(len(AN), np.nan)
    for i, t in enumerate(np.radians(AN)):
        r = np.arange(max(5, RO[i] - opt["--window"]), RO[i] + opt["--window"], 1.)
        z = mc(G, [(C[1] + r * np.sin(t)) / st - .5, (C[0] + r * np.cos(t)) / st - .5], order=0)
        dr = np.where(z[3:] < -1e8, np.where(z[:-3] < -1e8, 0, 55), np.clip(z[:-3] - z[3:], 0, 136))  # 外面是空的只算小断层，不然会越过下巴停在脖子边上
        j = np.where((dr > opt["--jump"]) & (dr >= .6 * dr.max()))[0]
        if len(j):
            r_[i] = r[j[-1]]  # 撒点会让边缘胖半个像素，正好抵掉取样间隔的一半
    ok = ~np.isnan(r_)
    if ok.sum() < len(AN) * .5:
        raise SystemExit(f"只在 {ok.sum()}/{len(AN)} 条射线上找到边：检查视角、下颌点，和 --skip 有没有把头发排除")
    r_ = np.interp(AN, AN[ok], r_[ok])
    e = r_ - RO
    e2 = medfilt(np.pad(e, 4, mode="edge"), 9)[4:-4]
    e = np.where(np.abs(e - e2) > 3.5, e2, e)
    z = G[np.clip(((C[1] + (r_ - 7) * np.sin(np.radians(AN))) / st).astype(int), 0, G.shape[0] - 1), np.clip(((C[0] + (r_ - 7) * np.cos(np.radians(AN))) / st).astype(int), 0, G.shape[1] - 1)]
    return r_, e, g1(np.where(z < -1e8, np.median(z[z > -1e8]), z), 2.5)


X = V.copy()
trust = None
for k in range(int(opt["--iters"]) + 1):
    rm, e, xj = measure(X)
    if trust is None:
        bad = np.abs(e) > opt["--limit"]
        if bad.mean() > .4:
            raise SystemExit(f"四成以上的角度差值超过 {opt['--limit']:.0f} 像素，先查对位、中心点和 --skip，不要硬推")
        if bad.any():
            print("差得太多、这次不推的角度（0=图右，90=正下）：", AN[bad].astype(int).tolist())
        trust = g1((~np.convolve(bad, np.ones(3), "same").astype(bool)).astype(float), 1.5)
        trust[bad] = 0
    ok_ = trust > .5
    print(f"第 {k} 次：平均 {np.abs(e[ok_]).mean():.2f} 像素，最大 {np.abs(e[ok_]).max():.1f}（{AN[ok_][np.abs(e[ok_]).argmax()]:.0f}°）")
    if k == int(opt["--iters"]):
        break
    Y = X[used]
    s = P2(Y)
    an = np.degrees(np.arctan2(*(s - C).T[::-1]))
    an = np.where(an < -90, an + 360, an)
    z = np.interp(an, AN, xj) - (Y - T) @ D / px
    w = m.ss(opt["--depth"], opt["--depth"] * .35, z) * m.ss(-opt["--depth"] * 1.5, -opt["--depth"] * .8, -z) * ~skip[used]
    for x0, y0, r0 in keep:
        w = w * m.ss(r0 * .75, r0 * 1.25, np.hypot(s[:, 0] - x0, s[:, 1] - y0))
    out_side = m.ss(12, 4, np.hypot(*(s - C).T) - np.interp(an, AN, rm))  # 轮廓外面的脖子、衣服不跟着走
    X[used] += m.push_contour(P, s, C, AN, -g1(e, 1.) * trust, rm, px, band=opt["--band"], up=U, right=R, depth=w * out_side, iters=6)
    tot = X[used] - V[used]
    ln = np.linalg.norm(tot, axis=1, keepdims=True)
    X[used] = V[used] + tot * np.minimum(1, opt["--limit"] * px / np.maximum(ln, 1e-12))
mv = np.abs(X - V).max(1)
d["v"] = d["v"].astype(float) + (X - V)[inv]
np.savez(out, **d)
print(f"挪动 {int((mv > 1e-6).sum())} 点，最多 {mv.max() / px:.1f} 像素；已写 {out}")
