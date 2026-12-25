"""上网站第 2 步：抽毛、烘遮光、选引导发、压缩打包。
python web_pack.py web_config.json 导出目录 输出目录

输出 名字-base.bin（全部网格 + 前几档毛，先下）、名字-full.bin（剩下的毛，特写才下）、各自的 .gz、贴图 webp（大的另存一份带 _s 的小图先下）、名字_floor.webp（地面影子）、viewer.json（告诉网页叫什么名字）。
输出目录里没有网页时，把 assets/web-viewer 一起复制过去；three.js 要自己放。
遮光：把网格和毛填进体素，每个点朝 8 个方位和天空各走一遍，算出还剩几成光。人绕竖轴转、灯不动，网页里按灯在哪个方位插值，所以转到哪儿影子都对。
压缩：位置 16 位、存和上一个的差、高低字节分开、按空间位置排序，gzip 才压得动。文件头带版本、总长和两份的配套校验。
打包完会自己解开核对一遍，对不上就报错。
"""
import gzip, io, json, shutil, struct, sys, time, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.cluster.vq import kmeans2
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

Image.MAX_IMAGE_PIXELS = None
MAGIC, VERSION = b"HERO", 1
cfg, D, OUT = json.loads(Path(sys.argv[1]).read_text(encoding="utf8")), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
for old in [*OUT.glob(f"{cfg['name']}_*.webp"), *OUT.glob(f"{cfg['name']}-*.bin*")]:
    old.unlink()                      # 上一次打包的，免得删掉的物体还留着贴图
index = json.loads((D / "index.json").read_text(encoding="utf8"))
safe = lambda n: "".join(c if c.isalnum() or c in "_-" else "_" for c in n)
rng = np.random.default_rng(5)
t0 = time.time()
say = lambda *a: print(f"{time.time() - t0:5.1f}s", *a, flush=True)
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
F = {"+X": (1, 0, 0), "-X": (-1, 0, 0), "+Y": (0, 1, 0), "-Y": (0, -1, 0)}[cfg["front"]]
AXES = np.array([(-F[1], F[0], 0), (0, 0, 1), F], "f8")
TIERS, FIRST = cfg.get("tiers", [.17, .35, .65, 1.]), cfg.get("base_tiers", 1)

# ---------------------------------------------------------------- 读
meshes = [{**m, **{k: v for k, v in np.load(D / f"m_{m['tag']}.npz").items()}} for m in index["meshes"]]
hair = {n: {k: v.astype("f4") for k, v in np.load(D / f"h_{safe(n)}.npz").items()} for n in index["strands"]}
every = np.concatenate([m["P"] for m in meshes] + [h["X"][::50].reshape(-1, 3) for h in hair.values()])
low, high = every.min(0), every.max(0)
tall = float(high[1] - low[1])
say("网格", len(meshes), "件，毛", {n: h["X"].shape[:2] for n, h in hair.items()}, "高", round(tall, 3), "单位")

# ---------------------------------------------------------------- 体素
V = cfg.get("voxel") or tall / 280
lo = low - .06 * tall
dim = np.ceil((high + .06 * tall - lo) / V).astype(int)
if dim.prod() > 4e7:
    raise SystemExit(f"体素太多 {dim}，把 voxel 调大")


def splat(X, R, gain):
    total = np.zeros(int(dim.prod()), "f4")
    for a in range(0, len(X), 100000):
        x, r = X[a:a + 100000], R[a:a + 100000]
        area = np.linalg.norm(np.diff(x, axis=1), axis=2) * (r[:, 1:] + r[:, :-1])
        i = (((x[:, 1:] + x[:, :-1]) / 2 - lo) / V).astype(int).reshape(-1, 3)
        ok = ((i >= 0) & (i < dim)).all(1)
        total += np.bincount(np.ravel_multi_index(i[ok].T, dim), area.ravel()[ok], total.size).astype("f4")
    return total.reshape(dim) / V ** 3 * gain


shell = np.zeros(dim, bool)
for m in meshes:
    if m["alpha"] < .9:               # 镜片、纱这类透明的不挡光
        continue
    c = m["P"][m["F"]].astype("f8")
    area = np.linalg.norm(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), axis=1) / 2
    p = rng.choice(len(c), int(area.sum() / V ** 2 * 14) + 100, p=area / area.sum())
    q = np.einsum("ijk,ij->ik", c[p], rng.dirichlet((1, 1, 1), len(p)))
    shell[tuple(((q - lo) / V).astype(int).T)] = True
density = sum((splat(h["X"], h["R"], cfg["strands"][n].get("density", .5 if cfg["strands"][n].get("kind") == "fur" else .35)) for n, h in hair.items()), np.zeros(dim, "f4"))
sigma = gaussian_filter(np.where(shell, .94 / V, density), .6).astype("f4")
say("体素", dim, "每格", round(V, 5))
STEPS = V * 1.25 * 1.3 ** np.arange(16)
AT = np.cumsum(STEPS) - STEPS * .5 + V * .8


def through(Q, d, at=AT, steps=STEPS):
    """从 Q 朝 d 走出去，还剩几成光"""
    tau = np.zeros(len(Q), "f4")
    for t, s in zip(at, steps):
        tau += map_coordinates(sigma, ((Q + d * t - lo) / V - .5).T, order=1, mode="constant") * s
    return np.exp(-tau)


def march(Q, groups, **kw):
    dirs = [d for g in groups for d in g]
    with ThreadPoolExecutor(8) as ex:
        T = np.array(list(ex.map(lambda d: through(Q, d, **kw), dirs)))
    cut = np.cumsum([0] + [len(g) for g in groups])
    return np.stack([T[a:b].mean(0) for a, b in zip(cut, cut[1:])], 1).astype("f4")


EL = np.radians(cfg.get("light_elevation", 28))
# 第 i 个方位朝 i × 45°，从 +z（正前）往 +x 数，和网页里的 lightRing 同一套
polar = lambda az, el: np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
cone = lambda d, n, a: [unit(d + rng.normal(0, a, 3)) for _ in range(n)]
RING = [cone(polar(i * np.pi / 4, EL), 3, .16) for i in range(8)]
k = np.arange(18) + .5
SKY = [np.array([np.cos(a) * np.sqrt(1 - b * b), b, np.sin(a) * np.sqrt(1 - b * b)]) for a, b in zip(np.pi * (1 + 5 ** .5) * k, 1 - 2 * k / 18 * .72)]
light = lambda Q: march(Q, RING + [SKY])

# ---------------------------------------------------------------- 抽毛


def spread(root, count):
    """排一个先后：取前几成都是均匀的，原来密的地方仍然密。随机抽会一簇一簇的"""
    want = max(count * TIERS[0], 1)
    a, b = tall / 4000, tall / 4
    for _ in range(24):
        size = (a * b) ** .5
        cells = len(np.unique(np.floor(root / size).astype("i8") @ [1, 100003, 100003 ** 2]))
        a, b = (size, b) if cells > want else (a, size)
    key = np.floor(root / size).astype("i8") @ [1, 100003, 100003 ** 2]
    o = np.lexsort((rng.random(len(root)), key))
    _, first, inv, num = np.unique(key[o], return_index=True, return_inverse=True, return_counts=True)
    rank = np.arange(len(o)) - first[inv]
    return o[np.argsort((rank + rng.random(len(o))) / num[inv])][:count]


def resample(X, K):
    """按长度等分成 K 个点"""
    s = np.concatenate([np.zeros((len(X), 1)), np.cumsum(np.linalg.norm(np.diff(X[..., :3], axis=1), axis=2), 1)], 1)
    s /= s[:, -1:] + 1e-12
    out, row = np.empty((len(X), K, X.shape[2]), "f4"), np.arange(len(X))
    for j, v in enumerate(np.linspace(0, 1, K)):
        i = np.clip((s < v).sum(1), 1, X.shape[1] - 1)
        f = np.clip((v - s[row, i - 1]) / (s[row, i] - s[row, i - 1] + 1e-12), 0, 1)[:, None]
        out[:, j] = X[row, i - 1] * (1 - f) + X[row, i] * f
    return out


groups = []
for name, h in hair.items():
    c = cfg["strands"][name]
    moves = c.get("moves", c.get("kind", "hair") == "hair")      # 长发默认会甩，短毛不会
    N, K = len(h["X"]), c.get("points", 14 if moves else 5)
    n = min(c.get("count", 3000 if c.get("blend") else 36000 if moves else 54000), N)
    pick = spread(h["X"][:, 0].astype("f8"), n)
    Z = resample(np.concatenate([h["X"][pick], h["R"][pick][..., None]], 2), K)
    X, R, C = Z[..., :3], Z[..., 3].mean(1), h["C"][pick]
    tidy = c.get("tidy", 0)
    if tidy:                          # 直接抽出来加粗会又炸又碎：往周围同类毛的平均走向靠
        near = cKDTree(h["X"][:, 0]).query(X[:, 0], k=16, workers=-1)[1]
        off = resample(h["X"][near.ravel()], K).reshape(n, 16, K, 3)
        off -= off[:, :, :1]
        mean, own = off.mean(1), X - X[:, :1]
        size = np.median(np.linalg.norm(np.diff(off, axis=2), axis=3).sum(2), 1) * np.clip(rng.normal(1, .1, n), .75, 1.25)
        o = mean * tidy + own * (1 - tidy)
        o *= (size / (np.linalg.norm(np.diff(o, axis=1), axis=2).sum(1) + 1e-12))[:, None, None]
        X = X[:, :1] + o
        C = h["C"][near].mean(1) * tidy + C * (1 - tidy)
    R = R * (N / n) ** c.get("thicken", .72) * c.get("radius", 1)       # 少画了多少根，就加粗一些补回来
    keys = [0, K - 1] if K < 8 else sorted({round((K - 1) * v) for v in (0, .15, .38, .69, 1)})
    L = light(X[:, keys].reshape(-1, 3)).reshape(n, len(keys), 9)
    for j in range(len(keys)):        # 一根亮一根暗会像撒了盐：和身边几根取平均
        d, i = cKDTree(X[:, keys[j]]).query(X[:, keys[j]], k=8, distance_upper_bound=.006 * tall, workers=-1)
        w = np.where(np.isfinite(d), 1., 0.)
        w /= w.sum(1, keepdims=True)
        L[:, j] = L[:, j] * .4 + np.einsum("ij,ijk->ik", w, L[np.minimum(i, n - 1), j]) * .6
    groups.append(dict(name=name, kind=c.get("kind", "hair"), moves=bool(moves), blend=bool(c.get("blend")), K=K, X=X, R=R, C=C, L=L, keys=keys, count=n))
    say(name, N, "→", n, "根，加粗", round(float((N / n) ** c.get("thicken", .72)), 2), "倍，根部天光", L[:, 0, 8].mean().round(2), "发梢", L[:, -1, 8].mean().round(2))

# ---------------------------------------------------------------- 引导发：每根头发绑整条曲线最像的 3 根
guide = None
moving = [g for g in groups if g["moves"]]
if moving:
    K = moving[0]["K"]
    if any(g["K"] != K for g in moving):
        raise SystemExit("会动的几组毛发，points 要一样")
    at = np.unique(np.linspace(1, K - 1, 6).round().astype(int))
    shape = lambda X: X[:, at].reshape(len(X), -1).astype("f8")
    rest, start = [], 0
    for blend in (False, True):       # 刘海和长发分开绑，刘海不会被长发拽走
        part = [g for g in moving if g["blend"] == blend]
        if not part:
            continue
        X = np.concatenate([g["X"] for g in part])
        n = min(cfg.get("guides", {}).get("blend" if blend else "long", 20 if blend else 172), len(X))
        f = shape(X)
        centre = kmeans2(f, n, minit="++", seed=3, iter=12)[0]
        G = np.unique(cKDTree(f).query(centre)[1])
        tree = cKDTree(f[G])
        for g in part:
            d, i = tree.query(shape(g["X"]), k=3)
            w = 1 / (d ** 2 + 1e-6 * tall ** 2)
            g["bind"] = np.c_[i + start, np.round(w[:, :2] / w.sum(1, keepdims=True) * 255)].astype("i8")
        rest.append(X[G]); start += len(G)
        if not blend: longs = start
    guide = dict(rest=np.concatenate(rest), long=longs if any(not g["blend"] for g in moving) else 0)
    if start > 255:
        raise SystemExit("引导发最多 255 根（编号存一个字节）")
    say("引导发", start, "根 ×", K, "节")


# ---------------------------------------------------------------- 写文件
class Bin:
    def __init__(self):
        self.body = io.BytesIO()

    def put(self, a, bits=8):
        """(数量, 分量) 的整数。每个分量一段，存和上一个的差；宽的按字节拆开，高位在前"""
        a = np.asarray(a).reshape(len(a), -1).astype("i8")
        at = self.body.tell()
        for c in a.T:
            d = np.diff(c, prepend=0) & ((1 << bits) - 1)
            for s in range(bits - 8, -1, -8):
                self.body.write(((d >> s) & 255).astype("u1").tobytes())
        return [at, len(a), a.shape[1], bits]

    def save(self, path, meta):
        head = json.dumps(meta, separators=(",", ":"), ensure_ascii=False).encode()
        head += b" " * (-len(head) % 4)
        raw = MAGIC + struct.pack("<III", VERSION, len(head), 16 + len(head) + self.body.tell()) + head + self.body.getvalue()
        path.write_bytes(raw)
        z = gzip.compress(raw, 9, mtime=0)
        Path(str(path) + ".gz").write_bytes(z)
        say(path.name, len(raw) // 1024, "KB，gzip 后", len(z) // 1024, "KB")
        return zlib.crc32(raw)


def unpack(body, slot):
    at, n, w, bits = slot
    out = np.empty((n, w), "i8")
    for c in range(w):
        d = np.zeros(n, "i8")
        for _ in range(bits // 8):
            d = d << 8 | np.frombuffer(body, "u1", n, at); at += n
        out[:, c] = np.cumsum(d) & ((1 << bits) - 1)
    return out


def grid(X, step=None):
    lo_ = X.reshape(-1, 3).min(0) - 1e-5 * tall
    step = step or max(float((X.reshape(-1, 3).max(0) - lo_).max()) / 65000, 1e-9)
    q = np.round((X - lo_) / step).astype("i8")
    assert q.min() >= 0 and q.max() < 65536, "位置超出 16 位"
    return q, [round(float(v), 7) for v in lo_], step


def morton(p, cell):
    q = ((p - p.min(0)) / cell).astype("i8")
    out = np.zeros(len(p), "i8")
    for b in range(12):
        for a in range(3):
            out |= ((q[:, a] >> b) & 1) << (3 * b + a)
    return out


seen = lambda t: np.round(np.sqrt(np.clip(t, 0, 1)) * 63) * 4        # 暗处多留几级
base, full, checks = Bin(), Bin(), []
side = lambda m, k: Image.open(D / f"t_{m['tag']}_{k}.png").width
upper = np.median(every[every[:, 1] > low[1] + .6 * tall], axis=0)       # 没写 axis、face、neck 就按上半身估
point = lambda k, y, z: [float(v) for v in AXES @ np.array(cfg[k], "f8")] if k in cfg else [float(upper[0]), float(high[1] - y * tall), float(upper[2] + z * tall)]
meta = dict(name=cfg["name"], floor=float(low[1]), top=float(high[1]), axis=[float(v) for v in ((AXES @ np.array([*cfg["axis"], 0.])) if "axis" in cfg else upper)[[0, 2]]],
            face=point("face", .1, .04), neck=point("neck", .22, 0), wide=float((high - low)[[0, 2]].max()), metres=cfg.get("meters_per_unit", 1), elevation=cfg.get("light_elevation", 28), meshes=[], strands=[])
for number, m in enumerate(meshes):
    file = f"{cfg['name']}_{number:02d}"        # 网址里不用中文名
    f = m["F"][np.argsort(morton(m["P"][m["F"]].mean(1), .008 * tall), kind="stable")]
    uv = m["U"][np.argsort(morton(m["P"][m["F"]].mean(1), .008 * tall), kind="stable")]
    key = np.c_[f.ravel(), np.round(uv.reshape(-1, 2) * 16383)].astype("i8")
    _, ix, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    o = np.argsort(ix)
    back = np.empty(len(o), "i8"); back[o] = np.arange(len(o))
    ix, tri = ix[o], back[inv.ravel()].reshape(-1, 3)
    v = f.ravel()[ix]
    P, N, U = m["P"][v], m["N"][v], uv.reshape(-1, 2)[ix]
    L = light(P + N * V * 1.6)
    q, l, s = grid(P)
    u0, u1 = np.floor(U.min(0)), np.maximum(np.ceil(U.max(0)), np.floor(U.min(0)) + 1)
    slots = dict(pos=base.put(q, 16), idx=base.put(tri, 32 if len(P) > 65535 else 16), nor=base.put(np.round(N * 127)), uv=base.put(np.round((U - u0) / (u1 - u0) * 65535), 16), vis=base.put(seen(L)))
    meta["meshes"].append(dict(name=m["name"], lo=l, step=s, uv0=u0.tolist(), uv1=(u1 - u0).tolist(), turn=np.round(m["turn"], 6).ravel().tolist(), color=m["color"], roughness=m["roughness"], metallic=m["metallic"], alpha=m["alpha"],
                               maps={k: [f"{file}_{k}{s}.webp" for s in ("_s", "")] if side(m, k) > 512 else [f"{file}_{k}.webp"] for k in m["baked"] if k != "alpha"}, clear="alpha" in m["baked"], **slots))
    checks.append((base, slots["pos"], q)); checks.append((base, slots["idx"], tri))
    if m["baked"]:
        im = Image.open(D / f"t_{m['tag']}_color.png").convert("RGB")
        if "alpha" in m["baked"]:
            im.putalpha(Image.open(D / f"t_{m['tag']}_alpha.png").convert("L").resize(im.size, Image.BILINEAR))
        for k_, q_ in (("color", 88), ("rm", 80), ("nrm", 88)):
            pic = im if k_ == "color" else Image.open(D / f"t_{m['tag']}_{k_}.png").convert("RGB")
            pic.save(OUT / f"{file}_{k_}.webp", quality=q_, exact=True)
            if pic.width > 512:       # 大图另存一份四分之一边长的，先下它，特写时再换大图
                small = max(pic.width // 4, 256)
                pic.resize((small, small), Image.LANCZOS).save(OUT / f"{file}_{k_}_s.webp", quality=q_, exact=True)
say("网格写好", sum(m["pos"][1] for m in meta["meshes"]), "点", sum(m["idx"][1] for m in meta["meshes"]), "面")

rest_slots = []
for g in groups:
    n, X = g["count"], g["X"]
    cut = [0] + [max(1, round(n * t)) for t in TIERS]
    o = np.concatenate([a + np.argsort(morton(X[a:b, 0], .006 * tall), kind="stable") for a, b in zip(cut, cut[1:])])
    q, l, s = grid(X[o])
    d1 = np.diff(q, axis=1)
    bend = np.concatenate([d1[:, :1], np.diff(d1, axis=1)], 1).reshape(n, -1)       # 存弯了多少，比存位移更小
    assert np.abs(bend).max() < 32768, "一节太长，points 加几个"
    cmax, rmax = g["C"].max(0) + 1e-9, float(g["R"].max())
    data = dict(root=(q[:, 0], 16), bend=(bend, 16), vis=(seen(g["L"][o]).reshape(n, -1), 8), col=(np.round(np.sqrt(g["C"][o] / cmax) * 255), 8), rad=(np.round(g["R"][o] / rmax * 255), 8))
    if g["moves"]:
        data["bind"] = (g["bind"][o], 8)
    e = cut[FIRST]
    slots = {k_: base.put(a[:e], b) for k_, (a, b) in data.items()}
    rest_slots.append({k_: full.put(a[e:], b) for k_, (a, b) in data.items()} if e < n else None)
    meta["strands"].append(dict(name=g["name"], kind=g["kind"], blend=g["blend"], count=n, K=g["K"], keys=g["keys"], tiers=cut[1:], lo=l, step=s, colour=cmax.tolist(), radius=rmax, base=slots))
    checks += [(base, slots[k_], data[k_][0][:e]) for k_ in ("root", "bend")]
if guide:
    q, l, s = grid(guide["rest"])
    meta["guide"] = dict(n=len(q), k=q.shape[1], long=guide["long"], lo=l, step=s, rest=base.put(q.reshape(-1, 3), 16))

# ---------------------------------------------------------------- 地面影子：8 个方位各一张（存在“顺着光往外”的坐标里）加一张接触阴影
TW, TH, NEAR = 160, 64, 128
W_ = max(meta["wide"], .5 * tall)
im = np.zeros((8 * TH, TW + NEAR), "f4")
along, across = np.meshgrid((np.arange(TW) + .5) / TW * 2.5 * tall - .45 * tall, ((np.arange(TH) + .5) / TH - .5) * 1.5 * W_)
far = dict(at=V * 2 + np.arange(90) * tall / 55, steps=np.full(90, tall / 55))
ax, az = meta["axis"]
for i in range(8):
    s, c = np.sin(i * np.pi / 4), np.cos(i * np.pi / 4)
    Q = np.stack([ax - along * s + across * c, np.full(along.shape, low[1] + V), az - along * c - across * s], -1).reshape(-1, 3)
    im[i * TH:(i + 1) * TH, :TW] = march(Q, [cone(polar(i * np.pi / 4, EL), 6, .05)], **far).reshape(TH, TW)
g_ = ((np.arange(NEAR) + .5) / NEAR * 2 - 1) * .9 * W_
gx, gz = np.meshgrid(g_, g_)          # 横着是 x、竖着是 z
k = np.arange(48) + .5
hemi = [np.array([np.cos(a) * np.sqrt(1 - b), np.sqrt(b), np.sin(a) * np.sqrt(1 - b)]) for a, b in zip(np.pi * (1 + 5 ** .5) * k, 1 - k / 48)]
im[:NEAR, TW:] = march(np.stack([ax + gx.ravel(), np.full(gx.size, low[1] + V), az + gz.ravel()], 1), [hemi], **far).reshape(NEAR, NEAR)
Image.fromarray(np.round(im * 255).astype("u1")).convert("RGB").save(OUT / f"{cfg['name']}_floor.webp", quality=92)
meta["shadow"] = dict(along=2.5 * tall, back=.45 * tall, across=1.5 * W_, near=1.8 * W_, tan=float(np.tan(EL)))

for b, slot, want in checks:
    bits = slot[3]
    if not np.array_equal(unpack(b.body.getvalue(), slot), np.asarray(want).reshape(slot[1], -1).astype("i8") & ((1 << bits) - 1)):
        raise SystemExit("解开后对不上，打包有错")
crc = base.save(OUT / f"{cfg['name']}-base.bin", meta)
full.save(OUT / f"{cfg['name']}-full.bin", dict(pair=crc, strands=rest_slots))
size = lambda names: sum((OUT / n).stat().st_size for n in names) / 1048576
maps = [v for m in meta["meshes"] for v in m["maps"].values()]
first = size([f"{cfg['name']}-base.bin.gz", f"{cfg['name']}_floor.webp", *(v[0] for v in maps)])
later = size([f"{cfg['name']}-full.bin.gz", *(v[1] for v in maps if len(v) > 1)])
say(f"解开核对过。先下 {first:.1f} MB（含贴图），特写再下 {later:.1f} MB")
if first > 3:
    say("  注意：先下的超过 3 MB。减 tris、调小 tiers 的第一档，或给小件写 texture: 0")
(OUT / "viewer.json").write_text(json.dumps({"name": cfg["name"]}), encoding="utf8")
page = Path(__file__).resolve().parents[2] / "assets" / "web-viewer"
if page.is_dir() and not (OUT / "index.html").exists():
    shutil.copytree(page, OUT, dirs_exist_ok=True)
    say("网页已复制到", OUT)
if not (OUT / "three.module.js").exists():
    say("  注意：还缺 three.js：把 npm 包 three 里 build/three.module.js 和 three.core.js 复制进来")
