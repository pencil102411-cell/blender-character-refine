"""第 3 步：抽毛、梳顺、烘遮光、压缩，写出 public/models/lamb-base.bin、lamb-full.bin、lamb_eye0/1.webp、lamb_floor.webp。

毛：127 万根里按均匀间隔抽约 17 万根。直接抽出来加粗会又炸又碎，所以每根都换成周围同类毛的平均走向，再压低贴身；
散乱的飞毛只留百分之几，画得很细，当轮廓上那圈绒光。分 6 档，网页离得远只画前几档，第 1 档进 base，其余进 full。
遮光：把毛和身体填进 4 mm 体素，朝 8 个方位（仰角 40°）和天空各走一遍，算出每根毛还剩多少光；灯在哪个方位就按方位插值。
坐标：网页的 x 右、y 上、z 朝观众，单位米；位置存成 0.07 mm 一格的整数，毛身存相邻点的差。
"""
import gzip, io, json, struct, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_fill_holes, gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree

Image.MAX_IMAGE_PIXELS = None
D, HERE = Path(sys.argv[1]), Path(__file__).resolve().parent
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parents[1] / 'public/models'
# 和 src/hall/lambLight.ts 里的 LAMB、uKeyDir、uRimDir 保持一致：舞台地板上的影子是按它们烘的
ROT, POS = -.12, np.array([-5.15, .552, 1.80])
KEY, RIM = np.array([-1.75, 3.3, 3.1]), np.array([1.9, 2.5, -2.0])
FLOOR, FLOOR_N = 3.6, 160
TIERS = [.16, .24, .36, .53, .74, 1.0]
# 名称: 组 s 直毛 / w 羊毛卷，抽多少根，半径毫米，跟周围几根取平均，自己的脾气留几成，竖起来的高度留几成，长度留几成，飞毛占几成
HAIR = {
    '毛_身体': ('s', 38000, .27, 26, .20, .68, 1.12, .05), '毛_腿和尾巴': ('s', 32000, .27, 20, .22, .60, .92, .03),
    '毛_脸和耳朵': ('s', 42000, .17, 18, .20, .64, .95, .02),
    '毛_左睫毛': ('w', 136, .11, 0, 1, 1, 1, 0), '毛_右睫毛': ('w', 136, .11, 0, 1, 1, 1, 0), '毛_长须': ('w', 60, .08, 0, 1, 1, .85, 0),
    '毛_帽顶小揪': ('w', 1300, .24, 6, .4, 1, .95, 0), '毛_贝雷帽': ('w', 28000, .23, 9, .30, .90, .92, .035),
    '毛_围巾': ('w', 28000, .21, 9, .30, .90, .92, .03), '毛_贝雷帽底绒': ('w', 5000, .30, 8, .4, .9, 1, 0), '毛_围巾底绒': ('w', 5000, .30, 8, .4, .9, 1, 0)}
POINTS = {'s': 5, 'w': 8}
STEP = 7e-5
LO = np.array([-.36, -.02, -.46])

rng = np.random.default_rng(5)
t0 = time.time()
say = lambda *a: print(f'{time.time() - t0:5.1f}s', *a, flush=True)
web = lambda p: np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1).astype('f4')
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
mix = lambda a, b, f: a * (1 - f[:, None]) + np.asarray(b) * f[:, None]


def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- 读
hair = {n: {k: v for k, v in np.load(D / f'h_{n}.npz').items()} for n in HAIR}
for h in hair.values():
    h['X'] = web(h['X'])
skin = np.load(D / 'skin.npz')
P, N = web(skin['co']), unit(web(skin['no']))
tree = cKDTree(P)
eyes = [{k: (web(np.array(v)) if k != 'radius' else v) for k, v in e.items()} for e in json.loads((HERE / 'eyes.json').read_text(encoding='utf8'))]


def soften(V, k, rounds=1):
    """每个点取周围 k 个朝向相近的点的平均。原模型表面坑洼，直接用它的法线，毛会一根亮一根暗"""
    d, i = tree.query(P, k=k, workers=-1)
    w = np.exp(-(d / (d[:, -1:] * .6 + 1e-9)) ** 2) * (np.einsum('ijk,ik->ij', N[i], N) > .35)
    w /= w.sum(1, keepdims=True)
    for _ in range(rounds):
        V = np.einsum('ij,ijk->ik', w, V[i])
    return V


SMOOTH = unit(soften(N, 32, 3))
say('读完，法线磨平')

# ---------------------------------------------------------------- 体素
V = .004
lo = P.min(0) - .05
dim = np.ceil((P.max(0) + .05 - lo) / V).astype(int)
vol = np.zeros(int(dim.prod()), 'f4')
for h in hair.values():
    X = h['X']
    mid = (X[:, 1:] + X[:, :-1]) / 2
    area = np.linalg.norm(np.diff(X, axis=1), axis=2) * (h['R'][:, 1:] + h['R'][:, :-1])
    i = ((mid - lo) / V).astype(int).reshape(-1, 3).T
    vol += np.bincount(np.ravel_multi_index(i, dim), area.ravel(), vol.size).astype('f4')
vol = vol.reshape(dim) / V ** 3 * .40
shell = np.zeros(dim, bool)
corners = P[skin['tri']]
for _ in range(6):
    q = np.einsum('ijk,ij->ik', corners, rng.dirichlet((1, 1, 1), len(corners)))
    shell[tuple(((q - lo) / V).astype(int).T)] = True
shell[tuple(((P - lo) / V).astype(int).T)] = True
thick = binary_dilation(shell)
body = binary_fill_holes(binary_fill_holes(thick) & ~(thick & ~shell))
sigma = gaussian_filter(np.where(body, 450., vol), .55).astype('f4')
say('体素', dim, '身体占', round(float(body.mean()), 3))

STEPS = .004 * 1.28 ** np.arange(19)
AT = np.cumsum(STEPS) - STEPS * .5 + .003


def through(Q, d, at=AT, steps=STEPS):
    """从 Q 朝 d 走出毛丛，返回剩下多少光"""
    tau = np.zeros(len(Q), 'f4')
    for t, s in zip(at, steps):
        tau += map_coordinates(sigma, ((Q + d * t - lo) / V - .5).T, order=1, mode='constant') * s
    return np.exp(-tau)


def local(v):
    c, s = np.cos(ROT), np.sin(ROT)
    return unit(np.array([v[0] * c - v[2] * s, v[1], v[0] * s + v[2] * c]))


cone = lambda d, n, a: [unit(d + rng.normal(0, a, 3)) for _ in range(n)]
k = np.arange(26) + .5
sky = [np.array([np.cos(a) * np.sqrt(1 - b * b), b, np.sin(a) * np.sqrt(1 - b * b)]) for a, b in zip(np.pi * (1 + 5 ** .5) * k, 1 - 2 * k / 26 * .62)]
# 第 i 个方位朝 i × 45°（从 +z 往 +x 数），和 memberdShader.ts 的 lightRing 同一套
polar = lambda az, el: np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
ring = [d for i in range(8) for d in cone(polar(i * np.pi / 4, np.radians(40)), 4, .10)]


def march(Q, groups, **kw):
    """每组方向取平均"""
    dirs = [d for g in groups for d in g]
    with ThreadPoolExecutor(8) as ex:
        T = np.array(list(ex.map(lambda d: through(Q, d, **kw), dirs)))
    cut = np.cumsum([0] + [len(g) for g in groups])
    return np.stack([T[a:b].mean(0) for a, b in zip(cut, cut[1:])], 1)


light = lambda Q: march(Q, [ring[i * 4:i * 4 + 4] for i in range(8)] + [sky])


# ---------------------------------------------------------------- 会动的部位：头、眼皮、耳朵
def weights(p, scarf):
    head = ss(.700, .775, p[:, 1] + .12 * (p[:, 2] - .12))
    head = np.where(scarf, 0, np.where(p[:, 1] > .80, 1, head))
    lid = np.zeros(len(p))
    for sign, e in zip((1, -1), eyes):
        q = p - e['center']
        r = np.linalg.norm(q, axis=1)
        f, u, v = q @ e['gaze'], q @ e['along'], q @ e['up']
        el = np.degrees(np.arctan2(v, np.maximum(f, 1e-4)))
        w = ss(.040, .024, r) * ss(.2, .6, f / r) * ss(70, 18, el) * ss(-4, 5, el) * ss(.024, .012, np.abs(u))
        lid = np.where(w > np.abs(lid), w * sign, lid)
    # 左耳往 -x 伸，右耳往 +x 伸（羊自己的方向相反）
    ear = ss(.000, -.075, p[:, 0]) * (p[:, 1] > .76) * (p[:, 1] < .92) - ss(.165, .215, p[:, 0]) * (p[:, 1] < .79) * (p[:, 1] > .60) * (p[:, 2] < .215)
    ear = np.where(scarf, 0, ear)
    return np.stack([np.round(head * 255), np.round(lid * 127) + 128, np.round(ear * 127) + 128], 1).astype('u1')


# ---------------------------------------------------------------- 抽毛、梳顺
def spread(p, count):
    """从 p 里挑 count 个，间隔尽量均匀，而且挑出来的前几成也均匀。返回按先后排好的下标"""
    n = len(p)
    if count >= n:
        return rng.permutation(n)
    t = cKDTree(p)
    near = t.query(p, k=min(9, n), workers=-1)[0][:, -1]      # 原来疏的地方仍然疏
    near = np.clip(near, np.median(near) * .4, np.median(near) * 2.5)
    chosen, taken, free = [], np.zeros(n, bool), np.ones(n, bool)
    scale = np.sqrt(n / (count * TIERS[0])) * .36
    while len(chosen) < count and scale > .05:
        alive = np.where(free & ~taken)[0]
        r = near * scale
        if taken.any():       # 离已挑的太近的这一轮不要
            on = np.where(taken)[0]
            alive = alive[cKDTree(p[on]).query(p[alive], workers=-1)[0] > r[alive]]
        rank = rng.random(len(alive))
        while len(alive):     # 每一轮挑出“比周围都靠前”的点，去掉它们的邻居，直到挑满
            sub = cKDTree(p[alive])
            pairs = sub.query_pairs(float(r[alive].max()), output_type='ndarray')
            d = np.linalg.norm(p[alive[pairs[:, 0]]] - p[alive[pairs[:, 1]]], axis=1)
            pairs = pairs[d < np.minimum(r[alive[pairs[:, 0]]], r[alive[pairs[:, 1]]])]
            a, b = pairs.T
            lose = np.where(rank[a] < rank[b], a, b)
            win = np.ones(len(alive), bool); win[lose] = False
            chosen.append(alive[win]); taken[alive[win]] = True
            gone = win.copy()
            gone[b[win[a]]] = True; gone[a[win[b]]] = True
            alive, rank = alive[~gone], rank[~gone]
        chosen = [np.concatenate(chosen)]
        if len(chosen[0]) >= count:
            break
        scale *= .82
    out = chosen[0]
    if len(out) < count:
        out = np.concatenate([out, rng.permutation(np.where(~taken)[0])[:count - len(out)]])
    return out[:count]


def resample(X, K):
    f = np.linspace(0, X.shape[1] - 1, K)
    i = np.minimum(f.astype(int), X.shape[1] - 2)
    f = (f - i)[None, :, None]
    return X[:, i] * (1 - f) + X[:, i + 1] * f


def lift(X, least):
    """钻进皮肤的点推回表面以上"""
    s = X.shape
    p = X.reshape(-1, 3)
    i = tree.query(p, workers=-1)[1]
    h = ((p - P[i]) * SMOOTH[i]).sum(1)
    p = p + SMOOTH[i] * np.clip(np.broadcast_to(least, s[:2]).ravel() - h, 0, .006)[:, None]
    p[:, 1] = np.maximum(p[:, 1], .0006)
    return p.reshape(s)


groups = {'s': [], 'w': []}
for n, (g, count, r, around, own, high, long, fly) in HAIR.items():
    K, src = POINTS[g], hair[n]['X']
    if around and g == 'w':      # 卷毛上细碎的小弯，8 个点画不出来，会变成乱折线：先抹掉，只留整绺的卷
        src = np.concatenate([src[:, :1], gaussian_filter1d(src, 1.7, axis=1, mode='nearest')[:, 1:]], 1)
    Y = resample(src, K).astype('f4')
    root = Y[:, 0]
    q = spread(root, count)
    up = SMOOTH[tree.query(root[q])[1]]
    wild = rng.random(len(q)) < fly
    R = np.where(wild, r * .5, r)
    X = Y[q]
    if around:
        off = Y - root[:, None]
        # 直毛找根部挨着的；卷毛找整根都相像的（同一绺）
        key = root if g == 's' else np.concatenate([root, (Y[:, K // 2] - root) * .8 + root, (Y[:, -1] - root) * .8 + root], 1)
        d, i = cKDTree(key).query(key[q], k=around + 1, workers=-1)
        same = (SMOOTH[tree.query(root[i.ravel()])[1]].reshape(*i.shape, 3) * up[:, None]).sum(2) > .5
        w = np.exp(-(d / (d[:, -1:] * .75 + 1e-9)) ** 2) * same + 1e-6
        for _ in range(2):       # 第二遍把和大家差得远的（飞毛）再压低
            mean = np.einsum('ij,ijkl->ikl', w / w.sum(1, keepdims=True), off[i])
            far = np.linalg.norm(off[i][:, :, -1] - mean[:, None, -1], axis=2)
            w = w / (1 + (far / (np.median(far, 1)[:, None] + 1e-6)) ** 2)
        size = np.linalg.norm(np.diff(off[i], axis=2), axis=3).sum(2)
        want = np.median(size, 1) * long * np.clip(rng.normal(1, .10, len(q)), .75, 1.25)
        keep = np.where(wild, .75, own)[:, None, None]
        o = mean * (1 - keep) + off[q] * keep
        rise = np.maximum((o * up[:, None]).sum(2), 0)
        o = o + up[:, None] * (rise * (np.where(wild, min(1, high + .25), high)[:, None] - 1))[..., None]
        o *= (want / (np.linalg.norm(np.diff(o, axis=1), axis=2).sum(1) + 1e-9))[:, None, None]
        X = root[q][:, None] + o
        s = np.linspace(0, 1, K)[None]
        X = lift(X, (.0002 + .0008 * np.minimum(1, s * 2.5)) * np.clip(want / .008, .3, 1)[:, None])
    elif long != 1:
        X = X[:, :1] + (X - X[:, :1]) * long
    colour_ = hair[n]['C']
    if around:                   # 颜色也跟周围取平均，不要一根深一根浅
        colour_ = colour_[i].mean(1) * .8 + colour_[q] * .2
    else:
        colour_ = colour_[q]
    W = weights(X[:, 0], np.full(len(q), '围巾' in n))
    if '帽' in n:
        W[:] = [255, 128, 128]
    groups[g].append(dict(X=X.astype('f4'), C=colour_, N=up, R=R, W=W, o=(np.arange(len(q)) + rng.random(len(q))) / len(q)))
    say(n, len(q), '根，平均长', round(float(np.linalg.norm(np.diff(X, axis=1), axis=2).sum(1).mean()) * 1000, 1), '毫米')


# ---------------------------------------------------------------- 写文件：同类数据排在一起、存差值，gzip 才压得动
class Bin:
    def __init__(self):
        self.body, self.meta = io.BytesIO(), {}

    def put(self, a):
        """a: (数量, 分量) 整数。每个分量一段，存和上一个的差；16 位的高低字节分开"""
        a = np.asarray(a).reshape(len(a), -1)
        wide = a.dtype == np.uint16
        bits = 16 if wide else 8
        at = self.body.tell()
        for c in a.T.astype('i8'):
            d = np.diff(c, prepend=0) & ((1 << bits) - 1)
            if wide:
                self.body.write((d >> 8).astype('u1').tobytes())
            self.body.write((d & 255).astype('u1').tobytes())
        return [at, len(a), a.shape[1], bits]

    def save(self, path, meta):
        head = json.dumps(meta, separators=(',', ':')).encode()
        head += b' ' * (-len(head) % 4)
        raw = b'LAMB' + struct.pack('<I', len(head)) + head + self.body.getvalue()
        path.write_bytes(raw)
        say(path.name, len(raw) // 1024, 'KB，gzip 后', len(gzip.compress(raw, 9)) // 1024, 'KB')


grid = lambda p: np.clip(np.round((p - LO) / STEP), 0, 65535).astype('i8')
colour = lambda c: (np.round(np.sqrt(np.clip(c, 0, 1)) * 63) * 4).astype('u1')
seen = lambda t: (np.round(np.sqrt(np.clip(t, 0, 1)) * 50) * 5).astype('u1')
normal = lambda v: (np.round(v * 63) * 2).astype('i1').view('u1')


def morton(p):
    q = ((p - LO) / .006).astype('i8')
    out = np.zeros(len(p), 'i8')
    for b in range(9):
        for a in range(3):
            out |= ((q[:, a] >> b) & 1) << (3 * b + a)
    return out


base, full = Bin(), Bin()
meta = {'lo': LO.tolist(), 'step': STEP, 'pivot': web(np.array([.045, -.115, .755])).round(5).tolist(), 'floor': FLOOR, 'hair': {}, 'eyes': []}
rest = {}
for g, parts in groups.items():
    a = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    a = {k: v[np.argsort(a['o'])] for k, v in a.items()}
    root, tip = light(a['X'][:, 0] + a['N'] * .004), light(a['X'][:, -1] + a['N'] * .003)
    # 原模型有夹层，长在里层的毛会从表面戳出几根黑的：天光比周围暗一大截的不要
    i = cKDTree(a['X'][:, 0]).query(a['X'][:, 0], k=41, workers=-1)[1][:, 1:]
    dim_ = tip[:, 8] < np.percentile(tip[i, 8], 75, axis=1) * .62
    # 夹层和折缝边上，有的毛记下的表面朝向和周围差很多，受光会算成黑的：换成周围的朝向
    around_ = unit(np.median(a['N'][i], 1))
    off_ = np.einsum('ij,ij->i', a['N'], around_) < .6
    a['N'] = np.where(off_[:, None], around_, a['N']).astype('f4')
    say(g, '朝向改成跟周围一样的', int(off_.sum()), '根')
    ok = ~dim_ if g == 's' else np.ones(len(root), bool)
    say(g, '去掉里层戳出来的', int((~ok).sum()), '根')
    a, root, tip = {k: v[ok] for k, v in a.items()}, root[ok], tip[ok]
    n = len(a['X'])
    cut = [0] + [round(n * t) for t in TIERS]
    idx = np.concatenate([lo_ + np.argsort(morton(a['X'][lo_:hi, 0])) for lo_, hi in zip(cut, cut[1:])])
    a = {k: v[idx] for k, v in a.items()}
    X = grid(a['X'])
    root, tip = root[idx], tip[idx]
    # 方位可见度只存一份（偏毛尖），毛根按天光的比例压暗
    vis = root * .35 + tip * .65
    say(g, n, '根', '根部天光', root[:, 8].mean().round(2), '毛尖', tip[:, 8].mean().round(2), '各方位', vis[:, :8].mean(0).round(2))
    step = np.clip(np.diff(X, axis=1), -127, 127)
    data = dict(root=X[:, 0].astype('u2'), step=step.reshape(n, -1).astype('i1').view('u1'), v0=seen(vis[:, :4]), v1=seen(vis[:, 4:8]), sky=seen(np.stack([root[:, 8], tip[:, 8]], 1)),
                col=colour(a['C']), nr=np.concatenate([normal(a['N']), np.clip(np.round(a['R'] * 250), 1, 127).astype('u1')[:, None]], 1), w=a['W'])
    meta['hair'][g] = {'points': POINTS[g], 'tiers': cut[1:], **{k: base.put(v[:cut[1]]) for k, v in data.items()}}
    rest[g] = {k: full.put(v[cut[1]:]) for k, v in data.items()}

# ---------------------------------------------------------------- 本体
low = np.load(D / 'low.npz')
Q, tri = web(low['co']), low['tri']
o = np.argsort(morton(Q))
back = np.empty(len(o), int); back[o] = np.arange(len(o))
Q, tri = Q[o], back[tri]
tri = np.array([np.roll(t, -int(np.argmin(t))) for t in tri])
tri = tri[np.lexsort((tri[:, 1], tri[:, 0]))]
# 原模型里有夹层：只从和减面后的表面朝向一致的邻点里取法线和颜色，不然会露出一块块黑斑
face = np.cross(Q[tri[:, 1]] - Q[tri[:, 0]], Q[tri[:, 2]] - Q[tri[:, 0]])
Ng = np.zeros_like(Q)
for c in range(3):
    np.add.at(Ng, tri[:, c], face)
Ng = unit(Ng)
dist, cand = tree.query(Q, k=24, workers=-1)
agree = np.einsum('ijk,ik->ij', N[cand], Ng)
near = cand[np.arange(len(Q)), np.argmin(dist + np.where(agree > .5, 0, .02 * (1 - agree)), 1)]
A = {k: skin['a_' + k][near] for k in ('wool', 'hoof', 'lidrim', 'eyeskin', 'muzzle', 'leather')}
# 鼻头露着皮、又带反光：原模型的坑洼会把反光碎成几块灰白片，法线和颜色都用磨平过的
nose = ss(.05, .55, A['leather'])
Nq = unit(mix(N[near], SMOOTH[near], np.maximum(nose, .6 * (A['lidrim'] < .1))))
bad = (Nq * Ng).sum(1) < .3
Nq[bad] = Ng[bad]
say('朝向对不上、改用减面后法线的点', int(bad.sum()))
im = np.asarray(Image.open(D / 'basecolor.img').convert('RGB').resize((4096, 4096), Image.BOX))
uv = skin['uv'][near] % 1
tex = im[np.clip(((1 - uv[:, 1]) * 4096).astype(int), 0, 4095), np.clip((uv[:, 0] * 4096).astype(int), 0, 4095)] / 255.
tex = np.where(tex <= .04045, tex / 12.92, ((tex + .055) / 1.055) ** 2.4)
if (nose > .5).any():            # 贴图上鼻头自带的白色反光：太亮太灰的点换成周围的粉色
    at = nose > .02
    t = cKDTree(Q[at])
    d, i = t.query(Q[at], k=min(60, int(at.sum())), workers=-1)
    c = tex[at]
    pink = np.median(c[i], 1)
    pale = ss(1.02, 1.25, c.mean(1) / pink.mean(1)) + ss(1.0, .8, (c[:, 0] / c[:, 1:].mean(1)) / (pink[:, 0] / pink[:, 1:].mean(1)))
    tex[at] = mix(c, pink, np.clip(pale, .55, 1) * nose[at])
tex = mix(tex, tex * [.60, .47, .44], A['muzzle'])
tex = mix(tex, [.40, .19, .155], A['eyeskin'])
tex = mix(tex, [.255, .082, .085], A['lidrim'])
long_ = [n for n in HAIR if '睫' not in n and '须' not in n]
roots, tint = np.concatenate([hair[n]['X'][:, 0] for n in long_]), np.concatenate([hair[n]['C'] for n in long_])
dist, i = cKDTree(roots).query(Q, k=16, workers=-1)
cover = ss(.0042, .0018, dist[:, 5]) * (1 - ss(.3, .8, A['lidrim']))
under = tint[i].mean(1)
W = weights(Q, (A['wool'] > .5) & (Q[:, 1] + .12 * (Q[:, 2] - .12) < .80))
ear = np.abs(W[:, 2].astype(int) - 128) > 6
tex = np.where(ear[:, None], np.maximum(tex, under * .75), tex)      # 贴图上耳朵里有几个小黑点
col = mix(tex, under * [.95, .92, .91], cover)
L = light(Q + Nq * .006)
nb = cKDTree(Q).query(Q, k=10)[1]
mid = np.median(L[nb], 1)
same = (Nq[nb] * Nq[:, None]).sum(2) > .3
avg = (L[nb] * same[..., None]).sum(1) / same.sum(1)[:, None]
L = np.where(L < mid * .6, mid, L * .5 + avg * .5)
wet = np.clip(A['leather'] + A['lidrim'], 0, 1)
u8 = lambda v: np.clip(np.round(v * 255), 0, 255).astype('u1')
meta['skin'] = dict(pos=base.put(grid(Q).astype('u2')), idx=base.put(tri.astype('u2')), nr=base.put(np.concatenate([normal(Nq), np.round(cover * 127).astype('u1')[:, None]], 1)),
                    col=base.put(np.concatenate([colour(col), u8(wet)[:, None]], 1)), v0=base.put(seen(L[:, :4])), v1=base.put(seen(L[:, 4:8])), sky=base.put(seen(L[:, 8:])),
                    w=base.put(np.concatenate([W, u8(A['wool'])[:, None]], 1)))
say('本体', len(Q), '点', len(tri), '面')

# ---------------------------------------------------------------- 眼球：球面只留正面一块，贴图缩到 320
for k, (e, name) in enumerate(zip(eyes, ('eyeL', 'eyeR'))):
    d = np.load(D / f'eye{k}.npz')
    pick = [0] + [1 + r * 128 + a for r in range(3, 44, 4) for a in range(0, 128, 4)]
    X, uv = web(d['co'])[pick], d['uv'][pick]
    I = 1 + np.arange(11 * 32).reshape(11, 32); J = np.roll(I, -1, 1)
    F = np.vstack([np.stack([0 * I[0], I[0], J[0]], 1), np.stack([I[:-1], I[1:], J[1:]], -1).reshape(-1, 3), np.stack([I[:-1], J[1:], J[:-1]], -1).reshape(-1, 3)])
    if np.cross(X[F[0, 1]] - X[0], X[F[0, 2]] - X[0]) @ e['gaze'] < 0:
        F = F[:, ::-1]
    meta['eyes'].append({'center': e['center'].round(6).tolist(), 'axis': e['along'].round(5).tolist(), 'up': e['up'].round(5).tolist(), 'pos': base.put(grid(X).astype('u2')),
                         'uv': base.put(np.round(uv * 65535).astype('u2')), 'idx': base.put(F.astype('u2'))})
    Image.open(D / f'{name}.img').convert('RGB').resize((320, 320), Image.LANCZOS).save(OUT / f'lamb_eye{k}.webp', quality=88)

# ---------------------------------------------------------------- 舞台地板上的影子：主光、轮廓光、银幕、接触
FAR = dict(at=.02 + np.arange(60) * .022, steps=np.full(60, .022))
centre = POS + [0, .6, 0]
screen = [local(np.array([x, y, .3]) - centre) for x in (-4.5, -1.5, 1.5, 4.5) for y in (3.6, 6.2)]
over = [d for d in sky if d[1] > .12]
g = (np.arange(FLOOR_N) + .5) / FLOOR_N * FLOOR - FLOOR / 2
gx, gz = np.meshgrid(g, g)
F = np.stack([gx.ravel(), np.full(gx.size, .004), gz.ravel()], 1).astype('f4')
shade = march(F, [cone(local(KEY), 4, .035), cone(local(RIM), 4, .045), screen, over], **FAR).reshape(FLOOR_N, FLOOR_N, 4)
fade = ss(1, .86, np.maximum(np.abs(gx), np.abs(gz)) / (FLOOR / 2))[..., None]
meta['shade'] = base.put(u8(1 - (1 - shade) * fade).reshape(-1, 4))
meta['shadeSize'] = FLOOR_N

# ---------------------------------------------------------------- 摄影棚地面的影子：8 个方位各一张（仰角 30°）加一张接触阴影，排法和 memberd_floor.webp 一样
TW, TH, NEAR = 160, 64, 128
im = np.zeros((8 * TH, TW + NEAR))
along, across = np.meshgrid((np.arange(TW) + .5) / TW * 2.5 - .45, ((np.arange(TH) + .5) / TH - .5) * 1.1)
for i in range(8):
    s, c = np.sin(i * np.pi / 4), np.cos(i * np.pi / 4)
    F = np.stack([-along * s + across * c, np.full(along.shape, .004), -along * c - across * s], -1).reshape(-1, 3).astype('f4')
    im[i * TH:(i + 1) * TH, :TW] = march(F, [cone(polar(i * np.pi / 4, np.radians(30)), 6, .05)], at=.02 + np.arange(90) * .024, steps=np.full(90, .024)).reshape(TH, TW)
g = ((np.arange(NEAR) + .5) / NEAR * 2 - 1) * .9
gz, gx = np.meshgrid(g, g)       # 横着是 z、竖着是 x
F = np.stack([gx.ravel(), np.full(gx.size, .004), gz.ravel()], 1).astype('f4')
k = np.arange(48) + .5
hemi = [np.array([np.cos(a) * np.sqrt(1 - b), np.sqrt(b), np.sin(a) * np.sqrt(1 - b)]) for a, b in zip(np.pi * (1 + 5 ** .5) * k, 1 - k / 48)]
im[:NEAR, TW:] = march(F, [hemi], **FAR).reshape(NEAR, NEAR)
Image.fromarray(u8(im)).convert('RGB').save(OUT / 'lamb_floor.webp', quality=92)
base.save(OUT / 'lamb-base.bin', meta)
full.save(OUT / 'lamb-full.bin', rest)
