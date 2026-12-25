"""改网格常用的几个函数（numpy + scipy）。几百万面也能在几秒到几十秒内算完，比逐点 bpy 操作快得多。
思路：Blender 里只做导出和写回，形状计算都在外面做。
"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl, scipy.sparse.csgraph as cg


def ss(a, b, x):
    """平滑过渡 0→1，做遮罩边缘用；a > b 时方向反过来"""
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def weld(v, tri, eps=None):
    """按位置合并点。带 UV 的网格在接缝处是断开的，不合并就平滑会把接缝撕开。
    返回 V, T, inv；改完用 V[inv] 写回原来的点"""
    eps = eps or np.ptp(v, axis=0).max() * 2e-6  # 按模型大小算，厘米单位的模型也对
    _, first, inv = np.unique(np.round(v / eps).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    T = inv[tri]
    T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 2] != T[:, 0])]
    return v[first].astype(float), T, inv


def adj(n, tri):
    e = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    A.data[:] = 1
    return A


def avg(A):
    return sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A


def smooth(P, x, k, w=.5):
    """P=avg(A)。x 可以是坐标、位移、遮罩、颜色。平滑"位移"而不是平滑"坐标"，细节才不会被磨掉"""
    for _ in range(k):
        x = x * (1 - w) + (P @ x) * w
    return x


def vnorm(co, tri):
    f = np.cross(co[tri[:, 1]] - co[tri[:, 0]], co[tri[:, 2]] - co[tri[:, 0]])
    n = np.zeros_like(co)
    for k in range(3):
        for a in range(3):
            n[:, a] += np.bincount(tri[:, k], f[:, a], len(co))
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def harmonic(A, idx, X, keep=None):
    """把 idx 这片点换成"由周围一圈自然绷过去的曲面"：抹掉睫毛硬片、旧耳环、旧眼镜这类鼓包。
    keep：允许当边界的点（布尔）；挨着头发、衣服那侧的邻点要排除，不然皮肤会被拉过去"""
    n = A.shape[0]
    keep = np.ones(n, bool) if keep is None else keep.copy()
    keep[idx] = True
    pos = np.full(n, -1)
    pos[idx] = np.arange(len(idx))
    co = A[idx].tocoo()
    g = keep[co.col]
    r, c = co.row[g], co.col[g]
    deg = np.bincount(r, minlength=len(idx)).astype(float)
    iso = deg < .5
    inn = pos[c] >= 0
    X = X.reshape(n, -1)
    L = sp.diags(deg + iso + 1e-9) - sp.coo_matrix((np.ones(inn.sum()), (r[inn], pos[c[inn]])), shape=(len(idx),) * 2)
    R = np.stack([np.bincount(r[~inn], X[c[~inn], k], len(idx)) for k in range(X.shape[1])], 1)
    R[iso] = X[idx[iso]]
    return sl.splu(L.tocsc()).solve(R)


def small_islands(n, tri, limit):
    """按“面”连通找小碎块，返回要删的点（布尔）。按边算会漏：有些碎块只靠没有面的边连着主体"""
    _, lb = cg.connected_components(adj(n, tri), directed=False)
    used = np.zeros(n, bool)
    used[tri.ravel()] = True
    cn = np.bincount(lb[used], minlength=lb.max() + 1)
    return used & (cn[lb] < limit)


def visible(v, normals, dirs, res=900, tol=.007):
    """从若干方向看能不能看到这个点：返回每个点的可见量。选区、生长密度、校色都只该用看得见的点"""
    c, r_ = (v.max(0) + v.min(0)) / 2, np.linalg.norm(v.max(0) - v.min(0)) / 2 * 1.01
    o = np.zeros(len(v))
    for az, el in dirs:
        a, e = np.radians(az), np.radians(el)
        D = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
        r = np.array([-np.sin(a), np.cos(a), 0])
        u = np.cross(D, r)
        q = np.clip((((v - c) @ u / r_ + 1) / 2 * res).astype(int), 0, res - 1) * res + np.clip((((v - c) @ r / r_ + 1) / 2 * res).astype(int), 0, res - 1)
        z = (v - c) @ D
        b = np.full(res * res, -1e9)
        np.maximum.at(b, q, z)
        o += (z > b[q] - tol * r_) * np.clip(normals @ D, 0, 1)
    return o


def push_contour(P, xy, center, angles, delta, radius, px, band=80, soft=10, up=(0, 0, 1), right=(0, 1, 0), depth=1., iters=6, step=1.05):
    """按 contour_error.py 量出的差值推顶点。返回位移，调用方加到坐标上，再重新量，来回 5–7 次收敛。
    P=avg(A)；xy=顶点在渲染图上的像素坐标；delta=要往外推多少像素（= 差的相反数）；radius=模型当前轮廓半径；
    px=1 像素等于多少 Blender 单位；band/soft=只动轮廓内侧这么宽的一条；depth=每个点的权重（越靠耳后越小，别动到后脑）"""
    d = xy - np.asarray(center, float)
    an = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    an = np.where(an < -90, an + 360, an)
    rh = np.hypot(*d.T) + 1e-6
    R = np.interp(an, angles, radius)
    w = ss(R - band, R - soft, rh) * ss(angles[0], angles[0] + 10, an) * ss(angles[-1], angles[-1] - 10, an) * depth
    q = (np.interp(an, angles, delta) * w * px)[:, None] * ((d[:, :1] / rh[:, None]) * np.asarray(right, float) - (d[:, 1:] / rh[:, None]) * np.asarray(up, float))
    return smooth(P, q, iters) * step
