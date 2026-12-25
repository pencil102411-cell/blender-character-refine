"""核对“没打算动的地方真的没动”。两个 npz 都用 check_blend.py --dump 存。
python verts_diff.py 旧版.npz 新版.npz "z<-0.16" ["abs(y)>0.05" …]
每个条件单独统计：旧版这个范围里的点，在新版里还在不在原位。可用 x y z abs & |，条件之间互不影响。
"""
import sys
import numpy as np
from scipy.spatial import cKDTree

A, B = [np.load(p)["v"].astype(float) for p in sys.argv[1:3]]
d, _ = cKDTree(B).query(A, workers=-1)
h = np.ptp(A[:, 2])
print(f"旧 {len(A)} 点，新 {len(B)} 点；挪动或被删掉（离新版最近点超过 0.01% 全高）的 {int((d > h * 1e-4).sum())} 点，最大 {d.max():.5f}")
mv = d > h * 1e-4
if mv.any():
    print("变化区域 z：", A[mv, 2].min().round(3), "～", A[mv, 2].max().round(3))
x, y, z = A.T
fail = False
for c in sys.argv[3:]:
    q = eval(c, {"__builtins__": {}}, {"x": x, "y": y, "z": z, "abs": np.abs})
    m = d[q] > h * 1e-6
    fail |= bool(m.any())
    print(f"  {c}：{int(q.sum())} 点，移动或丢失 {int(m.sum())}，最大 {d[q].max() if q.any() else 0:.6f}", "← 不该动却动了" if m.any() else "没动")
sys.exit(1 if fail else 0)
