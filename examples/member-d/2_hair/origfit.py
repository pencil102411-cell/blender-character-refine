# 原图正面 → 和脸部投影坐标对齐的 1000x1000 裁切 orig_fp.png（参数是配准算出来的，相关度 .89）
import numpy as np; from PIL import Image
k,ox,oy=4.06155394e-01,7.04956194e+02,1.81001133e+02; np.save("ofit.npy",np.array([k,ox,oy]))
Image.open("角色建模/成员D/成员D_坐姿_正面.png").convert("RGB").transform((1000,1000),Image.AFFINE,(k*.8,0,ox,0,k*.8,oy),Image.BICUBIC).save("orig_fp.png")
