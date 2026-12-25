# 成员D 毛发版重建：以 成员D_精修_v2.blend 为输入，生成 成员D_毛发_v3.blend
# 用前把 S 改成自己的工作目录，脚本放在 $S/h/
S="改成你的工作目录"; PY="python"; B="blender"; V2="角色建模/成员D/成员D_精修_v2.blend"; cd "$S/h"
"$B" -b "$V2" --python-exit-code 1 -P exp.py -- "$S"      # 导出网格 mesh.npz
"$PY" weld.py; "$PY" seg.py; "$PY" hflow.py                 # 焊接、分区、头发毛流
"$PY" fbase.py; "$PY" fmask2.py; "$PY" fbase.py                            # 皮草底面和毛流、皮草范围
"$PY" htrace.py 130000 tr130.npz                           # 追踪发丝
"$B" -b --factory-startup -P sdf1.py; "$PY" sdf2.py; "$B" -b --factory-startup -P sdf3.py; "$PY" shell.py   # 体素去毛刺，生成光滑内衬
"$PY" hbase.py                                             # 底模、独立额头、删除范围（部分脚本互相引用，首次跑按这个顺序）
cp base.npz base_h.npz; "$PY" origfit.py; "$PY" detail.py          # 下颌按原图轮廓贴合、脖子、耳朵、毛衣（重跑 hbase 后必须重新复制 base_h.npz）
"$PY" hgroom.py tr130.npz g130.npz 1500                    # 头发（最后一个数是沿雕刻追踪的刘海根数）
"$PY" shellfix.py g130.npz; "$PY" fgroom.py 620000 g130.npz f480.npz   # 内衬避开头发、皮草
bash ton.sh a9                                             # 脸和脖子的明暗、肤色按原图校两轮，写出 tone.npz（ton.sh 开头的 S 也要改）
rm -f stainfix.npz; "$B" -b "$V2" --python-exit-code 1 -P hbuild.py -- "$S" "$S/h/v3.blend" g130.npz=hair f480.npz=fur final   # 先出一版不带补色的
"$B" -b v3.blend --python-exit-code 1 -P alb.py -- "$S/h/alb.exr"; "$B" -b --factory-startup -P exr.py -- "$S/h"; "$PY" stainfix.py   # 左脸颊灰印补色系数 stainfix.npz，之后正式生成会自动用上
"$B" -b "$V2" --python-exit-code 1 -P hbuild.py -- "$S" "$S/h/v3.blend" g130.npz=hair f480.npz=fur final
"$B" -b "$V2" --python-exit-code 1 -P hbuild.py -- "$S" "$S/h/t.blend" g130.npz=hair f480.npz=fur   # 不带 final，出检查图用
"$B" -b "$S/h/t.blend" --python-exit-code 1 -P rend.py -- "$S" 前缀 f l r back side coat bang   # 检查图（rend.py 自带灯，用不带 final 的工程）

"$B" -b "$S/h/v3.blend" --python-exit-code 1 -P chk.py -- n3.npy   # 文件检查；ray.py 从相机打射线，查小洞属于哪个物体
