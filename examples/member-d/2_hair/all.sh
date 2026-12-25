# 成品 + 检查 + 全套图
S="改成你的工作目录"; BL="blender"; V2="角色建模/成员D/成员D_精修_v2.blend"; rm -f fin_*.png v3.blend t.blend
"$BL" -b "$V2" --python-exit-code 1 -P hbuild.py -- "$S" "$S/h/t.blend" g130.npz=hair f480.npz=fur 2>&1 | grep -E "saved|rror:|line|Error"
"$BL" -b "$V2" --python-exit-code 1 -P hbuild.py -- "$S" "$S/h/v3.blend" g130.npz=hair f480.npz=fur final 2>&1 | grep -E "saved|rror:|line|Error"; rm -f *.blend1
"$BL" -b v3.blend --python-exit-code 1 -P chk.py -- n3.npy > chk.log 2>&1; echo "chk $?"
"$BL" -b v3.blend --python-exit-code 1 -P ray.py > ray.log 2>&1; grep -c " --" ray.log
"$BL" -b t.blend --python-exit-code 1 -P rend.py -- "$S" fin $1 2>&1 | grep -E "Error:|Trace|line"; ls fin_* | wc -l
