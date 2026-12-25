# 用法: bash ton.sh 前缀 [视角] —— 先搭无校色工程，再在同一进程里校色两轮、出图，写出 tone.npz
S="改成你的工作目录"; BL="blender"; rm -f tone.npz
"$BL" -b "角色建模/成员D/成员D_精修_v2.blend" --python-exit-code 1 -P hbuild.py -- "$S" "$S/h/tn.blend" 2>&1 | grep -E "saved|rror:|line|Error"
"$BL" -b tn.blend --python-exit-code 1 -P tonit.py -- "$S" $1 ${2:-fp nq} 2>&1 | grep -E "shot|neck|ratio|Error|Trace|line"; rm -f tn.blend tn.blend1
