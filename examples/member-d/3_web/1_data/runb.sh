# 身体流程：减面 → 展开 → 转贴图 → 遮光 → 修手/指甲/表 → 打包。加 all 从头跑，不加只跑后两步
export PYTHONUTF8=1; set -e; PY="${PYTHON:-python}"; W="$(cygpath -m "$PWD")"
if [ "$1" = all ]; then $PY body1.py | tail -2; "${BLENDER:-blender}" -b --factory-startup -P dec_b.py -- "$W" 2>&1 | grep -E "\->|Error"; $PY body2.py | tail -1; $PY uvb2.py; $PY bodytex.py 2>/dev/null; $PY bodyvis.py | tail -1; fi
$PY bodyfix.py; $PY packb.py
