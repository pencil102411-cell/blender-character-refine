export PYTHONUTF8=1
set -e; set -o pipefail; PY="${PYTHON:-python}"; rm -f e.png a.png
$PY head2.py > head2.log 2>&1 || { tail -5 head2.log; exit 1; }; grep -E "图块|点|眼白|缝合|闭合" head2.log; $PY hvis.py 2>/dev/null | tail -1; $PY pack0.py
