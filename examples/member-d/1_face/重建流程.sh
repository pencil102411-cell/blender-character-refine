S="改成你的工作目录"; PY="python"
"$PY" "$S/scripts/flat.py" "$S" 1.25 & "$PY" "$S/scripts/fix.py" "$S" go | tail -1 & "$PY" "$S/scripts/fix2.py" "$S" | grep -E "glasses|earr|rror" & wait
"blender" -b "$S/out/m.blend" --python-exit-code 1 -P "$S/scripts/apply.py" -- "$S" 1 "$S/out/fx.blend" 2>&1 | grep -E "gain|rror|Trace|line"
"blender" -b "$S/out/fx.blend" --python-exit-code 1 -P "$S/scripts/build.py" -- "$S" "$S/out/v2.blend" 2>&1 | grep -E "desat|tuck|dirt|rror|line|Trace"
