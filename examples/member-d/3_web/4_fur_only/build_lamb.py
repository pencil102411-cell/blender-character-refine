"""把 小羊建模/导演羊_毛发/导演羊_毛发.blend 做成网页用的导演羊（约两分钟）。

    py -3 blender/lamb/build_lamb.py            写进 public/models
    py -3 blender/lamb/build_lamb.py --out DIR  写到别处先看看

需要：Blender 5.3（默认用 PATH 里的 blender，可用环境变量 BLENDER_EXE 指定），py -3 -m pip install numpy scipy pillow
"""
import argparse, os, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITE = HERE.parents[1]
BLEND = SITE.parent / '小羊建模/导演羊_毛发/导演羊_毛发.blend'
BLENDER = os.environ.get('BLENDER_EXE', 'blender')
args = argparse.ArgumentParser()
args.add_argument('--out', default=str(SITE / 'public/models'))
args.add_argument('--blend', default=str(BLEND))
args = args.parse_args()
Path(args.out).mkdir(parents=True, exist_ok=True)


def blender(script, *front):
    subprocess.run([BLENDER, '-b', *front, '--factory-startup', '--python-exit-code', '1', '-P', str(HERE / script), '--', tmp], check=True, stdout=subprocess.DEVNULL)


with tempfile.TemporaryDirectory(prefix='lamb_') as tmp:
    blender('dump.py', args.blend)
    blender('decimate.py')
    subprocess.run([sys.executable, str(HERE / 'pack.py'), tmp, args.out], check=True)
