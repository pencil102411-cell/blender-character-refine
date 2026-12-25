"""第 1 步（Blender 里跑）：从 导演羊_毛发.blend 只读导出网格、贴图和每一根毛。"""
import bpy, sys
import numpy as np

OUT = sys.argv[sys.argv.index('--') + 1]
NAMES = {'导演羊_本体': 'skin', '左眼球': 'eye0', '右眼球': 'eye1'}


def read(seq, key, n, dtype='f4'):
    a = np.empty(n, dtype)
    seq.foreach_get(key, a)
    return a


for o in bpy.data.objects:
    if o.type == 'MESH' and o.name in NAMES:
        m = o.data
        m.calc_loop_triangles()
        n, t = len(m.vertices), len(m.loop_triangles)
        loops = read(m.loop_triangles, 'loops', t * 3, 'i4')
        d = dict(co=read(m.vertices, 'co', n * 3).reshape(-1, 3), no=read(m.vertices, 'normal', n * 3).reshape(-1, 3),
                 tri=read(m.loop_triangles, 'vertices', t * 3, 'i4').reshape(-1, 3))
        uv = np.zeros((n, 2), 'f4')
        uv[d['tri'].ravel()] = read(m.uv_layers[0].data, 'uv', len(m.loops) * 2).reshape(-1, 2)[loops]
        d['uv'] = uv
        for a in m.attributes:
            if a.domain == 'POINT' and a.data_type == 'FLOAT':
                d['a_' + a.name] = read(a.data, 'value', n)
        np.savez(f'{OUT}/{NAMES[o.name]}.npz', **d)
    elif o.type == 'CURVES':
        c = o.data
        n, m = len(c.points), len(c.curves)
        np.savez(f'{OUT}/h_{o.name}.npz', X=read(c.attributes['position'].data, 'vector', n * 3).reshape(m, -1, 3),
                 R=read(c.attributes['radius'].data, 'value', n).reshape(m, -1), C=read(c.attributes['毛色'].data, 'color', m * 4).reshape(m, 4)[:, :3])
for i in bpy.data.images:
    if i.packed_file and ('basecolor' in i.name or i.name in ('eyeL', 'eyeR')):
        name = 'basecolor' if 'basecolor' in i.name else i.name
        with open(f'{OUT}/{name}.img', 'wb') as f:
            f.write(i.packed_file.data)
