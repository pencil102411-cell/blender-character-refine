"""第 2 步（Blender 里跑）：本体减到 4.8 万面。眼周、鼻头、蹄多留，被毛盖住的地方少留。"""
import bpy, sys, json
from pathlib import Path
import numpy as np

OUT, TARGET = sys.argv[sys.argv.index('--') + 1], 48000
d = np.load(OUT + '/skin.npz')
co, tri = d['co'], d['tri']
eyes = json.loads((Path(__file__).parent / 'eyes.json').read_text(encoding='utf8'))
me = bpy.data.meshes.new('s')
me.vertices.add(len(co)); me.vertices.foreach_set('co', co.ravel())
me.loops.add(tri.size); me.loops.foreach_set('vertex_index', tri.ravel())
me.polygons.add(len(tri)); me.polygons.foreach_set('loop_start', np.arange(0, tri.size, 3, dtype='i4'))
me.update()
ob = bpy.data.objects.new('s', me)
bpy.context.scene.collection.objects.link(ob)
bpy.context.view_layer.objects.active = ob
eyed = np.min([np.linalg.norm(co - e['center'], axis=1) for e in eyes], 0) * 1000
face = np.linalg.norm((co - np.array([.10, -.32, .77])) * [1, 1, .8], axis=1)
head = (co[:, 2] > .70) & (d['a_wool'] < .3)
keep = np.where(head, np.maximum(.10, np.clip((.10 - face) / .05, 0, 1) * .30), 0)
keep = np.max([keep, np.clip((30 - eyed) / 10, 0, 1) * .42 * head, d['a_hoof'] * .12, d['a_leather'] * .35], 0)
group = ob.vertex_groups.new(name='k')
w = np.round(np.clip(1 - keep * 1.6, 0, 1), 2)
for v in np.unique(w):
    group.add(np.where(w == v)[0].tolist(), float(v), 'REPLACE')
m = ob.modifiers.new('d', 'DECIMATE')
m.ratio, m.vertex_group, m.vertex_group_factor, m.use_collapse_triangulate = TARGET / len(tri), 'k', .05, True
e = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
e.calc_loop_triangles()
X, t = np.empty(len(e.vertices) * 3, 'f4'), np.empty(len(e.loop_triangles) * 3, 'i4')
e.vertices.foreach_get('co', X); e.loop_triangles.foreach_get('vertices', t)
np.savez(OUT + '/low.npz', co=X.reshape(-1, 3), tri=t.reshape(-1, 3))
print('减面', len(X) // 3, '点', len(t) // 3, '面')
