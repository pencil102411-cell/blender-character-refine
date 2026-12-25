import bpy,sys,numpy as np
from mathutils import Vector,Matrix
out=sys.argv[-1]; sc=bpy.context.scene
for o in bpy.data.objects:
    if o.type=="CURVES" or o.name.startswith("耳环"): o.hide_render=True
az=np.radians(50); d=Vector((np.cos(az),np.sin(az),0)); R=Vector((-np.sin(az),np.cos(az),0)); t=Vector((-.085,.025,.372))
c=bpy.data.cameras.new("a"); co=bpy.data.objects.new("a",c); sc.collection.objects.link(co); c.type="ORTHO"; c.ortho_scale=.10; c.clip_end=50
co.matrix_world=Matrix(((R.x,0,d.x,t.x+4*d.x),(R.y,0,d.y,t.y+4*d.y),(R.z,1,d.z,t.z),(0,0,0,1))); sc.camera=co
sc.render.resolution_x=sc.render.resolution_y=1000; sc.render.resolution_percentage=100; sc.cycles.samples=16; sc.cycles.use_denoising=False
vl=sc.view_layers[0]; vl.use_pass_diffuse_color=True; sc.render.image_settings.media_type="MULTI_LAYER_IMAGE" if hasattr(sc.render.image_settings,"media_type") else "IMAGE"
sc.render.image_settings.file_format="OPEN_EXR_MULTILAYER"; sc.render.image_settings.color_depth="32"; sc.render.image_settings.exr_codec="ZIP"; sc.render.filepath=out; bpy.ops.render.render(write_still=True); print("done")
