# 一个 Blender 进程里完成：无校色渲染 → 校色 → 再渲染 → 二次校色 → 出图。用法 blender -b tn.blend -P tonit.py -- S 前缀 视角…
import bpy,sys,os,subprocess,time,numpy as np
A=sys.argv[sys.argv.index("--")+1:]; S,PX,VW=A[0],A[1],A[2:]; H=S+"/h/"; PYX="python"; T0=time.time()
h=open(H+"hbuild.py",encoding="utf-8").read(); i=h.index("# ---------- 脸部整体明暗"); j=h.index("# ---------- 毛衣和领口用同一种针织"); SEC=h[i:j]; import re
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
me=bpy.data.objects["成员D_修脸"].data
def shot(p,v):
    k=set(o.name for o in bpy.data.objects); sys.argv=["b","--",S,p,"nohair"]+v; exec(compile(open(H+"rend.py",encoding="utf-8").read(),"rend.py","exec"),{"__name__":"r"})
    for o in [o for o in bpy.data.objects if o.name not in k]: bpy.data.objects.remove(o)
    print("shot",p,round(time.time()-T0,1),flush=True)
def tone():   # 只更新属性；第一次顺便接节点
    s=SEC; a=me.attributes.get("脸部调色")
    if a: me.attributes.remove(a); s=s[:s.index("    bt=me.materials[0].node_tree; pb1=")]
    exec(compile(s,"tone","exec"),dict(globals()))
    g=dict(globals()); g["pc"]=bpy.data.collections["成员D_配件"]; i=h.index("def mkmesh"); j=h.index('pc=bpy.data.collections["成员D_配件"]'); exec(compile(h[i:j],"mk","exec"),g); i=h.index("# ---------- 脖子侧面"); j=h.index("# ---------- 高领领口、耳朵"); exec(compile(h[i:j],"ns","exec"),g)
if os.path.exists(H+"tone.npz"): os.remove(H+"tone.npz")
shot("a0",["fp"]); subprocess.check_call([PYX,"tone.py","a0_nh_fp.png"],cwd=H); tone(); shot("a1",["fp"]); subprocess.check_call([PYX,"tone.py","a1_nh_fp.png","2"],cwd=H); tone(); shot(PX,VW)
