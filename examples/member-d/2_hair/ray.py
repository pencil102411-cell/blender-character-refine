import bpy,numpy as np
from mathutils import Vector
sc=bpy.context.scene; dg=bpy.context.evaluated_depsgraph_get(); me=bpy.data.objects["成员D_修脸"].data
att={k:np.zeros(len(me.vertices),"f4") for k in ("毛衣",)}
for k in att: me.attributes[k].data.foreach_get("value",att[k])
print("ATTR",[a.name for a in me.attributes])
V={"l":(35,(-.07,0,.39),.22,1000,(660.5,493)),"r":(-35,(-.07,0,.39),.22,1000,(463,956)),"nq":(35,(-.1,0,.33),.10,800,(301.5,722)),"fp90":(90,(-.09,0,.365),.15,900,(785,619)),"coat":(0,(-.05,0,.115),.38,1000,(474.6,747))}
for n,(az,t,s,px,(u,v)) in V.items():
    a=np.radians(az); d=np.array([np.cos(a),np.sin(a),0]); R=np.array([-np.sin(a),np.cos(a),0]); print("==",n); w={"l":5,"r":7,"nq":14,"fp90":8,"coat":6}[n]
    for dv in np.linspace(-w,w,7):
        row=[]
        for du in np.linspace(-w,w,7):
            o=np.array(t)+R*(u+du-px/2)*s/px+np.array([0,0,1])*(px/2-v-dv)*s/px+d*2
            h,loc,nn,fi,ob,_=sc.ray_cast(dg,Vector(o),Vector(-d))
            if not h: row.append("--"); continue
            depth=2-(np.array(loc)-np.array(t))@d; row.append(f"{ob.name[:2]}{ob.name[-1]}{(np.array(loc)-np.array(t))@d*1e4:5.0f}")
            if abs(du)<.1 and abs(dv)<.1:
                e=me.polygons[fi].vertices if ob.name=="成员D_修脸" else []; print("   center",ob.name,[round(x,4) for x in loc],"毛衣",[round(float(att["毛衣"][i]),2) for i in e])
        print("  "," ".join(row))
