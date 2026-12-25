import bpy,sys,math,numpy as np
from mathutils import Vector
GD=.0036; s,out=sys.argv[sys.argv.index("--")+1:][:2]; z=np.load(s+"/out/fix2.npz"); fz=np.load(s+"/out/fix.npz")
o=bpy.data.objects["成员D_修脸"]; m=o.data; M=np.array(o.matrix_world); Mi=np.linalg.inv(M)
v=z["v"]; m.vertices.foreach_set("co",(v@Mi[:3,:3].T+Mi[:3,3]).astype(np.float32).ravel()); m.update(); m.normals_split_custom_set_from_vertices((z["n"]@M[:3,:3]).astype(np.float32))
C=np.load(s+"/out/col.npy"); C=np.where(C<=.04045,C/12.92,((C+.055)/1.055)**2.4); X=800+v[:,1]/.15*1600; Y=800-(v[:,2]-.375)/.15*1600; rg=C[:,0]/(C[:,1]+1e-4); lum=C.mean(1)
hair=(v[:,2]>.30)&(v[:,2]<.44)&(rg<1.12)&(lum>.12)&(lum<.45); tint=np.median(C[hair],0); print("hair tint",tint)
ss=lambda a,b,t:(lambda u:u*u*(3-2*u))(np.clip((t-a)/(b-a),0,1))
t=z["t"]; const=z['k'].copy()
skinz=(t>0)&(v[:,2]>.3622)&(v[:,2]<.38)           # 耳垂收口处恢复成皮肤
const[(v[:,2]>.3612)&(v[:,2]<.392)&(np.abs(v[:,1])<.056)&(v[:,0]>-.135)]=0
ear=(np.abs(np.abs(v[:,1])-.0445)<.0065)&(v[:,2]>.357)&(v[:,2]<.392)&(v[:,0]<-.108)
neck=(np.hypot(v[:,0]+.128,v[:,1])<.034)&(v[:,2]<.36)&(v[:,2]>.30)
facep=((np.abs(v[:,1])<.043)&(v[:,2]>.295)&(v[:,0]>-.118))*(1-ss(.394,.420,v[:,2])); facep=np.maximum(facep,fz['wm']*(1-ss(.394,.420,v[:,2])))
des=((v[:,2]>.20)&~ear&~neck&(rg>1.08)).astype(np.float32)*(1-facep)*np.clip((lum-.10)/.06,0,1)
des=np.maximum(des,ss(.396,.420,v[:,2])*(1-np.clip(fz["wf"]*1.0,0,1))*.9*(rg>1.05))
sk_=(ss(1.38,1.55,rg)*(lum>.16)*((v[:,2]<.428)&(np.abs(v[:,1])<np.where(v[:,2]<.392,.0505,.046))&(v[:,2]>.355)&((v[:,0]<-.098)|(np.abs(v[:,1])<.034)))); sk_=np.maximum(sk_,ss(1.5,1.7,rg)*(lum>.16)*(np.abs(v[:,1])<np.where(v[:,2]<.392,.0505,.046))*(v[:,2]<.425)*(v[:,2]>.295)); tmp=np.zeros(len(v)); const=const*(1-ss(1.35,1.6,rg)*(lum>.16)*(v[:,2]<.40)*(np.abs(v[:,1])<.0385)); des=des*(1-sk_)*(1-tmp);  m.attributes['wh'].data.foreach_set('value',(fz['wh']*(1-sk_)).astype(np.float32)); hd=(ss(.19,.22,v[:,2])*(1-facep)*(1-sk_)*(1-neck)*np.clip((lum-.05)/.05,0,1)).astype(np.float32); q=m.attributes.new('hz_head','FLOAT','POINT'); q.data.foreach_set('value',hd)
for k,a in(("hz_const",const),("hz_desat",des),("sz_skin",skinz.astype(np.float32))):
    q=m.attributes.new(k,"FLOAT","POINT"); q.data.foreach_set("value",a.astype(np.float32))
print("desat verts",int((des>.5).sum()),"const",int((const>.5).sum()))
mt=m.materials[0]; N=mt.node_tree.nodes; L=mt.node_tree.links; bs=[x for x in N if x.type=="BSDF_PRINCIPLED"][0]; c0=bs.inputs["Base Color"].links[0].from_socket
def attr(k): x=N.new("ShaderNodeAttribute"); x.attribute_name=k; return x.outputs["Fac"]
def mix(f,a,b,mode="MIX"):
    x=N.new("ShaderNodeMix"); x.data_type="RGBA"; x.blend_type=mode; i=[q for q in x.inputs if q.enabled]
    for so,c in zip(i,(f,a,b)):
        if hasattr(c,"links"): L.new(c,so)
        else: so.default_value=c
    return [q for q in x.outputs if q.enabled][0]
bw=N.new("ShaderNodeRGBToBW"); L.new(c0,bw.inputs[0]); tl=float(tint@[.2126,.7152,.0722]); tn=mix(1.0,bw.outputs[0],(*(tint/tl),1),"MULTIPLY")
xm=N.new('ShaderNodeMath'); xm.operation='MAXIMUM'; L.new(attr('wm'),xm.inputs[0]); L.new(attr('hz_head'),xm.inputs[1]); xs=N.new('ShaderNodeMath'); xs.operation='MULTIPLY_ADD'; L.new(xm.outputs[0],xs.inputs[0]); xs.inputs[1].default_value=-.2; xs.inputs[2].default_value=.5; L.new(xs.outputs[0],bs.inputs['Specular IOR Level']); c1=mix(attr("hz_desat"),c0,tn); kc=np.concatenate([np.where(z['kc'].max(1,keepdims=True)>0,z['kc'],tint),np.ones((len(v),1))],1).astype(np.float32); kc[:,:3]=(kc[:,:3]@[.2126,.7152,.0722])[:,None]/tl*tint; qa=m.attributes.new('fill_col','FLOAT_COLOR','POINT'); qa.data.foreach_set('color',kc.ravel()); xa=N.new('ShaderNodeAttribute'); xa.attribute_name='fill_col'; hc=attr('hz_const'); c1=mix(hc,c1,xa.outputs['Color'])
for nm_,val in(('Roughness',.55),('Metallic',0.0)):
    so=bs.inputs[nm_]; mm=N.new('ShaderNodeMix'); mm.data_type='FLOAT'; L.new(so.links[0].from_socket,mm.inputs[2]); mm.inputs[3].default_value=val; mh=N.new('ShaderNodeMath'); mh.operation='MAXIMUM'; L.new(hc,mh.inputs[0]); L.new(attr('hz_head'),mh.inputs[1]); L.new(mh.outputs[0],mm.inputs[0]); L.new(mm.outputs[0],so)
if 1: pass; c1=mix(attr("sz_skin"),c1,(.40,.225,.195,1)); L.new(c1,bs.inputs["Base Color"])
# ---------- 材质
def mat(n,col,met=0,ro=.5,**k):
    x=bpy.data.materials.new(n); x.use_nodes=True; b=[q for q in x.node_tree.nodes if q.type=="BSDF_PRINCIPLED"][0]; b.inputs["Base Color"].default_value=(*col,1); b.inputs["Metallic"].default_value=met; b.inputs["Roughness"].default_value=ro
    for a,c in k.items(): b.inputs[a.replace("_"," ")].default_value=c
    return x
gold=mat("M_金色金属",(.86,.60,.33),1,.22); pearl=mat("M_珍珠",(.82,.79,.76),0,.2,Coat_Weight=.8,Coat_Roughness=.06,Sheen_Weight=.15)
lens=mat("M_红色镜片",(.30,.006,.010),0,.05,Transmission_Weight=.8,IOR=1.12,Alpha=.95); knit=mat("M_黑色针织",(.010,.010,.011),0,.92,Sheen_Weight=.06,Specular_IOR_Level=.25)
col=bpy.data.collections.new("成员D_配件"); bpy.context.scene.collection.children.link(col)
def add(n,me,ma):
    x=bpy.data.objects.new(n,me); me.materials.append(ma); col.objects.link(x)
    for p in me.polygons: p.use_smooth=True
    return x
def tube(paths,rad,n,ma,res=8):
    vs,fs=[],[]
    for pts,closed in paths:
        p=[Vector(q) for q in pts]; k=len(p); base=len(vs); up=None
        for i in range(k):
            a=p[i-1] if (i or closed) else p[0]; b=p[(i+1)%k] if (i<k-1 or closed) else p[-1]; d=(b-a).normalized()
            if up is None: up=d.orthogonal().normalized()
            up=(up-d*up.dot(d)).normalized(); w=d.cross(up)
            vs+=[p[i]+(up*math.cos(2*math.pi*j/res)+w*math.sin(2*math.pi*j/res))*rad for j in range(res)]
        for i in range(k if closed else k-1):
            for j in range(res): a,b=base+i*res,base+((i+1)%k)*res; fs.append((a+j,a+(j+1)%res,b+(j+1)%res,b+j))
        if not closed: fs+= [tuple(base+j for j in range(res))[::-1],tuple(base+(k-1)*res+j for j in range(res))]
    me=bpy.data.meshes.new(n); me.from_pydata(vs,[],fs); return add(n,me,ma)
def ball(n,cs,ma,seg=40):
    vs,fs=[],[]
    for c,r in cs:
        b=len(vs); R=seg//2
        for i in range(R+1):
            for j in range(seg): a,q=math.pi*i/R,2*math.pi*j/seg; vs.append((c[0]+r*math.sin(a)*math.cos(q),c[1]+r*math.sin(a)*math.sin(q),c[2]+r*math.cos(a)))
        for i in range(R):
            for j in range(seg): fs.append((b+i*seg+j,b+(i+1)*seg+j,b+(i+1)*seg+(j+1)%seg,b+i*seg+(j+1)%seg))
    me=bpy.data.meshes.new(n); me.from_pydata(vs,[],fs); me.validate(); return add(n,me,ma)
ring=lambda c,a,b,ra,rb,k=20:[tuple(Vector(c)+Vector(a)*ra*math.cos(2*math.pi*i/k)+Vector(b)*rb*math.sin(2*math.pi*i/k)) for i in range(k)]
# ---------- 耳环
for tag,x,y in(("右",-.1158,-.0445),("左",-.1178,.0440)):
    links=[]; zt=.3628; links.append((ring((x,y,zt+.0003),(1,0,0),(0,0,1),.0016,.0019),True))
    def chain(z0,z1,k):
        h=(z0-z1)/k
        for i in range(k): links.append((ring((x,y,z0-h*(i+.5)),(1,0,0) if i%2 else (0,1,0),(0,0,1),.00062,h*.66,14),True))
    chain(zt-.0013,.3513,6); chain(.3443,.3395,3); tube(links,.00022,f"耳环链_{tag}",gold)
    ball(f"耳环珍珠_{tag}",[((x,y,.3478),.0033),((x,y,.3360),.0034)],pearl); ball(f"耳环金扣_{tag}",[((x,y,zz),.0007) for zz in(.3512,.3444,.3395,.3325)],gold,16)
# ---------- 墨镜
u=Vector((0,1,0)); w=Vector((-.639,0,.739)).normalized(); n=Vector((.758,0,.652)).normalized(); c0=Vector((-.0812,0,.4782))-n*GD; pt=lambda a,b,d=0:c0+u*a+w*b+n*d
rim=[]; vs,fs=[],[]
for sy in(-1,1):
    K=72; e=[(sy*.0277+.0193*math.cos(2*math.pi*i/K),.0108*math.sin(2*math.pi*i/K)) for i in range(K)]; rim.append(([pt(a,b) for a,b in e],True))
    for d in(.0004,-.0004):
        b0=len(vs)
        for r in range(0,9): vs+=[pt(sy*.0277+(a-sy*.0277)*r/8,b*r/8,d+.0009*(1-(r/8)**2)) for a,b in e]
        for r in range(8):
            for i in range(K): q=(b0+r*K+i,b0+(r+1)*K+i,b0+(r+1)*K+(i+1)%K,b0+r*K+(i+1)%K); fs.append(q if d>0 else q[::-1])
tube(rim,.00052,"墨镜_镜框",gold,10); me=bpy.data.meshes.new("墨镜_镜片"); me.from_pydata(vs,[],fs); me.validate(); add("墨镜_镜片",me,lens)
W=[([pt(-.0088+.0176*i/16,.0022+.0030*math.sin(math.pi*i/16),.0008*math.sin(math.pi*i/16)) for i in range(17)],False)]
for sy in(-1,1):
    W.append(([pt(sy*.0092,-.002),pt(sy*.0082,-.0036,-.0012),pt(sy*.0068,-.0045,-.0022)],False)); W.append(([pt(sy*.0469,.0012),pt(sy*.0488,.0014,-.0004),pt(sy*.0500,.0012,-.0016)],False))
    A=[Vector(q) for q in((-.0826-.758*GD,sy*.0500,.4775-.652*GD),(-.0905,sy*.0528,.4660),(-.1015,sy*.0572,.4502),(-.1138,sy*.0612,.4325),(-.1250,sy*.0632,.4150),(-.1340,sy*.0635,.4000))]
    P=[]
    for i in range(len(A)-1):
        p0,p1,p2,p3=A[max(i-1,0)],A[i],A[i+1],A[min(i+2,len(A)-1)]
        for k in range(8): t_=k/8; P.append(.5*((2*p1)+(p2-p0)*t_+(2*p0-5*p1+4*p2-p3)*t_**2+(3*p1-p0-3*p2+p3)*t_**3))
    W.append((P+[A[-1]],False))
tube(W,.00045,"墨镜_镜腿鼻梁",gold,8); ball("墨镜_鼻托",[(pt(sy*.0066,-.0050,-.0026),.0011) for sy in(-1,1)],mat("M_鼻托",(.8,.75,.7),0,.25,Transmission_Weight=.6),16)
# ---------- 领口
q=np.load(s+"/out/collar.npz"); T,Zs,G=q["T"],q["Z"],q["G"].copy()
from math import exp
W0=~np.isnan(G); G0=np.where(W0,G,0); Gs=np.zeros_like(G)
for i in range(len(T)):
    for j in range(len(Zs)): k=np.exp(-((T-T[i])/11)**2)[:,None]*np.exp(-((Zs-Zs[j])/.0022)**2)[None]*W0; Gs[i,j]=(k*G0).sum()/k.sum()
def R(t,zz): j=np.clip((zz-Zs[0])/.002,0,len(Zs)-1.001); a=int(j); i=np.clip((t+90)/5,0,len(T)-1.001); b=int(i); fa,fb=j-a,i-b; return (Gs[b,a]*(1-fa)+Gs[b,a+1]*fa)*(1-fb)+(Gs[b+1,a]*(1-fa)+Gs[b+1,a+1]*fa)*fb
_z=np.polyfit(np.array([0,20,45,60,75,88.])**2/1e3,[.3190,.3197,.3232,.3280,.3350,.3405],3); ZT=lambda t:float(np.polyval(_z,t*t/1e3))
_n=np.polyfit(np.array([0,25,50,75,90.])**2/1e3,[.0190,.0183,.0187,.0236,.0262],3); neck=lambda t:float(np.polyval(_n,t*t/1e3))
_t=np.arange(-88,89,2.); _r=np.array([R(t,min(ZT(t)-.0045,.314))+.0011 for t in _t]); _c=np.clip((abs(_t)-52)/18,0,1); _c=_c*_c*(3-2*_c); _r=_r*(1-_c)+np.minimum(_r,.0300)*_c
_k=np.exp(-((_t[:,None]-_t[None])/7)**2); _r=(_k*_r).sum(1)/_k.sum(1); RT=lambda t:float(np.interp(t,_t,_r))
vs,uv=[],[]; TH=np.arange(-88,88.1,1.)
for t in TH:
    zt=ZT(t); rt=RT(t); prof=[]
    zb=.2915; prof.append((R(t,zb)-.0012,zb+.0006)); prof.append((R(t,zb)+.0006,zb-.0003))
    for k in range(1,19): zz=zb+(zt-.0022-zb)*k/18; prof.append((R(t,min(zz,.314))+.0013 if zz<.313 else rt,zz))
    ri=neck(t)+.0001
    for k in range(1,11): a=math.pi*k/10; prof.append(((rt+ri)/2+(rt-ri)/2*math.cos(a),zt-.0022+.0022*math.sin(a)-(.0016*k/10)))
    prof.append((ri-.0008,zt-.0065)); L_=0; pr=None
    for r_,zz in prof:
        if pr: L_+=math.hypot(r_-pr[0],zz-pr[1])
        pr=(r_,zz); vs.append((-.128+r_*math.cos(math.radians(t)),r_*math.sin(math.radians(t)),zz)); uv.append((math.radians(t)*.026,L_))
a_=np.degrees(np.arctan2(v[:,1],v[:,0]+.128)); r_=np.hypot(v[:,0]+.128,v[:,1]); cand=np.where((abs(a_)<88)&(v[:,2]>.2935)&(v[:,2]<.345)&(r_<.0345)&(lum<.30))[0]
gt=np.arange(-88,88.5,1.); ztv=np.interp(a_[cand],gt,[ZT(t) for t in gt]); rtv=np.interp(a_[cand],gt,[RT(t) for t in gt]); nv=np.interp(a_[cand],gt,[neck(t) for t in gt])
low=v[cand,2]<.313; ro=rtv.copy(); ro[low]=[R(t,zz)+.0013 for t,zz in zip(a_[cand][low],v[cand,2][low])]
hairlike=(rg[cand]<1.12)&(lum[cand]>.12); inside=(v[cand,2]<ztv+.004)&(r_[cand]>ro-.0010)&(r_[cand]<ro+.0045)&~hairlike; ii=cand[inside]; w_=ss(64,50,np.abs(a_[ii])); k_=1+w_*((ro[inside]-.0016)/r_[ii]-1)
nb=v.copy(); nb[ii,0]=-.128+(v[ii,0]+.128)*k_; nb[ii,1]=v[ii,1]*k_; nb[ii,2]=v[ii,2]*(1-w_)+w_*np.minimum(v[ii,2],ztv[inside]-.0030); m.vertices.foreach_set("co",(nb@Mi[:3,:3].T+Mi[:3,3]).astype(np.float32).ravel()); print("collar tuck",len(ii))
sk2=skinz.astype(np.float32); sk2=np.maximum(sk2,tmp.astype(np.float32)); dirt=cand[(np.abs(a_[cand])<62)&(v[cand,2]>ztv-.004)&(r_[cand]<nv+.0055)&(lum[cand]<.30)]; sk2[dirt]=1; m.attributes["sz_skin"].data.foreach_set("value",sk2.astype(np.float32)); print("neck dirt",len(dirt))
K=len(prof); fs=[(i*K+j,(i+1)*K+j,(i+1)*K+j+1,i*K+j+1) for i in range(len(TH)-1) for j in range(K-1)]
me=bpy.data.meshes.new("高领领口"); me.from_pydata(vs,[],fs); ul=me.uv_layers.new(name="UVMap")
for l in me.loops: ul.data[l.index].uv=(uv[l.vertex_index][0]*10,uv[l.vertex_index][1]*10)
c_=add("高领领口",me,knit); sm=c_.modifiers.new("s","SUBSURF"); sm.levels=1; sm.render_levels=2
kn=knit.node_tree; b=[x for x in kn.nodes if x.type=="BSDF_PRINCIPLED"][0]; uvn=kn.nodes.new("ShaderNodeUVMap"); uvn.uv_map="UVMap"; hts=[]
for ax_,sc in(("X",20),):
    wv=kn.nodes.new("ShaderNodeTexWave"); wv.bands_direction=ax_; wv.inputs["Scale"].default_value=sc; kn.links.new(uvn.outputs[0],wv.inputs[0]); hts.append(wv.outputs["Fac"])
ma=kn.nodes.new("ShaderNodeMath"); ma.operation="MULTIPLY_ADD"; ma.inputs[0].default_value=0; ma.inputs[1].default_value=.25; kn.links.new(hts[0],ma.inputs[2])
bp=kn.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value=.45; bp.inputs["Distance"].default_value=.0004; kn.links.new(ma.outputs[0],bp.inputs["Height"]); kn.links.new(bp.outputs[0],b.inputs["Normal"])
bpy.ops.wm.save_as_mainfile(filepath=out,compress=True); print("saved",[ (x.name,len(x.data.polygons)) for x in col.objects])
