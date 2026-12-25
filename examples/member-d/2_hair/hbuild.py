# 打开 v2，改底模、挂上毛发曲线 → 输出
import bpy,sys,numpy as np,time,os; t0=time.time()
s_,out,*G=sys.argv[sys.argv.index("--")+1:]; H=s_+"/h/"
ob=bpy.data.objects["成员D_修脸"]; me=ob.data; n=len(me.vertices); w=np.load(H+"w.npz"); inv=w["inv"]; b=np.load(H+"base.npz"); B=b["B"][inv].astype("f4"); hw=b["hw"][inv]; fh=b["fh"][inv]; NB=b["NB"][inv].astype("f4"); C=w["C"][inv]; v0=w["v"][inv]
moved=np.linalg.norm(B-v0,axis=1)>1e-6
no=np.empty(len(me.loops)*3,"f4"); me.corner_normals.foreach_get("vector",no); no=no.reshape(-1,3); vi=np.empty(len(me.loops),"i4"); me.loops.foreach_get("vertex_index",vi)
me.vertices.foreach_set("co",B.ravel()); q=moved[vi]; no[q]=NB[vi][q]; me.update(); me.normals_split_custom_set(no.tolist()) if False else None
if "custom_normal" in me.attributes: me.attributes.remove(me.attributes["custom_normal"])
a=me.attributes.new("custom_normal","FLOAT_VECTOR","CORNER"); a.data.foreach_set("vector",no.ravel())
sc=bpy.context.scene; co=bpy.data.collections.new("成员D_毛发"); sc.collection.children.link(co)
def get(k): x=np.empty(n,"f4"); me.attributes[k].data.foreach_get("value",x); return x
def put(k,x): me.attributes[k].data.foreach_set("value",x.astype("f4"))
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
fc=np.empty(n*4,"f4"); me.attributes["fill_col"].data.foreach_get("color",fc); fc=fc.reshape(-1,4); hc=get("hz_const"); z=B[:,2]
base=np.array([.105,.097,.104])*(1-.75*ss(.446,.458,z)*ss(.040,.012,np.abs(B[:,1]))*ss(-.135,-.115,B[:,0]))[:,None]; skin=np.array([.46,.285,.245]); fw=ss(.25,.8,fh)[:,None]; hl=ss(.432,.452,z)[:,None]; fk=skin*(1-hl)+np.array([.15,.12,.12])*hl; col=base*(1-fw)+fk*fw
k=np.where(fh>.02,ss(.02,.3,fh)*ss(.389,.3915,z),ss(.15,.7,hw)*ss(.389,.396,np.where((np.abs(B[:,1])<.050)&(B[:,0]>-.085),z,1))); pw=np.maximum(ss(.0,.5,b["pw"][inv]),b["nk"][inv]); k=k*(1-pw); ph=np.maximum(ss(.02,.3,fh)*ss(.3915,.389,z),pw); uq_=np.empty(len(me.loops)*2,"f4"); me.uv_layers["FaceProj"].uv.foreach_get("vector",uq_); uq_=uq_.reshape(-1,2); lp=pw[vi]>0; uq_[lp]=np.stack([B[vi][lp][:,1]/.15+.5,.5+(B[vi][lp][:,2]-.375)/.15],1); me.uv_layers["FaceProj"].uv.foreach_set("vector",uq_.ravel()); put("wh",get("wh")*(1-pw)); put("wm",np.maximum(get("wm"),pw)); put("wf",np.maximum(get("wf"),ph)); put("wh",get("wh")*(1-ss(.02,.3,fh))); put("hz_desat",get("hz_desat")*(1-ph)); hc=hc*(1-ph); put("sz_skin",get("sz_skin")*(1-ph)); put("hz_head",get("hz_head")*(1-ph)); fc[:,:3]=np.where((k>0)[:,None],col*np.minimum(1,k/np.maximum(k,1e-6))[:,None],fc[:,:3]); me.attributes["fill_col"].data.foreach_set("color",fc.ravel().astype("f4")); pk=np.clip(b["pw"][inv],0,1); fc[pk>0,:3]=[.60,.295,.255]; nk=b["nk"][inv]; fc[nk>0,:3]=[.50,.275,.225]; pk=np.maximum(pk,nk); me.attributes["fill_col"].data.foreach_set("color",fc.ravel().astype("f4")); k=np.maximum(k,pk); put("hz_const",np.maximum(hc*(1-fw[:,0]),k)); put("sz_skin",get("sz_skin")*(1-k)); put("wm",np.maximum(get("wm"),k))
cw=ss(.1,.6,b["cw"][inv]); me.attributes["fill_col"].data.foreach_get("color",(q_:=np.empty(n*4,"f4"))); q_=q_.reshape(-1,4); q_[cw>0,:3]=[.010,.0085,.0098]; me.attributes["fill_col"].data.foreach_set("color",q_.ravel()); put("hz_const",np.maximum(get("hz_const"),cw)); put("wm",np.maximum(get("wm"),cw)); # 删掉外套上的雕刻毛刺面（由独立内衬代替）
me.attributes.new("毛衣","FLOAT","POINT").data.foreach_set("value",b["swt"][inv].astype("f4")); dl=me.attributes.new("del","BOOLEAN","POINT"); dl.data.foreach_set("value",b["dele"][inv])
ng=bpy.data.node_groups.new("tmp_del","GeometryNodeTree"); ng.interface.new_socket("G",in_out="INPUT",socket_type="NodeSocketGeometry"); ng.interface.new_socket("G",in_out="OUTPUT",socket_type="NodeSocketGeometry"); i_=ng.nodes.new("NodeGroupInput"); o_=ng.nodes.new("NodeGroupOutput"); de=ng.nodes.new("GeometryNodeDeleteGeometry"); de.domain="POINT"; na=ng.nodes.new("GeometryNodeInputNamedAttribute"); na.data_type="BOOLEAN"; na.inputs[0].default_value="del"; ng.links.new(i_.outputs[0],de.inputs[0]); ng.links.new([x for x in na.outputs if x.enabled][0],de.inputs[1]); en=ng.nodes.new("GeometryNodeInputMeshEdgeNeighbors"); cq=ng.nodes.new("FunctionNodeCompare"); cq.data_type="INT"; cq.operation="LESS_THAN"; ci_=[x for x in cq.inputs if x.enabled]; ci_[1].default_value=1; ng.links.new(en.outputs[0],ci_[0]); d2=ng.nodes.new("GeometryNodeDeleteGeometry"); d2.domain="EDGE"; d2.mode="EDGE_FACE"; ng.links.new(de.outputs[0],d2.inputs[0]); ng.links.new(cq.outputs[0],d2.inputs[1]); ng.links.new(d2.outputs[0],o_.inputs[0])
md=ob.modifiers.new("d","NODES"); md.node_group=ng; dg=bpy.context.evaluated_depsgraph_get(); nm=bpy.data.meshes.new_from_object(ob.evaluated_get(dg),preserve_all_data_layers=True,depsgraph=dg); ob.modifiers.clear(); old=me; ob.data=nm; bpy.data.meshes.remove(old); nm.name="成员D_本体"; me=nm; bpy.data.node_groups.remove(ng); me.attributes.remove(me.attributes["del"]); print("mesh now",len(me.vertices),len(me.polygons),[m.name[:10] for m in me.materials],[u.name for u in me.uv_layers])
def mkmesh(name,P,F,mt,col):
    F=np.asarray(F,"i4"); q=bpy.data.meshes.new(name); q.vertices.add(len(P)); q.vertices.foreach_set("co",P.astype("f4").ravel()); q.loops.add(F.size); q.loops.foreach_set("vertex_index",F.ravel()); q.polygons.add(len(F)); q.polygons.foreach_set("loop_start",np.arange(0,F.size,F.shape[1],dtype="i4")); q.polygons.foreach_set("use_smooth",np.ones(len(F),bool)); q.update(); q.validate(); q.materials.append(mt); o=bpy.data.objects.new(name,q); col.objects.link(o); return o
pc=bpy.data.collections["成员D_配件"]; g_=np.load(H+"brow.npz"); gp,gf=g_["P"],g_["F"]; bo=mkmesh("额头",gp,gf,me.materials[0],pc); bo.visible_shadow=False; bo.visible_diffuse=False; bo.visible_glossy=False; q=bo.data; zz=gp[:,2]; yy=gp[:,1]
uv=np.stack([gp[:,1]/.15+.5,.5+(gp[:,2]-.375)/.15],1)[gf.ravel()].astype("f4"); q.uv_layers.new(name="UVMap"); q.uv_layers.new(name="FaceProj"); q.uv_layers["FaceProj"].uv.foreach_set("vector",uv.ravel()); q.uv_layers.active_index=0
kk=ss(.403,.413,zz); sh_=ss(.428,.452,zz)[:,None]; cs=skin*(1-sh_)+np.array([.035,.03,.032])*sh_
for a_,x_ in dict(wf=1-kk*0,wm=1,wh=0,sk=1,hz_head=0,hz_const=kk,hz_desat=0,sz_skin=0).items(): q.attributes.new(a_,"FLOAT","POINT").data.foreach_set("value",(np.zeros(len(gp))+x_).astype("f4"))
q.attributes.new("fill_col","FLOAT_COLOR","POINT").data.foreach_set("color",np.c_[cs,np.ones(len(gp))].astype("f4").ravel())
q.attributes.new("渐隐","FLOAT","POINT").data.foreach_set("value",g_["fade"].astype("f4")); bm_=me.materials[0].copy(); bm_.name="M_额头"; q.materials[0]=bm_; nt=bm_.node_tree; ou=[x for x in nt.nodes if x.type=="OUTPUT_MATERIAL" and x.is_active_output][0]; sk_=ou.inputs[0].links[0].from_socket; tp=nt.nodes.new("ShaderNodeBsdfTransparent"); mx=nt.nodes.new("ShaderNodeMixShader"); fa=nt.nodes.new("ShaderNodeAttribute"); fa.attribute_name="渐隐"; nt.links.new(fa.outputs["Fac"],mx.inputs[0]); nt.links.new(tp.outputs[0],mx.inputs[1]); nt.links.new(sk_,mx.inputs[2]); nt.links.new(mx.outputs[0],ou.inputs[0])
# ---------- 下巴左侧一粒暗像素（原始贴图自带）：这一小块改取旁边 5px 处的贴图坐标
k_=len(me.vertices); vv=np.empty(k_*3,"f4"); me.vertices.foreach_get("co",vv); vv=vv.reshape(-1,3); du_=vv[:,1]/.00015+500; dv_=(.375-vv[:,2])/.00015+500; fr_=vv[:,0]>-.076
ds_=np.where(fr_,np.hypot(du_-447.5,dv_-851),99); dq_=np.where(fr_,np.hypot(du_-450,dv_-843),99); li_=np.empty(len(me.loops),"i4"); me.loops.foreach_get("vertex_index",li_); uvm=me.uv_layers[0]; uw=np.empty(len(li_)*2,"f4"); uvm.uv.foreach_get("vector",uw); uw=uw.reshape(-1,2)
sf_=np.repeat((ds_[li_].reshape(-1,3)<5).any(1),3); uw[sf_]=uw[np.argmin(dq_[li_])]; uvm.uv.foreach_set("vector",uw.ravel()); print("dot loops",sf_.sum(),uvm.name)
# ---------- 眼睛：去掉盖在瞳孔上的一层反光（照片贴图自带高光点）
def inpoly(P,x,y):
    r=np.zeros(len(x),bool)
    for (x1,y1),(x2,y2) in zip(P,P[1:]+P[:1]): c=(y1>y)!=(y2>y); r^=c&(x<(x2-x1)*(y-y1)/(y2-y1 if y2!=y1 else 1)+x1)
    return r
ey=np.zeros(k_)
for P_e in([(268,424),(330,394),(400,430),(402,458),(340,468),(280,448)],[(572,440),(640,394),(716,414),(708,446),(640,466),(574,460)]):
    cx=np.mean([p[0] for p in P_e]); cy=np.mean([p[1] for p in P_e])
    for s_ in(1.0,.96,.92,.88,.84): ey+=inpoly([(cx+(x-cx)*s_,cy+(y-cy)*s_) for x,y in P_e],du_,dv_)*.2
ey*=vv[:,0]>-.095; me.attributes.new("眼部","FLOAT","POINT").data.foreach_set("value",ey.astype("f4")); bt=me.materials[0].node_tree; pe=[x for x in bt.nodes if x.type=="BSDF_PRINCIPLED"][0]; se=pe.inputs["Specular IOR Level"].links[0].from_socket; ae=bt.nodes.new("ShaderNodeAttribute"); ae.attribute_name="眼部"; me_=bt.nodes.new("ShaderNodeMapRange"); me_.inputs[3].default_value=1; me_.inputs[4].default_value=.04; mu=bt.nodes.new("ShaderNodeMath"); mu.operation="MULTIPLY"; bt.links.new(ae.outputs["Fac"],me_.inputs[0]); bt.links.new(se,mu.inputs[0]); bt.links.new(me_.outputs[0],mu.inputs[1]); bt.links.new(mu.outputs[0],pe.inputs["Specular IOR Level"]); print("eye verts",(ey>.5).sum())
# ---------- 脸部整体明暗和肤色往原图校
if os.path.exists(H+"tone.npz"):
    tn=np.load(H+"tone.npz"); k_=len(me.vertices); vv=np.empty(k_*3,"f4"); me.vertices.foreach_get("co",vv); vv=vv.reshape(-1,3); uu=vv[:,1]/.00015+500; w2=(.375-vv[:,2])/.00015+500; iu=np.clip(uu,0,998.99); iv=np.clip(w2,0,998.99)
    def smp(Z): a,b_=iv.astype(int),iu.astype(int); fa,fb=(iv-a)[:,None],(iu-b_)[:,None]; return (Z[a,b_]*(1-fa)+Z[a+1,b_]*fa)*(1-fb)+(Z[a,b_+1]*(1-fa)+Z[a+1,b_+1]*fa)*fb
    ns=np.empty(k_*3,"f4"); me.vertex_normals.foreach_get("vector",ns); ns=ns.reshape(-1,3); under=ss(-.50,-.78,ns[:,2])   # 下巴底面朝下的部分归脖子
    jf_=np.load(H+'jawfit.npz'); gj=~np.isnan(jf_['rm']); aj=np.degrees(np.arctan2(w2-690.,uu-500.)); aj=np.where(aj<-90,aj+360,aj); RH_=np.hypot(w2-690.,uu-500.)-np.interp(aj,jf_['an'][gj],jf_['rm'][gj]); xj_=np.interp(aj,jf_['an'],jf_['xj']); nw=(ss(.004,.015,xj_-vv[:,0])*ss(560,610,w2))[:,None]   # 按前后深度分脸和脖子，下巴底面慢慢过渡
    rho=np.hypot(w2-690.,uu-500.)+1e-6; kc=np.where(w2>560,np.minimum(1,(rho-RH_-11)/rho),1)   # 贴近轮廓处取往里 11px 的值，转到侧面不拉花
    iu=np.clip(500+(uu-500)*kc,0,998.99); iv=np.clip(690+(w2-690)*kc,0,998.99); TR=smp(tn["R"]); iu=np.clip(uu,0,998.99); iv=np.clip(w2,0,998.99)
    vis=ss(-4,4,RH_)[:,None]; Nn=smp(tn["N"]); hid=.62*TR+.38*np.median(Nn[(RH_>4)&(RH_<40)&(nw[:,0]>.9)],axis=0)   # 正面看不到的下颌底：不用外推值，取脸和脖子之间
    T_=TR*(1-nw)+(Nn*vis+hid*(1-vis))*nw; low=ss(.348,.342,vv[:,2]); fx=ss(-.124,-.112,vv[:,0])*(1-low)+ss(-.152,-.140,vv[:,0])*low; fa_=(ss(395,455,w2)*ss(935,905,w2)*fx*(np.abs(uu-500)<330))[:,None]; T_=1+(T_-1)*fa_
    ev_=np.empty(len(me.edges)*2,"i4"); me.edges.foreach_get("vertices",ev_); ev_=ev_.reshape(-1,2); rg_=(vv[:,0]>-.155)&(np.abs(vv[:,1])<.062)&(w2>560)&(w2<940)&((RH_>-14)|(nw[:,0]>.01)); ev_=ev_[rg_[ev_].any(1)]; iv_=np.unique(ev_); _,fi_,wd=np.unique(np.round(vv[iv_]*2e6).astype(np.int64),axis=0,return_index=True,return_inverse=True); wd=wd.ravel(); ids=iv_[fi_]; mp=np.full(k_,-1); mp[iv_]=wd; e0,e1=mp[ev_].T; ok_=e0!=e1; e0,e1=e0[ok_],e1[ok_];   # 贴图接缝处网格是断开的，先按位置合并
    dg=np.bincount(e0,minlength=len(ids))+np.bincount(e1,minlength=len(ids)); X_=T_[ids].astype(float); wt=(rg_[ids]*ss(-14,-4,np.maximum(RH_[ids],nw[ids,0]*20-14))*(1-.75*ss(4,14,RH_[ids])*ss(.8,1,nw[ids,0])))[:,None]
    for _ in range(60): X_+=(np.stack([(np.bincount(e0,X_[e1,c],len(ids))+np.bincount(e1,X_[e0,c],len(ids)))/dg for c in range(3)],1)-X_)*.6*wt
    T_[iv_]=X_[wd]
    if os.path.exists(H+"stainfix.npz"):   # 左脸颊靠头发的灰印：乘上补色系数（az=50 正交图，见 alb.py / stainfix.py）
        Fs=np.load(H+"stainfix.npz")["F"]; a5=np.radians(50); d5=np.array([np.cos(a5),np.sin(a5),0]); R5=np.array([-np.sin(a5),np.cos(a5),0]); q5=vv-np.array([-.085,.025,.372]); px=500+q5@R5/.0001; py=500-q5[:,2]/.0001; dp=q5@d5; in5=(px>420)&(px<860)&(py>300)&(py<700)&(vv[:,1]>.012); ii=np.where(in5)[0]; cx=(px[ii]/6).astype(int); cy=(py[ii]/6).astype(int); top=np.full((170,170),-9.); np.maximum.at(top,(cy,cx),dp[ii]); ii=ii[dp[ii]>top[cy,cx]-.0035]
        x0=px[ii]-.5; y0=py[ii]-.5; ix=x0.astype(int); iy=y0.astype(int); fx=(x0-ix)[:,None]; fy=(y0-iy)[:,None]; T_[ii]*=(Fs[iy,ix]*(1-fx)+Fs[iy,ix+1]*fx)*(1-fy)+(Fs[iy+1,ix]*(1-fx)+Fs[iy+1,ix+1]*fx)*fy; print("stain verts",len(ii))
    me.attributes.new("脸部调色","FLOAT_COLOR","POINT").data.foreach_set("color",np.c_[T_,np.ones(k_)].astype("f4").ravel())
    bt=me.materials[0].node_tree; pb1=[x for x in bt.nodes if x.type=="BSDF_PRINCIPLED"][0]; s1=pb1.inputs["Base Color"].links[0].from_socket; ta=bt.nodes.new("ShaderNodeAttribute"); ta.attribute_name="脸部调色"; tm=bt.nodes.new("ShaderNodeMix"); tm.data_type="RGBA"; tm.blend_type="MULTIPLY"; tm.clamp_result=False; tm.inputs[0].default_value=1; bt.links.new(s1,tm.inputs[6]); bt.links.new(ta.outputs["Color"],tm.inputs[7]); bt.links.new(tm.outputs[2],pb1.inputs["Base Color"])
# ---------- 毛衣和领口用同一种针织
bt=me.materials[0].node_tree; kb=bpy.data.materials["M_黑色针织"].node_tree; ks=[x for x in kb.nodes if x.type=="BSDF_PRINCIPLED"][0]; ou=[x for x in bt.nodes if x.type=="OUTPUT_MATERIAL" and x.is_active_output][0]; s0=ou.inputs[0].links[0].from_socket; k2=bt.nodes.new("ShaderNodeBsdfPrincipled")
ks.inputs["Base Color"].default_value=(.0062,.0062,.0070,1); ks.inputs["Sheen Weight"].default_value=.035
for nm_ in("Base Color","Roughness","Specular IOR Level","Sheen Weight"): k2.inputs[nm_].default_value=ks.inputs[nm_].default_value
tc_=bt.nodes.new("ShaderNodeTexCoord"); mp_=bt.nodes.new("ShaderNodeMapping"); mp_.inputs["Rotation"].default_value=(0,0,-1.5708); mp_.inputs["Scale"].default_value=(10,10,10); wv_=bt.nodes.new("ShaderNodeTexWave"); wv_.bands_direction="X"; wv_.inputs["Scale"].default_value=20; bp_=bt.nodes.new("ShaderNodeBump"); bp_.inputs["Strength"].default_value=.35; bp_.inputs["Distance"].default_value=.0004
bt.links.new(tc_.outputs["Object"],mp_.inputs[0]); bt.links.new(mp_.outputs[0],wv_.inputs[0]); bt.links.new(wv_.outputs["Fac"],bp_.inputs["Height"]); bt.links.new(bp_.outputs[0],k2.inputs["Normal"]); at_=bt.nodes.new("ShaderNodeAttribute"); at_.attribute_name="毛衣"; mx_=bt.nodes.new("ShaderNodeMixShader"); bt.links.new(at_.outputs["Fac"],mx_.inputs[0]); bt.links.new(s0,mx_.inputs[1]); bt.links.new(k2.outputs[0],mx_.inputs[2]); bt.links.new(mx_.outputs[0],ou.inputs[0])
# ---------- 脖子侧面：和本体同一个材质，各项属性从旁边的脖子皮肤取
from mathutils import kdtree
for o in [o for o in bpy.data.objects if o.name.startswith("脖子_侧面")]: bpy.data.objects.remove(o)
ns_=np.load(H+"neckside.npz"); k_=len(me.vertices); vv=np.empty(k_*3,"f4"); me.vertices.foreach_get("co",vv); vv=vv.reshape(-1,3); r_=np.hypot(vv[:,0]+.128,vv[:,1]); t_=np.abs(np.degrees(np.arctan2(vv[:,1],vv[:,0]+.128))); ca=np.where((r_<.034)&(t_>45)&(t_<70)&(vv[:,2]>.296)&(vv[:,2]<.352))[0]; kd=kdtree.KDTree(len(ca))
for i,c in enumerate(ca): kd.insert(vv[c],i)
kd.balance(); nn_=[kd.find_n(p,10) for p in ns_["S"]]; ii_=ca[np.array([[q[1] for q in l] for l in nn_])]; ww=1/(np.array([[q[2] for q in l] for l in nn_])+3e-4); ww/=ww.sum(1,keepdims=True)
nm2=me.materials[0].copy(); nm2.name="M_脖子侧面"; n2=nm2.node_tree; ou=[x for x in n2.nodes if x.type=="OUTPUT_MATERIAL" and x.is_active_output][0]; s2=ou.inputs[0].links[0].from_socket; tp=n2.nodes.new("ShaderNodeBsdfTransparent"); mx=n2.nodes.new("ShaderNodeMixShader"); fa=n2.nodes.new("ShaderNodeAttribute"); fa.attribute_name="渐隐"; n2.links.new(fa.outputs["Fac"],mx.inputs[0]); n2.links.new(tp.outputs[0],mx.inputs[1]); n2.links.new(s2,mx.inputs[2]); n2.links.new(mx.outputs[0],ou.inputs[0])   # 边缘渐隐，和原皮肤搭接不露缝
no_=mkmesh("脖子_侧面",ns_["P"],ns_["F"],nm2,pc); no_.visible_shadow=False; no_.visible_diffuse=False; no_.visible_glossy=False; no_.data.attributes.new("渐隐","FLOAT","POINT").data.foreach_set("value",ns_["A"].astype("f4")); q=no_.data; Fn=ns_["F"].ravel()
for a_ in list(me.attributes):
    if a_.domain!="POINT" or a_.data_type not in("FLOAT","FLOAT_COLOR") or a_.name.startswith("."): continue
    c_=1 if a_.data_type=="FLOAT" else 4; key="value" if c_==1 else "color"; u_=np.empty(k_*c_,"f4"); a_.data.foreach_get(key,u_); u_=u_.reshape(k_,c_); o_=(u_[ii_]*ww[...,None]).sum(1)*(0 if a_.name=="毛衣" else 1); q.attributes.new(a_.name,a_.data_type,"POINT").data.foreach_set(key,o_.astype("f4").ravel())
q.uv_layers.new(name=me.uv_layers[0].name); q.uv_layers.new(name="FaceProj"); q.uv_layers["FaceProj"].uv.foreach_set("vector",np.stack([ns_["S"][:,1]/.15+.5,.5+(ns_["S"][:,2]-.375)/.15],1)[Fn].astype("f4").ravel()); q.uv_layers.active_index=0; print("neck side ok",len(q.vertices))
# ---------- 高领领口、耳朵、耳环（重做）
import math; from mathutils import Vector
for o in list(bpy.data.objects):
    if o.name.startswith(("耳环","高领")): bpy.data.objects.remove(o)
cn_=np.load(H+"collar_n.npz"); th_=cn_["th"]; vs=[]; uvs=[]; K_=0; rg=np.random.default_rng(4); ph1=rg.uniform(0,6.28,6)
wr=lambda a,zz:.00028*(math.sin(a*2.3+zz*420+ph1[0])+.7*math.sin(a*4.1-zz*610+ph1[1])+.5*math.sin(a*1.2+zz*900+ph1[2]))
for td,zt,rn,rs,zb in zip(th_,cn_["zt"],cn_["rn"],cn_["rs"],cn_["zb"]):
    a=math.radians(td); ro=rn+.0046; rb_=rs+.0021; pr=[(rs-.0006,zb+.0030),(rs+.0003,zb+.0010),(rb_-.0008,zb-.0002),(rb_-.0002,zb-.0001)]; z1=zt-.0024
    for k in range(0,21): u=k/20; zz=zb+.0006+(z1-zb-.0006)*u; w1=u*u*(3-2*u); pr.append((rb_+(ro-rb_)*(.55*u+.45*w1)+.0007*math.sin(math.pi*u)+wr(a,zz)*math.sin(math.pi*min(u*1.15,1))**.5 if 0<u<.87 else rb_+(ro-rb_)*(.55*u+.45*w1)+.0007*math.sin(math.pi*u),zz))
    ri=rn+.00015
    for k in range(1,13): q_=math.pi*k/12; pr.append(((ro+ri)/2+(ro-ri)/2*math.cos(q_),z1+.0024*math.sin(q_)**.85-.0010*k/12))
    pr.append((ri-.0006,zt-.0060)); L_=0; p0=None
    for r1_,zz in pr:
        if p0: L_+=math.hypot(r1_-p0[0],zz-p0[1])
        p0=(r1_,zz); vs.append((-.128+r1_*math.cos(a),r1_*math.sin(a),zz)); uvs.append((a*.026*10,L_*10))
    K_=len(pr)
Fc=np.array([(i*K_+j,(i+1)*K_+j,(i+1)*K_+j+1,i*K_+j+1) for i in range(len(th_)-1) for j in range(K_-1)]); kn_=bpy.data.materials["M_黑色针织"]
co_=mkmesh("高领领口",np.array(vs),Fc,kn_,pc); co_.data.uv_layers.new(name="UVMap").uv.foreach_set("vector",np.array(uvs)[Fc.ravel()].astype("f4").ravel()); sm_=co_.modifiers.new("s","SUBSURF"); sm_.levels=1; sm_.render_levels=2
# 小洞后面垫黑衬：领口下沿两端、肩领处、腰部（不垫会透出背景，看着像浅色碎渣）
lv,lf=[],[]
def strip(pts,z0,z1):
    b0=len(lv); [lv.extend([(x,y,z0),(x,y,z1)]) for x,y in pts]; lf.extend([(b0+2*i,b0+2*i+2,b0+2*i+3,b0+2*i+1) for i in range(len(pts)-1)])
pol=lambda T,r:(-.128+r*np.cos(np.radians(T)),r*np.sin(np.radians(T)))
for sg_,r0 in((1,.0230),(-1,.0258)): strip([pol(sg_*T,r) for T,r in((70,r0),(76,.0275),(84,.0320),(94,.0375),(106,.0440),(122,.0510))],.262,.304)
strip([pol(T,.0222) for T in range(100,261,10)],.262,.350); strip([(-.0824,-.0140),(-.0824,-.0068)],.0165,.0240)
lo_=mkmesh("黑色内衬",np.array(lv),np.array(lf),kn_,pc); lo_.visible_shadow=False
def tube(name,paths,rad,mt,res=10):
    V_,F_=[],[]
    for pts in paths:
        p=[Vector(q) for q in pts]; k=len(p); b0=len(V_); up=None
        for i in range(k):
            d=(p[(i+1)%k]-p[i-1]).normalized()
            if up is None: up=d.orthogonal().normalized()
            up=(up-d*up.dot(d)).normalized(); w_=d.cross(up); V_+=[p[i]+(up*math.cos(2*math.pi*j/res)+w_*math.sin(2*math.pi*j/res))*rad for j in range(res)]
        F_+=[(b0+i*res+j,b0+i*res+(j+1)%res,b0+((i+1)%k)*res+(j+1)%res,b0+((i+1)%k)*res+j) for i in range(k) for j in range(res)]
    return mkmesh(name,np.array([tuple(q) for q in V_]),F_,mt,pc)
def balls(name,cs,mt,seg=40):
    V_,F_=[],[]
    for c,r in cs:
        b0=len(V_); R_=seg//2
        V_+=[(c[0]+r*math.sin(math.pi*i/R_)*math.cos(2*math.pi*j/seg),c[1]+r*math.sin(math.pi*i/R_)*math.sin(2*math.pi*j/seg),c[2]+r*math.cos(math.pi*i/R_)) for i in range(R_+1) for j in range(seg)]
        F_+=[(b0+i*seg+j,b0+(i+1)*seg+j,b0+(i+1)*seg+(j+1)%seg,b0+i*seg+(j+1)%seg) for i in range(R_) for j in range(seg)]
    return mkmesh(name,np.array(V_),F_,mt,pc)
oval=lambda c,a,b_,ra,rb,k:[tuple(Vector(c)+Vector(a)*ra*math.cos(2*math.pi*i/k)+Vector(b_)*rb*math.sin(2*math.pi*i/k)) for i in range(k)]
er=np.load(H+"ear.npz"); gold=bpy.data.materials["M_金色金属"]; prl=bpy.data.materials["M_珍珠"]
for tag in("左","右"):
    V_,Q_,fd,mm=er["V"+tag],er["Q"+tag],er["f"+tag],er["m"+tag]; eo=mkmesh("耳朵_"+tag,V_,Q_,bm_,pc); q=eo.data
    P0,nv=er["R"+tag]; sv,zv,nz,hv,dz=mm.T; hd=np.sqrt(sv**2+(zv-.0030)**2)
    c_=np.tile(np.array([.56,.278,.238]),(len(V_),1))*(1-.50*hv[:,None]*np.array([.75,1,1])); c_*=(1-.55*ss(.00060,.00022,hd))[:,None]
    for a_,x_ in dict(wf=1,wm=1,wh=0,sk=1,hz_head=0,hz_const=1,hz_desat=0,sz_skin=0).items(): q.attributes.new(a_,"FLOAT","POINT").data.foreach_set("value",(np.zeros(len(V_))+x_).astype("f4"))
    q.attributes.new("fill_col","FLOAT_COLOR","POINT").data.foreach_set("color",np.c_[c_,np.ones(len(V_))].astype("f4").ravel()); q.attributes.new("渐隐","FLOAT","POINT").data.foreach_set("value",fd.astype("f4"))
    uv=np.stack([V_[:,1]/.15+.5,.5+(V_[:,2]-.375)/.15],1)[Q_.ravel()].astype("f4"); q.uv_layers.new(name="UVMap"); q.uv_layers.new(name="FaceProj"); q.uv_layers["FaceProj"].uv.foreach_set("vector",uv.ravel()); q.uv_layers.active_index=0
    up=(0,0,1); ev=(-nv[1],nv[0],0); RA,RB=.0023,.0030; x_,y_,z_=P0; lk=[]; tube(f"耳环钩_{tag}",[oval(P0,nv,up,RA,RB,48)],.00026,gold,12)
    def chain(z0,z1,k,first):
        h_=(z0-z1)/k
        for i in range(k): lk.append(oval((x_,y_,z0-h_*(i+.5)),(ev if (i+first)%2==0 else tuple(nv)),up,.00062,h_*.68,18))
    zr=z_-RB+.0005; p1,p2=(.3489,.3365); r1_,r2_=.0030,.0033; chain(zr,p1+r1_+.0003,5,0); chain(p1-r1_-.0003,p2+r2_+.0003,3,0); tube(f"耳环链_{tag}",lk,.00021,gold)
    balls(f"耳环珍珠_{tag}",[((x_,y_,p1),r1_),((x_,y_,p2),r2_)],prl); balls(f"耳环金扣_{tag}",[((x_,y_,zz),.00062) for zz in(p1+r1_+.0002,p1-r1_-.0002,p2+r2_+.0002,p2-r2_-.0002)],gold,16)
fm=bpy.data.materials.new("M_皮草内衬"); fm.use_nodes=True; pb=[x for x in fm.node_tree.nodes if x.type=="BSDF_PRINCIPLED"][0]; pb.inputs["Base Color"].default_value=(.006,.005,.006,1); pb.inputs["Roughness"].default_value=.9; pb.inputs["Specular IOR Level"].default_value=.1
sl=np.load(H+"shell.npz"); mkmesh("皮草_内衬",sl["P"],sl["T"],fm,co); print("base ok",round(time.time()-t0,1))
def hmat(name,rough,rr,var,root,ior=1.55):
    m=bpy.data.materials.new(name); m.use_nodes=True; nt=m.node_tree; nt.nodes.clear(); N=nt.nodes.new; L=nt.links.new
    o=N("ShaderNodeOutputMaterial"); h=N("ShaderNodeBsdfHairPrincipled"); h.model="CHIANG"; h.parametrization="COLOR"; c=N("ShaderNodeAttribute"); c.attribute_name="毛色"; r=N("ShaderNodeAttribute"); r.attribute_name="随机"; hi=N("ShaderNodeHairInfo")
    g=N("ShaderNodeValToRGB"); g.color_ramp.elements[0].color=(root,root*.97,root*.98,1); g.color_ramp.elements[1].color=(1,1,1,1); g.color_ramp.elements[1].position=.20; 
    if name=="M_银灰头发": rk=N("ShaderNodeAttribute"); rk.attribute_name="发根"; dv=N("ShaderNodeMath"); dv.operation="DIVIDE"; L(hi.outputs["Intercept"],dv.inputs[0]); L(rk.outputs["Fac"],dv.inputs[1]); L(dv.outputs[0],g.inputs[0]); g.color_ramp.elements[1].position=1.0; mi=N("ShaderNodeMapRange"); mi.inputs[1].default_value=.30; mi.inputs[2].default_value=1.0; mi.inputs[3].default_value=1.14; mi.inputs[4].default_value=ior; L(dv.outputs[0],mi.inputs[0]); L(mi.outputs[0],h.inputs["IOR"])
    else: L(hi.outputs["Intercept"],g.inputs[0])
    x=N("ShaderNodeMix"); x.data_type="RGBA"; x.blend_type="MULTIPLY"; x.inputs[0].default_value=1; L(c.outputs["Color"],x.inputs[6]); L(g.outputs[0],x.inputs[7]); hs=N("ShaderNodeHueSaturation"); L(x.outputs[2],hs.inputs["Color"]); mr=N("ShaderNodeMapRange"); mr.inputs[3].default_value=1-var; mr.inputs[4].default_value=1+var; L(r.outputs["Fac"],mr.inputs[0]); L(mr.outputs[0],hs.inputs["Value"]); L(hs.outputs[0],h.inputs["Color"])
    h.inputs["Roughness"].default_value=rough; h.inputs["Radial Roughness"].default_value=rr; h.inputs["IOR"].default_value=ior; h.inputs["Random Roughness"].default_value=.2; L(h.outputs[0],o.inputs[0]); return m
# 视图里只显示一部分毛，渲染时全部出现（做法同导演羊）
ngv=bpy.data.node_groups.new('视图减毛','GeometryNodeTree');ngv.interface.new_socket('Geometry',in_out='INPUT',socket_type='NodeSocketGeometry');sk_=ngv.interface.new_socket('视图显示比例',in_out='INPUT',socket_type='NodeSocketFloat');sk_.default_value=.10;sk_.min_value=0;sk_.max_value=1;ngv.interface.new_socket('Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry')
gi=ngv.nodes.new('NodeGroupInput');go=ngv.nodes.new('NodeGroupOutput');vp=ngv.nodes.new('GeometryNodeIsViewport');rv=ngv.nodes.new('FunctionNodeRandomValue');cp=ngv.nodes.new('FunctionNodeCompare');an=ngv.nodes.new('FunctionNodeBooleanMath');de=ngv.nodes.new('GeometryNodeDeleteGeometry');de.domain='CURVE'
cp.operation='GREATER_THAN';Lk=ngv.links.new;fo=[s for s in rv.outputs if s.enabled][0];Lk(fo,cp.inputs[0]);Lk(gi.outputs[1],cp.inputs[1]);Lk(cp.outputs[0],an.inputs[0]);Lk(vp.outputs[0],an.inputs[1]);Lk(gi.outputs[0],de.inputs[0]);Lk(an.outputs[0],de.inputs[1]);Lk(de.outputs[0],go.inputs[0])
def curves(name,X,R,C,S,m):
    M,K,_=X.shape; cu=bpy.data.hair_curves.new(name); cu.add_curves([K]*M); cu.attributes["position"].data.foreach_set("vector",X.ravel()); r=cu.attributes.get("radius") or cu.attributes.new("radius","FLOAT","POINT"); r.data.foreach_set("value",R.ravel())
    c=cu.attributes.new("毛色","FLOAT_COLOR","CURVE"); cc=np.ones((M,4),"f4"); cc[:,:3]=C; c.data.foreach_set("color",cc.ravel()); q=cu.attributes.new("随机","FLOAT","CURVE"); q.data.foreach_set("value",S); cu.materials.append(m); o=bpy.data.objects.new(name,cu); co.objects.link(o); md_=o.modifiers.new('视图减毛','NODES'); md_.node_group=ngv; return o
MH=hmat("M_银灰头发",.31,.42,.16,.10); 
for g in [q for q in G if "=" in q]:
    f,kind=g.split("="); d=np.load(H+f)
    if kind=="hair":
        b_=d["ban"]; 
        for nm,k in(("头发_长发",~b_),("头发_刘海",b_)): o_=curves(nm,d["X"][k],d["R"][k],d["C"][k],d["S"][k],MH); o_.data.attributes.new("发根","FLOAT","CURVE").data.foreach_set("value",np.maximum(d["dk"][k],.02)); print(nm,k.sum())
MF=hmat("M_皮草",.30,.50,.25,.22,1.5); r_=[x for x in MF.node_tree.nodes if x.type=="VALTORGB"][0].color_ramp; r_.elements[1].position=.55; e_=r_.elements.new(1.0); e_.color=(1.45,1.40,1.42,1)
for g in [q for q in G if "=" in q]:
    f,kind=g.split("=")
    if kind=="fur": d=np.load(H+f); curves("皮草_外套",d["X"],d["R"],d["C"],d["S"],MF); print("fur",len(d["X"]))
def P_(n,**k):
    q=[x for x in bpy.data.materials[n].node_tree.nodes if x.type=="BSDF_PRINCIPLED"][0]
    for i,c in k.items(): q.inputs[i.replace("_"," ")].default_value=c
gm=bpy.data.materials["M_金色金属"].copy(); gm.name="M_香槟金镜框"
for o in bpy.data.objects:
    if o.name.startswith("墨镜") and o.type=="MESH":
        for i,m in enumerate(o.data.materials):
            if m and m.name=="M_金色金属": o.data.materials[i]=gm
for nm_,dr_ in(("墨镜_镜腿鼻梁",.00042),("墨镜_镜框",.00016)):   # 镜腿加粗，接近原图
    o=bpy.data.objects[nm_]; q=o.data; k_=len(q.vertices); vv=np.empty(k_*3,"f4"); q.vertices.foreach_get("co",vv); nn=np.empty(k_*3,"f4"); q.vertex_normals.foreach_get("vector",nn); vv=vv.reshape(-1,3); nn=nn.reshape(-1,3); print(nm_,vv.min(0).round(3),vv.max(0).round(3)); w_=(np.abs(vv[:,1])>.030)[:,None] if "镜腿" in nm_ else 1; vv+=nn*dr_*w_; q.vertices.foreach_set("co",vv.ravel()); q.update()
P_("M_金色金属",Base_Color=(.70,.55,.42,1),Roughness=.26); P_("M_香槟金镜框",Base_Color=(.60,.45,.34,1),Roughness=.30); P_("M_珍珠",Base_Color=(.50,.455,.455,1),Roughness=.17,Coat_Weight=1.0,Coat_Roughness=.16)
pm=bpy.data.materials["M_珍珠"].node_tree; pb_=[x for x in pm.nodes if x.type=="BSDF_PRINCIPLED"][0]; lw=pm.nodes.new("ShaderNodeLayerWeight"); lw.inputs[0].default_value=.42; rp=pm.nodes.new("ShaderNodeValToRGB"); rp.color_ramp.elements[0].color=(.60,.55,.53,1); rp.color_ramp.elements[1].color=(.30,.40,.42,1); rp.color_ramp.elements[1].position=.92; e1=rp.color_ramp.elements.new(.38); e1.color=(.56,.45,.49,1); e2=rp.color_ramp.elements.new(.68); e2.color=(.42,.45,.52,1); pm.links.new(lw.outputs["Facing"],rp.inputs[0]); pm.links.new(rp.outputs[0],pb_.inputs["Base Color"]); P_("M_红色镜片",Base_Color=(.17,.004,.007,1))
sc.cycles_curves.shape="RIBBONS"; sc.cycles.max_bounces=12; sc.cycles.transmission_bounces=8; sc.cycles.glossy_bounces=6; sc.cycles.transparent_max_bounces=8
print("scene",[(o.name,o.type,o.users_collection[0].name) for o in bpy.data.objects])
for o in bpy.data.objects:   # 毛发、内衬、额头都挂到本体下，整体能一起移动
    if o is not ob and o.type in("MESH","CURVES"): o.parent=ob; o.matrix_parent_inverse=ob.matrix_world.inverted()
if "final" in sys.argv:   # 展示用灯光和机位：打开后直接渲染就是对比图的效果
    import math; from mathutils import Vector
    lc=bpy.data.collections.new("展示_灯光机位"); sc.collection.children.link(lc)
    def at(o,az,el,tg,dd):
        a_,e_=math.radians(az+90),math.radians(el); vv=Vector((math.sin(a_)*math.cos(e_),-math.cos(a_)*math.cos(e_),math.sin(e_))); o.location=Vector(tg)+vv*dd; o.rotation_euler=(-vv).to_track_quat("-Z","Y").to_euler()
    for nm_,az,el,e_,sz,c_ in(("主光",32,28,9,.8,(1,.97,.95)),("补光",-50,10,2.2,1.2,(.9,.93,1)),("右后暖光",150,35,11,.5,(1,.78,.66)),("左后冷光",-150,35,8,.5,(.75,.8,1)),("正面柔光",4,-14,2.6,1.0,(1,.97,.95))):
        l=bpy.data.objects.new(nm_,bpy.data.lights.new(nm_,"AREA")); l.data.energy=e_; l.data.shape="DISK"; l.data.size=sz; l.data.color=c_; lc.objects.link(l); at(l,az,el,(-.05,0,.25),1.3)
    cam=bpy.data.objects.new("机位_半身",bpy.data.cameras.new("机位_半身")); cam.data.type="ORTHO"; cam.data.ortho_scale=.62; lc.objects.link(cam); at(cam,0,0,(-.1,0,.22),4); sc.camera=cam
    w_=bpy.data.worlds.new("展示环境"); sc.world=w_; bg=[x for x in w_.node_tree.nodes if x.type=="BACKGROUND"][0]; bg.inputs[0].default_value=(.42,.42,.44,1); bg.inputs[1].default_value=.62
    sc.render.engine="CYCLES"; sc.cycles.device="GPU"; sc.cycles.samples=128; sc.cycles.use_denoising=True; sc.cycles.adaptive_threshold=.02; sc.render.resolution_x=sc.render.resolution_y=1600; sc.view_settings.view_transform="Standard"; sc.view_settings.exposure=.45; sc.render.filepath="//成员D_渲染.png"
bpy.ops.wm.save_as_mainfile(filepath=out,compress=True,copy=True); print("saved",os.path.getsize(out)//2**20,"MB",round(time.time()-t0,1))
