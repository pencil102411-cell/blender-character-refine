# 互动截图：acts.py mood|shades|side 输出 s2/z.png
import sys; from playwright.sync_api import sync_playwright; from PIL import Image
what=sys.argv[1]; S=600
JS="""(o)=>{const S=window.__app.studio,m=S.member;if('turn' in o){S.turn=S.goalTurn=o.turn*Math.PI/180;S.mode='idle';S.speed=0}if('zoom' in o)S.zoom=S.goalZoom=o.zoom;if('tilt' in o)S.tilt=S.goalTilt=o.tilt*Math.PI/180;if('mood' in o)m.setMood(o.mood);if('at' in o){m.shades.on=o.at>=.5;m.shades.at=o.at;m.shades.__at=o.at;if(!m.shades.__f){m.shades.__f=m.shades.update;m.shades.update=function(dt,s,out){this.at=this.__at;this.__f(0,s,out);return false}}}}"""
with sync_playwright() as p:
    b=p.chromium.launch(headless=True,args=["--use-angle=d3d11","--enable-gpu","--ignore-gpu-blocklist"]); g=b.new_context(viewport={"width":S,"height":S}).new_page()
    g.on("console",lambda m:print("con",m.type,m.text[:1500]) if m.type in("error","warning") else None); g.on("pageerror",lambda e:print("err",str(e)[:1500]))
    g.goto("http://localhost:5173/?intro=0&debug=1&view=studio"); g.wait_for_function("window.__app&&window.__app.studio.member.level==='full'&&window.__app.studio.front>.985",timeout=60000)
    g.add_style_tag(content=".studio-ui,.music-wrap{display:none!important}")
    if what=="mood": shots=[dict(mood=i,turn=0,zoom=.9) for i in range(5)]+[dict(mood=4,turn=0,zoom=.9,_w=450)]
    elif what=="shades": shots=[dict(at=a,turn=t,zoom=.8,tilt=4) for t in(0,60) for a in(.2,.4,.55,.7,.85,1)]
    elif what=="top": shots=[dict(at=1,turn=t,zoom=.95,tilt=25) for t in(0,40,-40)]
    else: shots=[dict(at=1,turn=t,zoom=.85,tilt=l) for t,l in((0,0),(35,0),(-35,0),(80,0),(-110,5),(0,20))]
    c=3 if what!="shades" else 6; o=Image.new("RGB",(S*c,S*((len(shots)+c-1)//c)))
    if what=="top": g.evaluate("()=>{const S=window.__app.studio;const f=S.frame;S.frame=function(){const r=f.call(this);this.camera.position.y+=.1;this.camera.updateMatrixWorld();return r}}")
    for i,s in enumerate(shots):
        w=s.pop("_w",1600 if what!="mood" else 2600); g.evaluate(JS,s); g.wait_for_timeout(w); g.screenshot(path="s2/_.png"); o.paste(Image.open("s2/_.png").convert("RGB"),(S*(i%c),S*(i//c)))
    o.save("s2/z_%s.png"%what); b.close()
