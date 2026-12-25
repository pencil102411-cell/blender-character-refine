from PIL import Image,ImageDraw,ImageFont; D="角色建模/成员D/成员D_坐姿_"; import sys
F=Image.open(D+"正面.png").convert("RGB"); K=Image.open(D+"背面.png").convert("RGB"); H=900; g=12; T=54
R=lambda im,h=H: im.resize((round(im.width*h/im.height),h),Image.LANCZOS); o=lambda p:Image.open(p).convert("RGB")
rows=[[("原图",F.crop((629,73,1106,550))),("上一版",o("v2_f.png")),("这一版",o("fin_f.png"))],[("原图",F.crop((480,440,1260,1220))),("上一版",o("v2_coat.png")),("这一版",o("fin_coat.png"))],[("原图",K.crop((370,20,1370,1020))),("上一版",o("v2_back.png")),("这一版",o("fin_back.png"))],[("这一版 左前",o("fin_l.png")),("这一版 右前",o("fin_r.png")),("这一版 全身",o("fin_34.png").crop((100,0,900,800)))]]
W=3*H+4*g; im=Image.new("RGB",(W,len(rows)*(H+T+g)+g),(28,28,30)); d=ImageDraw.Draw(im); ft=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",30)
for j,r in enumerate(rows):
    for i,(n,p) in enumerate(r): x=g+i*(H+g); y=g+j*(H+T+g); d.text((x+4,y+6),n,font=ft,fill=(235,235,235)); q=R(p); im.paste(q.crop((max(0,(q.width-H)//2),0,max(0,(q.width-H)//2)+min(H,q.width),H)),(x,y+T))
im.save(sys.argv[1]); print(im.size)
