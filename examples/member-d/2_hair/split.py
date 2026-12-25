import sys,numpy as np; from PIL import Image,ImageDraw
k,ox,oy=np.load("ofit.npy"); im=Image.open("角色建模/成员D/成员D_坐姿_正面.png").convert("RGB")
# fin_f：1000 px = .22，中心 y=0 z=.39 → 换到原图像素
s=.22/1000/.00009375*2*k/2   # 每个 fin 像素对应的原图像素（投影坐标 800px=.15）
s=.22/1000/(.15/800)*k; cx=ox+400*k; cy=oy+(.375-.39+.075)/(.15/800)*k
A=im.transform((2000,2000),Image.AFFINE,(s/2,0,cx-500*s,0,s/2,cy-500*s),Image.BICUBIC); M=Image.open(sys.argv[1]).convert("RGB").resize((2000,2000),Image.LANCZOS)
bx=(540,900,1460,1760); a,m=A.crop(bx),M.crop(bx); w,h=a.size; c1=m.copy(); c1.paste(a.crop((0,0,w//2,h)),(0,0)); c2=a.copy(); c2.paste(m.crop((0,0,w//2,h)),(0,0))
o=Image.new("RGB",(w*4,h)); [o.paste(x,(i*w,0)) for i,x in enumerate((a,m,c1,c2))]; d=ImageDraw.Draw(o)
for y in range(0,h,40): d.line([(0,y),(w*4,y)],fill=(90,200,200) if y%200==0 else (110,130,130),width=1); d.text((2,y),str((y+900)//2),fill=(0,255,255))
o.save(sys.argv[2]); print(o.size)
