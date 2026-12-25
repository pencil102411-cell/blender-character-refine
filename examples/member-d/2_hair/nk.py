import sys,numpy as np; from PIL import Image,ImageDraw
import cont as K
a=Image.open(sys.argv[1]).convert("RGB"); o_=Image.open("orig_fp.png").convert("RGB"); b=(210,640,790,920); w,h=1160,560; o=Image.new("RGB",(w*2,h*2)); c=[x.crop(b).resize((w,h),Image.LANCZOS) for x in(o_,a)]
o.paste(c[0],(0,0)); o.paste(c[1],(w,0)); d=ImageDraw.Draw(c[1]); d.line([((u-210)*2,(v-640)*2) for u,v in K.JAW],fill=(0,255,120),width=2); d.line([((u-210)*2,(v-640)*2) for u,v in K.COL],fill=(255,220,0),width=2); o.paste(c[1],(0,h))
if len(sys.argv)>3: q=Image.open(sys.argv[3]).convert("RGB"); o.paste(q.resize((h,h),Image.LANCZOS),(w,h))
if len(sys.argv)>4: q=Image.open(sys.argv[4]).convert("RGB"); o.paste(q.resize((h,h),Image.LANCZOS),(w+h+20,h))
o.save(sys.argv[2])
