import sys;from PIL import Image
s,o,cols,w=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]);ims=[Image.open(f"{s}/out/{n}.png").convert("RGB") for n in sys.argv[5:]]
ims=[i.resize((w,round(i.height*w/i.width)),Image.LANCZOS) for i in ims];h=max(i.height for i in ims);r=-(-len(ims)//cols)
c=Image.new("RGB",(cols*w,r*h),(120,)*3)
for k,i in enumerate(ims): c.paste(i,(k%cols*w,k//cols*h))
c.save(f"{s}/out/{o}.png")
