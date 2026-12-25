import sys,numpy as np, OpenImageIO as oi
i=oi.ImageInput.open(sys.argv[-1]+"/alb.exr"); k=0; out={}
while i.seek_subimage(k,0):
    s=i.spec(); a=i.read_image(k,0,0,s.nchannels,"float")
    for j,c in enumerate(s.channelnames): out[c]=np.array(a)[:,:,j]
    k+=1
n=[c for c in out if "iffuse" in c]; print(n)
np.save(sys.argv[-1]+"/alb.npy",np.stack([out[[c for c in n if c.endswith("."+x)][0]] for x in "RGB"],-1))
