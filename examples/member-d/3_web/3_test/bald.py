# 数露出内帽的像素：静止和甩动时各角度（头部以上区域），输出表格
import json,subprocess,sys,numpy as np; from PIL import Image
A=[0,35,-35,90,-90,180]; P={"静止":[[.02,0]],"急转":[[.3,500]],"刚停":[[.3,500],[.12,0]],"反向急转":[[.3,-500]],"来回":[[.25,500],[.25,-500],[.12,0]]}
subprocess.run(["py","-3","shot.py","x",json.dumps([dict(az=a,u={"uMode":9},play=p) for p in P.values() for a in A]),"w=700&h=856"],check=True,stdout=subprocess.DEVNULL); print("角度",A)
for i,n in enumerate(P):
    r=[]
    for j in range(6): m=np.asarray(Image.open(f"x_{i*6+j}.png")).astype(int)[:int(856*.553)]; r.append(int(((m[...,0]>120)&(m[...,2]>120)&(m[...,1]<60)).sum()))
    print(n,r)
