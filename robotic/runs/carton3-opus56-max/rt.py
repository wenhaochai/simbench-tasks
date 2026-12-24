"""Small numpy ray caster: nearest hit, normal and id per pixel for boxes, capsules and cylinders."""
import numpy as np, cv2
from camera import SG,extent,hit
def normal(kind,X,p,R,size):
    q=(X-p)@R
    if kind==6: a=np.abs(q)/size; i=a.argmax(1); n=np.zeros_like(q); n[np.arange(len(q)),i]=np.sign(q[np.arange(len(q)),i])
    else:
        r,h=size[0],size[1]
        if kind==3: z=np.clip(q[:,2],-h,h); n=q.copy(); n[:,2]-=z; n/=r
        else: cap=np.abs(q[:,2])>h-1e-4; n=np.c_[q[:,:2]/r,np.zeros(len(q))]; n[cap]=0; n[cap,2]=np.sign(q[cap,2])
    return n@R.T
def cast(cam,geoms):
    D=np.full((cam.h,cam.w),np.inf); I=np.full((cam.h,cam.w),-1,np.int16)
    for i,(k,p,R,size,*_) in enumerate(geoms):
        Q,z=cam.project(SG*extent(k,size)@R.T+p)
        if z.min()<.05: continue
        x0,y0=np.maximum(np.floor(Q.min(0)).astype(int),0); x1,y1=np.minimum(np.ceil(Q.max(0)).astype(int)+1,[cam.w,cam.h])
        if x1<=x0 or y1<=y0: continue
        T=np.zeros((y1-y0,x1-x0),np.uint8); cv2.fillConvexPoly(T,np.round((cv2.convexHull(Q.astype(np.float32))[:,0]-[x0,y0])*16).astype(np.int32),1,shift=4); yx=np.argwhere(T)
        if not len(yx): continue
        yx=yx+[y0,x0]; d=cam.rays(yx[:,::-1].astype(float)); t=hit(k,cam.C,d,p,R,np.asarray(size,float)); v=t<D[yx[:,0],yx[:,1]]; yx=yx[v]; D[yx[:,0],yx[:,1]]=t[v]; I[yx[:,0],yx[:,1]]=i
    return D,I
def normals(cam,D,I,geoms):
    yx=np.argwhere(I>=0); d=cam.rays(yx[:,::-1].astype(float)); X=cam.C+D[yx[:,0],yx[:,1]][:,None]*d; ids=I[yx[:,0],yx[:,1]]; N=np.zeros_like(X)
    for i in np.unique(ids): m=ids==i; k,p,R,s=geoms[i][:4]; N[m]=normal(k,X[m],p,R,np.asarray(s,float))
    return yx,ids,X,N,d/np.linalg.norm(d,axis=1)[:,None]
