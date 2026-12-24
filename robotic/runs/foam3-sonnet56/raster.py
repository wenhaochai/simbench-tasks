"""Small z-buffer rasteriser for boxes (CPU only, no OpenGL)."""
import numpy as np,cv2
from geom import FACES

def draw(cam,verts,color,zbuf,img=None,ids=None,tag=1):
    """verts: (n,8,3) world corners of n boxes. zbuf holds 1/depth (0 = empty)."""
    if not len(verts): return
    uv,z=cam.project(verts);H,W=zbuf.shape;eye=-cam.R.T@cam.t;light=np.array([.3,-.35,.88])
    for b in range(len(verts)):
        if z[b].min()<0.05: continue
        cen=verts[b].mean(0)
        for face in FACES:
            X=verts[b,face];n=np.cross(X[1]-X[0],X[3]-X[0]);m=X.mean(0)
            if n@(m-cen)<0: n=-n
            if n@(eye-m)<=0: continue
            q=uv[b,face];lo=np.maximum(np.floor(q.min(0)).astype(int),0);hi=np.minimum(np.ceil(q.max(0)).astype(int)+1,[W,H])
            if (hi<=lo).any(): continue
            A=np.c_[q,np.ones(4)];co=np.linalg.lstsq(A,1/z[b,face],rcond=None)[0]
            mk=np.zeros((hi[1]-lo[1],hi[0]-lo[0]),np.uint8)
            cv2.fillConvexPoly(mk,np.round((q-lo)*16).astype(np.int32),1,8,4)
            yy,xx=np.nonzero(mk);X_=xx+lo[0];Y_=yy+lo[1]
            iz=co[0]*X_+co[1]*Y_+co[2];k=iz>zbuf[Y_,X_];X_,Y_=X_[k],Y_[k]
            zbuf[Y_,X_]=iz[k]
            if ids is not None: ids[Y_,X_]=tag
            if img is not None:
                sh=0.55+0.45*max(0,n@light/np.linalg.norm(n))
                img[Y_,X_]=np.clip(np.multiply(color,sh),0,255)
