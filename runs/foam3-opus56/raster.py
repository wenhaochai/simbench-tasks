"""Small z-buffer rasterizer for convex parts (numpy + OpenCV)."""
import numpy as np, cv2
def draw(cam,parts,poses,k,zb=None,idb=None,start=0,cull=True):
    """Depth buffer (1/z) and face ids. Returns zb,idb,list of (part, face, world normal)."""
    H,W=cam.h*cam.ss,cam.w*cam.ss
    if zb is None: zb=np.zeros((H,W),np.float32);idb=np.full((H,W),-1,np.int32)
    faces=[]
    for p in parts:
        o,M=(poses[p.body][0][k],poses[p.body][1][k]) if p.body in poses else (np.zeros(3),np.eye(3))
        X=p.v@M.T+o;uv,z=cam.project(X);N=p.n@M.T
        for f,n in zip(p.f,N):
            i=start+len(faces);faces.append((p,X[f],n))
            if z[f].min()<.03 or (cull and n@(cam.p-X[f[0]])<=0): continue
            q=uv[f];lo=np.maximum(np.floor(q.min(0)).astype(int),0);hi=np.minimum(np.ceil(q.max(0)).astype(int)+1,[W,H])
            if (hi<=lo).any(): continue
            m=np.zeros((hi[1]-lo[1],hi[0]-lo[0]),np.uint8);cv2.fillConvexPoly(m,np.round((q-lo)*16).astype(np.int32),1,shift=4)
            A=np.c_[q-lo,np.ones(len(f))];c=np.linalg.lstsq(A,1/z[f],rcond=None)[0]
            iz=(c[0]*np.arange(m.shape[1],dtype=np.float32)[None]+c[1]*np.arange(m.shape[0],dtype=np.float32)[:,None]+c[2]).astype(np.float32)
            s=np.s_[lo[1]:hi[1],lo[0]:hi[0]];u=(m>0)&(iz>zb[s]);zb[s][u]=iz[u];idb[s][u]=i
    return zb,idb,faces
def foam_mask(cam,foam,robot,poses,k):
    zb,idb,F=draw(cam,foam,poses,k);n=len(F);_,idb,_=draw(cam,robot,poses,k,zb,idb,n)
    return (idb>=0)&(idb<n)
