"""Pinhole camera fitted to the scene and analytic ray casting of convex primitives (no GL needed)."""
import numpy as np, cv2
def rodr(v):
    a=np.linalg.norm(v)
    if a<1e-12: return np.eye(3)
    k=np.asarray(v)/a; K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]]); return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K
BASE=np.array([[0,1,0],[0,0,-1],[-1,0,0.]])
class Cam:
    def __init__(s,f,rot,C,w=640,h=480,cx=319.5,cy=239.5): s.f=f; s.R=rodr(rot)@BASE; s.C=np.array(C,float); s.w=w; s.h=h; s.cx=cx; s.cy=cy
    def project(s,X): c=(np.asarray(X)-s.C)@s.R.T; z=np.maximum(c[...,2:3],1e-3); return s.f*c[...,:2]/z+[s.cx,s.cy],c[...,2]
    def rays(s,px): return np.c_[(px[:,0]-s.cx)/s.f,(px[:,1]-s.cy)/s.f,np.ones(len(px))]@s.R
SG=np.array([[a,b,c] for a in (-1,1) for b in (-1,1) for c in (-1,1)],float)
def hit_box(o,d,p,R,h):
    o=(o-p)@R; d=d@R; d=np.where(np.abs(d)<1e-9,1e-9,d); a=(-h-o)/d; b=(h-o)/d; n=np.minimum(a,b).max(1); f=np.maximum(a,b).min(1); return np.where((n<=f)&(f>0),n,np.inf)
def hit_capsule(o,d,p,R,r,l):
    o=(o-p)@R; d=d@R; best=np.full(len(d),np.inf); a=(d[:,:2]**2).sum(1); b=(d[:,:2]*o[:2]).sum(1); c=(o[:2]**2).sum()-r*r; q=b*b-a*c; ok=q>0; t=np.where(ok,(-b-np.sqrt(np.maximum(q,0)))/np.maximum(a,1e-12),np.inf); z=o[2]+t*d[:,2]; m=ok&(np.abs(z)<=l); best[m]=t[m]
    for sg in (-l,l):
        oc=o-[0,0,sg]; A=(d**2).sum(1); B=d@oc; C=oc@oc-r*r; q=B*B-A*C; t=np.where(q>0,(-B-np.sqrt(np.maximum(q,0)))/A,np.inf); best=np.minimum(best,t)
    return best
def extent(kind,size): return size if kind==6 else np.array([size[0],size[0],size[1]+(size[0] if kind==3 else 0)])
def hit(kind,o,d,p,R,size):
    if kind==3: return hit_capsule(o,d,p,R,size[0],size[1])
    if kind==5: # cylinder: capsule body clipped by caps ~ box test on z
        O=(o-p)@R; Dd=d@R; a=(Dd[:,:2]**2).sum(1); b=(Dd[:,:2]*O[:2]).sum(1); c=(O[:2]**2).sum()-size[0]**2; q=np.maximum(b*b-a*c,0); ok=(b*b-a*c)>0; n=(-b-np.sqrt(q))/np.maximum(a,1e-12); f=(-b+np.sqrt(q))/np.maximum(a,1e-12); dz=np.where(np.abs(Dd[:,2])<1e-9,1e-9,Dd[:,2]); z1=(-size[1]-O[2])/dz; z2=(size[1]-O[2])/dz; n=np.maximum(n,np.minimum(z1,z2)); f=np.minimum(f,np.maximum(z1,z2)); return np.where(ok&(n<=f)&(f>0),n,np.inf)
    return hit_box(o,d,p,R,size)
def fill(H,h,w):
    """pixels whose centre lies inside the convex polygon H"""
    M=np.zeros((h,w),np.uint8); x0,y0=np.maximum(np.floor(H.min(0)),0).astype(int); x1=min(int(np.ceil(H[:,0].max())),w-1); y1=min(int(np.ceil(H[:,1].max())),h-1)
    if x1<x0 or y1<y0: return M
    A=np.asarray(H,float); d=np.roll(A,-1,0)-A; sg=np.sign((A[:,0]*np.roll(A[:,1],-1)-np.roll(A[:,0],-1)*A[:,1]).sum()); X=np.arange(x0,x1+1)[None,None]; Y=np.arange(y0,y1+1)[None,:,None]
    M[y0:y1+1,x0:x1+1]=(sg*(d[:,0,None,None]*(Y-A[:,1,None,None])-d[:,1,None,None]*(X-A[:,0,None,None]))>=0).all(0); return M
def box_mask(cam,bp,bR,half,occ):
    """visible silhouette of the box; occ: list of (kind,pos,R,size)"""
    q,z=cam.project(SG*half@bR.T+bp)
    if z.min()<.05: return np.zeros((cam.h,cam.w),bool)
    hull=cv2.convexHull(q.astype(np.float32))[:,0]; M=fill(hull,cam.h,cam.w).astype(bool); x0,y0=hull.min(0); x1,y1=hull.max(0); a0=np.maximum([x0-1,y0-1],0).astype(int); W=M[a0[1]:int(max(y1,0))+2,a0[0]:int(max(x1,0))+2]; yx=np.argwhere(W)+[a0[1],a0[0]]
    if not len(yx): return M
    px=yx[:,::-1].astype(float); d=tb=None; hid=np.zeros(len(px),bool)
    for k,p,R,size in occ:
        Q,zz=cam.project(SG*extent(k,size)@R.T+p)
        if zz.min()<.05: continue
        a=Q.min(0); b=Q.max(0)
        if a[0]>x1 or b[0]<x0 or a[1]>y1 or b[1]<y0: continue
        if d is None: d=cam.rays(px); tb=hit_box(cam.C,d,bp,bR,half); tb=np.where(np.isinf(tb),1e9,tb)
        i=np.nonzero((px[:,0]>=a[0]-1)&(px[:,0]<=b[0]+1)&(px[:,1]>=a[1]-1)&(px[:,1]<=b[1]+1)&~hid)[0]
        if len(i): hid[i]=hit(k,cam.C,d[i],p,R,np.asarray(size))<tb[i]
    M[yx[hid,0],yx[hid,1]]=False; return M
