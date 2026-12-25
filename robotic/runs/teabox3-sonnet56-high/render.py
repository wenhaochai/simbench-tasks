"""A small ray caster for convex polyhedra, seen through the fitted camera (with its lens distortion)."""
import numpy as np
from kin import rod
class Cam:
    def __init__(s,f,rv,tv,k1=0.0,W=640,H=480,cx=320.,cy=240.):
        s.R=rod(np.asarray(rv,float)); s.t=np.asarray(tv,float); s.f=f; s.k1=k1; s.W,s.H=W,H; s.cx,s.cy=cx,cy
        s.C=-s.R.T@s.t
        u,v=np.meshgrid(np.arange(W),np.arange(H))
        x=(u-cx)/f; y=(v-cy)/f
        x0,y0=x.copy(),y.copy()
        for _ in range(3):
            r2=x*x+y*y; x=x0/(1+k1*r2); y=y0/(1+k1*r2)
        d=np.stack([x,y,np.ones_like(x)],-1)
        s.rays=(d@s.R).astype(np.float32)   # world directions, depth along camera z = t
    def project(s,X):
        Xc=np.atleast_2d(X)@s.R.T+s.t
        z=np.maximum(Xc[:,2:],1e-3)
        xy=Xc[:,:2]/z; r2=(xy**2).sum(1,keepdims=True)
        return xy*(1+s.k1*r2)*s.f+np.array([s.cx,s.cy])
BOXF=[(0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)]
def box_verts(lo,hi):
    return np.array([(x,y,z) for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])],float)
def box_mesh(lo,hi):
    return box_verts(lo,hi),BOXF
def prism_mesh(poly,a,b,axis=1):
    """convex polygon (list of 2D points) extruded along axis from a to b"""
    n=len(poly); V=[]
    for s in (a,b):
        for p in poly:
            v=[p[0],p[1]]; v.insert(axis,s); V.append(v)
    F=[tuple(range(n)),tuple(range(2*n-1,n-1,-1))]+[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)]
    return np.array(V,float),F
class Prim:
    """convex polyhedron in world coordinates"""
    def __init__(s,mesh,T=None,Rm=None,color=(128,128,128),pid=0,tag=None):
        V,F=mesh
        if Rm is not None: V=V@Rm.T
        if T is not None: V=V+T
        c=V.mean(0); N=np.zeros((len(F),3)); D=np.zeros(len(F))
        for i,f in enumerate(F):
            p=V[list(f)]; fc=p.mean(0)
            q=p-fc; n=np.cross(q,np.roll(q,-1,0)).sum(0); n/=np.linalg.norm(n)+1e-15
            if n@(fc-c)<0: n=-n
            N[i]=n; D[i]=n@fc
        s.V,s.F,s.N,s.D,s.color,s.pid,s.tag=V,F,N,D,color,pid,tag
def raycast(cam,prims,depth=None,ids=None,normals=None,face=None,index=None,roi=None):
    W,H=cam.W,cam.H
    if depth is None:
        depth=np.full((H,W),np.inf,np.float32); ids=np.zeros((H,W),np.int16)
    C=cam.C
    for k,p in enumerate(prims):
        q=cam.project(p.V)
        zc=(p.V@cam.R.T+cam.t)[:,2]
        if (zc<=0.01).all(): continue
        x0,y0=np.floor(q.min(0)).astype(int)-1; x1,y1=np.ceil(q.max(0)).astype(int)+2
        if (zc<=0.01).any(): x0,y0,x1,y1=0,0,W,H
        x0,y0=max(x0,0),max(y0,0); x1,y1=min(x1,W),min(y1,H)
        if roi is not None: x0,y0,x1,y1=max(x0,roi[0]),max(y0,roi[1]),min(x1,roi[2]),min(y1,roi[3])
        if x0>=x1 or y0>=y1: continue
        d=cam.rays[y0:y1,x0:x1]
        dx,dy,dz=d[...,0],d[...,1],d[...,2]
        num=(p.D-p.N@C).astype(np.float32)
        N=p.N.astype(np.float32)
        tn=np.zeros(dx.shape,np.float32); tf=np.full(dx.shape,np.inf,np.float32)
        which=np.zeros(dx.shape,np.int16) if normals is not None else None
        for j in range(len(num)):
            nd=dx*N[j,0]; nd+=dy*N[j,1]; nd+=dz*N[j,2]
            if num[j]<0:    # the camera is outside this face: rays enter through it
                np.minimum(nd,-1e-9,out=nd); np.divide(num[j],nd,out=nd)
                if which is not None: which[nd>tn]=j
                np.maximum(tn,nd,out=tn)
            else:           # rays leave through it
                np.maximum(nd,1e-9,out=nd); np.divide(num[j],nd,out=nd)
                np.minimum(tf,nd,out=tf)
        hit=(tn<=tf)&(tn>0)
        sub=depth[y0:y1,x0:x1]
        m=hit&(tn<sub)
        if not m.any(): continue
        sub[m]=tn[m]; ids[y0:y1,x0:x1][m]=p.pid
        if normals is not None:
            normals[y0:y1,x0:x1][m]=p.N[which[m]]
        if index is not None: index[y0:y1,x0:x1][m]=k
    return depth,ids

