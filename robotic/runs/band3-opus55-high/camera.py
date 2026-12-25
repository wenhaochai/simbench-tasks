import numpy as np, cv2
class Cam:
    def __init__(s,p,W=640,H=480):
        s.rv=np.array(p[:3],float); s.tv=np.array(p[3:6],float); s.f=float(p[6])
        s.k1=float(p[7]) if len(p)>7 else 0.; s.k2=float(p[8]) if len(p)>8 else 0.
        s.cx=float(p[9]) if len(p)>9 else 320.; s.cy=float(p[10]) if len(p)>10 else 240.
        s.R,_=cv2.Rodrigues(s.rv); s.C=-s.R.T@s.tv; s.W=W; s.H=H
    def project(s,X):
        q=X@s.R.T+s.tv; z=q[...,2]; x=q[...,0]/z; y=q[...,1]/z; r2=x*x+y*y; d=1+s.k1*r2+s.k2*r2*r2
        return np.stack([s.f*x*d+s.cx, s.f*y*d+s.cy],-1), z
    def rays(s,u,v):
        x=(u-s.cx)/s.f; y=(v-s.cy)/s.f
        xu,yu=x.copy(),y.copy()
        for _ in range(10):
            r2=xu*xu+yu*yu; d=1+s.k1*r2+s.k2*r2*r2; xu=x/d; yu=y/d
        d=np.stack([xu,yu,np.ones_like(xu)],-1)@s.R   # cam->world: R.T @ d  == d @ R
        return d/np.linalg.norm(d,axis=-1,keepdims=True)
def ray_cyl(O,D,P0,a,L,r):
    """capped cylinder from P0 along unit a, length L, radius r. returns t (inf if miss)"""
    w=O-P0; da=D@a; wa=w@a
    Dp=D-da[...,None]*a; wp=w-wa[...,None]*a
    A=(Dp*Dp).sum(-1); B=2*(Dp*wp).sum(-1); Cc=(wp*wp).sum(-1)-r*r
    disc=B*B-4*A*Cc; t=np.full(D.shape[:-1],np.inf)
    ok=disc>0; sq=np.sqrt(np.where(ok,disc,0))
    t1=(-B-sq)/(2*A+1e-12); h=wa+t1*da
    hit=ok&(t1>0)&(h>=0)&(h<=L); t=np.where(hit,t1,t)
    # caps
    for hc in (0.,L):
        tc=(hc-wa)/np.where(np.abs(da)>1e-9,da,1e-9)
        q=wp+tc[...,None]*Dp; inside=((q*q).sum(-1)<=r*r)&(tc>0)
        t=np.where(inside&(tc<t),tc,t)
    return t
