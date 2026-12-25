"""Small ray caster (numpy): boxes and capsules seen by a pinhole camera. Used for the masks and the videos."""
import numpy as np
from scipy.spatial.transform import Rotation as R
W,HH=640,480
class Cam:
    def __init__(s,c): s.f,s.c=c[0],np.array(c[7:9],float);s.R=R.from_rotvec(c[1:4]).as_matrix();s.e=np.array(c[4:7],float)
    @staticmethod
    def look(eye,at,f,cx=320.,cy=240.):
        z=np.array(at,float)-eye;z/=np.linalg.norm(z);x=np.cross(z,[0,0,1.]);x/=np.linalg.norm(x);s=Cam.__new__(Cam);s.f=f;s.c=np.array([cx,cy]);s.R=np.array([x,np.cross(z,x),z]);s.e=np.array(eye,float);return s
    def proj(s,X): Y=(np.asarray(X)-s.e)@s.R.T;return s.c+s.f*Y[...,:2]/Y[...,2:],Y[...,2]
    def rays(s,x0,x1,y0,y1):
        u,v=np.meshgrid(np.arange(x0,x1,dtype=float),np.arange(y0,y1,dtype=float));d=np.stack([(u-s.c[0])/s.f,(v-s.c[1])/s.f,np.ones(u.shape)],-1);return d@s.R   # unnormalised: t = depth
SG=np.array([[a,b,c] for a in(-1,1) for b in(-1,1) for c in(-1,1)],float)
def bbox(cam,P,r=0,clip=(0,W,0,HH)):
    uv,z=cam.proj(P)
    if z.min()<.05:return None
    m=r*cam.f/z.min()*1.1+2;x0,y0=np.floor(uv.min(0)-m).astype(int);x1,y1=np.ceil(uv.max(0)+m).astype(int)+1
    x0,x1,y0,y1=max(x0,clip[0]),min(x1,clip[1]),max(y0,clip[2]),min(y1,clip[3]);return (x0,x1,y0,y1) if x0<x1 and y0<y1 else None
def hit_box(o,d,h):
    with np.errstate(divide='ignore',invalid='ignore'):
        a=(-h-o)/d;b=(h-o)/d
    lo=np.minimum(a,b);hi=np.maximum(a,b);t=lo.max(-1);ok=(t<=hi.min(-1))&(t>0);ax=lo.argmax(-1);n=np.zeros(d.shape);np.put_along_axis(n,ax[...,None],-np.sign(np.take_along_axis(d,ax[...,None],-1)),-1);return np.where(ok,t,np.inf),n
def hit_capsule(e,d,a,b,r):
    """cylinder a-b with ball ends"""
    ba=b-a;oa=e-a;bb=ba@ba;bd=d@ba;bo=ba@oa;dd=(d*d).sum(-1);od=d@oa;oo=oa@oa
    A=bb*dd-bd*bd+1e-15;B=bb*od-bo*bd;C=bb*oo-bo*bo-r*r*bb;h=B*B-A*C;t=np.full(h.shape,np.inf);ok=h>=0
    tt=np.where(ok,(-B-np.sqrt(np.maximum(h,0)))/A,np.inf);y=bo+np.where(ok,tt,0)*bd;body=ok&(y>0)&(y<bb);t[body]=tt[body]
    n=np.zeros(d.shape);n[body]=(oa+tt[body][:,None]*d[body]-ba*(y[body]/bb)[:,None])/r
    for c in(a,b):
        oc=e-c;B=d@oc;C=oc@oc-r*r;h=B*B-dd*C;k=h>=0;ts=np.where(k,(-B-np.sqrt(np.maximum(h,0)))/dd,np.inf);k&=(ts<t)&(ts>0)&~body;t[k]=ts[k];n[k]=(oc+ts[k][:,None]*d[k])/r
    return t,n
def hit_cylinder(e,d,a,b,r):
    """cylinder a-b with flat ends"""
    L=np.linalg.norm(b-a);z=(b-a)/L;o=e-a;dz=d@z;oz=o@z;dp=d-dz[...,None]*z;op=o-oz*z;A=(dp*dp).sum(-1)+1e-15;B=dp@op;h=B*B-A*(op@op-r*r);ok=h>=0
    t=np.where(ok,(-B-np.sqrt(np.maximum(h,0)))/A,np.inf);y=oz+np.where(ok,t,0)*dz;t=np.where(ok&(y>0)&(y<L)&(t>0),t,np.inf);hit=np.isfinite(t);n=np.where(hit[...,None],(op+np.where(hit,t,0)[...,None]*dp)/r,0)
    for c,s in((0,-1.),(L,1.)):
        with np.errstate(divide='ignore',invalid='ignore'):
            tc=(c-oz)/dz
        q=op+np.where(np.isfinite(tc),tc,0)[...,None]*dp;k=np.isfinite(tc)&(tc>0)&((q*q).sum(-1)<r*r)&(tc<t);t=np.where(k,tc,t);n=np.where(k[...,None],s*z,n)
    return t,n
def hit_cone(e,d,a,b,ra,rb):
    """tapered capsule: ball ra at a, ball rb at b and the cone that touches both"""
    q=np.sqrt((d*d).sum(-1));d=d/q[...,None];ba=b-a;oa=e-a;ob=e-b;rr=ra-rb;m0=ba@ba;m1=ba@oa;m2=d@ba;m3=d@oa;m5=oa@oa;D=m0-rr*rr;t=np.full(q.shape,np.inf);n=np.zeros(d.shape);body=np.zeros(q.shape,bool)
    if D>0:
        k2=D-m2*m2;k1=D*m3-m1*m2+m2*rr*ra;k0=D*m5-m1*m1+2*m1*rr*ra-m0*ra*ra;h=k1*k1-k0*k2;ok=(h>=0)&(k2>1e-12);tt=np.where(ok,(-np.sqrt(np.maximum(h,0))-k1)/np.where(ok,k2,1),0);y=m1-ra*rr+tt*m2;body=ok&(y>0)&(y<D)&(tt>0)
        t[body]=tt[body];v=D*(oa+tt[body][:,None]*d[body])-ba*y[body][:,None];n[body]=v/np.linalg.norm(v,axis=1,keepdims=True)
    for c,r in((oa,ra),(ob,rb)):
        B=d@c;h=B*B-c@c+r*r;ts=np.where(h>=0,-B-np.sqrt(np.maximum(h,0)),np.inf);k=(h>=0)&~body&(ts<t)&(ts>0);t[k]=ts[k];n[k]=(c+ts[k][:,None]*d[k])/r
    return t/q,n
def cast(cam,prims,clip=(0,W,0,HH)):
    """prims: ('box',p,R,half) or ('cap'|'cyl',a,b,r) or ('cone',a,b,ra,rb). Returns prim index (-1 none), depth, world normal and body-frame hit point on the clip window"""
    x0,x1,y0,y1=clip;sh=(y1-y0,x1-x0);Z=np.full(sh,np.inf);I=np.full(sh,-1,int);N=np.zeros(sh+(3,));L=np.zeros(sh+(3,));D=cam.rays(*clip)
    for k,q in enumerate(prims):
        bb=bbox(cam,q[1]+(SG*q[3])@q[2].T,0,clip) if q[0]=='box' else bbox(cam,np.array([q[1],q[2]]),max(q[3:]),clip)
        if bb is None:continue
        s=np.s_[bb[2]-y0:bb[3]-y0,bb[0]-x0:bb[1]-x0];d=D[s]
        if q[0]=='box':
            o=(cam.e-q[1])@q[2];dl=d@q[2];t,n=hit_box(o,dl,np.asarray(q[3]));n=n@q[2].T;l=None
        else: t,n={'cap':hit_capsule,'cyl':hit_cylinder,'cone':hit_cone}[q[0]](cam.e,d,*q[1:])
        w=t<Z[s];Z[s]=np.where(w,t,Z[s]);I[s]=np.where(w,k,I[s]);N[s]=np.where(w[...,None],n,N[s])
        if q[0]=='box':L[s]=np.where(w[...,None],o+np.where(w,t,0)[...,None]*dl,L[s])
    return I,Z,N,L
def box_mask(cam,bx,occ):
    """visible part of the box: bx prim, occ list of prims in front"""
    M=np.zeros((HH,W),bool);bb=bbox(cam,bx[1]+(SG*bx[3])@bx[2].T)
    if bb is None:return M
    I,_,_,_=cast(cam,[bx]+occ,bb);M[bb[2]:bb[3],bb[0]:bb[1]]=I==0;return M
