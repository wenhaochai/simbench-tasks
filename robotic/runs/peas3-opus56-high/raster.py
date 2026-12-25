"""ctypes wrapper of the renderer, camera helpers, and the silhouettes of the peas."""
import ctypes as C,numpy as np,os,cv2
from scene import *
from native import load
_h=os.path.dirname(os.path.abspath(__file__));L=load('render');F=C.c_float;I=C.c_int;P=C.c_void_p
for k,a in dict(clear_buf=[I,I,P,P],tris=[P,I,I,I,P,P,P,P],ells=[P,I,I,I,P,P,P,I,P,P,P],visib=[P,I,I,P,P,I,I,P,F,F,P],openness=[I,I,P,F,F,P]).items():
    getattr(L,k).argtypes=a;getattr(L,k).restype=None
f32=lambda a:np.ascontiguousarray(a,np.float32)
def cam(R,t,f,cx,cy):return f32(np.r_[np.asarray(R).ravel(),t,f,cx,cy])
def scaled(s,R=RC,t=TC,f=F_,W=W_,H=H_): # s x s samples per pixel
    return cam(R,t,f*s,W/2*s+(s-1)/2-0*s,H/2*s+(s-1)/2),W*s,H*s
def look(eye,target,f,W,H,up=(0,0,1)):
    z=np.asarray(target,float)-eye;z/=np.linalg.norm(z);x=np.cross(z,up);x/=np.linalg.norm(x);y=np.cross(z,x);R=np.stack([x,y,z]);return cam(R,-R@np.asarray(eye),f,W/2,H/2)
class View:
    def __init__(s,c,W,H,normals=False):s.c=c;s.W=W;s.H=H;s.z=np.empty((H,W),np.float32);s.id=np.empty((H,W),np.int32);s.n=np.zeros((H,W,3),np.float32) if normals else None
    def clear(s):L.clear_buf(s.W,s.H,s.z.ctypes.data,s.id.ctypes.data);return s
    def tris(s,T,ids):T=f32(T);ids=np.ascontiguousarray(ids,np.int32);L.tris(s.c.ctypes.data,s.W,s.H,len(T),T.ctypes.data,ids.ctypes.data,s.z.ctypes.data,s.id.ctypes.data);return s
    def ells(s,x,q,ax,id0):x=f32(x);q=f32(q);ax=f32(ax);L.ells(s.c.ctypes.data,s.W,s.H,len(x),x.ctypes.data,q.ctypes.data,ax.ctypes.data,id0,s.z.ctypes.data,s.id.ctypes.data,None if s.n is None else s.n.ctypes.data);return s
    def lamp(s,l,bias,rad):o=np.empty((s.H,s.W),np.float32);L.visib(s.c.ctypes.data,s.W,s.H,s.z.ctypes.data,l.c.ctypes.data,l.W,l.H,l.z.ctypes.data,bias,rad,o.ctypes.data);return o
    def open(s,R):o=np.empty((s.H,s.W),np.float32);L.openness(s.W,s.H,s.z.ctypes.data,s.c[12],R,o.ctypes.data);return o
def fan(p):p=np.asarray(p,float);return np.array([[p[0],p[i],p[i+1]] for i in range(1,len(p)-1)])
def polys_to_tris(ps):return np.concatenate([fan(p) for p in ps]) if len(ps) else np.zeros((0,3,3))
SHAPE=np.array([1.34,1.24,.84])   # drawn pea: ellipsoid semi axes / contact radius
def axes(n,r,seed=1):
    g=np.random.default_rng(seed);return r*SHAPE*(1+.08*g.normal(size=(n,1)))*(1+.05*g.normal(size=(n,3)))
class Masks:
    """visible peas inside region: depth test against box, tray, scoop and arm, 2x2 samples per pixel"""
    def __init__(s,tray_pose,region,r,n,extra=None,ss=2,rim=.0045):
        s.reg=region;s.ax=axes(n,r);s.r=r;c,W,H=scaled(ss);s.ss=ss
        ys,xs=np.where(region);s.b=b=(max(0,xs.min()-4),max(0,ys.min()-4),min(W_,xs.max()+5),min(H_,ys.max()+5))
        c=c.copy();c[13]-=b[0]*ss;c[14]-=b[1]*ss;s.v=View(c,(b[2]-b[0])*ss,(b[3]-b[1])*ss)
        T=polys_to_tris(shell(BOX,BOX_POSE,4)+shell(TRAY,tray_pose,5,rim));s.base=s.v.clear().tris(T,np.zeros(len(T)));s.z0=s.v.z.copy();s.i0=s.v.id.copy()
        s.sc=polys_to_tris(scoop_polys())
    def __call__(s,x,q,M,moving=None,close=5,open_=3,thr=.72,blur=.6):
        v=s.v;v.z[:]=s.z0;v.id[:]=s.i0;R=M[:9].reshape(3,3);T=np.einsum('ij,nkj->nki',R,s.sc)+M[9:]
        if moving is not None:T=np.concatenate([T,moving])
        v.tris(T,np.ones(len(T)));v.ells(x,q,s.ax,2)
        m=cv2.resize((v.id>=2).astype(np.float32),None,fx=1/s.ss,fy=1/s.ss,interpolation=cv2.INTER_AREA)
        b=s.b;reg=s.reg[b[1]:b[3],b[0]:b[2]]
        # same clean-up as a colour segmentation of a real frame: lens blur, threshold, closing, opening
        if blur:m=cv2.GaussianBlur(m,(0,0),blur)
        m=((m>=thr)&reg).astype(np.uint8)
        if close:m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((close,close),np.uint8))
        if open_:m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((open_,open_),np.uint8))
        o=np.zeros((H_,W_),bool);o[b[1]:b[3],b[0]:b[2]]=m>0;return o&s.reg
