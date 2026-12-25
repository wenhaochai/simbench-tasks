"""Cameras and a small software z-buffer rasteriser (numpy only, so it needs no GPU)."""
import numpy as np, cv2
class Camera:
    def __init__(s,f,R,t,size=224,ss=1):
        s.f=f;s.R=R;s.t=np.asarray(t,float);s.n=size;s.c=(size-1)/2;s.pos=-R.T@s.t
    def project(s,X):
        Y=np.asarray(X,float)@s.R.T+s.t; z=np.maximum(Y[...,2],1e-3)
        return np.stack([s.f*Y[...,0]/z+s.c,s.f*Y[...,1]/z+s.c,Y[...,2]],-1)
    def ray(s,u,v): return np.stack([(np.asarray(u,float)-s.c)/s.f,(np.asarray(v,float)-s.c)/s.f,np.ones_like(u,float)],-1)@s.R
    def on_plane(s,u,v,z):
        d=s.ray(u,v); return s.pos+d*((z-s.pos[2])/d[...,2])[...,None]
# recorded camera, calibrated from the known motion of the gripper
REC=Camera(425.2,cv2.Rodrigues(np.array([2.036,.0327,-.0244]))[0],[-.4210,-.0933,1.0909])
def look_at(pos,target,f):
    z=np.subtract(target,pos).astype(float); z/=np.linalg.norm(z); x=np.cross(z,[0,0,1.]); x/=np.linalg.norm(x); y=np.cross(z,x)
    R=np.stack([x,y,z]); return Camera(f,R,-R@np.asarray(pos,float))

class Buffer:
    def __init__(s,cam,ss,box=None):
        """box=(x0,y0,w,h) in pixels"""
        s.cam=cam;s.ss=ss;s.box=box or (0,0,cam.n,cam.n); w,h=s.box[2]*ss,s.box[3]*ss
        s.iz=np.zeros((h,w)); s.id=np.full((h,w),-1,np.int32); s.bc=np.zeros((h,w,2),np.float32)
    def tris(s,V,ids,cull=False):
        """V (n,3,3) world triangles, ids (n,)"""
        p=s.cam.project(V); h,w=s.iz.shape
        q=(p[...,:2]-[s.box[0],s.box[1]]+.5)*s.ss-.5; Z=p[...,2]
        for k in range(len(V)):
            if Z[k].min()<.02: continue
            (x0,y0),(x1,y1),(x2,y2)=q[k]; a0,a1=max(0,int(np.ceil(min(x0,x1,x2)))),min(w-1,int(np.floor(max(x0,x1,x2)))); b0,b1=max(0,int(np.ceil(min(y0,y1,y2)))),min(h-1,int(np.floor(max(y0,y1,y2))))
            if a0>a1 or b0>b1: continue
            A=(x1-x0)*(y2-y0)-(x2-x0)*(y1-y0)
            if abs(A)<1e-9 or (cull and A>0): continue
            X=np.arange(a0,a1+1)[None]; Y=np.arange(b0,b1+1)[:,None]
            u=((X-x0)*(y2-y0)-(x2-x0)*(Y-y0))/A; v=((x1-x0)*(Y-y0)-(X-x0)*(y1-y0))/A
            iz=(1-u-v)/Z[k,0]+u/Z[k,1]+v/Z[k,2]; S=(slice(b0,b1+1),slice(a0,a1+1))
            m=(u>=0)&(v>=0)&(u+v<=1)&(iz>s.iz[S])
            if m.any(): s.iz[S][m]=iz[m]; s.id[S][m]=ids[k]; B=s.bc[S]; B[...,0][m]=u[m]; B[...,1][m]=v[m]

def quad(a,b,c,d): return np.array([[a,b,c],[a,c,d]],float)
def box_tris(lo,hi):
    x0,y0,z0=lo;x1,y1,z1=hi; P=lambda i,j,k:np.array([(x0,x1)[i],(y0,y1)[j],(z0,z1)[k]])
    f=[((0,0,0),(1,0,0),(1,0,1),(0,0,1)),((1,1,0),(0,1,0),(0,1,1),(1,1,1)),((0,1,0),(0,0,0),(0,0,1),(0,1,1)),((1,0,0),(1,1,0),(1,1,1),(1,0,1)),((0,0,1),(1,0,1),(1,1,1),(0,1,1)),((0,1,0),(1,1,0),(1,0,0),(0,0,0))]
    return np.concatenate([quad(*[P(*i) for i in q]) for q in f])
def hex_tris(V):
    """12 vertices (bottom 0-5, top 6-11) -> triangles, face index (0-5 sides, 6 top, 7 bottom)"""
    T=[];F=[]
    for j in range(6):
        k=(j+1)%6; T+=[(V[j],V[k],V[k+6]),(V[j],V[k+6],V[j+6])]; F+=[j,j]
    for j in range(1,5): T+=[(V[6],V[6+j],V[7+j]),(V[0],V[j+1],V[j])]; F+=[6,7]
    return np.array(T),np.array(F)
def qrot(q):
    w,x,y,z=q; return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

LIP=.0012                                                        # the bright front plate stands this much proud of the pad
def finger_boxes(row,P):
    """visible finger parts next to the block (world): front plates and the dark finger bodies"""
    X=row[7:10]; out=[]
    for s,xf,z in ((-1,row[10],row[12]),(1,row[11],row[14])):
        a=xf+s*P['inset']; y0=P['yv']
        for p,q,ya,yb,h,kind in ((a-s*LIP,a+s*P['tp'],y0,y0+.004,.040,1),(a,a+s*P['ft'],y0+.004,P['yf']+P['yl'],.046,2)):
            out.append((box_tris((min(p,q)+X[0],ya+X[1],z+X[2]),(max(p,q)+X[0],yb+X[1],z+h+X[2])),kind))
    return out
def block_mask(row,P,HV,cam=REC,ss=4,thr=.05):
    """visible part of the block, as the recorded camera sees it"""
    V=HV@qrot(row[3:7]).T+row[:3]; p=cam.project(V); n=cam.n; M=np.zeros((n,n),bool)
    x0,y0=np.floor(p[:,:2].min(0)).astype(int)-2; x1,y1=np.ceil(p[:,:2].max(0)).astype(int)+3
    x0,y0=max(0,x0),max(0,y0);x1,y1=min(n,x1),min(n,y1)
    if x1<=x0 or y1<=y0: return M
    b=Buffer(cam,ss,(x0,y0,x1-x0,y1-y0)); T,_=hex_tris(V); b.tris(T,np.full(len(T),0))
    for t,k in finger_boxes(row,P): b.tris(t,np.full(len(t),k))
    c=cv2.resize((b.id==0).astype(np.float32),(x1-x0,y1-y0),interpolation=cv2.INTER_AREA); M[y0:y1,x0:x1]=c>thr
    return M
