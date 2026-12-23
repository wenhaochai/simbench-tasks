"""Camera, T geometry, silhouette and pose-from-mask."""
import numpy as np,cv2
from scipy.optimize import least_squares
C0=np.array([159.5,119.5])
def project(c,X):
    R=cv2.Rodrigues(np.asarray(c[2:5],float))[0];q=X@R.T+c[5:8];u=q[...,:2]/q[...,2:]
    r=(u**2).sum(-1,keepdims=True);return u*(1+c[1]*r)*c[0]+C0
def rects(s):
    """s=(bar length, bar width, stem width, total length, height). Origin: middle of the bar's outer edge, stem along -y."""
    L,w,v,H,h=s
    return [(-L/2,L/2,-w,0.),(-v/2,v/2,-H,-w*.5)]
def corners(s):
    h=s[4];return np.array([[[x,y,z] for x in(a,b) for y in(c,d) for z in(0,h)] for a,b,c,d in rects(s)])
def centroid(s):
    L,w,v,H,h=s;A=L*w;B=v*(H-w);return np.array([0,(-A*w/2-B*(w+(H-w)/2))/(A+B)])
def hulls(c,s,p):
    """projected convex hulls; p=(x,y,th) of the area centroid"""
    X=corners(s).copy();X[...,:2]-=centroid(s);co,si=np.cos(p[2]),np.sin(p[2])
    Y=X.copy();Y[...,0]=co*X[...,0]-si*X[...,1]+p[0];Y[...,1]=si*X[...,0]+co*X[...,1]+p[1]
    out=[]
    for y in Y:
        u=project(c,y);out.append(u[cv2.convexHull(u.astype(np.float32),returnPoints=False)[:,0]])  # keep float64 for finite differences
    return out
def sdf(h,q):
    e=np.roll(h,-1,0)-h;n=np.c_[e[:,1],-e[:,0]]/np.linalg.norm(e,axis=1)[:,None]
    if ((h.mean(0)-h[0])@n[0])>0:n=-n
    return ((q[:,None]-h[None])*n[None]).sum(-1).max(1)
def mask(c,s,p):
    m=np.zeros((240,320),np.uint8)
    for h in hulls(c,s,p): cv2.fillConvexPoly(m,np.round(h*256).astype(np.int32),1,cv2.LINE_8,8)
    return m>0
def contour(m,n=60):
    """sub-pixel boundary points: midpoints between inside and outside pixels"""
    a=m.astype(bool);y,x=np.nonzero(a[:,1:]!=a[:,:-1]);A=np.c_[x+.5,y]
    y,x=np.nonzero(a[1:]!=a[:-1]);q=np.r_[A,np.c_[x,y+.5]].astype(float)
    return q[np.linspace(0,len(q)-1,min(n,len(q))).astype(int)]
def res(c,s,p,q):
    d=np.min([sdf(h,q) for h in hulls(c,s,p)],0);return np.clip(d,-15,60)
def ground(c,uv):
    """image point -> table plane"""
    f=lambda X:project(c,np.array([X[0],X[1],0.]))-uv
    return least_squares(f,[.6,0.]).x
def fit_pose(c,s,m,p0=None):
    q=contour(m,200);f=lambda p:res(c,s,p,q)
    if p0 is not None: return least_squares(f,p0,x_scale=[.01,.01,.1],loss='soft_l1').x
    y,x=np.nonzero(m);g=ground(c,np.array([x.mean(),y.mean()]))
    best=None
    for a in np.arange(12)*np.pi/6:
        r=least_squares(f,[g[0],g[1],a],x_scale=[.01,.01,.1],loss='soft_l1')
        e=(mask(c,s,r.x)^m).sum()
        if best is None or e<best[0]:best=(e,r.x)
    return best[1]
