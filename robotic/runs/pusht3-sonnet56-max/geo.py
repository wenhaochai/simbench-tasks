"""Camera model, the block's shape as seen by it, and the start-pose fit.
World frame: the robot's x, y (m); z up from the table top.  A pose is (x, y, angle) of the block."""
import cv2, numpy as np
def rod(r): return cv2.Rodrigues(np.asarray(r,float))[0]
class Cam:
    """pinhole camera; p = f, cx, cy, rotation vector, translation"""
    def __init__(s,p):
        p=np.asarray(p,float); s.f,s.cx,s.cy=p[:3]; s.R=rod(p[3:6]); s.t=p[6:9]; s.p=p
    def proj(s,X):
        c=X@s.R.T+s.t
        return np.stack([s.f*c[...,0]/c[...,2]+s.cx, s.f*c[...,1]/c[...,2]+s.cy],-1)
    @property
    def center(s): return -s.R.T@s.t
def t_rects(d):
    """two rectangles (4 corners each, ccw) of the T in body frame, origin at centre of mass. d=(L,w1,Ls,w2)"""
    L,w1,Ls,w2=d
    A=L*w1; B=w2*Ls; yc=(A*w1/2-B*Ls/2)/(A+B)
    bar=np.array([[-L/2,0],[L/2,0],[L/2,w1],[-L/2,w1]])-[0,yc]
    stem=np.array([[-w2/2,-Ls],[w2/2,-Ls],[w2/2,0],[-w2/2,0]])-[0,yc]
    return [bar,stem]
def place(poly,pose):
    x,y,th=pose; c,s=np.cos(th),np.sin(th)
    return poly@np.array([[c,s],[-s,c]])+[x,y]
def prism_pts(d,h,pose):
    out=[]
    for b in t_rects(d):
        q=place(b,pose)
        out.append(np.concatenate([np.c_[q,np.zeros(4)],np.c_[q,np.full(4,h)]]))
    return out
def hull(pts):
    return cv2.convexHull(pts.astype(np.float32)).reshape(-1,2).astype(float)
def sdist(poly,P):
    """signed distance (approx outside) to convex polygon; negative inside"""
    a=poly; b=np.roll(poly,-1,0); e=b-a; n=np.c_[e[:,1],-e[:,0]]
    n/=np.linalg.norm(n,axis=1)[:,None]+1e-12
    c=poly.mean(0)
    if np.sum((c-a[0])*n[0])>0: n=-n
    return (P@n.T-np.sum(a*n,1)).max(1)
def coverage(cam,d,h,pose,P):
    sd=None
    for pts in prism_pts(d,h,pose):
        s=sdist(hull(cam.proj(pts)),P); sd=s if sd is None else np.minimum(sd,s)
    return np.clip(0.5-sd,0,1)
def silhouette(cam,d,h,pose,shape=(240,320)):
    """full mask of the block (two extruded rectangles) at a pose, ignoring anything in front of it"""
    H,W=shape; m=np.zeros(shape,bool)
    hs=[hull(cam.proj(p)) for p in prism_pts(d,h,pose)]
    allp=np.concatenate(hs)
    x0,y0=np.floor(allp.min(0)).astype(int)-1; x1,y1=np.ceil(allp.max(0)).astype(int)+2
    x0,y0=max(x0,0),max(y0,0); x1,y1=min(x1,W),min(y1,H)
    if x1<=x0 or y1<=y0: return m
    xx,yy=np.meshgrid(np.arange(x0,x1),np.arange(y0,y1)); P=np.c_[xx.ravel(),yy.ravel()].astype(float)
    sd=np.minimum(sdist(hs[0],P),sdist(hs[1],P))
    m[y0:y1,x0:x1]=(sd<=0).reshape(yy.shape)
    return m
def backproject(cam,uv,z):
    uv=np.atleast_2d(uv)
    ray=np.c_[(uv[:,0]-cam.cx)/cam.f,(uv[:,1]-cam.cy)/cam.f,np.ones(len(uv))]@cam.R
    C=cam.center; s=(z-C[2])/ray[:,2]
    return C[:2]+s[:,None]*ray[:,:2]
def fit_pose(cam,d,h,mask,init=None):
    """pose (x,y,th) of the T from its silhouette: try 48 angles at the mask's centroid, refine the best 6"""
    from scipy.optimize import least_squares
    m=mask.astype(np.uint8)
    dil=cv2.dilate(m,np.ones((13,13),np.uint8)); ero=cv2.erode(m,np.ones((9,9),np.uint8))
    yy,xx=np.nonzero(dil&(1-ero)); P=np.c_[xx,yy].astype(float); tv=m[yy,xx].astype(float)
    res=lambda p: coverage(cam,d,h,p,P)-tv
    if init is None:
        M=cv2.moments(m,True); cen=np.array([M['m10']/M['m00'],M['m01']/M['m00']])
        xy=backproject(cam,cen,h/2)[0]
        cands=[(xy[0],xy[1],th) for th in np.linspace(-np.pi,np.pi,48,endpoint=False)]
        cost=[np.sum(res(p)**2) for p in cands]
        order=np.argsort(cost)
        best=None
        for k in order[:6]:
            r=least_squares(res,cands[k],x_scale=[0.01,0.01,0.1],diff_step=1e-4,loss='soft_l1',f_scale=0.5,max_nfev=60)
            if best is None or r.cost<best.cost: best=r
        r=best
    else:
        r=least_squares(res,init,x_scale=[0.01,0.01,0.1],diff_step=1e-4,loss='soft_l1',f_scale=0.5,max_nfev=40)
    return r.x, r.cost/len(P)
