"""Start state from the first frame: pose of the red cube (from its mask) and of the black cube (found by colour)."""
import numpy as np, cv2
from scipy.optimize import least_squares
from robot import PAR
C8=np.array([[x,y,z] for x in(-.5,.5) for y in(-.5,.5) for z in(-.5,.5)])
def corners(q,s): c,n=np.cos(q[2]),np.sin(q[2]);return C8*s@np.array([[c,-n,0],[n,c,0],[0,0,1]]).T+[q[0],q[1],PAR['z0']+s/2]
def signed(h,P):
    """signed distance of points P to the convex polygon h, > 0 outside"""
    e=np.roll(h,-1,0)-h;L=np.linalg.norm(e,axis=1)+1e-9;n=np.stack([e[:,1],-e[:,0]],-1)/L[:,None];s=np.sign(((h.mean(0)-h)*n).sum(1));n=-n*s[:,None]
    w=P[:,None]-h;d=(w*n).sum(-1);t=np.clip((w*e).sum(-1)/L**2,0,1);D=np.linalg.norm(w-t[...,None]*e,axis=-1).min(1);return np.where(d.max(1)>0,D,-D)
def fit(mask,cam,s=PAR['side']):
    H,W=mask.shape;cs,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);c=max(cs,key=cv2.contourArea)[:,0].astype(float)
    ok=(c[:,0]>1)&(c[:,0]<W-2)&(c[:,1]>1)&(c[:,1]<H-2);cut=not ok.all();c=c[ok];c=c[np.linspace(0,len(c)-1,min(90,len(c))).astype(int)]
    lo=c.min(0);u=np.array([lo[0]+22 if cut and lo[0]>W/2 else c[:,0].mean(),c[:,1].mean()]);X=cam.on_z(u,PAR['z0']+s/2);best=None
    def res(q): return signed(cv2.convexHull(cam.proj(corners(q,s)).astype(np.float32))[:,0].astype(float),c)+.5
    jac=lambda q:np.stack([(res(q+e)-res(q-e))/2e-4 for e in np.eye(3)*1e-4],1)
    for y in np.arange(-.1,1.47,.2):
        o=least_squares(res,[X[0],X[1],y],jac,x_scale=[.03,.03,.3],loss='soft_l1',max_nfev=40)
        if best is None or o.cost<best.cost: best=o
    q=best.x.copy();q[2]=(q[2]+np.pi/4)%(np.pi/2)-np.pi/4
    return q,float(np.abs(res(best.x)).mean())
def black_mask(im):
    """dark compact blob on the table, right of the robot"""
    m=(im.max(2)<62).astype(np.uint8);m[:335]=0;m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((5,5),np.uint8));m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    n,l,s,_=cv2.connectedComponentsWithStats(m);b=[i for i in range(1,n) if s[i,4]>300 and s[i,0]>150 and s[i,4]>.5*s[i,2]*s[i,3]]
    return l==max(b,key=lambda i:s[i,4]) if b else None
