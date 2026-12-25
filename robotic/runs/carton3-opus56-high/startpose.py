"""Start pose of the box from the first mask: the box lies flat on the table, so x, y and yaw are fitted to the outline."""
import numpy as np, cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
from render import SG
def outline(cam,P,s):
    d=np.array(P['dims'])/2;X=np.array([s[0],s[1],P['zt']+d[2]])+(SG*d)@R.from_euler('z',s[2]).as_matrix().T;return cv2.convexHull(cam.proj(X)[0].astype(np.float32))[:,0].astype(float)
def dense(H,n=80):
    B=np.roll(H,-1,0);L=np.hypot(*(B-H).T);c=np.r_[0,L.cumsum()];t=np.linspace(0,c[-1],n,endpoint=False);k=np.searchsorted(c,t,'right')-1;return H[k]+(B-H)[k]*((t-c[k])/L[k])[:,None]
def dist(Q,H): d=np.roll(H,-1,0)-H;t=np.clip(((Q[:,None]-H)*d).sum(2)/(d**2).sum(1),0,1);return np.hypot(*np.moveaxis(Q[:,None]-H-t[...,None]*d,2,0)).min(1)
def fit(cam,P,mask,near=None):
    m=(np.asarray(mask)>0).astype(np.uint8);c=max(cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=cv2.contourArea);C=dense(cv2.convexHull(c)[:,0].astype(float))
    # the centre of the mask, seen on the plane at half height, starts the search
    u=C.mean(0);d=np.array([(u[0]-cam.c[0])/cam.f,(u[1]-cam.c[1])/cam.f,1])@cam.R;z=P['zt']+P['dims'][2]/2;x=cam.e+d*(z-cam.e[2])/d[2];best=None
    def res(s): H=outline(cam,P,s);return np.r_[dist(C,H),dist(dense(H),C)]
    for q in ([[x[0],x[1],a] for a in np.arange(0,np.pi,np.pi/8)] if near is None else [near]):
        r=least_squares(res,q,x_scale=[.02,.02,.2],loss='soft_l1',max_nfev=40,diff_step=2e-3)
        # the two long-axis directions look the same: keep the one of the examples (yaw 0..pi)
        if best is None or r.cost<best.cost:best=r
    s=best.x;s[2]=s[2]%np.pi;return s,float(np.sqrt(np.mean(res(s)**2)))
