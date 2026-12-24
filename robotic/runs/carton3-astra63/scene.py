"""Calibrated world (mm), pinhole camera, input pose fit and robot kinematics."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline
from calibration import CAM, DIM, FLOOR, HAND, TIMING, RADII

X, Y, Z = np.eye(3)


def rot(axis, t):
    return Rotation.from_rotvec(np.asarray(t)[...,None]*axis).as_matrix()


SIGNS=np.array([[-1,-1,1],[-1,1,1],[1,1,1],[1,-1,1],[-1,-1,-1],[-1,1,-1],[1,1,-1],[1,-1,-1]])

class Camera:
    def __init__(self,c=CAM):
        u,v,d,p,y,r,f,cx,cy=c
        self.R=rot(Z,r) @ rot(X,p) @ np.array([Y,-Z,-X]) @ rot(Z,-y)
        self.T=np.array([(u-cx)/f,(v-cy)/f,1.])*d
        self.f=f
        self.center=np.array([cx,cy])
    def project(self,points):
        q=np.asarray(points)@self.R.T + self.T
        return q[...,:2]*(self.f/q[...,2:])+self.center
    def unproject(self,uv,z):
        d=(np.asarray(uv)-self.center)/self.f
        a=d@self.R[:2]+self.R[2]; origin=-self.T@self.R
        return (np.asarray(z)[...,None]-origin[2])/a[...,2:]*a+origin


def initial_pose(mask,cam,dim=DIM,floor=FLOOR):
    """Optimize yaw and table position against support lines of the first silhouette."""
    ct,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    poly=cv2.convexHull(max(ct,key=cv2.contourArea))[:,0,:].astype(float)
    angles=np.arange(180)*(np.pi/90)
    dirs=np.stack([np.cos(angles), np.sin(angles)])
    support=(poly@dirs).max(axis=0)+.5
    height=floor+dim[2]/2
    offset=SIGNS*(dim*.5)
    def loss(z):
        verts=offset@rot(Z,z[2]).T+[z[0],z[1],height]
        return (cam.project(verts)@dirs).max(axis=0)-support
    xy=cam.unproject((poly.min(0)+poly.max(0))*.5,height)[:2]
    candidates=[least_squares(loss,[*xy,a],loss='soft_l1',f_scale=1.0,max_nfev=30) for a in (.7,.25,1.35,-.4,-1.17)]
    x,y,a=min(candidates,key=lambda r:r.cost).x
    return np.array([x,y,height]), (a+np.pi*.5)%np.pi-np.pi*.5

# Fixed transforms between arm joints before their rotations.
ARM_D=np.array([[0,0,267],[0,0,0],[0,-293,0],[52.5,0,0],[77.5,-342.5,0],[0,0,0],[76,97,0]])
ARM_R=rot(X,np.radians([0,-90,90,90,90,90,-90]))

def arm_fk(q):
    n=len(q)
    points=[np.zeros((n,3))]
    bases=[np.broadcast_to(np.eye(3),(n,3,3))]
    for r,d,u in zip(ARM_R,ARM_D,q.T):
        points.append(points[-1]+bases[-1]@d)
        bases.append(bases[-1]@r@rot(Z,u))
    return np.stack(points,axis=1),np.stack(bases,axis=1)

# log timestamps are slightly ahead of the camera; model actuator lag.
def robot_stream(data):
    lag, finger_lag, blur = TIMING
    t=data['t']; q=data['joints'].copy(); f=data['fingers']; n=len(t)
    # This installation includes a 120 mm base offset in the logged flange
    # height compared to the kinematic chain (checked across all dev poses).
    h=data['hand']*1000-[0,0,120];r=data['hand_rot']
    # Some recordings start with stale, repeated arm packets from before
    # the reset. Start at first valid reading in that case.
    if n>4:
        change=np.flatnonzero(np.linalg.norm(np.diff(q,axis=0),axis=1)>1e-5)
        if len(change) and 3<=change[0]<12:
            k=change[0]+1
            if np.linalg.norm(h[k]-h[0])>45:
                q[:k]=q[k]; h[:k]=h[k]; r=r.copy();r[:k]=r[k]
    def shift(a,dt,s):
        if n==1:return a
        vals=gaussian_filter1d(a,s,axis=0,mode='nearest') if s>0 else a
        tau=np.clip(t-dt*.1,t[0],t[-1]);return CubicSpline(t,vals)(tau)
    q=shift(q,lag,.32)
    h=shift(h,lag,.32)
    r=shift(r,lag,.32)
    u,_,v=np.linalg.svd(r);r=u@v
    f=shift(f,finger_lag,blur).reshape(n,4,4)
    return h,r,f,q


def hand_fk(f,par=HAND):
    """Return all hinge positions and link frames in flange coordinates.
    A link is oriented along the first basis vector. Finger slots 0:3 run
    from index to ring, the last slot is the opposed thumb.
    """
    x,y,h,g,l,m,n,ya,el,roll,g0,g1,g2,g3,limit=par[:15]
    off=par[15:24].reshape(3,3)
    tx,ty,th,ll,mm,tw,tg,thg,tb,tr,txr=par[24:]
    a,b,c,d=f[:,:3].transpose(2,0,1)
    # The raw finger stream can go far beyond the mechanical stops.
    a=np.clip(a,-.38,.38)*g0
    b=np.clip(b,-.18,1.)*g1
    c=np.clip(c,-.32,.8)*g2
    d=np.clip(d,-.12,limit)*g3
    base=Rotation.from_rotvec([roll,-el,ya]).as_matrix()
    G=base@rot(Y,-b)@rot(Z,a)
    H=G@rot(Y,-c)
    J=H@rot(Y,-d)
    p1=np.broadcast_to(np.array([[x,y-g,h],[x,y,h],[x,y+g,h]])+off,(len(f),3,3))
    p2=p1+G[...,0]*l
    p3=p2+H[...,0]*m
    tip=p3+J[...,0]*n
    a,b,c,d=f[:,3].T
    T=rot(Y,tr)@rot(Z,txr+b-.61)@rot(X,-a*tg+tw)
    U=T@rot(X,-(c-1.2)*thg-tb)
    V=U@rot(X,-d)
    A=np.broadcast_to([tx,ty,th],(len(f),3))
    B=A+T[...,2]*ll
    C=B+U[...,2]*(mm-19.)
    D=C+V[...,2]*19.
    pts=np.concatenate([np.stack([p1,p2,p3,tip],axis=2),np.stack([A,B,C,D],axis=1)[:,None]],axis=1)
    ori=np.concatenate([np.stack([G,H,J],axis=2), (np.stack([T,U,V],axis=1)@rot(Y,-np.pi/2))[:,None]],axis=1)
    return pts,ori


def nodes(h,r,pts,ori):
    """Sample compliant contact surfaces. Last axis: center, angular
    velocity, radius and relative stiffness of each integration point."""
    radius, thumb, side, palm = RADII
    out=[]
    def add(pp,rr,rad,weight):
        c=h[:,None]+pp@r.transpose(0,2,1)
        basis=r[:,None]@rr
        w=Rotation.from_matrix(basis[1:]@basis[:-1].swapaxes(-1,-2)).as_rotvec()*10 if len(r)>1 else np.zeros_like(c[:0])
        y=np.zeros((len(r),c.shape[1],8))
        y[:,:,:3]=c; y[:-1,:,3:6]=w; y[:,:,6]=rad; y[:,:,7]=weight
        out.append(y)
    pad=np.array([radius]*3+[thumb])
    tip=pts[:,:,3];last=ori[:,:,2];direction=last[...,0]
    add(tip+direction*5,last,pad,.6)
    add(tip-direction*6,last,pad,.6)
    for j,u in [(2,.18),(1,.65),(1,.1),(0,.54)]:
        add(pts[:,:,j]*(1-u)+pts[:,:,j+1]*u,ori[:,:,j],np.array([side]*3+[side*.78]),.52)
    pl=np.array([[x,y,37.] for x in (-21,3,27,50) for y in (-41,-15,11,37)])
    add(np.broadcast_to(pl,(len(h),)+pl.shape),np.eye(3)[None,None],palm,.5)
    return np.ascontiguousarray(np.concatenate(out,axis=1))
