"""Scene reconstruction, mm, s. World axes are those of the arm base."""
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

# Intrinsics / extrinsics from bundle adjustment of wrist and bench landmarks.
K = np.array([293.54778,5.58119,420.29009,-2.66428,3.74591,2.53222,
              722.53817,298.46459,260.65129,-.54145,.32322])
view = Rotation.from_rotvec(np.deg2rad(K[3:6])).as_matrix() @ np.array([[0,1,0],[1,0,0],[0,0,-1.]])
FLOOR = -55.5
WALL = 379.5
# Cap centers, at the free ends of the pegs. Pins point towards -X.
PEGS = np.array([[319.,-81.,6.],[317.5,-33.4,85.],[315.,59.,57.]])


def project(x):
    p = (x-K[:3]) @ view.T
    t = p[...,:2]/p[...,2:]
    r = np.sum(t*t,axis=-1,keepdims=True)
    return t*(K[6]*(1+r*(K[9]+K[10]*r)))+K[7:9]


def on_plane(q,z):
    a = (q-K[7:9])/K[6]
    d = a
    for _ in range(8):
        r = (d*d).sum(1,keepdims=True)
        d = a/(1+r*(K[9]+K[10]*r))
    v = np.c_[d,np.ones(len(d))] @ view
    return K[:3]+((z-K[2])/v[:,2])[:,None]*v


def resample(x,n):
    xy = np.vstack([x,x[:1]])
    d = np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    u = np.arange(n)*d[-1]/n
    return np.stack([np.interp(u,d,c) for c in xy.T],axis=1)


def fit_loop(mask,n,h,rad):
    """Get midline samples from the visible annulus; interpolate through holes."""
    y,x = np.nonzero(mask)
    pixels = np.c_[x,y]
    c = pixels.mean(0)*.35 + (.65*.5)*(pixels.min(0)+pixels.max(0))
    q = pixels-c
    r = np.linalg.norm(q,axis=1)
    k = 240
    b = np.rint(np.arctan2(q[:,1],q[:,0])*(k/(2*np.pi))).astype(int)%k
    raw = np.array([np.median(r[b==i]) if (b==i).any() else np.nan for i in range(k)])
    idx, = np.where(np.isfinite(raw))
    d = np.interp(np.arange(k),idx,raw[idx],period=k)
    theta = (2*np.pi/k)*np.arange(k)
    path = c+d[:,None]*np.c_[np.cos(theta),np.sin(theta)]
    path = gaussian_filter1d(path,1,axis=0,mode='wrap')
    curve = resample(on_plane(path,FLOOR+h+rad),n*4)
    curve = gaussian_filter1d(curve,2.35,axis=0,mode='wrap')
    center = resample(curve,n)
    return np.stack([center-[0.,0.,h],center+[0.,0.,h]],axis=1)


def fk(q):
    """SO101 forward kinematics. D extension, V across jaws, W along pad."""
    from numpy import sin,cos
    az,a,b,c,f=np.deg2rad(q).T
    az=-az; b=b+a; d=b+c
    L=np.stack([-sin(az),cos(az),az*0],1)
    R=np.stack([cos(az),sin(az),az*0],1)
    Z=np.array([0.,0.,1.])
    D=cos(d)[:,None]*R-sin(d)[:,None]*Z
    U=sin(d)[:,None]*R+cos(d)[:,None]*Z
    V=cos(f)[:,None]*L-sin(f)[:,None]*U
    W=sin(f)[:,None]*L+cos(f)[:,None]*U
    S=30.3992*R+np.array([38.8353,0.,116.6])-.1778*L
    E=S+R*(28*cos(a)+112.57*sin(a))[:,None]+Z*(112.57*cos(a)-28*sin(a))[:,None]
    P=E+R*(134.9*cos(b)+5.2*sin(b))[:,None]+Z*(5.2*cos(b)-134.9*sin(b))[:,None]
    H=P+159.227*D+11.97518*W-.80167*V
    return H,D,V,W,P,E,S,L,R

# Encoder and tool frame calibration
SCALE = np.array([.95480,.97606,.98614,.98205,1.00782])
BIAS = np.array([4.38874,-.00951,-5.32021,-.57664,2.45856])


def robot(record, cfg):
    q=record['joints'].astype(float)
    t=record['t'].astype(float)
    delay=cfg['latency']
    # Use the supplied tip position plus the difference between calibrated
    # and nominal FK. Retain translations even if hand is edited independently.
    residual=record['hand'].astype(float)*1e3-fk(q)[0]
    # The camera and logged encoders have a small time offset.
    a=np.c_[q,residual,record['gripper']]
    if len(a)>1:
        a=CubicSpline(t,a)(np.clip(t-delay,t[0],t[-1]))
    H,D,V,W,P,E,S,L,R=fk(a[:,:5]*SCALE+BIAS)
    H+=a[:,5:8];P+=a[:,5:8]
    O=H+cfg['tool_d']*D+cfg['tool_v']*V+cfg['tool_w']*W
    gap=np.clip(cfg['zero']+cfg['pitch']*(a[:,8]-1.31),.08,82.)
    return np.ascontiguousarray(np.c_[O,D,V,W,gap,P,E,S,L,R,H],dtype=np.float64)
