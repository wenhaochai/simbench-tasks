"""Metric reconstruction. x right, y away from the camera, z up. Geometry in mm."""
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from scipy.interpolate import CubicSpline

DEG = np.pi/180
W = 257.65
H = 240.
DEPTH = 119.
SIDE = 10.25
PIN = np.array([-2.22,0.,134.4])
TOP = 230.5
BOT = 124.85
THICK = 6.
FACE = .45
MAX_ANGLE = 61.1*DEG
ANCHOR = np.array([FACE,0,TOP-1.5])


def ry(a):
    s,c=np.sin(a),np.cos(a)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])


def rz(a):
    s,c=np.sin(a),np.cos(a)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])


def norm(v):
    return v / np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)


class Camera:
    def __init__(self, novel=False):
        self.novel = novel
        if not novel:
            self.center=np.array([0.,0.,95.14])
            self.R=Rotation.from_euler('zx',[1.0245,-.259],degrees=True).as_matrix() @ [[1,0,0],[0,0,-1],[0,1,0]]
            self.f=641.28
            self.offset=np.array([320.41,244.34])
        else:
            self.center=np.array([496.,41.,431.])
            fwd=norm(np.array([-24.,544.,165.])-self.center)
            right=norm(np.cross(fwd,[0.,0.,1.]))
            self.R=np.array([right,np.cross(fwd,right),fwd])
            self.f=738.
            self.offset=np.array([320.,240.])

    def project(self, pts, depth=False):
        cam=(np.asarray(pts)-self.center) @ self.R.T
        uv=cam[...,:2]/np.maximum(cam[...,2:3],.0001)
        if not self.novel:
            r2=(uv**2).sum(axis=-1,keepdims=True)
            uv *= 1 + r2*(.0028-.0218*r2)
        pix=uv*self.f+self.offset
        return np.concatenate([pix,cam[...,2:3]],axis=-1) if depth else pix


def estimate(first,mask):
    """Fit 3 planar pose parameters. Door outline, blue panel and side silhouette."""
    cam=Camera()
    y,x=np.nonzero(mask)
    xmin,xmax,ymin,ymax=np.percentile(x,0.35),np.percentile(x,99.65),y.min(),y.max()
    m=((y>ymin+40)&(y<ymax-25))
    near=np.percentile(x[m],.3) if m.any() else xmin
    # Outer pixels of the exposed side, not the far, foreshortened edge
    b,g,r=cv2.split(first.astype(float))
    cm=((b-r>50)&(g-r>26)&(b-g<77)&(b>80)).astype('uint8')
    cs=cv2.findContours(cm,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    blue=max(cs,key=cv2.contourArea).reshape(-1,2) if cs else np.empty((0,2))
    xcol=int(max(6,min(near-22,near*.5)))
    # horizontal wood/background and wood/table transitions on the visible side
    cols=np.arange(max(0,xcol-10),min(int(near)-7,xcol+11))
    cols=cols if len(cols) else np.arange(0,2)
    ii=np.argmax(b[:120,cols]<121,axis=0)
    bot=np.argmax(b[330:,cols]<47,axis=0)+330
    top_y=np.median(ii)-.5
    bot_y=np.median(bot)-.5
    col=cols.mean()
    w=W/2
    points=np.array([[0,-w,H],[0,-w,0],[-90,-w,H],[-90,-w,0],
                     [FACE,SIDE-w,TOP],[FACE,SIDE-w,BOT],[FACE,w-SIDE,TOP],[FACE,w-SIDE,BOT],
                     [FACE,SIDE-w,11],[FACE,w-SIDE,11],[FACE,SIDE-w,114.5],[FACE,w-SIDE,114.5]])
    def residual(q):
        x,y,a=q
        uv=cam.project(points @ rz(a*DEG).T+[x,y,0])
        p1,p2,p3,p4,tl,bl,tr,br,ll,lr,ul,ur=uv
        def along(a,b,x):
            return a[1]+(b[1]-a[1])*(x-a[0])/(b[0]-a[0])
        out=[(along(p1,p3,col)-top_y)/.8,(along(p2,p4,col)-bot_y)/.85,
             (tl[1]-ymin+2)/1.9,(bl[0]-near+.9)/.85,(tr[0]-xmax-.15)/.95,
             (br[1]-ymax-4)/2,(a+1)/18]
        if len(blue)>10:
            pb=blue[(blue[:,1]>240)&(blue[:,1]<310),0]
            if len(pb)>3:
                out.extend([((ll[0]+ul[0])/2+1.2-np.percentile(pb,2))/1.5,
                            ((lr[0]+ur[0])/2-np.percentile(pb,98))/1.5])
            out.append((ll[1]-np.max(blue[:,1])-1.4)/1.7)
        return out
    x,y,a=least_squares(residual,[-149,544,-1],loss='soft_l1',bounds=([-320,360,-40],[-35,725,35])).x
    return np.array([x,y,a*DEG])


def arm(q, offset=(0.,0.,0.), opening=1.119):
    """The encoder calibration includes small fitted scale errors and wrist offsets.
    Returns segment origins and frames, and the two independent finger frames.
    """
    j0,j1,j2,j3,j4,gr=q.T
    theta=(j0-54.7611)*DEG
    F=np.stack([-np.cos(theta),np.sin(theta),theta*0],axis=-1)
    N=np.stack([-np.sin(theta),-np.cos(theta),theta*0],axis=-1)
    Z=np.array([0,0,1])
    def spin(t,u,v):
        return np.cos(t)[:,None]*u+np.sin(t)[:,None]*v
    a=(j1-2.111+2.674*(j1-90)/90)*DEG
    b=(j1-j2-8.956+3.297*(j2-55)/65)*DEG
    c=(j1-j2-j3-1.971+1.016*(j3-85)/50)*DEG
    roll=(j4+4.188-.039*(j4+80)/75)*DEG
    A=spin(a,F,Z); B=spin(b,F,Z)
    U=spin(c,F,Z); V=spin(c,Z,-F)
    J0=np.array([123.805,598.968,99.431])+7.795*F
    J1=J0+137.211*A
    J2=J1+134.703*B
    G=spin(roll,V,-N); S=spin(roll,N,V)
    wrist=J2+30.586*N+54.538*V+13.247*S-6.991*G+np.array(offset)
    pivot=wrist+53.084*U+24.735*G
    fixed=wrist+140.225*U-10.991*G
    angle=opening*DEG*gr
    M=spin(angle,U,G); D=spin(angle,G,-U)
    moving=pivot+87.141*M-23.463*D
    # pad tip centers, axial, closing and transverse axes
    return np.stack([moving,M,D,S,fixed,U,G,S,J0,J1,J2,F,N,A,B,V,wrist,pivot],axis=1)


def motion(record, offset=(3.8,3.25,-1.7), opening=1.09, delay=.055):
    t=np.array(record['t'])
    q=np.c_[record['joints'],record['gripper']]
    if len(q)>1:
        # Common camera/encoder synchronization offset
        sample=CubicSpline(t,q)
        q=sample(np.clip(t-delay,t[0],t[-1]))
    return arm(q,offset,opening)


def frames(state):
    x,y,yaw,tilt,theta=state[:5]
    R=rz(yaw)@ry(tilt)
    t=np.array([x,y,0])
    L=R@ry(theta)
    return (R,t),(L,t+R@PIN-L@PIN)
