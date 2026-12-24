"""Calibration, initial state estimation, and kinematic hand model. SI units.
World coordinates are the robot's, with z=0 at table level.
"""
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


def rot(x):
    return Rotation.from_euler('xyz',x).as_matrix()

def unit(x):
    return x / (np.linalg.norm(x,axis=-1,keepdims=True)+1e-15)

class Camera:
    def __init__(self, eye, R, f, c, k=0, width=640, height=480):
        self.eye = np.array(eye)
        self.R = np.array(R)
        self.f = f
        self.c = np.array(c)
        self.k = k
        self.width, self.height = width, height

    def project(self, x, depth=False):
        q = (x-self.eye)@self.R.T
        uv = q[...,:2]/np.maximum(q[...,2:],.00001)
        uv = self.c+self.f*uv*(1+self.k*np.sum(uv*uv,axis=-1,keepdims=True))
        if depth:
            return np.concatenate([uv,q[...,2:]],axis=-1)
        return uv

    def ray(self, uv):
        q = (uv-self.c)/self.f
        a = q
        if self.k:
            for _ in range(5):
                a = q/(1+self.k*np.sum(a*a,axis=-1,keepdims=True))
        return a@self.R[:2]+self.R[2]

    def at(self, uv, z):
        v = self.ray(uv)
        return self.eye+v*((z-self.eye[2])/v[...,2])[...,None]

    @staticmethod
    def look(eye, at, f, width=640, height=480):
        z = unit(np.array(at)-np.array(eye))
        x = unit(np.cross(z,[0,0,1]))
        return Camera(eye,[x,np.cross(z,x),z],f,[width/2,height/2],0,width,height)

TABLE = .97856
CAM = Camera([.32439,.03645,1.44648-TABLE],
             [[-.038,-.99856,-.03798],[-.82906,.05272,-.55667],[.55787,.01033,-.82986]],620.58,[319.16,240],-.070)
RIM = .10845
BALL = .0272
GRIP = .225


def racket_start(image):
    """Find the circular pattern of dark fasteners in the blue hoop.
    Hough vote using all nine landmarks, constrained to the table plane.
    """
    yy,xx = np.mgrid[0:480,0:640]
    u = np.stack([xx,yy],-1)
    g = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype(np.float32)
    b,_,r = cv2.split(image.astype(np.float32))
    score = cv2.GaussianBlur(g,(13,13),3)-cv2.GaussianBlur(g,(5,5),.82)
    score *= np.clip((b-r+3)/29,0,1)*np.clip((cv2.GaussianBlur(b,(15,15),4)-100)/80,0,1)
    peaks = (score>=cv2.dilate(score,np.ones((7,7),'uint8')))&(score>8)&(xx<470)&(yy<397)&(yy>36)
    uv = u[peaks]; strength = np.clip(score[peaks]/25,0,1)
    pts = CAM.at(uv,.027)[:,:2]
    a = np.arange(9)*np.pi*2/9
    seeds = np.arange(-.36,.39,.02)
    dirs = np.stack([np.sin(a-seeds[:,None]),np.cos(a-seeds[:,None])],-1)
    circles = dirs*RIM
    origin = np.array([.52,-.015])
    # search separately for each yaw, then refine via least squares
    best=-1
    for arc in circles:
        ctr=(pts[:,None,:]-arc[None,:,:]-origin)*250
        ix,iy=np.rint(ctr).astype(np.int32).reshape(-1,2).T
        ok=(ix>=0)&(ix<66)&(iy>=0)&(iy<65)
        acc=np.bincount((ix*65+iy)[ok],np.repeat(strength,9)[ok],minlength=66*65).reshape(66,65)
        acc=cv2.GaussianBlur(acc,(5,5),.85)
        p=np.array(np.unravel_index(np.argmax(acc),acc.shape))/250+origin
        d2=np.sum((pts[:,None]-(p+arc))**2,axis=-1)
        val=(np.exp(-d2/.000035)*strength[:,None]).max(0,initial=0).sum()
        if val>best:
            best=val
            guess=p+arc
    # centers weight adjacent pixels, improving subpixel registration
    for _ in range(4):
        uv0=CAM.project(np.c_[guess,np.full(9,.027)])
        du=np.arange(-6,7); dy,dx=np.meshgrid(du,du)
        coords=np.rint(uv0[:,None,None,:]+np.stack([dx,dy],-1)).astype(int)
        x,y=coords.clip([0,0],[639,479]).transpose(3,0,1,2)
        w=np.maximum(score[y,x]-10,0)**3*np.exp(-np.sum((coords-uv0[:,None,None,:])**2,axis=-1)/20)
        mass=w.sum((1,2)); match=mass>1200
        if match.sum()<3: break
        seen=CAM.at(np.sum(w[...,None]*coords,axis=(1,2))/np.maximum(1,mass[:,None]),.027)[:,:2]
        def align(target,valid):
            a1=target[valid]; a0=circles[0][valid];
            U,_,V=np.linalg.svd((a0-a0.mean(0)).T@(a1-a1.mean(0)))
            return a1.mean(0)+(circles[0]-a0.mean(0))@U@V
        guess=align(seen,match)
    p=guess.mean(0); v=guess[0]-p
    yaw=np.arctan2(-v[0],v[1]);
    return np.array([*p,.015,yaw])


def initial(path):
    path=Path(path)
    image=cv2.imread(str(path/'first.png'))
    mask=cv2.imread(str(path/'mask_ball.png'),0)>127
    ctr=np.argwhere(mask).mean(axis=0)[::-1]
    ball=CAM.at(ctr,BALL)
    racket=racket_start(image)
    with np.load(path/'robot.npz') as rec:
        d=dict(rec)
    return d,image,mask,ball,racket


def wrist(data,side,delay,sharpen,fd=0):
    """Interpolate records with a sub-frame time calibration. A small unsharp
    filter accounts for the rather strong low-pass filtering in the log."""
    from scipy.interpolate import CubicSpline
    P=data['hand_'+side]-[0,0,TABLE]
    R=Rotation.from_euler('xyz',data['hand_rot_'+side])
    r0=R.mean()
    a=np.c_[P,(r0.inv()*R).as_rotvec()]
    t=data['t']
    def sample(u,lag):
        return CubicSpline(t,u)(np.clip(t-lag*.1,t[0],t[-1])) if len(t)>1 else u.copy()
    a=sample(a+sharpen*(a-gaussian_filter1d(a,1.6,axis=0)),delay)
    f=sample(data['fingers_'+side],fd)
    return a[:,:3],(r0*Rotation.from_rotvec(a[:,3:])).as_matrix(),np.rad2deg(f)


def transform(x,u,p):
    return x+np.einsum('nij,nj->ni',u,np.broadcast_to(np.array(p),x.shape))


def pads(x,u,sections):
    a=[]
    for l,r in sections:
        a.append(np.c_[transform(x,u,l*.001),np.broadcast_to(.001*r,len(x))])
    return np.stack(a,1)


class Hand:
    def __init__(self,data):
        self.data=data


def points(a,b,c):
    return np.column_stack(np.broadcast_arrays(a,b,c)).astype(float)

def clamp(x): return np.clip(x,0,1)

# Approximate pad model. Axes in left grasp frame: forward, across fingers,
# dorsal. Each finger has a proximal pad, a distal segment and a curled tip.
def left_hand(d,pars=None):
    params=dict(delay=.65,sharp=.85,fd=-.3,gx=24,gy=-10,gz=-42,
                roll=.65,pitch=1.3,yaw=.75,reach=33,lift=16,width=27,spread=62,
                pre=8,depth=0,radius=10,gap=23.7,aft=0,
                shift=39,splay=22,twist=17,slope=22,openlift=25,
                flare=1,offset=7,turn=1.25,close=98,sweep=63,mcpLag=1.4,
                brace=.28,lever=.08,extend=.1,drop=.12,side=.08,tilt=.06,
                openTip=16, handroll=0, palmTilt=0, skew=0, pronation=0, lateral=0,
                thumbSpin=0,thumbSpread=0,thumbLift=0,thumbSlide=0)
    params.update(pars or {}); a=type('settings',(),params)
    p,R,f=wrist(d,'left',a.delay,a.sharp,a.fd)
    n=len(p);h=Hand(d)
    r0=np.array([[.00262,.29973,-.95402],[.53409,.80614,.25473],[.84542,-.51020,-.15797]])
    u=R@r0@rot(np.radians([a.roll,a.pitch,a.yaw]))
    x=p+R@(np.array([a.gx,a.gy,a.gz])*.001)
    # Power grasp: the distal joints curl first, then MCP flexion sweeps
    # the pads inward across the palm. Model them in a moving pad frame.
    prox=f[:,4::2]; dist=f[:,5::2]
    curl=clamp((dist[:,:3].mean(1)-a.pre)/(a.close-a.pre))
    mcp=np.interp(np.arange(n)-a.mcpLag,np.arange(n),prox[:,1:].mean(1))
    bend=clamp((a.sweep-mcp)/42)
    bend=1-(1-bend)**a.turn
    # Opposition and proximal joint articulation cant the contact surfaces
    thumb=np.clip(f[:,0]-80,-27,13)
    tilt=np.clip(prox[:,1:].mean(1)-82,-10,12)
    flex=np.clip(prox[:,0]-52,-11,16)
    twist=np.clip(prox[:,1]-74,-9,11)
    dthumb=(9.55-f[:,3])
    h.x=x;h.u=u;h.f=f;h.curl=curl
    x=x+np.einsum('nij,nj->ni',u,points(a.reach*bend+a.extend*thumb,-a.shift*bend+a.side*thumb+a.lateral*tilt+a.thumbSlide*dthumb,-a.lift*bend-a.drop*tilt)*.001)
    u=u@rot(np.radians(points(-a.splay*bend+a.lever*thumb+a.handroll*flex+a.thumbLift*dthumb,
                              -a.twist*bend+a.tilt*tilt+a.palmTilt*flex+a.pronation*twist+a.thumbSpin*dthumb,
                              -a.slope*bend+a.brace*thumb+a.skew*flex+a.thumbSpread*dthumb)))
    h.padX=x;h.padU=u
    sections=[];h.collect=[]
    for j,t in enumerate(np.linspace(-1,1,4)):
        c=clamp(curl+.0005*(dist[:,j]-dist.mean(1)))
        o=1-c
        s=t*a.width
        X=a.aft;Z=a.depth
        gap=a.gap+a.flare*t*t;radius=a.radius
        # palm side, finger side, lower pad, front of phalanx
        base=points(X-a.offset,s,Z+gap+o*a.openlift)
        back=points(X+gap+o*a.spread*.60,s,Z+o*8+a.offset)
        tip=points(X-a.offset+o*(a.spread*1.18),s,Z-gap-o*a.openTip)
        fold=points(X+gap*.90+o*(a.spread*.85),s,Z-gap*.9-o*5)
        near=points(X-gap-o*a.spread*.76,s,Z-o*2+a.offset)
        extra=points(X+a.offset+o*(a.spread*1.18),s,Z-gap-o*a.openTip)
        top=points(X+a.offset,s,Z+gap+o*a.openlift)
        for q in [base,back,fold,tip,near,extra,top]: sections.append((q,radius))
        h.collect.append((base,back,fold,tip,near))
    h.pads=pads(x,u,sections)
    return h


def right_hand(d,pars=None):
    params=dict(delay=.25,sharp=1.15,fd=.03,gx=74,gy=-39,gz=13,
                roll=-2,pitch=1,yaw=5, width=19, up=0, gap=32,
                spread=42, tip=11, p0=21, p1=56, thumb=0, scoop=3, bend=6, dz=1)
    params.update(pars or {}); a=type('settings',(),params)
    p,R,f=wrist(d,'right',a.delay,a.sharp,a.fd)
    h=Hand(d); x=p+R@(np.array([a.gx,a.gy,a.gz])*.001)
    r0=rot([1.85,.927,2.57]).T
    u=R@r0@rot(np.radians([a.roll,a.pitch,a.yaw]))
    # right hand: thumb in opposition to index and middle fingers
    flex=.42*f[:,4]+.40*f[:,6]+.18*f[:,8]+.22*f[:,9]+.11*(f[:,0]-66)
    c=clamp((flex-a.p0)/(a.p1-a.p0))
    h.x=x;h.u=u;h.f=f;h.curl=c
    s=[];h.collect=[]
    for sign in (1,-1):
        o=1-c
        for j in (-1,0,1):
            y=j*a.width
            X=a.gap+a.spread*o+a.thumb*(sign<0)-j*j*a.bend
            Z=a.up+o*a.scoop
            foot=points(sign*X,y,Z)
            top=points(sign*(X+a.dz),y,Z+18)
            s.extend([(foot,a.tip),(top,a.tip)])
            h.collect.append((foot,top))
    h.pads=pads(x,u,s)
    return h
