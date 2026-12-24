"""Metric scene construction (mm), camera, tool kinematics and dynamics interface."""
from pathlib import Path
from ctypes import CDLL,c_void_p,c_int
from dataclasses import dataclass
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline

HERE=Path(__file__).resolve().parent

def rot(axis,a):
    a=np.asarray(a)
    return Rotation.from_euler(axis,a[...,None]).as_matrix()

class Camera:
    def __init__(self,eye,R,f,c,k=0):
        self.eye=np.array(eye,float);self.R=R;self.f=f;self.c=np.array(c);self.k=k

    def project(self,p):
        a=(np.asarray(p)-self.eye)@self.R.T
        uv=a[...,:2]/a[...,2:]
        return self.c+self.f*uv*(1+self.k*(uv*uv).sum(-1,keepdims=True))

    def on_plane(self,px,z):
        xy=(np.asarray(px)-self.c)/self.f
        a=xy.copy()
        for i in range(4):a=xy/(1+self.k*(a*a).sum(-1,keepdims=True))
        v=np.concatenate([a,np.ones_like(a[...,:1])],axis=-1)@self.R
        return self.eye+v*((z-self.eye[2])/v[...,2:])

    @classmethod
    def recorded(cls):
        a,y,b=np.radians([62.425,-2.816,-2.364]); co=np.cos(a);s=np.sin(a)
        R=rot('z',b)@np.array([[0,1,0],[s,0,-co],[-co,0,-s]])@rot('z',y)
        return cls([671.27,247.07,425.64],R,421.98,[326.13,240.96],.00913)

    @classmethod
    def look_at(cls,eye,target,f=490):
        d=np.asarray(target,float)-eye;d/=np.linalg.norm(d)
        h=np.cross(d,[0,0,1]);h/=np.linalg.norm(h)
        return cls(eye,np.stack([h,np.cross(d,h),d]),f,[320,240])

@dataclass
class Bin:
    x: float
    y: float
    angle: float
    rx: float
    ry: float
    floor: float
    top: float
    flare: float
    corner: float
    thick: float=2.5

    def values(self):return [self.x,self.y,np.cos(self.angle),np.sin(self.angle),self.rx,self.ry,self.floor,self.top,self.flare,self.corner,self.thick]

    def to_world(self,local):
        return np.asarray(local)@rot('z',self.angle).T+[self.x,self.y,0]

    def inside(self,p):
        a=(p-[self.x,self.y,0])@rot('z',self.angle)
        z=a[...,2]
        q=np.abs(a[...,:2])-[self.rx,self.ry]+self.corner-self.flare*((z-self.floor)/(self.top-self.floor))[...,None]
        return (z>self.floor-2)&(z<self.top)&((np.maximum(q,0)**2).sum(-1)<self.corner**2)

# Adjust to the position of the red tub in this particular first frame.
def tray_location(img,cam,top=37.):
    b,g,r=img.astype(float).transpose(2,0,1)
    red=(r>1.9*g)&(r>1.95*b)&(r>60)
    red[:,:220]=False;red[:,395:]=False
    ys=np.where(red[60:180].sum(1)>58)[0]; rear=(ys[0]+59 if len(ys) else 88)
    rows=[]
    for v in range(rear+17,rear+109):
        xs=np.where(red[v])[0]
        if len(xs)>85:rows.append([v,*np.percentile(xs,[1,99])])
    if len(rows)>20:
        v,l,h=np.array(rows).T
        q=cam.on_plane(np.stack([(l+h)/2,v],-1),top)[:,:2]
        m,c=np.polyfit(q[:,0],q[:,1],1)
        a=np.arctan(np.clip(m,-.12,.12))
        x=cam.on_plane([(l[0]+h[0])/2,rear],top)[0]+103
        return x, c+m*x, a
    return 349.,218.,0.

def eef(q):
    # Local +X roughly points forward; Z up at the arm's zero pose.
    return rot('z',q[:,0])@rot('y',q[:,1]-q[:,2]-q[:,3])@rot('z',-q[:,4])@rot('x',q[:,5])

@dataclass
class Material:
    radius: float=3.55
    density: float=.00145
    mu: float=.205
    tool: float=.14
    bin: float=.32
    tray: float=.109
    restitution: float=.31
    floor_restitution: float=.48
    beta: float=.21
    warm: float=.97
    iters: int=8
    steps: int=44
    fill: float=84.
    bottom: float=-41.
    depth: float=56.
    tilt: float=-.8
    thickness: float=2.7
    seed: int=501

class Scene:
    def __init__(self,inp,mat=None,limit=None):
        self.mat=M=mat or Material()
        path=Path(inp)
        self.im=cv2.imread(str(path/'first.png'))
        self.region=cv2.imread(str(path/'region.png'),0)>0
        self.initial=cv2.imread(str(path/'mask_peas.png'),0)>0
        self.cam=Camera.recorded()
        self.table=-46.
        self.box=Bin(334,-52,-.032,119,75,M.bottom,58.,7.,9.)
        tx,ty,angle=tray_location(self.im,self.cam,42.)
        self.tray=Bin(tx-1,ty,angle,95.,61.,-5.,42.,4.,17.)
        # A pointed scoop, open on top. Fitted landmark coordinates in the gripper.
        self.tool=np.array([[151,2,-33],[31,-60,-33],[29,62,-33],[-27,0,-33],[31,1,-33-M.depth]],float)
        self.tool=(self.tool-[30,0,-33])@rot('y',np.radians(-M.tilt)).T+[30,0,-33]
        self.faces=np.array([[4,0,2],[4,2,3],[4,3,1],[4,1,0]])
        with np.load(path/'robot.npz') as inp:
            self.t=inp['t'][:limit]
            self.q=inp['joints'][:limit]
            self.hand=1000.*inp['hand'][:limit]
        nf=len(self.t)
        assert nf>0
        if nf>1:
            samples=np.linspace(self.t[0],self.t[-1],1+(nf-1)*M.steps)
            cs=CubicSpline(self.t,np.column_stack((self.hand,self.q)))
            frames=cs(samples)
            self.dt=(self.t[-1]-self.t[0])/(len(samples)-1)
        else:
            frames=np.column_stack((self.hand,self.q));self.dt=.1/M.steps
        poses=eef(frames[:,3:])
        self.poses=np.concatenate((frames[:,None,:3],poses.transpose(0,2,1)),1)
        self.R=poses[::M.steps]

    def initial_bed(self):
        M=self.mat; box=self.box
        rng=np.random.default_rng(M.seed)
        step=2*M.radius
        # Jittered loose packing with a slight rise toward the near side and
        # a lower strip along the left wall, as seen through the opening.
        nx=int(2*box.rx/step); ny=int(2*box.ry/step)
        nz=int((M.fill+20)/step)+2
        l=np.mgrid[:nx,:ny,:nz].reshape(3,-1).T
        p=(l+.5)*step-[nx*step/2,ny*step/2,0]
        x,y,z=p.T
        h=M.fill+.045*y-9.*np.exp(-((y+66.)/26)**2)+5.*np.exp(-((x-65)/40)**2)
        # The grains settle gravitationally from a slightly expanded bed before t=0.
        p=p[(z<h*1.115+rng.uniform(-3,3,len(z))) & ((abs(x)<110)|(abs(y)<66))]
        p+=rng.uniform(-.15,.15,p.shape)*step
        p[:,2]+=box.floor+2.
        r=rng.uniform(.915,1.085,len(p))*M.radius
        return np.column_stack([box.to_world(p),r])

    def run(self,lib=None):
        M=self.mat
        grains=self.initial_bed()
        self.radius=grains[:,3]
        self.mass=M.density*(4*np.pi/3)*np.mean(self.radius**3)
        params=np.array([self.dt,9810,M.tool,M.bin,M.mu,M.tray,M.restitution,M.floor_restitution,M.thickness,M.beta,M.warm,self.table,0.],np.float32)
        params.view(np.int32)[-1]=M.iters
        bins=np.array([self.box.values(),self.tray.values()],np.float32)
        faces=self.tool[self.faces].astype(np.float32)
        initial=grains.astype(np.float32)
        poses=np.ascontiguousarray(self.poses,dtype=np.float32)
        out=np.empty((len(self.t),len(grains),3),np.float32)
        sim=CDLL(str(lib or (HERE/'grains.so'))).simulate
        sim.argtypes=[c_void_p,c_void_p,c_int,c_void_p,c_int,c_void_p,c_int,c_int,c_int,c_void_p,c_void_p]
        sim.restype=None
        sim(params.ctypes.data,bins.ctypes.data,len(grains),initial.ctypes.data,len(faces),faces.ctypes.data,len(out),M.steps,int(.64/self.dt),poses.ctypes.data,out.ctypes.data)
        self.pos=out
        self.grams=np.array([np.count_nonzero(self.tray.inside(f))*self.mass for f in out])
        return self
