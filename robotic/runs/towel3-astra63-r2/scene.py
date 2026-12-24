"""Scene calibration, YAM kinematics, and fitting the rest mesh. Lengths in mm."""
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d


def rot(axis, angle):
    return Rotation.from_euler(axis, np.asarray(angle)[...,None]).as_matrix()


class Camera:
    def __init__(self, novel=False):
        if not novel:
            self.f=403.35
            self.principal=np.array([332.7,242.53])
            self.k=.0408
            self.R=rot('z',.03873)@rot('x',np.pi-.55814)@rot('z',.00789)
            self.eye=np.array([-11.72,322.90,0.])-621.15*self.R[2]
        else:
            self.f=611.
            self.principal=np.array([320.,224.])
            self.k=0.
            self.eye=np.array([497.,1200.,602.])
            z=np.array([-20.,412.,96.])-self.eye
            z/=np.linalg.norm(z)
            x=np.cross(z,[0,0,1]); x/=np.linalg.norm(x)
            self.R=np.stack([x,np.cross(z,x),z])

    def project(self, xyz, depth=False):
        a=(xyz-self.eye)@self.R.T
        u=a[...,:2]/np.maximum(a[...,2:],1.)
        uv=self.principal+self.f*u*(1+self.k*(u*u).sum(-1,keepdims=True))
        return np.concatenate((uv,a[...,2:]),axis=-1) if depth else uv

    def at_height(self, uv, z=0.):
        w=u=(uv-self.principal)/self.f
        for _ in range(5):
            w=u/(1+self.k*(w*w).sum(-1,keepdims=True))
        ray=np.concatenate([w,np.ones_like(w[...,:1])],-1)@self.R
        return self.eye+ray*((z-self.eye[2])/ray[...,2:])


def rest_mesh(mask, cam, nx, ny, z):
    # Corners of the towel on the plane, then follow the four marginal curves.
    c=max(cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:,0,:]
    p=cam.at_height(c,z)[:,:2]
    # PCA in the table plane gives an approximate grain direction. Refine on long edges.
    a=np.linalg.eigh(np.cov(p.T))[1][:,1]; a*=1 if a[0]>0 else -1
    for _ in range(2):
        r=np.array([a,[-a[1],a[0]]])
        q=p@r.T; x,y=q.T
        x0,y0=np.percentile(q,3,axis=0); x1,y1=np.percentile(q,97,axis=0)
        mid=(x>x0+.12*(x1-x0)) & (x<x1-.12*(x1-x0))
        b=np.median([np.polyfit(x[k],y[k],1)[0] for k in (mid&(y<y0+25),mid&(y>y1-25)) if k.sum()>3])
        a=np.array([1,b])@r; a/=np.linalg.norm(a)
    # Find corner indices and sample smoothed boundary lengths. Coons patch in between.
    q=p@r.T
    ids=[np.argmax(q@[sx,sy]) for sx,sy in ((-1,-1),(1,-1),(1,1),(-1,1))]
    def side(l,h,n):
        a,b=ids[l],ids[h]; d=(b-a)%len(c)
        ids_=(a+np.arange(d+1))%len(c) if d<len(c)/2 else (a-np.arange(len(c)-d+1))%len(c)
        s=p[ids_]; u=np.linspace(0.,1.,n); v=(s-s[0])@(s[-1]-s[0]); v/=max(v[-1],1.)
        v=np.maximum.accumulate(v)
        d=np.column_stack([np.interp(u,v,y) for y in s.T]); w=gaussian_filter1d(d,.72,axis=0,mode='nearest');w[[0,-1]]=s[[0,-1]]
        return w
    b,t=side(0,1,nx),side(3,2,nx)
    l,r=side(0,3,ny),side(1,2,ny)
    u,v=np.linspace(0,1,nx)[None,:,None],np.linspace(0,1,ny)[:,None,None]
    blend=(1-u)*l[:,None]+u*r[:,None]
    xy=blend+(1-v)*(b-blend[0])+v*(t-blend[-1])
    return np.dstack([xy,np.full((ny,nx),z)])


def frames(record,side,delay=.30):
    # Approximate measured lag of video relative to encoders, in frames.
    name=('left','right')[side]
    q=record['joints_'+name];g=record['gripper_'+name];x=record['hand_'+name]*1000
    vals=np.column_stack([q,g,x]); vals=vals*(1-delay)+np.vstack([vals[0],vals[:-1]])*delay
    q=vals[:,:6]; g=vals[:,6]; x=vals[:,7:]
    base=np.array([(2*side-1)*285.42,0,0])
    world=rot('z',np.pi/2+(.050,.03358)[side])
    A=world@rot('z',q[:,0]); B=A@rot('y',q[:,1]); C=A@rot('y',q[:,1]-q[:,2]); D=A@rot('y',q[:,1]-q[:,2]-q[:,3]); E=D@rot('z',-q[:,4]); F=E@rot('x',q[:,5]);
    hand=x@world.T+base
    shoulder=base+A@[20.,0,104.]
    elbow=shoulder-B[:,:,0]*264
    pitch=elbow+C@[245.,0,60.]
    yaw=pitch+D[:,:,0]*74.
    return base,shoulder,elbow,pitch,yaw,hand,A,B,C,D,E,F,g


def pads(arms, opening=50., forward=6., width=47., thick=17., zleft=10., zright=-1., xleft=14., xright=-5., floor=.25, height=24.):
    # Model the soft tips as self-levelling shoes on the last part of the jaws.
    # F[:, :, 1] is the direction of travel along the parallel rails.
    ans=[]
    for k,arm in enumerate(arms):
        F=arm[-2]; hand=arm[5]+np.array([(xleft,xright)[k],0,(zleft,zright)[k]])
        across=F[:,:,1]; along=across.copy(); along[:,2]=0
        along/=np.maximum(1.e-8,np.linalg.norm(along,axis=1,keepdims=True))
        vertical=np.tile([0.,0.,1.],(len(hand),1)); lateral=np.cross(along,vertical)
        for s in (-1,1):
            h=np.tile([width/2,thick/2,height/2],(len(hand),1))
            tip=hand+forward*F[:,:,0]+s*opening*(1-np.clip(arm[-1][:,None],0.,1.))*across
            # Saturate downward travel at the table (pad and arm deflection).
            tip[:,2]=np.maximum(tip[:,2],floor)
            center=tip+s*thick/2*along+height/2*vertical
            ans.append(np.c_[center,lateral,along,vertical,h])
    return np.stack(ans,axis=1)
