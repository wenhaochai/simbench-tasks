import numpy as np
import cv2
from scipy.optimize import least_squares
from drive import rot,apply

# All geometry in mm with the origin at the arm base.
HALF=np.array([74.,48.35,52.])
SIGNS=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])

class Camera:
    def __init__(self,R,p,f,u=320.,v=240.):
        self.R=R
        self.p=p
        self.f=f
        self.c=np.array([u,v])
    def project(self,p):
        q=(p-self.p)@self.R.T
        return q[...,:2]/q[...,2:]*self.f+self.c
    def unproject(self,uv,z):
        ray=np.r_[(uv-self.c)/self.f,1.]@self.R
        return self.p+ray*((z-self.p[2])/ray[2])

def calibration():
    f,u,v,u0,v0,s,tilt,yaw,roll=[457.467014,328.201718,241.526080,327.418376,283.073273,.323870904,19.8137114,.096595854,.901917408]
    R=rot('z',np.deg2rad(roll))@rot('x',np.deg2rad(tilt))@np.array([[0.,1,0],[0,0,-1],[-1,0,0]])@rot('z',np.deg2rad(yaw))
    return Camera(R,-R.T@np.array([u0-u,v0-v,f])/s,f,u,v)

def look(p,target,f):
    z=np.subtract(target,p);z=z/np.linalg.norm(z)
    x=np.cross(z,[0.,0.,1.]);x/=np.linalg.norm(x)
    return Camera(np.array([x,np.cross(z,x),z]),np.array(p,dtype=float),f)

CAM=calibration()

def fit_box(mask,table,first=None):
    # Invert projection of a resting cuboid. Minimize contour distances to
    # the boundary of its convex silhouette, from several initial headings.
    contours,_=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    contour=max(contours,key=cv2.contourArea)[:,0].astype(float)
    v=np.roll(contour,3,axis=0)-np.roll(contour,-3,axis=0)
    normal=v@np.array([[0,-1],[1,0]])
    normal/=np.maximum(1e-6,np.linalg.norm(normal,axis=-1,keepdims=True))
    center=contour.mean(0)
    if ((contour-center)*normal).sum()<0:normal=-normal
    boundary=contour+.45*normal
    z=table+HALF[2]
    def residual(x):
        uv=CAM.project(np.array([x[0],x[1],z])+SIGNS*HALF@rot('z',x[2]).T)
        P=uv[cv2.convexHull(uv.astype('f'),returnPoints=False).ravel()]
        N=(np.roll(P,-1,axis=0)-P)@np.array([[0,-1],[1,0]])
        N/=np.linalg.norm(N,axis=-1,keepdims=True)
        return (boundary@N.T-(N*P).sum(-1)).max(-1)
    pos=CAM.unproject(center,z)
    fits=[least_squares(residual,np.r_[pos[:2],a],loss='soft_l1',f_scale=2.) for a in np.arange(-1.4,1.6,.4)]
    x=min(fits,key=lambda r:r.cost).x
    pos=np.array([x[0],x[1],z])
    R=rot('z',(x[2]+np.pi/2)%np.pi-np.pi/2)
    if first is not None:
        # A silhouette determines the heading only modulo a half-turn.
        # Look for the white label at each candidate position on the lid.
        def label(sign):
            uv=CAM.project(pos+np.array([48*sign,-32*sign,HALF[2]])@R.T)
            patch=cv2.getRectSubPix(first,(11,11),tuple(uv))
            return float(patch[:,:,0].mean())
        if label(-1)>label(1)+12:
            R=R@np.diag([-1.,-1.,1.])
    return pos,R
