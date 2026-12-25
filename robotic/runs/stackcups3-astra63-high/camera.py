import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from physics import params

# Pinhole camera with one radial distortion coefficient
class Camera:
    def __init__(self,novel=False):
        if not novel:
            self.K=np.array([616.654169, 617.289851, 333.884509, 228.958981, 0.06436])
            self.eye=np.array([585.214273, -3.198269, 589.176496])
            self.R=Rotation.from_rotvec([-0.4205397, -0.0123321, 0.0019034]).as_matrix()@np.array([[0,1,0],[1,0,0],[0,0,-1]])
        else:
            self.eye=np.array([1120.,814.,557.])
            forward=np.array([237.,26.,191.])-self.eye
            forward/=np.linalg.norm(forward)
            right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right)
            self.R=np.array([right,np.cross(forward,right),forward])
            self.K=np.array([816.,816.,319.5,239.5,0])
    def project(self,X):
        cam=(X-self.eye)@self.R.T
        d=cam[...,:2]/cam[...,2:]
        return d*(1+self.K[4]*(d*d).sum(-1,keepdims=True))*self.K[:2]+self.K[2:4]
    def backproject(self,p,z):
        d=(p-self.K[2:4])/self.K[:2]
        D=d.copy()
        for j in range(4):D=d/(1+self.K[4]*(D*D).sum(-1,keepdims=True))
        X=np.concatenate([D,np.ones_like(D[...,:1])],axis=-1)@self.R
        return X/X[...,2:]*(z-self.eye[2])+self.eye

camera=Camera()
angles=np.arange(96)*np.pi/48
dirs=np.c_[np.cos(angles),np.sin(angles)]
shape=np.vstack((np.c_[dirs*params['rim'],np.full(96,1.4)],np.c_[dirs*params['top'],np.full(96,params['height'])]))
shape[:,2]+=params['table']

def fit_initial(first,mask):
    # Detect the bright, elliptical upper faces. Compare a central disk to
    # the slightly larger surrounding annulus, suppressing background edges.
    gray=cv2.cvtColor(first,cv2.COLOR_BGR2GRAY).astype(np.float32)
    v,u=np.mgrid[-52:53,-52:53];r=np.hypot(u/34,v/30)
    kernel=(r<.97).astype(np.float32);kernel/=kernel.sum()
    inner=cv2.filter2D(gray,-1,kernel)
    ring=((r>1.02)&(r<1.37)).astype(np.float32);ring/=ring.sum()
    score=inner-.71*cv2.filter2D(gray,-1,ring)+.36*gray
    score*=cv2.GaussianBlur((mask>0).astype('float32'),(51,51),10)
    centers=[]
    for j in range(3):
        p=cv2.minMaxLoc(score)[3];centers.append(p);cv2.circle(score,p,67,-1000,-1)
    xy=camera.backproject(np.array(centers),params['table']+params['height'])[:,:2]
    contours=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
    pts=np.vstack([c[:,0,:] for c in contours if len(c)>15])
    dot=pts@dirs.T
    # Fit the three projected cone envelopes jointly to the visible boundary
    # of their union, assigning points to the nearest outer segment.
    def error(x):
        b=x.reshape(3,2)
        world=shape[None]+np.c_[b,np.zeros(3)][:,None]
        support=(camera.project(world)@dirs.T).max(1)
        d=(dot[:,None]-support).max(-1).min(1)
        separation=np.linalg.norm(b-np.roll(b,1,0),axis=1)
        return np.r_[d+.46,np.minimum(separation-2*params['rim'],0)*12]
    return least_squares(error,xy.ravel(),loss='soft_l1',f_scale=1.5,max_nfev=20).x.reshape(3,2)
