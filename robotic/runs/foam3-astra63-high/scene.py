import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares


SIZE=np.array([.318,.305,.118])
CORNERS=np.array(np.meshgrid(*([[-.5,.5]]*3))).reshape(3,-1).T*SIZE

def rotation(axis,a):
    return Rotation.from_euler(axis,np.asarray(a)[...,None] if np.ndim(a) else a).as_matrix()

def mul(m,x):
    return np.einsum('...ij,...j->...i',m,x)

class Camera:
    def __init__(self, novel=False):
        if novel:
            self.pos=np.array([.64,-1.42,.82])
            z=np.array([0,0,.17])-self.pos
            z/=np.linalg.norm(z)
            x=np.cross(z,[0,0,1]); x/=np.linalg.norm(x)
            self.R=np.array([x,np.cross(z,x),z])
            self.f,self.center,self.k=742.,np.array([320,240]),0.
        else:
            self.R=rotation('z',-.01754)@rotation('x',np.pi/2+1.12187)@rotation('z',-.00046)
            self.pos=np.array([0,.19189,0])-self.R[2]*1.23346
            self.f,self.center,self.k=428.99151,np.array([322.52881,238.13175]),.01181
    def project(self,x):
        v=mul(self.R,x-self.pos)
        uv=v[...,:2]/v[...,2:]
        return self.f*uv*(1+self.k*np.sum(uv*uv,axis=-1,keepdims=True))+self.center
    def plane(self,uv,z):
        ray=(np.array(uv)-self.center)/self.f
        ray/=1+self.k*np.sum(ray*ray,axis=-1,keepdims=True)
        ray=ray@self.R[:2]+self.R[2]
        return self.pos+ray*((z-self.pos[2])/ray[...,2:])

CAM=Camera()

def initial(mask):
    # Match support lines of the visible silhouette. An occluded corner
    # can make support smaller than predicted, so robustify that residual.
    # Ignore isolated pixel specks, which otherwise affect many support lines.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    area = stats[:, cv2.CC_STAT_AREA].copy()
    area[0] = 0
    keep = area >= max(1, .003 * area.max())
    hull = cv2.convexHull(cv2.findNonZero(keep[labels].astype(np.uint8)))[:, 0]
    phi=np.arange(180)*np.pi/90
    normals=np.stack([np.cos(phi),np.sin(phi)])
    target=(hull@normals).max(0)
    c0=CAM.plane((target[:90:45]-target[90::45])*.5,.08)[:2]
    def residual(q):
        x,y,yaw=q
        preds=CAM.project(CORNERS@rotation('z',yaw).T+[x,y,SIZE[2]/2])
        e=(preds@normals).max(0)-target
        return np.where(e>0,.66,1)*e
    fits=[]
    for a in np.linspace(-.85,.85,7):
        q=np.r_[c0,a]
        for sc in [5.,1.3]:
            sol=least_squares(residual,q,loss='cauchy',f_scale=sc,max_nfev=45)
            q=sol.x
        fits.append((sol.cost+4*q[2]**2,q))
    return min(fits,key=lambda a:a[0])[1]

# Product of joint rotations and link translations in the two base frames.
def kinematics(j,base,yaw):
    a,b,c,d,e,f=j.T
    m=rotation('z',a+yaw)
    shoulder=base+mul(m,[.020,0,.1035])
    upper=m@rotation('y',b)
    elbow=shoulder+mul(upper,[-.264,0,0])
    fore=m@rotation('y',b-c)
    wrist=elbow+mul(fore,[.245,0,.060])
    pitch=m@rotation('y',b-c-d)
    pivot=wrist+mul(pitch,[.06775,0,0])
    palm=pitch@rotation('z',-e)@rotation('x',f)
    tip=pivot+mul(palm,[.185012,0,0])
    return shoulder,elbow,wrist,pivot,tip,m,upper,fore,pitch,palm
