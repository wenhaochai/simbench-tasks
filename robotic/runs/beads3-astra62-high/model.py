from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
FIT = np.load(ROOT / 'calibration.npy')
FOCAL = FIT[:1] * np.array([1., FIT[1]])
PRINCIPAL = FIT[2:4]
MOUNT = FIT[5:].reshape(2,-1)
REFERENCE = np.array([[0.,-1,0],[-.8,0,-.6],[.6,0,-.8]])
NORMAL = np.array([.009,.478,.8783]); NORMAL /= np.linalg.norm(NORMAL)
AX = np.cross([0,1,0],NORMAL); AX /= np.linalg.norm(AX)
AY = np.cross(NORMAL,AX)
BASIS = np.stack([AX,AY,-NORMAL])
DEPTH = .400
CENTER = NORMAL * DEPTH

def table_to_camera(p):
    return p @ BASIS + CENTER

def camera_to_table(p):
    return (p-CENTER) @ BASIS.T

def project(p):
    return p[...,:2] / np.maximum(.001,p[...,2:]) * FOCAL + PRINCIPAL

def unproject(uv,height=0.):
    ray = np.concatenate([(uv-PRINCIPAL)/FOCAL,np.ones((*uv.shape[:-1],1))],axis=-1)
    return camera_to_table(ray*((DEPTH-height)/(ray@NORMAL))[...,None])

def transforms(robot,side):
    name=('left','right')[side]
    t=robot['t']; offset=FIT[4]*.1
    pos=np.interp(t+offset,t,np.arange(len(t)))
    i=pos.astype(int); j=np.minimum(i+1,len(t)-1); a=pos-i
    h=robot['hand_'+name]; r=robot['hand_rot_'+name]
    h=h[i]+(h[j]-h[i])*a[:,None]
    r=r[i]+(r[j]-r[i])*a[:,None,None]
    u,_,v=np.linalg.svd(r)
    u[:,:,-1] *= np.sign(np.linalg.det(u@v))[:,None]
    r=u@v
    mount=Rotation.from_rotvec(MOUNT[side,:3]).as_matrix()@REFERENCE
    return mount@r,h@mount.T+MOUNT[side,3:6]

NOVEL_FOCAL = np.array([165.,171.6])
NOVEL_CENTER = np.array([111.5,114.])

def optics(view):
    return (FOCAL,PRINCIPAL) if view is None else (NOVEL_FOCAL,NOVEL_CENTER)
