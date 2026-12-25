import ctypes as ct
import cv2
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from model import K, R, T, engine, pose, rz, unpack

def kinematics(joints):
    p=np.zeros(3);q=np.eye(3);out=[]
    for angle,d,a,alpha in zip(joints,[89.159,0,0,109.15,94.65,82.3],[0,-425,-392.25,0,0,0],[90,0,0,90,-90,0]):
        q=q@rz(angle); p=p+q@[a,0,d];q=q@Rotation.from_euler('x',alpha,degrees=True).as_matrix()
        out.append(pose(p,q))
    return np.array(out)

def camera(scale=1,novel=False):
    if novel:
        eye=np.array([-790.,-1510.,418.]);focus=np.array([-430.,-260.,235.]);z=focus-eye;z/=np.linalg.norm(z)
        x=np.cross(z,[0,0,1]);x/=np.linalg.norm(x);y=np.cross(z,x)
        a=np.r_[eye,x,y,z,604.,319.5,179.5,0.]
    else:a=np.r_[-T@R,R.ravel(),K]
    a[12]*=scale;a[13:15]=(a[13:15]+.5)*scale-.5
    return a

class Video:
    def __init__(self,s,tree,o,a,d):
        pole,base,self.pegs=s.stand(tree);self.bars=np.vstack([s.handle(),pole,base]);self.scene=s
        self.out=o;self.arms=a; self.par=s.params()
        t=d['t'];q=d['joints']
        if s.blur:q=gaussian_filter1d(q,s.blur,axis=0,mode='nearest')
        if len(t)>1:q=CubicSpline(t,q)(np.clip(t-.1*s.delay,t[0],t[-1]))
        self.joints=np.array([kinematics(j) for j in q])
    def raster(self,j,scale=1,novel=False,mask=False):
        h=360*scale;w=640*scale;cam=camera(scale,novel)
        rgb=np.zeros((h,w,3),np.uint8);ids=np.zeros((h,w),np.uint8);z=np.zeros((h,w),np.float32)
        def p(a):
            assert a.flags.c_contiguous
            return a.ctypes.data_as(ct.c_void_p)
        engine.render(p(cam),w,h,p(rgb),p(ids),p(z),int(not mask),p(self.par),p(self.bars),len(self.bars)-2,p(self.pegs),ct.c_double(self.scene.pegR),p(self.out[j]),p(self.arms[j]),p(self.joints[j]))
        return rgb,ids,z
    def masks(self):
        return np.stack([self.raster(j,mask=True)[1]==1 for j in range(len(self.out))])
