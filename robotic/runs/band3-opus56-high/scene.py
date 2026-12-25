"""Calibrated scene: camera, arm kinematics (public SO-101 model + fitted joint zeros), robot shape, table, pillars.
All constants were fitted on the three dev videos; lengths in metres. World frame = robot base frame."""
import numpy as np

def _q(w,x,y,z):
    n=np.sqrt(w*w+x*x+y*y+z*z);w,x,y,z=w/n,x/n,y/n,z/n
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
def _T(p,q):
    M=np.eye(4);M[:3,:3]=_q(*q);M[:3,3]=p;return M
def rodrigues(r):
    a=np.linalg.norm(r);k=np.asarray(r)/a;K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K
def euler_zyx(z,y,x):  # extrinsic z,y,x order in degrees (same as scipy 'zyx')
    z,y,x=np.radians([z,y,x]);cz,sz,cy,sy,cx,sx=np.cos(z),np.sin(z),np.cos(y),np.sin(y),np.cos(x),np.sin(x)
    Rz=np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]]);Ry=np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]]);Rx=np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
    return Rx@Ry@Rz
LINKS=[_T((0.0388353,0,0.0624),(0,0,-1,0)),_T((-0.0303992,-0.0182778,-0.0542),(.5,-.5,-.5,-.5)),_T((-0.11257,-0.028,0),(.707107,0,0,.707107)),
 _T((-0.1349,0.0052,0),(.707107,0,0,-.707107)),_T((0,-0.0611,0.0181),(0.0172091,-0.0172091,0.706897,0.706897)),_T((0.0202,0.0188,-0.0234),(.707107,.707107,0,0))]

class Calib:
    def __init__(s,p):
        p=np.asarray(p,float);s.p=p
        s.f,s.k1,s.k2,s.cx,s.cy=p[:5];s.Rc=rodrigues(p[5:8]);s.tc=p[8:11];s.dt=p[11]
        s.qoff=p[18:23];s.ga,s.gb=p[23],p[24]
        s.Rb=euler_zyx(*p[25:28]);s.zt,s.yl,s.yr,s.xw,s.yc=p[28:33]
        s.pil=p[40:46].reshape(3,2);s.rs,s.rc,s.plen,s.capt=p[46:50]
        s.cam=-s.Rc.T@s.tc
    def project(s,X):
        """world points -> image x, image y, depth"""
        Y=np.asarray(X)@s.Rc.T+s.tc;z=np.maximum(Y[...,2],1e-6);r=np.hypot(Y[...,0],Y[...,1])/z+1e-12
        th=np.arctan(r);k=s.f*th*(1+s.k1*th**2+s.k2*th**4)/r/z
        return np.stack([s.cx+Y[...,0]*k,s.cy+Y[...,1]*k,Y[...,2]],-1)
    def board(s,X): return np.asarray(X,float)@s.Rb.T   # board coordinates -> world
    def fk(s,joints,grip):
        """world transforms (n,6,4,4) of shoulder, upper arm, lower arm, wrist, gripper, moving jaw"""
        q=np.radians(np.c_[np.asarray(joints)+s.qoff,s.ga+s.gb*np.asarray(grip)]);M=np.tile(np.eye(4),(len(q),1,1));out=[]
        for j in range(6):
            R=np.zeros((len(q),4,4));c,sn=np.cos(q[:,j]),np.sin(q[:,j]);R[:,0,0]=c;R[:,0,1]=-sn;R[:,1,0]=sn;R[:,1,1]=c;R[:,2,2]=R[:,3,3]=1
            M=M@LINKS[j]@R;out.append(M)
        return np.stack(out,1)

def load():
    import os
    return Calib(np.loadtxt(os.path.join(os.path.dirname(os.path.abspath(__file__)),'calib.txt')))
