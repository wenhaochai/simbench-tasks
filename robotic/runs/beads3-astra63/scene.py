"""Camera calibration and tool geometry. Lengths in millimetres."""
import numpy as np
from scipy.spatial.transform import Rotation

# Pitch from top down, fx, distance to (0,235,0), pixel aspect, roll, principal point.
PITCH, FX, D, ASPECT, ROLL, CX, CY = .5270,140.622,464.753,1.3386,-.0300,114.116,109.310
BASE = ((299.047,-6.427,-.0226),(-289.094,7.425,-.0220))
# Location of the free bristles and tangent of the wide edge, in each hand frame
MOUNT = ((20.63,-1.60,282.85,.2163,.0636,2.18,1.41),
         (6.52,3.83,288.84,.0618,.0065,3.32,-3.49))
FLOOR = -6.17
FRAME = np.array([[75.,43.],[146.2,41.],[157.9,133.3],[62.2,135.6]])

def unit(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1.e-12)

class Camera:
    def __init__(self,side=False,size=(224,224)):
        self.side=side
        self.size=size
        if not side:
            c,s=np.cos(PITCH),np.sin(PITCH)
            self.loc=np.array([0.,235.-s*D,c*D])
            self.axes=Rotation.from_rotvec([0.,0.,ROLL]).as_matrix() @ np.array([[1.,0.,0.],[0.,-c,-s],[0.,s,-c]])
            self.f=np.array([FX,FX*ASPECT])*np.array(size)/224
            self.center=(np.array([CX,CY])+.5)*np.array(size)/224-.5
        else:
            self.loc=np.array([-287.,1040.,812.]);target=np.array([-10.,207.,149.]);z=unit(target-self.loc)
            x=unit(np.cross(z,[0,0,1.]));self.axes=np.stack([x,np.cross(z,x),z])
            self.f=np.array([1.,1.])*size[0]*.94
            self.center=(np.array(size)-1)*.5
        self.shift=-self.loc@self.axes.T

    def project(self, pts, depth=False):
        p=pts@self.axes.T+self.shift
        xy=p[...,:2]*(self.f/np.maximum(p[...,2:3],1.))+self.center
        if depth: return xy,p[...,2]
        return xy

    def plane(self, xy, z):
        d=(xy-self.center)/self.f
        v=d@self.axes[:2]+self.axes[2]
        return self.loc+v*((z-self.loc[2])/v[...,2:])

CAM=Camera()

class Motion:
    def __init__(self, data):
        self.times=data['t'].astype(float);self.n=len(self.times)
        self.arms=[]
        # common camera timestamp offset estimated from the moving silhouettes
        q=np.interp(self.times-.115,self.times,np.arange(self.n));i=q.astype(int);j=np.minimum(i+1,self.n-1)
        def at(x):
            t=(q-i).reshape((-1,)+(1,)*(x.ndim-1))
            return x[i]*(1-t)+x[j]*t
        for side,name in enumerate(('right','left')):
            offset=BASE[side];base=Rotation.from_rotvec([0,0,np.pi/2+offset[2]]).as_matrix()
            p=1000*at(data['hand_'+name])@base.T+[*offset[:2],0.]
            r=base@at(data['hand_rot_'+name]);r=Rotation.from_matrix(r).as_matrix()
            self.arms.append(Arm(side,p,r,at(data['joints_'+name]),base))

class Arm:
    def __init__(self,side,p,r,joints,base):
        self.side,self.p,self.r,self.joints,self.base=side,p,r,joints,base
        tx,ty,tz,theta,phi,nx,ny=MOUNT[side];self.length=tz
        self.tip=np.array([tx,ty,tz]);self.neck=np.array([nx,ny,155.5])
        self.wide=Rotation.from_euler('zy',[phi,theta]).as_matrix()[:,0]
        self.thin=unit(np.cross(self.tip-self.neck,self.wide))
        self.loaded_edge=None

    def world(self,pts):
        return self.p[:,None,:]+np.asarray(pts)@self.r.transpose(0,2,1)

    def sections(self,z,w,d):
        z=np.array(z);w=np.array(w);d=np.array(d)
        center=self.neck+(self.tip-self.neck)*((z-155.5)/(self.length-155.5))[:,None]
        pts=center[:,None,:]+np.array([-1,-1,1,1])[None,:,None]*w[:,None,None]*self.wide/2+np.array([1,-1,-1,1])[None,:,None]*d[:,None,None]*self.thin/2
        return self.world(pts.reshape(-1,3)).reshape(len(self.p),len(z),4,3)

    def blade(self, cfg):
        # Line of elastic fibre bundles. The z component stores the free
        # extension (used to compute preload in the contact model).
        width,bend,offset,tilt,ext,shift=cfg[:6]
        yaw,arc=cfg[6:] if len(cfg)>6 else (0.,0.)
        v=self.wide.copy()+yaw*self.thin;v[2]-=tilt;v=unit(v)
        tip=self.tip+self.wide*shift+self.thin*offset
        ends=self.world(tip+np.array([[-1.],[1.]])*v*width*.5)
        ends[:,:,2]-=FLOOR+ext
        # Buckling of the tips on contact with the table, in the direction
        # of the lean of the brush. A smooth square-root response.
        sag=np.sqrt(np.maximum(0.,-ends[:,:,2])*20.+4.)-2.
        ends[:,:,:2]+=bend*sag[:,:,None]*(self.r[:,:2,1][:,None,:]*(-1 if self.side else 1))
        ends[:,:,:2]+=arc*sag[:,:,None]*self.r[:,:2,0][:,None,:]
        return ends

    def brush(self):
        S=self.sections([155.5,174.,192.,203.,211.,213.,232.,self.length],
                        [21,24,36,60,86,95,95,107],[15,14,13,13,11,11,11,18.55])
        tips=S[:,-1];bend=np.sqrt(np.maximum(FLOOR-tips[:,:,2],0.)*20.)
        tips[:,:,2]=np.maximum(tips[:,:,2],FLOOR)
        # The contact strip follows the stiffer inside fibres. The loose
        # outer fibres have a longer free length and trail behind the core.
        tips[:,:,:2]+=.79*bend[:,:,None]*(self.r[:,:2,1][:,None,:]*(-1 if self.side else 1))
        if self.loaded_edge is not None:
            edge,radius=self.loaded_edge
            weight=np.clip((14.-edge[:,:,2])/12.,0,1)
            lateral=unit(edge[:,1,:2]-edge[:,0,:2])
            normal=np.stack([-lateral[:,1],lateral[:,0]],axis=1)*(1-2*self.side)
            # Splay the leading face out to the compressed bristles.
            for k,(front,back) in enumerate(((1,0),(2,3)) if not self.side else ((0,1),(3,2))):
                a=weight[:,k,None]
                fore=edge[:,k,:2]+radius*normal
                tips[:,front,:2]+=a*(fore-tips[:,front,:2])
                tips[:,front,2]+=a[:,0]*(FLOOR+np.maximum(edge[:,k,2],0)-tips[:,front,2])
                tips[:,back,:2]+=.22*a*(edge[:,k,:2]-radius*normal-tips[:,back,:2])
        return S
