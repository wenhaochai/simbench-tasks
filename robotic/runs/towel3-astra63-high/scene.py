"""Camera geometry, initial sheet, and kinematics in millimetres."""
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d


def rot(axis,*args):
    return Rotation.from_euler(axis,np.stack(args,-1)).as_matrix()

class Camera:
    def __init__(self,f,cx,cy,pos,R):
        self.pos=np.array(pos)
        self.R=R
        self.f=f
        self.c=np.array([cx,cy])
    def project(self,points):
        p=(points-self.pos)@self.R
        return p[...,:2]*self.f/p[...,2:]+self.c
    def plane(self,uv,z):
        d=(uv-self.c)/self.f@self.R[:,:2].T + self.R[:,2]
        return d*((z-self.pos[2])/d[...,2:])+self.pos

camera=Camera(406.,337.,233.,[-5.,-4.,514.],rot('ZXZ',-.010,.583-np.pi,-.012))


def initial(mask,cam,spacing,height):
    # Rectangular material coordinates. Fit each of four smooth edge curves in
    # table space, extending the residuals into the interior of the mesh.
    c=max(cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=cv2.contourArea)
    p=cam.plane(c[:,0],height)[:,:2]
    rect=cv2.minAreaRect(p.astype('f'))
    axis=np.deg2rad(rect[-1]); axis=(axis+np.pi*.25)%(np.pi*.5)-np.pi*.25
    mat=rot('Z',axis)[:2,:2]
    xy=(p-rect[0])@mat
    h=np.ptp(xy,axis=0)
    # Locate the corners using support directions and trace the actual outline
    corners=np.argmax(xy@np.array([[-1,-1],[1,-1],[1,1],[-1,1]]).T,axis=0)
    nx,ny=np.maximum(5,np.rint(h/spacing).astype(int))+1
    def edge(i,j,n):
        k=(corners[j]-corners[i])%len(xy)
        line=xy[(np.arange(k+1)+corners[i])%len(xy)]
        diff=line[-1]-line[0]
        t=(line-line[0])@diff/max(1.,diff@diff)
        t=.84*t+.16*np.linspace(0,1,len(t))
        order=t.argsort()
        samples=np.linspace(0,1,n)
        return np.stack([np.interp(samples,t[order],gaussian_filter1d(a,1.35)[order]) for a in line.T],-1)
    near=edge(0,1,nx);right=edge(1,2,ny);far=edge(2,3,nx)[::-1];left=edge(3,0,ny)[::-1]
    for i,side in enumerate([left,right]):
        j=-i
        near[j]=side[0]=(near[j]+side[0])*.5
        far[j]=side[-1]=(far[j]+side[-1])*.5
    u=np.linspace(0,1,nx)[:,None];v=np.linspace(0,1,ny)[:,None,None]
    grid=near*(1-v)+far*v
    grid+=(left[:,None]-grid[:,:1])*(1-u)+(right[:,None]-grid[:,-1:])*u
    return np.dstack([grid@mat.T+rect[0],np.full((ny,nx),height)])


def arm(d,h,delay=.29):
    # Use the hand measurement for translation, the joint chain for rotation.
    # A constant calibration delay is expressed in 10 Hz camera frames.
    side=['left','right'][h]
    t=np.arange(len(d['t']))
    def read(k):
        raw=d[k+'_'+side];return (1-delay)*raw+delay*raw[np.maximum(t-1,0)]
    a,b,c,u,v,w=read('joints').T
    yaw=np.pi/2+[.014,.026][h]
    base=np.array([-284,1.2,0] if not h else [284,-1.2,0])
    a=a+yaw
    R1=rot('Z',a);R2=rot('ZY',a,b);R3=rot('ZY',a,b-c)
    R4=rot('ZY',a,b-c-u);R5=rot('ZYZ',a,b-c-u,-v);R6=R5@rot('X',w)
    j2=base+R1@[20,0,104];j3=j2+R2@[-264,0,0];j4=j3+R3@[245,0,60];j5=j4+R4@[74,0,0]
    tool=base+read('hand')@rot('Z',yaw).T*1000
    return (base+0*j2,j2,j3,j4,j5,tool),(R1,R2,R3,R4,R5,R6),read('gripper')


def fingers(arms,tip,width,thick,pad,tilt,offset,stop):
    # Output is packed as centre, three local axes, and half extents.
    boxes=[]
    for points,Rs,grip in arms:
        R=Rs[-1]@rot('Y',tilt)
        gap=width*(1-grip)
        for s in [-1,1]:
            center=points[-1]+Rs[-1]@[-tip,0,offset]-R[:,:,0]*22+R[:,:,1]*s*(gap[:,None]+thick/2)
            extent=np.tile([22,thick/2,pad],(len(R),1))
            # Compliant mounts deflect at the hard table stop
            reach=(np.abs(R[:,2,:])*(extent-3.5)).sum(1)+3.5
            center[:,2]=np.maximum(center[:,2],reach+stop)
            boxes.append(np.stack([center,*R.transpose(2,0,1),extent],1))
    return np.stack(boxes,1)
