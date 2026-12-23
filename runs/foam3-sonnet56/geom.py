"""Scene geometry: arm kinematics, robot and foam-box shapes, camera. All numbers that were fitted are in params.json."""
import numpy as np
from scipy.spatial.transform import Rotation as R

# WidowX AI chain (link origin, joint axis); reproduces the recorded hand poses to ~1e-5 m
CHAIN=[((0,0,0.05175),(0,0,1)),((0.02,0,0.05175),(0,1,0)),((-0.264,0,0),(0,1,0)),((0.245,0,0.06),(0,1,0)),((0.06775,0,0),(0,0,1)),((0.09251,0,0),(1,0,0))]
SIGN=(1,1,-1,-1,-1,1)

def fk(q):
    """q (N,6) -> list of 6 (origin (N,3), rotation (N,3,3)) in the arm's base frame."""
    N=len(q);p=np.zeros((N,3));M=np.tile(np.eye(3),(N,1,1));out=[]
    for j,((o,a),s) in enumerate(zip(CHAIN,SIGN)):
        p=p+M@np.array(o);M=M@R.from_rotvec(np.outer(q[:,j]*s,a)).as_matrix();out.append((p,M))
    return out

def base_pose(P,side):
    if side=='left': return np.zeros(3),np.eye(3)
    x,y,z,yaw=P['base_right'];return np.array([x,y,z]),R.from_euler('z',yaw).as_matrix()

def arm_poses(P,rob):
    """World pose of every moving robot body in every recorded frame."""
    out={}
    for side in ('left','right'):
        t,B=base_pose(P,side);T=fk(rob['joints_'+side])
        off=np.array(P['hand_off_'+side])
        hp=rob['hand_'+side]+off; hR=rob['hand_rot_'+side]
        for name,(p,M) in (('upper',T[1]),('fore',T[2]),('hand',(hp,hR))):
            out[f'{name}_{side}']=(p@B.T+t, B@M)
    return out

def box(x0,x1,y0,y1,z0,z1): return ((x0+x1)/2,(y0+y1)/2,(z0+z1)/2),(max((x1-x0)/2,.001),max((y1-y0)/2,.001),max((z1-z0)/2,.001)),None

def segment(a,b,r):
    a,b=np.array(a,float),np.array(b,float);d=b-a;n=np.linalg.norm(d);x=d/n
    y=np.cross([0,0,1],x) if abs(x[2])<.9 else np.cross([0,1,0],x);y/=np.linalg.norm(y)
    return tuple((a+b)/2),(n/2,r,r),np.stack([x,y,np.cross(x,y)],1)

def robot_parts(P,gap=0.0):
    """name -> list of (centre, half sizes, rotation or None) in the body frame."""
    g=gap/2;ft=P['finger_t'];fz=P['finger_z'];py=P['pad_y'];px=P['pad_x']
    hand=[]
    for s in (1,-1):
        yy=lambda a,b: (min(s*a,s*b),max(s*a,s*b))
        hand+=[box(-0.035,P['tip_x'],*yy(g,g+ft*.6),-fz*.7,fz*.7),
               box(-0.075,-0.035,*yy(g,g+ft*1.6),-fz,fz),
               box(px-0.018,px+0.018,*yy(py-0.018,py+0.018),-0.022,0.022)]
    hand+=[box(-0.100,-0.058,-py,py,-0.018,0.018),           # carriage rail
           box(-0.165,-0.095,-0.036,0.036,-0.033,0.033),     # wrist motor
           box(-0.140,-0.095,-0.045,0.045,0.038,0.080),      # wrist camera
           segment((-0.24,0,0),(-0.165,0,0),0.028)]
    return {'hand':hand,
            'fore':[segment((0,0,0.01),(0.06,0,0.06),0.030),segment((0.04,0,0.06),(0.245,0,0.06),P['fore_r']),segment((0,-.035,0),(0,.035,0),0.033)],
            'upper':[segment((0,0,0),(-0.264,0,0),0.030)]}

def box_parts(P):
    """Foam insert in its own frame: origin at the centre of the flat underside, u along the long side, w up."""
    L,W,H=P['box'];hb=P['base_h']*H;a=L/2;b=W/2
    s0,s1=0.082,0.099;v0,v1=-0.075,-0.02
    out=[box(-a,-s1,-b,b,0,hb),box(s1,a,-b,b,0,hb),box(-s0,s0,-b,b,0,hb)]
    for u0,u1 in ((-s1,-s0),(s0,s1)): out+=[box(u0,u1,-b,v0,0,hb),box(u0,u1,v1,b,0,hb)]
    out+=[box(-0.082,0.080,-0.075,b,hb,H*P['plat_h'])]
    wi=P['wall_in']
    for u0,u1 in ((-a,-wi),(wi,a)): out+=[box(u0,u1,-b,b-0.012,hb,H*P['wall_h'])]
    out+=[box(-wi,wi,-b,-b+0.024,hb,H*P['lip_h'])]
    return out

CORNERS=np.array([[i,j,k] for i in (-1,1) for j in (-1,1) for k in (-1,1)],float)
FACES=[[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]]

def local_verts(parts):
    return np.array([np.array(c)+(CORNERS*h)@(np.eye(3) if M is None else M).T for c,h,M in parts])

class Camera:
    def __init__(s,f,Rc,tc): s.f,s.R,s.t=f,np.asarray(Rc),np.asarray(tc)
    @classmethod
    def recorded(cls,P): return cls(P['f'],R.from_rotvec(P['cam_rvec']).as_matrix(),P['cam_t'])
    @classmethod
    def look_at(cls,f,eye,target):
        z=np.subtract(target,eye);z=z/np.linalg.norm(z);x=np.cross(z,[0,0,1]);x/=np.linalg.norm(x)
        Rc=np.stack([x,np.cross(z,x),z]);return cls(f,Rc,-Rc@eye)
    def project(s,X):
        c=X@s.R.T+s.t;return s.f*c[...,:2]/c[...,2:]+[320,240],c[...,2]
    def on_plane(s,uv,z):
        d=s.R.T@np.r_[(np.asarray(uv,float)-[320,240])/s.f,1];o=-s.R.T@s.t
        return o+d*(z-o[2])/d[2]
