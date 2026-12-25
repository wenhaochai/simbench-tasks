"""Scene: arm kinematics, camera, and the shapes of scoop, box, tray (metres, arm base frame)."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
AX=np.array([[0,0,1],[0,1,0],[0,-1,0],[0,-1,0],[0,0,-1],[1,0,0]],float)
JC=np.array([[0,0,0],[.02,0,.104],[-.244,0,.104],[.001,0,.164],[.075,0,.164],[.245,0,.164]])
HAND0=np.array([.245,0,.164])
LAG=-.0229           # s, camera frame time minus robot sample time
FINGER=np.array([0,-.0475,0])   # the scoop sits on one finger: its slide (hand frame) per unit of gripper
def links(q):
    """rotation and translation of the six links (zero pose = identity) for joints q (n,6)"""
    q=np.atleast_2d(q);n=len(q);M=np.tile(np.eye(3),(n,1,1));t=np.zeros((n,3));O=[]
    for i in range(6):
        Ri=Rot.from_rotvec(AX[i]*q[:,i:i+1]).as_matrix()
        t=t+np.einsum('nij,nj->ni',M,JC[i]-Ri@JC[i]);M=M@Ri;O.append((M,t))
    return O
def hand(q,grip=None):
    M,t=links(q)[-1];p=np.einsum('nij,j->ni',M,HAND0)+t
    if grip is not None:p=p+np.einsum('nij,j->ni',M,FINGER)*np.asarray(grip)[:,None]
    return M,p
# ---- camera (pinhole)
F_=382.4;W_,H_=640,480
RC=np.array([[.0031,1.,.0019],[.8985,-.002,-.439],[-.439,.0031,-.8985]]);RC=Rot.from_matrix(RC).as_matrix()
EYE=np.array([.6459,.2281,.4011]);TC=-RC@EYE
def project(P,Rc=RC,tc=TC,f=F_):
    c=P@Rc.T+tc;return np.stack([f*c[...,0]/c[...,2]+W_/2,f*c[...,1]/c[...,2]+H_/2],-1),c[...,2]
LIGHT=np.array([.010,.407,1.685])   # lamp position
TABLE=-.0366
# ---- scoop, hand frame: kite shaped rim, one lowest point A
_x=[.029,.0635,-.0334,.0304,-.0968,.150,.0052,-.0305];Y0=.0011
SC=dict(Q=(_x[0],Y0-_x[1],_x[2]),P=(_x[0],Y0+_x[1],_x[2]),A=(_x[3],Y0,_x[4]),L=(_x[5],Y0-_x[6],_x[7]),R=(_x[5],Y0+_x[6],_x[7]),
        B=(-.020,Y0-.010,-.0340),C=(-.020,Y0+.010,-.0340))
SCOOP_FACES=[ 'QAL','ALR','PRA','QBA','BCA','CPA']
SCOOP_T=.002
def scoop_polys(): return [np.array([SC[c] for c in f]) for f in SCOOP_FACES]
# ---- open boxes: local frame centre, yaw; half sizes at the rim, inset of the floor
TRAY=dict(a=0.1035,b=0.0689,zr=0.0410,zb=-0.0062,ta=0.0080,tb=0.0080,r=.020,rb=.014)
BOX=dict(a=.1220,b=.0830,zr=.073,zb=-.0364,ta=.0122,tb=.0118,r=.010,rb=.008)
BOX_POSE=(.3462,-.0441,-.0391)
def ring(a,b,r,k=5):
    P=[]
    for sx,sy,a0 in [(1,1,0),(-1,1,90),(-1,-1,180),(1,-1,270)]:
        for t in np.deg2rad(np.linspace(a0,a0+90,k)):P.append((sx*(a-r)+r*np.cos(t),sy*(b-r)+r*np.sin(t)))
    return np.array(P)
def place(P,pose):
    c,s=np.cos(pose[2]),np.sin(pose[2]);return np.stack([pose[0]+c*P[:,0]-s*P[:,1],pose[1]+s*P[:,0]+c*P[:,1],P[:,2]],-1)
def container(B,pose,k=5,wall=.0015):
    """rim ring, floor ring (inner faces) and wall polygons in the base frame"""
    top=ring(B['a']-wall,B['b']-wall,B['r'],k);bot=ring(B['a']-B['ta']-wall,B['b']-B['tb']-wall,B['rb'],k)
    T=place(np.c_[top,np.full(len(top),B['zr'])],pose);Bt=place(np.c_[bot,np.full(len(bot),B['zb'])],pose)
    W=[np.array([T[i],T[(i+1)%len(T)],Bt[(i+1)%len(T)],Bt[i]]) for i in range(len(T))]
    return T,Bt,W+[Bt]
def shell(B,pose,k=5,rim=.0015):
    """inner and outer surface, for drawing"""
    top=lambda i:place(np.c_[ring(B['a']-i,B['b']-i,B['r'],k),np.full(4*k,B['zr'])],pose);T,Ti=top(0),top(rim);n=4*k
    return container(B,pose,k)[2]+container(B,pose,k,wall=0.)[2]+[np.array([T[i],T[(i+1)%n],Ti[(i+1)%n],Ti[i]]) for i in range(n)]
def local(P,pose):
    c,s=np.cos(pose[2]),np.sin(pose[2]);d=P[...,:2]-np.array(pose[:2]);return np.stack([c*d[...,0]+s*d[...,1],-s*d[...,0]+c*d[...,1]],-1)
