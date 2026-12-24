"""Kinematics, camera and convex-part geometry of the SO-100 arm (all lengths m, angles rad)."""
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial import ConvexHull

def _q(w,x,y,z): return R.from_quat([x,y,z,w]).as_matrix()
# joint frames of the public SO-100 model: offset, fixed rotation, axis
CHAIN=[((0,-.0452,.0165),_q(1,1,0,0),(0,1,0)),((0,.1025,.0306),_q(1,1,0,0),(1,0,0)),
       ((0,.11257,.028),_q(1,-1,0,0),(1,0,0)),((0,.0052,.1349),_q(1,-1,0,0),(1,0,0)),
       ((0,-.0601,0),_q(1,0,1,0),(0,1,0))]
SIGN=np.array([-1.,-1,1,1,1])
PIVOT=np.array([-.0202,-.0244,0])
# calibration fitted by bundle adjustment on the green finger marks (dev videos)
CAL=np.load(__file__.replace('robot.py','calib.npz'))
_x=CAL['x']; BASE=_x[:6]; CAM=_x[6:15]; PP=_x[15:17]; ROLL0=_x[17]; JA,JB=_x[18],_x[19]; JOFF=np.r_[0,_x[38:41],0]
Rc=R.from_rotvec(CAM[3:6]).as_matrix(); tc=CAM[6:9]
Rb=R.from_euler('zxy',[BASE[0],BASE[4],BASE[5]]).as_matrix(); tb=BASE[1:4]
GAP0=0.0; SAG=CAL['sag']

def frames(joints_deg,grip):
    """world pose (R,t) of: base, 5 links, moving jaw. World: z up, table plane z=0."""
    j=np.radians(joints_deg)*SIGN+JOFF; j[4]+=ROLL0
    # the loaded arm sags with its reach: small extra angle in shoulder and elbow
    P=np.zeros(3); M=np.eye(3)
    for k,(p,r,a) in enumerate(CHAIN): P=P+M@np.array(p); M=M@r@R.from_rotvec(j[k]*np.array(a,float)).as_matrix()
    h=P+M@np.array([0,-.1,0]); w=(np.hypot(h[0],h[1]+.0452)-.2)/.1; j[1]+=SAG[0]*w; j[2]+=SAG[1]*w
    P=tb.copy(); M=Rb.copy(); out=[(M,P)]
    for k,(p,r,a) in enumerate(CHAIN):
        P=P+M@np.array(p); M=M@r@R.from_rotvec(j[k]*np.array(a,float)).as_matrix(); out.append((M,P))
    a=JA*grip+JB+GAP0; c,s=np.cos(a),np.sin(a); J=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
    out.append((M@J,P+M@(PIVOT-J@PIVOT)))
    return out

class Cam:
    """pinhole camera with radial distortion"""
    def __init__(s,Rm=Rc,t=tc,f=CAM[0],k1=CAM[1],k2=CAM[2],c=(320+PP[0],240+PP[1])): s.R,s.t,s.f,s.k1,s.k2,s.c=Rm,t,f,k1,k2,np.array(c); s.C=-Rm.T@t
    def project(s,X):
        Y=X@s.R.T+s.t; z=np.maximum(Y[...,2:],1e-3); u=Y[...,:2]/z; r=np.minimum((u**2).sum(-1,keepdims=True),1.5)
        return u*(1+s.k1*r+s.k2*r*r)*s.f+s.c,Y[...,2]
    def rays(s,p):
        q=(np.asarray(p,float)-s.c)/s.f; u=q.copy()
        for _ in range(15):
            r=(u**2).sum(-1,keepdims=True); u=q/(1+s.k1*r+s.k2*r*r)
        return np.concatenate([u,np.ones(u.shape[:-1]+(1,))],-1)@s.R
    def unproject(s,p,h):
        d=s.rays(p); return s.C+d*((h-s.C[2])/d[...,2])[...,None]

W=(.97,.96,.94); K=(.06,.06,.07); G=(.42,.56,.14); P3=(.96,.96,.98)
def prism(poly,z0,z1): # poly (n,2) in xy ; z0,z1 scalars or per-vertex
    p=np.asarray(poly,float); n=len(p); return np.r_[np.c_[p,np.broadcast_to(z0,n)],np.c_[p,np.broadcast_to(z1,n)]]
def box(a,b): a,b=np.minimum(a,b),np.maximum(a,b); return np.array([[x,y,z] for x in(a[0],b[0]) for y in(a[1],b[1]) for z in(a[2],b[2])],float)
def cyl(c,ax,r,h,n=14):
    t=np.linspace(0,2*np.pi,n,endpoint=False); o=np.zeros((2*n,3)); i=[k for k in range(3) if k!=ax]
    for m,s in enumerate((-h,h)): o[m*n:(m+1)*n,i[0]]=c[i[0]]+r*np.cos(t); o[m*n:(m+1)*n,i[1]]=c[i[1]]+r*np.sin(t); o[m*n:(m+1)*n,ax]=c[ax]+s
    return o
# rotate moving-jaw points given for the closed jaw back to the zero-angle frame
_ac=JA*2.6+JB; _c,_s=np.cos(-_ac),np.sin(-_ac)
def closed(p):
    p=np.asarray(p,float).copy(); q=p-PIVOT; p[:,0]=_c*q[:,0]-_s*q[:,1]+PIVOT[0]; p[:,1]=_s*q[:,0]+_c*q[:,1]+PIVOT[1]; return p
A=_x[20:29].reshape(3,3); B=_x[29:38].reshape(3,3)
XC=.0088  # plane where the closed finger tips meet
TIP=-.1135
_zf=[-.0035,-.0035,-.0085,-.0085,-.0080]; _zb=[.0045,.0045,.0110,.0115,.0110]
FIX_F=prism([(XC+.0002,TIP),(XC+.005,TIP+.001),(.036,-.056),(.034,-.045),(.0180,-.050)],_zf,_zb)
MOV_F=closed(prism([(XC-.0002,TIP),(XC-.005,TIP+.001),(-.026,-.060),(-.026,-.040),(-.0048,-.050)],[z-.001*(z<-.006) for z in _zf],_zb))
def _mark(T): T=T+np.array([0,0,-.0016]); return np.r_[T,T+np.array([0,0,.002])]
PARTS=[ # link index, name, points, colour
 (5,'fix_finger',FIX_F,W),(6,'mov_finger',MOV_F,W),(5,'fix_mark',_mark(A),G),(6,'mov_mark',_mark(B),G),
 (5,'fix_body',prism([(.036,-.056),(.037,-.034),(.033,-.008),(.010,-.008),(.010,-.054)],-.016,.022),W),
 (5,'fix_plate',box((-.036,-.013,-.016),(.033,-.006,.022)),W),
 (5,'jaw_motor',box((.006,-.050,-.008),(-.040,-.013,.022)),K),
 (6,'mov_head',np.r_[cyl((-.0202,-.0270,-.0140),2,.0125,.003),box((-.033,-.047,-.0170),(-.009,-.042,-.0095))],W),
 (6,'mov_neck',box((-.031,-.056,-.0145),(-.007,-.042,.012)),W),
 (4,'wrist_motor',box((-.012,-.062,-.018),(.012,-.012,.018)),K),
 (4,'wrist_shell',box((-.017,-.040,-.021),(.017,.012,.021)),P3),
 (3,'forearm',box((-.016,-.005,-.004),(.016,.022,.120)),P3),
 (3,'elbow',box((-.026,-.012,-.014),(.026,.012,.014)),K),
 (2,'upper',box((-.018,-.012,.0),(.018,.122,.030)),P3),
 (1,'shoulder',box((-.022,.055,-.018),(.022,.115,.040)),P3),
 (0,'pan',box((-.030,-.075,.0),(.030,.02,.065)),P3),
 (0,'base',box((-.04,-.03,.0),(.04,.075,.03)),P3)]
def _faces(v):
    h=ConvexHull(v); o=[]
    for s,e in zip(h.simplices,h.equations):
        a,b,c=v[s]; o.append(s if np.dot(np.cross(b-a,c-a),e[:3])>0 else s[::-1])
    return np.array(o)
FACES=[_faces(p[2]) for p in PARTS]
