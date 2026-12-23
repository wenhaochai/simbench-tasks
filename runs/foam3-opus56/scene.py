"""Geometry of the scene: camera, robot links, foam box, convex parts shared by physics and rendering.
World frame = base frame of the left arm (metres, z up)."""
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as R

# --- camera: f/100, k1, rotvec (world<-cam), position; fitted on finger tips and box corners of the dev videos
CAM=np.array([3.8305,.0985,3.6052,.0592,-.0305,.4664,-.2933,1.011])
RBASE=np.array([3.18938,0.89791,0.03557,-0.01108])       # right arm base in the left base: yaw, x, y, z
LBASE=np.array([0.00441,-0.00829,0.00545])                                   # small correction of the left base
LYAW=np.array([-0.003754])                                    # small yaw correction of the left base
TIP=dict(z=0.00369)
ZT=-.0077                                           # table height
LAG=.05                                             # the image of time t shows the robot of t-LAG
W,L,H=.3148,.3088,.1157                             # foam box

# --- robot kinematics (WidowX AI, checked against hand/hand_rot in robot.npz)
AX=np.array([[0,0,1],[0,1,0],[0,-1,0],[0,-1,0],[0,0,-1],[1,0,0]],float)
OFF=np.array([[0,0,.05725],[.02,0,.04625],[-.264,0,0],[.245,0,.06],[.06775,0,0],[.04029,0,0]])
HAND=.14472                                         # finger tip point in the last link

class Part:
    """Convex part: verts in the body frame, faces as vertex loops (outward), colour, collision flag."""
    def __init__(s,body,verts,faces,col,hit=False,tag=''):
        s.body,s.v,s.f,s.col,s.hit,s.tag=body,np.asarray(verts,float),faces,np.asarray(col,float),hit,tag
        s.n=[]
        c=s.v.mean(0)
        for i,f in enumerate(s.f):
            n=np.cross(s.v[f[1]]-s.v[f[0]],s.v[f[2]]-s.v[f[0]]);n/=np.linalg.norm(n)+1e-12
            if n@(s.v[f[0]]-c)<0: n=-n
            s.n.append(n)
        s.n=np.array(s.n)
BOXF=[[0,1,3,2],[4,5,7,6],[0,1,5,4],[2,3,7,6],[0,2,6,4],[1,3,7,5]]
def box(body,lo,hi,col,rot=None,at=(0,0,0),**k):
    v=np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])],float)
    if rot is not None: v=R.from_euler('xyz',rot).apply(v)
    return Part(body,v+at,BOXF,col,**k)
def cyl(body,p0,p1,r0,col,r1=None,n=10,**k):
    p0,p1=np.array(p0,float),np.array(p1,float);r1=r0 if r1 is None else r1
    d=(p1-p0)/np.linalg.norm(p1-p0);a=np.cross(d,[1,0,0] if abs(d[0])<.7 else [0,1,0]);a/=np.linalg.norm(a);b=np.cross(d,a)
    t=np.arange(n)*2*np.pi/n+.2;c=np.cos(t)[:,None]*a+np.sin(t)[:,None]*b
    return Part(body,np.vstack([p0+r0*c,p1+r1*c]),[list(range(n)),list(range(n,2*n))]+[[i,(i+1)%n,n+(i+1)%n,n+i] for i in range(n)],col,**k)
def hull(body,v,col,**k):
    v=np.array(v,float);h=ConvexHull(v)
    return Part(body,v,[list(s) for s in h.simplices],col,**k)

def foam_parts():
    """Slab with two side rails (each with a notch), a plateau between two trenches and a front wall with a gap."""
    w,l=W/2,L/2-.002;C=(.93,.98,1.);b='foam';o=[]
    def a(x0,x1,y0,y1,z0,z1): o.append(box(b,(x0,y0,z0),(x1,y1,z1),C,hit=True,tag='foam'))
    a(-w,w,-l,l,0,.022)                                   # floor slab
    a(-.093,.087,-l,l+.003,.022,.072)                     # plateau, reaches the front
    for x0,x1,yn,yf in ((-w,-.124,-.023,.020),(.124,w,-.030,.044)):   # rails and their notches
        a(x0,x1,-l,yn,.022,H);a(x0,x1,yf,l,.022,H);a(x0,x1,yn,yf,.022,.045)
    a(-.124,-.085,-l,-.118,.022,H)                        # front wall, left and right of the gap
    a(.023,.124,-l,-.118,.022,H)
    a(-.124,-.093,-.118,-.075,.022,.050)
    return o
HOLES=[(-.110,-.091,-.067,-.006),(.097,.113,-.063,0.)]    # openings in the floor slab (drawn only)

RP=dict(bx=.0555,by0=.056,by1=.0905,bz=.009,br=.021,gx0=.03,gx1=.068,gy=.036,gz0=-.025,gz1=.045, fr=.032,ft=.0065,fz=.014,
  px0=-.01,py=.028,pz0=-.03,pz1=.03, w4r=.028,w4z0=-.03,w4z1=.07, w3x0=0,w3x1=.055,w3y=.032,w3z0=-.022,w3z1=.05, w3r=.030,w3l=.038,
  ax1=.18,ay=.024,az0=0.,az1=.06, ex0=.165,ex1=.235,ey=.032,ez0=.03,ez1=.09, uy=.022,uz0=-.022,uz1=.03, er=.028,el=.045,sr=.028,sl=.045)
def robot_parts(s,q=None):
    q=RP if q is None else q
    K=(.075,.09,.10);D=(.045,.055,.062);G=(.23,.27,.29);o=[]
    n=lambda i:f'{s}{i}'
    o.append(cyl(n('b'),(0,0,-.005),(0,0,.06),.05,D))
    o.append(box(n('b'),(-.07,-.05,-.012),(.06,.05,.012),D))
    o.append(box(n(0),(-.03,-.05,0),(.055,.05,.075),K))
    o.append(cyl(n(1),(0,-q['sl'],0),(0,q['sl'],0),q['sr'],D))
    o.append(box(n(1),(-.264,-q['uy'],q['uz0']),(0,q['uy'],q['uz1']),K,tag='arm'))
    o.append(cyl(n(1),(-.264,-q['el'],0),(-.264,q['el'],0),q['er'],D))
    o.append(box(n(2),(0,-q['ay'],q['az0']),(q['ax1'],q['ay'],q['az1']),K,tag='arm'))
    o.append(box(n(2),(.03,-q['ay']*.65,q['az1']),(.16,q['ay']*.65,q['az1']+.004),(.24,.28,.30),tag='label'))
    o.append(box(n(2),(q['ex0'],-q['ey'],q['ez0']),(q['ex1'],q['ey'],q['ez1']),K))
    o.append(cyl(n(3),(0,-q['w3l'],0),(0,q['w3l'],0),q['w3r'],D))
    o.append(box(n(3),(q['w3x0'],-q['w3y'],q['w3z0']),(q['w3x1'],q['w3y'],q['w3z1']),G))
    o.append(cyl(n(4),(0,0,q['w4z0']),(0,0,q['w4z1']),q['w4r'],G,n=12))
    o.append(box(n(5),(q['px0'],-q['py'],q['pz0']),(q['gx0']+.005,q['py'],q['pz1']),K))
    o.append(box(n(5),(q['gx0'],-q['gy'],q['gz0']),(q['gx1'],q['gy'],q['gz1']),D,hit=True))
    for y in (-1,1):                                      # closed fingers: tapered, the tips a few mm apart
        a,t,z=q['gx1']-.005,HAND+.002,q['fz']
        o.append(hull(n(6),[(a,y*.004,-z),(a,y*.004,z),(a,y*q['fr'],-z),(a,y*q['fr'],z),(t,y*.003,-TIP['z']),(t,y*.003,TIP['z']),(t,y*q['ft'],-TIP['z']),(t,y*q['ft'],TIP['z'])],K,hit=True,tag='finger'))
        o.append(cyl(n(5),(q['bx'],y*.03,q['bz']),(q['bx'],y*q['by0'],q['bz']),.007,D))
        o.append(cyl(n(5),(q['bx'],y*q['by0'],q['bz']),(q['bx'],y*q['by1'],q['bz']),q['br'],D,n=8,hit=True))
    return o

def rot_base(): return R.from_euler('z',RBASE[0]).as_matrix()
CR=R.from_rotvec(CAM[2:5]).as_matrix()
class Camera:
    def __init__(s,rot,pos,f,k1=0,w=640,h=480,ss=1): s.R,s.p,s.f,s.k1,s.w,s.h,s.ss=rot,np.array(pos,float),f,k1,w,h,ss
    def project(s,X):
        c=(X-s.p)@s.R;z=np.maximum(c[...,2],1e-3);xy=c[...,:2]/z[...,None];r2=np.minimum((xy**2).sum(-1,keepdims=True),1.5)
        return (s.f*xy*(1+s.k1*r2)+[s.w/2,s.h/2])*s.ss,c[...,2]
def real_camera(ss=1): return Camera(CR,CAM[5:8],CAM[0]*100,CAM[1],ss=ss)
