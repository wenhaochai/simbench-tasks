"""Geometry of the scene, fitted on the example videos. Units: metres, base frame of the arm."""
import os,ctypes,subprocess,tempfile
import numpy as np, cv2
HERE=os.path.dirname(os.path.abspath(__file__))
# camera: position, rotation vector (world->camera), focal length, radial term
CAM=np.array([0.67409, 0.22372, 0.42371, 1.96368, 1.93767, -0.45143, 412.50853, -0.02149])
# scoop corners in the hand frame: back, left, right, bottom, tip left, tip right (thin sheet, 5 triangles)
SCOOP=np.array([[-0.0226, 0.007, -0.0337], [0.0315, -0.063, -0.0327], [0.0324, 0.066, -0.0348], [0.0367, 0.0049, -0.0992], [0.153, -0.0005, -0.0323], [0.15, 0.012, -0.0325]])
SCOOP_TRI=np.array([[0,1,3],[0,3,2],[4,3,1],[5,2,3],[4,5,3]],np.int32)
CXY=(320.4,239.5)
LIGHT=np.array([-0.541, 0.925, 5.077]); BOARD=-0.0555
# open containers: cx,cy,cos,sin, half sizes at floor, half sizes at rim, corner radius, z floor, z rim, wall
def _box(cx,cy,yaw,h0,h1,r,z0,z1,th): return [cx,cy,np.cos(yaw),np.sin(yaw),*h0,*h1,r,z0,z1,th]
_y=-0.0575
BIN =_box(0.2177+0.1273*np.cos(_y)+0.086*np.sin(_y),0.0469+0.1273*np.sin(_y)-0.086*np.cos(_y),_y,(0.1175,0.0800),(0.1255,0.0845),0.012,-0.0515,0.060,0.002)
TRAY=_box(0.3538,0.2255,-0.017,(0.0985,0.0635),(0.1040,0.0660),0.020,-0.017,0.034,0.002)
def Rx(a):
    c,s=np.cos(a),np.sin(a);return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def Ry(a):
    c,s=np.cos(a),np.sin(a);return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def Rz(a):
    c,s=np.cos(a),np.sin(a);return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def chain(q):
    """Joint frames of the arm (recovered from joints -> hand); returns points along the arm, hand rotation."""
    R=Rz(q[0]);p=np.array([0,0,.104])+R@[.02,0,0];pts=[np.array([0,0,0.]),np.array([0,0,.104]),p]
    for F,a,o in((Ry,q[1],(-.264,0,0)),(Ry,-q[2],(.245,0,.06)),(Ry,-q[3],(.074,0,0)),(Rz,-q[4],(.17,0,0))):
        R=R@F(a);p=p+R@np.array(o);pts.append(p)
    return pts,R@Rx(q[5])
def scoop(q):
    pts,R=chain(q);return pts[-1]+SCOOP@R.T
CAMR=cv2.Rodrigues(CAM[3:6])[0]
def lib(name):
    """Load the shipped library; build it from the source next to it if the machine cannot load it."""
    try: return ctypes.CDLL(os.path.join(HERE,name+'.so'))
    except OSError:
        so=os.path.join(tempfile.mkdtemp(),name+'.so')
        subprocess.check_call(['g++','-O3','-ffast-math','-shared','-fPIC',os.path.join(HERE,name+'.cpp'),'-o',so]);return ctypes.CDLL(so)
def loop(B,z,grow=0.,n=6):
    """rounded-rectangle outline of a container at height z"""
    u=(z-B[9])/(B[10]-B[9]);hx=B[4]+(B[6]-B[4])*u+grow;hy=B[5]+(B[7]-B[5])*u+grow;r=B[8]+max(grow,0);P=[]
    for k,(sx,sy) in enumerate(((1,1),(-1,1),(-1,-1),(1,-1))):
        for a in np.linspace(0,np.pi/2,n)+k*np.pi/2: P.append((sx*(hx-r)+r*np.cos(a),sy*(hy-r)+r*np.sin(a)))
    P=np.array(P);return np.c_[B[0]+P[:,0]*B[2]-P[:,1]*B[3],B[1]+P[:,0]*B[3]+P[:,1]*B[2],np.full(len(P),z)]
def band(a,b):
    a1,b1=np.roll(a,-1,0),np.roll(b,-1,0);return np.concatenate([np.stack([a,b,b1],1),np.stack([a,b1,a1],1)])
def container(B,zb):
    """triangles: inner wall, floor, outer wall, rim"""
    i0,i1=loop(B,B[9]),loop(B,B[10]);o0,o1=loop(B,zb,.0025),loop(B,B[10],.0035);c=i0.mean(0)
    fl=np.stack([np.repeat(c[None],len(i0),0),i0,np.roll(i0,-1,0)],1)
    return dict(inner=band(i0,i1),floor=fl,outer=band(o0,o1),rim=band(i1,o1))
MBIN=container(BIN,BOARD);MTRAY=container(TRAY,-0.021)
TRAY0=list(TRAY)
def set_tray(dx,dy,dyaw):
    global MTRAY,WALLS
    y=np.arctan2(TRAY0[3],TRAY0[2])+dyaw;TRAY[:4]=[TRAY0[0]+dx,TRAY0[1]+dy,np.cos(y),np.sin(y)]
    MTRAY=container(TRAY,-0.021);WALLS=_walls()
def _walls(): return np.concatenate([m[k] for m in(MBIN,MTRAY) for k in('inner','floor','outer','rim')])
WALLS=_walls()
