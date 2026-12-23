"""Geometry shared by physics and rendering: camera, arm kinematics, shapes."""
import json, os
import numpy as np
from scipy.spatial.transform import Rotation as Rot
HERE = os.path.dirname(os.path.abspath(__file__))
L1 = .1126                       # upper arm length (m): sets the scale
DEG = np.pi/180
def load(path=None):
    return json.load(open(path or os.path.join(HERE, 'params.json')))
def rot(a, ax):
    c, s = np.cos(a), np.sin(a)
    return np.array({'x': [[1,0,0],[0,c,-s],[0,s,c]], 'y': [[c,0,s],[0,1,0],[-s,0,c]], 'z': [[c,-s,0],[s,c,0],[0,0,1]]}[ax], float)
def joint_angles(p, J):
    """recorded degrees (n,5)+gripper -> model joint angles (n,6) in rad"""
    q = np.array(J, float)
    q1 = 95+(q[:,1]-95)*p['g1']; q2 = 60+(q[:,2]-60)*p['g2']; q3 = 100+(q[:,3]-100)*p['g3']
    return np.c_[p['s0']*(q[:,0]+p['o0']), -(q1-95+p['o1']), q2+p['o2'], q3+p['o3'], p['s4']*(q[:,4]+p['o4']), p['k0']+p['kg']*q[:,5]]*DEG
class Camera:
    N = np.array([[-1,0,0],[0,0,-1],[0,-1,0.]])
    def __init__(s, R, C, f, k1, w, h, cx, cy):
        s.R, s.C, s.f, s.k1, s.w, s.h, s.cx, s.cy = R, np.asarray(C,float), f, k1, w, h, cx, cy
        x = (np.arange(w)-cx)/f; y = (np.arange(h)-cy)/f; X, Y = np.meshgrid(x, y); U, V = X.copy(), Y.copy()
        for _ in range(8):
            r = 1+k1*(U*U+V*V); U, V = X/r, Y/r
        s.X, s.Y = U.astype(np.float32), V.astype(np.float32)
    @classmethod
    def real(cls, p, ss=1):
        R = Rot.from_rotvec([p['rx'],p['ry'],p['rz']]).as_matrix()@cls.N
        return cls(R, -R.T@[p['tx'],p['ty'],p['tz']], p['f']*ss, p['k1'], 640*ss, 480*ss, 320*ss+(ss-1)/2, 240*ss+(ss-1)/2)
    @classmethod
    def look(cls, C, T, f, ss=1):
        z = np.subtract(T, C); z = z/np.linalg.norm(z); x = np.cross(z, [0,0,1]); x /= np.linalg.norm(x)
        return cls(np.array([x, np.cross(z, x), z]), C, f*ss, 0., 640*ss, 480*ss, 320*ss+(ss-1)/2, 240*ss+(ss-1)/2)
    def cam(s, P): return (np.asarray(P,float)-s.C)@s.R.T
    def px(s, Y):
        x = Y[:,:2]/Y[:,2:]; return x*(1+s.k1*(x**2).sum(1, keepdims=True))*s.f+[s.cx, s.cy]
    def proj(s, P): return s.px(s.cam(P))
def box_pose(p, pose):
    bx, by, yaw = pose; return np.array([bx, by, p['zt']]), rot(yaw, 'z')
def door_corners(p):
    m, W, y0, y1 = p['m'], p['W'], p['rec'], p['rec']+p['T']
    return np.array([(x,y,z) for x in (m, W-m) for y in (y0, y1) for z in (p['dB'], p['dT'])])
