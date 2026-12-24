"""Camera, arm kinematics and rope layout shared by the simulator and the renderer."""
import json, os
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
C = json.load(open(os.path.join(HERE, 'calib.json')))
ZT = C['zt']                       # height of the table top in the arm frame
CAM = np.array(C['cam']); RC = cv2.Rodrigues(np.array(C['rv']))[0]   # columns: x right, y down, z forward
SGN = np.array([-1, -1, 1, 1, 1.])

def project(P, cam=None):
    """world points (...,3) -> pixels (...,2), depth"""
    X = (np.asarray(P) - CAM) @ RC
    z = np.maximum(X[..., 2], .01); x = X[..., 0]/z; y = X[..., 1]/z
    d = 1/(1 + C['k1']*np.minimum(x*x + y*y, 1.9))
    return np.stack([320 + C['f']*x*d, 240 + C['f']*y*d], -1), X[..., 2]

def rays(u, v):
    """pixels -> unit-z ray directions in the world frame (lens distortion undone)"""
    xd = (np.asarray(u, float) - 320)/C['f']; yd = (np.asarray(v, float) - 240)/C['f']
    r2 = xd*xd + yd*yd; g = 2/(1 + np.sqrt(np.maximum(1 - 4*C['k1']*r2, 0))); x = xd*g; y = yd*g
    return np.stack([x, y, np.ones_like(x)], -1) @ RC.T

def ground(u, v, h=0.):
    D = rays(u, v); return CAM + D*((ZT + h - CAM[2])/D[..., 2])[..., None]

# ---- rope layout: arc length measured from one end (metres)
R = json.load(open(os.path.join(HERE, 'rope.json')))

def layout(r=R):
    """knot arc positions and total length"""
    k1 = r['tail']; k2 = k1 + r['pair']; k3 = k2 + r['span']; k4 = k3 + r['pair2']
    return [k1, k2, k3, k4], k4 + r['tail']
