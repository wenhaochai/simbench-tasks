"""YAM arm: kinematics (joint axes recovered from the joints/hand pairs of the dev data, exact to 1e-10 m) and simple shapes.
All shapes are given in the base frame at the zero pose (all joints 0); x forward, y left, z up; fingertips at x=.245, z=.164."""
import numpy as np
from scipy.interpolate import PchipInterpolator
AX = np.array([[0,0,1],[0,1,0],[0,-1,0],[0,-1,0],[0,0,-1],[1,0,0]], float)
PT = np.array([[0,0,0],[.02,0,.104],[-.244,0,.104],[.001,0,.164],[.075,0,.164],[.1,0,.164]], float)
HAND0 = np.array([.245, 0, .164])

def _rot(ax, a):
    K = np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]])
    return np.eye(3) + np.sin(a)[:,None,None]*K + (1-np.cos(a))[:,None,None]*(K@K)

def fk(Q):
    """transforms (relative to the zero pose) of base + links 1..6: R (n,7,3,3), t (n,7,3)"""
    n = len(Q); R = np.repeat(np.eye(3)[None], n, 0); t = np.zeros((n,3)); Rs, ts = [R], [t]
    for i in range(6):
        Ri = _rot(AX[i], Q[:,i]); t = np.einsum('nij,nj->ni', R, PT[i]-Ri@PT[i]) + t; R = R@Ri
        Rs.append(R); ts.append(t)
    return np.stack(Rs,1), np.stack(ts,1)

def base_tf(cal, arm):
    if arm == 'left': return np.eye(3), np.zeros(3)
    x, y, yaw = cal['baseR']; c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c,-s,0],[s,c,0],[0,0,1.]]), np.array([x,y,0.])

def resample(rb, sub):
    """joint and gripper motion at `sub` poses per video frame"""
    n = len(rb['t']); ti = np.arange(n); tf = np.arange((n-1)*sub+1)/sub; out = {}
    for a in ('left','right'):
        for k in ('joints_','gripper_'):
            out[k+a] = PchipInterpolator(ti, rb[k+a], axis=0)(tf) if n > 1 else rb[k+a]
    return out

def body_poses(cal, mot, go, gc=0.):
    """world poses of all bodies: per arm base, link1..6, finger +y, finger -y -> (n, 18, 12)"""
    P = []
    for a in ('left','right'):
        B, b = base_tf(cal, a); R, t = fk(mot['joints_'+a]); R = B@R; t = t@B.T + b
        g = go*(1-mot['gripper_'+a]) + gc*mot['gripper_'+a]
        for l in range(7): P.append(np.concatenate([R[:,l].reshape(-1,9), t[:,l]], 1))
        for s in (1,-1): P.append(np.concatenate([R[:,6].reshape(-1,9), t[:,6] + R[:,6,:,1]*(s*g)[:,None]], 1))
    return np.stack(P, 1)
NB = 9  # bodies per arm
FING = np.array([0]*7+[1,2]+[0]*7+[1,2], np.int32)   # 1: +y finger, 2: -y finger

def collision_shapes(p):
    """prisms: body, polygon in (x,z), y0, y1, rounding.  Finger bodies have the pad face at y=0 (sign s outward)."""
    S = []; tx = .245 + p['tip_dx']; zt = .164 + p['tip_dz']; hw = p['tip_hw']
    for arm in (0,1):
        o = arm*NB
        for k, s in ((7,1),(8,-1)):
            rt = .0038; th = p['pad_th']   # one tapered plate per finger, pad face at y=0
            y = sorted((s*rt, s*(th-rt))); S.append((o+k, [(.184,.190),(.190,.126),(tx-rt,zt-hw+rt-.0005),(tx-rt,zt+hw-rt+.0005)], y[0], y[1], rt))
        S.append((o+6, [(.145,.122),(.186,.122),(.186,.200),(.145,.200)], -.075, .075, .002))
        S.append((o+6, [(.06,.130),(.145,.130),(.145,.200),(.06,.200)], -.035, .035, .004))
        S.append((o+3, [(-.24,.125),(-.02,.140),(-.02,.200),(-.24,.205)], -.03, .03, .004))
    return S
