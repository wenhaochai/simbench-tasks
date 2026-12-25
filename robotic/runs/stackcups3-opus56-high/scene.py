"""calibrated camera, frames of every body, drawing of silhouettes"""
import numpy as np, json, os
import raster as R, robotmodel as RM
from scipy.spatial.transform import Rotation as Ro
C = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'params.json')))

class Camera:
    """pinhole camera with the small lens distortion found in the calibration"""
    def __init__(s, f, cx, cy, k1, rvec, tvec, k2=0, p1=0, W=640, H=480): s.f, s.cx, s.cy, s.k1, s.k2, s.p1, s.W, s.H = f, cx, cy, k1, k2, p1, W, H; s.R = Ro.from_rotvec(rvec).as_matrix(); s.t = np.asarray(tvec, float); s.C = -s.R.T@s.t
    def project(s, X):
        x = X@s.R.T+s.t; z = x[..., 2]; u = x[..., :2]/np.where(np.abs(z) < 1e-6, 1e-6, z)[..., None]; r2 = np.minimum((u**2).sum(-1, keepdims=True), 1.); q = u*(1+s.k1*r2+s.k2*r2**2); a, b = u[..., :1], u[..., 1:]
        return np.concatenate([q[..., :1]+2*s.p1*a*b, q[..., 1:]+s.p1*(r2+2*b*b)], -1)*s.f+[s.cx, s.cy], z
    def rays(s, u):
        d = (np.asarray(u, float)-[s.cx, s.cy])/s.f; q = d.copy()
        for _ in range(6): r2 = (q**2).sum(-1, keepdims=True); q = (d-np.concatenate([2*s.p1*q[..., :1]*q[..., 1:], s.p1*(r2+2*q[..., 1:]**2)], -1))/(1+s.k1*r2+s.k2*r2**2)
        return np.concatenate([q, np.ones_like(q[..., :1])], -1)@s.R
    @staticmethod
    def look(eye, at, f, W=640, H=480):
        z = np.subtract(at, eye).astype(float); z /= np.linalg.norm(z); x = np.cross(z, [0, 0, 1.]); x /= np.linalg.norm(x); M = np.stack([x, np.cross(z, x), z]); return Camera(f, W/2-.5, H/2-.5, 0, Ro.from_matrix(M).as_rotvec(), -M@np.asarray(eye, float), W=W, H=H)
CAM = Camera(*C['cam'][:4], C['cam'][4:7], C['cam'][7:10]); FLOOR = C['floor']; CUP = C['cup']; DQ = np.array(C['dq'])

def cup_mesh(n=56):
    Rl, Rw, Rt, H, hl = CUP; r = lambda z: Rw+(Rt-Rw)*z/H; e = .0065
    out = R.lathe([(Rl-.0012, 0), (Rl, .0010), (Rl, .0024), (Rl-.0010, .0034), (r(.0036), .0036), (r(H*.5), H*.5), (Rt, H-.0004), (Rt-.0006, H), (Rt-.0017, H), (Rt-.0020, H-e), (Rt*.6, H-e), (Rt*.59, H-e+.0003)], n, cap0=False)
    inn = R.lathe([(Rl-.0012, 0), (r(.004)-.001, .004), (Rt-.002, H-.008)], n, cap0=False); return out, (inn[0], inn[1][:, ::-1])
_P = None
def robot():
    global _P
    if _P is None:
        _P = RM.parts()
        for p in _P: p['V'], p['F'] = p['mesh']; p['V'] = np.asarray(p['V'], float)
    return _P
def frames(L, g):
    """L (7,4,4) link frames, g gripper opening -> dict of transforms"""
    f = {i: L[i] for i in range(7)}
    for n, s in (('fl', 1), ('fr', -1)): T = L[6].copy(); T[:3, 3] += T[:3, 1]*s*(g/2+C['finger_delta']); f[n] = T
    return f
def pose(q): M = np.eye(4); M[:3, :3] = Ro.from_quat([q[4], q[5], q[6], q[3]]).as_matrix(); M[:3, 3] = q[:3]; return M
def tf(T, V): return V@T[:3, :3].T+T[:3, 3]
CUPM = R.merge(cup_mesh())
def bz(a, t): return (1-t)**3*a[0]+3*t*(1-t)**2*a[1]+3*t*t*(1-t)*a[2]+t**3*a[3]
def cables(f):
    """camera lead and wrist loop, drawn as curves tied to the moving links (visual only)"""
    v = C['cable']; P0 = np.array([-.072, -.100, .041]); t = np.linspace(0, 1, 26)[:, None]
    a = tf(f[6], np.array([P0, P0+v[:3]])); b = tf(f[C['cable_frame']], np.array([v[3:6]])); c1 = bz(np.vstack([a, b+v[6:9], b]), t)
    c2 = bz(tf(f[6], np.array([[0, -.028, v[9]], [v[13], -.028-v[10], v[9]+v[14]], [v[13], -.028-v[10], v[11]+v[15]], [0, -.030, v[12]]])), t[::2]/t[::2].max())
    return [R.tube(c1, .0030, 8), R.tube(c2, .0030, 8)]
def lead(f):
    """rest of the camera lead, from the arm down to the foot (visual only)"""
    v = C['cable']; b = tf(f[C['cable_frame']], np.array([v[3:6], np.array(v[3:6])-.35*np.array(v[6:9])])); e = np.array([[-.10, -.10, .10], [-.07, -.07, .02]]); return R.tube(bz(np.vstack([b, e]), np.linspace(0, 1, 26)[:, None]), .0030, 8)

def masks(poses, L, grip, cam=CAM):
    """visible part of the three cups in every frame"""
    n = len(poses); W, H = cam.W, cam.H; out = np.zeros((n, H, W), bool); rob = [p for p in robot() if p['frame'] != 0]; Vc, Fc = CUPM; last = None
    for k in range(n):
        key = np.r_[poses[k].ravel(), L[k].ravel(), grip[k]]
        if last is not None and np.abs(key-last).max() < 1e-5: out[k] = out[k-1]; continue
        last = key; f = frames(L[k], grip[k]); uc, zc = cam.project(np.stack([tf(pose(poses[k, c]), Vc) for c in range(3)]))
        lo = np.floor(np.maximum(uc.reshape(-1, 2).min(0), 0)).astype(int); hi = np.ceil(np.minimum(uc.reshape(-1, 2).max(0), [W-1, H-1])).astype(int)+1; w, h = hi-lo
        if w <= 0 or h <= 0: continue
        T = [uc[c][Fc] for c in range(3)]; Z = [zc[c][Fc] for c in range(3)]; ncf = 3*len(Fc)
        for V, F in [(tf(f[p['frame']], p['V']), p['F']) for p in rob]+cables(f): u, z = cam.project(V); T.append(u[F]); Z.append(z[F])
        T = np.concatenate(T)-lo; Z = np.concatenate(Z); I = R.zbuffer(T, Z, w, h, cull=True)[1]; out[k, lo[1]:hi[1], lo[0]:hi[0]] = (I >= 0) & (I < ncf)
    return out
