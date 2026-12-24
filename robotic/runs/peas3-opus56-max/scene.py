"""Fitted scene constants, arm kinematics and the ctypes wrapper of the DEM engine."""
import os, ctypes, subprocess, tempfile, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
FP = np.float32

# ---- arm (public YAM model): joint offsets recovered from joints -> hand (exact to 1e-15 m)
def _rot(ax, a):
    a = np.asarray(a, float); c, s = np.cos(a), np.sin(a); R = np.zeros(a.shape + (3, 3)); i, j, k = ax, (ax + 1) % 3, (ax + 2) % 3
    R[..., i, i] = 1; R[..., j, j] = c; R[..., k, k] = c; R[..., j, k] = -s; R[..., k, j] = s
    return R
CHAIN = [(2, 1, (.02, 0, .104)), (1, 1, (-.264, 0, 0)), (1, -1, (.245, 0, .06)), (1, -1, (.074, 0, 0)), (2, -1, (.17, 0, 0)), (0, 1, (0, 0, 0))]
def fk(J, links=False):
    """J (...,6) -> hand rotation (...,3,3), hand position (...,3)"""
    J = np.asarray(J, float); R = np.broadcast_to(np.eye(3), J.shape[:-1] + (3, 3)); p = np.zeros(J.shape[:-1] + (3,)); L = []
    for k, (ax, sg, off) in enumerate(CHAIN):
        R = R @ _rot(ax, sg * J[..., k]); p = p + R @ np.array(off); L.append((R, p))
    return L if links else (R, p)

# ---- camera (pinhole, 640x480), fitted together with the scoop and the light
F, CX, CY = 387.18, 331.0, 237.35
RC = np.array([[0.0101, 0.9999, 0.008], [0.8963, -0.0056, -0.4435], [-0.4434, 0.0117, -0.8963]])
C0 = np.array([0.6505, 0.2372, 0.4104])
LIGHT = np.array([0.161, 0.381, 1.373])
ZB = -0.0643            # board on which box and scale stand
def project(X):
    q = (np.asarray(X) - C0) @ RC.T
    return np.stack([F * q[..., 0] / q[..., 2] + CX, F * q[..., 1] / q[..., 2] + CY], -1), q[..., 2]
def unproject(uv, z):
    uv = np.asarray(uv, float); d = np.stack([(uv[..., 0] - CX) / F, (uv[..., 1] - CY) / F, np.ones(uv.shape[:-1])], -1) @ RC
    return C0 + d * ((z - C0[2]) / d[..., 2])[..., None]

# ---- scoop in the hand frame: H handle corner, L, R side corners, T tip, B deepest point
SCOOP = np.array([[-0.0219, 0.0003, -0.0335], [0.0285, -0.0606, -0.0327], [0.0269, 0.0625, -0.0329], [0.147, 0.0025, -0.0302], [0.0298, 0.0009, -0.093]])
SFACES = [(0, 1, 4), (0, 2, 4), (3, 1, 4), (3, 2, 4)]

# ---- cups: cx, cy, yaw, z floor, z rim, half x, half y at the rim (inner), taper, corner radius, wall thickness
BOX = dict(cx=0.3305, cy=-0.0557, yaw=-0.055, zf=ZB + 0.002, zr=0.060, ax=0.1245, ay=0.0818, tp=0.10, cr=0.015, th=0.0025)
TRAY = dict(cx=0.3411, cy=0.2198, yaw=0.0, zf=-0.028, zr=0.027, ax=0.1049, ay=0.0684, tp=0.075, cr=0.025, th=0.002)

PAR = dict(dt=2e-4, kn=300., kt=220., zeta=0.3, zetat=0.10, mupp=0.5, mus=0.10, mub=0.4, mut=0.35, mur=0.10, murs=0.10, g=9.81,
           nreb=25, vs=0.010, vw=0.030, nst=12, sth=0.0012, rho=1400., r=0.0032)
ORDER = ['dt', 'kn', 'kt', 'zeta', 'zetat', 'mupp', 'mus', 'mur', 'murs', 'g', 'zb', 'mub', 'nreb', 'vs', 'vw', 'nst', 'sth']

def _load():
    cands = [os.environ.get('DEMLIB', ''), os.path.join(HERE, 'libdem.so'), os.path.join(HERE, 'libdem_generic.so')]
    try: fl = open('/proc/cpuinfo').read(20000)
    except OSError: fl = ''
    if not (' avx2 ' in fl and ' fma ' in fl): cands = cands[:1] + cands[2:]
    for c in cands:
        if c and os.path.exists(c):
            try: return ctypes.CDLL(c)
            except OSError: pass
    t = os.path.join(tempfile.mkdtemp(), 'libdem.so')
    subprocess.check_call(['gcc', '-O3', '-ffast-math', '-fno-finite-math-only', '-shared', '-fPIC', '-o', t, os.path.join(HERE, 'dem.c'), os.path.join(HERE, 'render.c'), '-lm'])
    return ctypes.CDLL(t)
LIB = _load()
_f = ctypes.POINTER(ctypes.c_float); _d = ctypes.POINTER(ctypes.c_double); _u = ctypes.POINTER(ctypes.c_uint8); _i = ctypes.POINTER(ctypes.c_int)
LIB.dem_new.restype = ctypes.c_void_p; LIB.dem_new.argtypes = [ctypes.c_int, _f, _f, ctypes.c_float, _d]
LIB.dem_cup.argtypes = [ctypes.c_void_p, ctypes.c_int, _d]; LIB.dem_scoop.argtypes = [ctypes.c_void_p, ctypes.c_int, _d]
LIB.dem_run.argtypes = [ctypes.c_void_p, ctypes.c_int, _d, ctypes.c_int]; LIB.dem_get.argtypes = [ctypes.c_void_p, _f, _f, _f, _u]
LIB.dem_soften.argtypes = [ctypes.c_void_p, ctypes.c_double]; LIB.dem_dt.argtypes = [ctypes.c_void_p]; LIB.dem_dt.restype = ctypes.c_double; LIB.dem_quat.argtypes = [ctypes.c_void_p, _f]; LIB.dem_free.argtypes = [ctypes.c_void_p]; LIB.dem_wake.argtypes = [ctypes.c_void_p]; LIB.dem_stat.argtypes = [ctypes.c_void_p, _d]
def P(a, t): return a.ctypes.data_as(t)

class Dem:
    def __init__(self, x, rad, par, box, tray, scoop=True):
        self.par = p = dict(PAR, **par); self.n = len(x); x = np.ascontiguousarray(x, np.float32); rad = np.ascontiguousarray(rad, np.float32); self.rad = rad
        v = np.array([dict(p, zb=ZB)[k] for k in ORDER], float); self.h = ctypes.c_void_p(LIB.dem_new(self.n, P(x, _f), P(rad, _f), p['rho'], P(v, _d)))
        for k, (c, mu) in enumerate(((box, p['mub']), (tray, p['mut']))):
            q = np.array([c[a] for a in ('cx', 'cy', 'yaw', 'zf', 'zr', 'ax', 'ay', 'tp', 'cr', 'th')] + [mu], float); LIB.dem_cup(self.h, k, P(q, _d))
        self.mass = p['rho'] * 4 / 3 * np.pi * rad.astype(float) ** 3
        self.scoop(SCOOP if scoop else None)
    def scoop(self, S):
        t = np.ascontiguousarray(np.array([S[list(f)] for f in SFACES], float) if S is not None else np.zeros((0, 3, 3))); LIB.dem_scoop(self.h, len(t), P(t, _d))
    def run(self, nstep, pose, sub):
        pose = np.ascontiguousarray(pose, float); assert len(pose) >= nstep // sub + 1; LIB.dem_run(self.h, nstep, P(pose, _d), sub)
    def get(self):
        x = np.empty((self.n, 3), np.float32); v = np.empty_like(x); w = np.empty_like(x); a = np.empty(self.n, np.uint8); LIB.dem_get(self.h, P(x, _f), P(v, _f), P(w, _f), P(a, _u)); return x, v, w, a
    def soften(self, q): LIB.dem_soften(self.h, q)
    def dt(self): return LIB.dem_dt(self.h)
    def quat(self): q = np.empty((self.n, 4), np.float32); LIB.dem_quat(self.h, P(q, _f)); return q
    def wake(self): LIB.dem_wake(self.h)
    def stat(self): o = np.zeros(4); LIB.dem_stat(self.h, P(o, _d)); return o
    def close(self): LIB.dem_free(self.h); self.h = None

def cup_local(c, x):
    d = x[:, :2] - np.array([c['cx'], c['cy']]); k, s = np.cos(c['yaw']), np.sin(c['yaw']); return np.stack([k * d[:, 0] + s * d[:, 1], -s * d[:, 0] + k * d[:, 1]], 1)
def cup_world(c, q):
    k, s = np.cos(c['yaw']), np.sin(c['yaw']); return np.stack([c['cx'] + k * q[..., 0] - s * q[..., 1], c['cy'] + s * q[..., 0] + k * q[..., 1]], -1)
def in_cup(c, x, m=0.0):
    q = cup_local(c, x); return (abs(q[:, 0]) < c['ax'] + m) & (abs(q[:, 1]) < c['ay'] + m) & (x[:, 2] < c['zr'] + 0.004)
FAR = np.concatenate([np.eye(3).ravel(), [0, 0, 5.0]])
