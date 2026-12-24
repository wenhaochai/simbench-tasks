"""Meshes, camera views, pea masks and images."""
import numpy as np, cv2, ctypes
from scene import *
from scene import _f, _d, _u, _i
L_ = LIB
L_.rv_new.restype = ctypes.c_void_p; L_.rv_new.argtypes = [ctypes.c_int] * 3
for n_, a_ in dict(rv_free=[ctypes.c_void_p], rv_cam=[ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_float, _f, _f], rv_clear=[ctypes.c_void_p], rv_copy=[ctypes.c_void_p] * 2,
        rv_tris=[ctypes.c_void_p, ctypes.c_int, _f, _f, _i], rv_ell=[ctypes.c_void_p, ctypes.c_int, _f, _f, _f, _f, ctypes.c_int], rv_down=[_f, ctypes.c_int, ctypes.c_int, ctypes.c_int, _u],
        rv_shade=[ctypes.c_void_p, _f, ctypes.c_void_p, _f, _f, _u, _u, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, _f, ctypes.c_float, ctypes.c_float, ctypes.c_float, _f]).items():
    getattr(L_, n_).argtypes = a_; getattr(L_, n_).restype = None
L_.rv_id.restype = _i; L_.rv_id.argtypes = [ctypes.c_void_p]; L_.rv_z.restype = _f; L_.rv_z.argtypes = [ctypes.c_void_p]
L_.rv_alb.restype = _f; L_.rv_alb.argtypes = [ctypes.c_void_p]
f32 = lambda a: np.ascontiguousarray(a, np.float32)
PEA0 = 1000

class View:
    def __init__(self, w, h, color=True): self.w, self.h = w, h; self.p = ctypes.c_void_p(L_.rv_new(w, h, int(color)))
    def cam(self, f, cx, cy, R, C): R, C = f32(R), f32(C); L_.rv_cam(self.p, f, cx, cy, P(R, _f), P(C, _f)); return self
    def clear(self): L_.rv_clear(self.p); return self
    def copy(self, o): L_.rv_copy(self.p, o.p); return self
    def tris(self, m):
        T, c, i = m; T = f32(T); c = f32(c); i = np.ascontiguousarray(i, np.int32)
        if len(T): L_.rv_tris(self.p, len(T), P(T, _f), P(c, _f), P(i, _i))
        return self
    def ell(self, X, Q, A, col): X, Q, A, col = map(f32, (X, Q, A, col)); L_.rv_ell(self.p, len(X), P(X, _f), P(Q, _f), P(A, _f), P(col, _f), PEA0); return self
    def ids(self): return np.ctypeslib.as_array(L_.rv_id(self.p), (self.h, self.w)).copy()
    def depth(self): return np.ctypeslib.as_array(L_.rv_z(self.p), (self.h, self.w)).copy()

def look(C, tgt, up=(0, 0, 1)):
    C, tgt = np.array(C, float), np.array(tgt, float); fw = tgt - C; fw /= np.linalg.norm(fw); r = np.cross(fw, np.array(up, float)); r /= np.linalg.norm(r); return np.stack([r, np.cross(fw, r), fw])

# ---- meshes: (triangles n x 3 x 3, colours n x 3 (bgr), ids n)
def mesh(T, col, oid): T = np.asarray(T, float).reshape(-1, 3, 3); return T, np.tile(np.asarray(col, float), (len(T), 1)), np.full(len(T), oid, np.int32)
def join(*ms): ms = [m for m in ms if len(m[0])]; return tuple(np.concatenate([m[k] for m in ms]) for k in range(3))
def move(m, R, p): return m[0] @ np.asarray(R).T + p, m[1], m[2]
def quad(a, b, c, d): return [[a, b, c], [a, c, d]]
def strip(A, B, closed=True):
    n = len(A); k = np.arange(n if closed else n - 1); q = (k + 1) % n; return np.concatenate([np.stack([A[k], B[k], B[q]], 1), np.stack([A[k], B[q], A[q]], 1)])
def rrect(ax, ay, r, m=6):
    t = np.linspace(0, np.pi / 2, m); o = []
    for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))): a = t + k * np.pi / 2; o.append(np.stack([sx * (ax - r) + r * np.cos(a), sy * (ay - r) + r * np.sin(a)], 1))
    return np.concatenate(o)
def cup_mesh(c, col, oid, rimw=None, colrim=None, lip=0):
    def ring(z, off): s = c['tp'] * (c['zr'] - z); r = max(c['cr'] - 0.5 * s, 0.004) + off; q = rrect(c['ax'] - s + off, c['ay'] - s + off, r); return np.column_stack([cup_world(c, q), np.full(len(q), z)])
    t = c['th']; I1, I0, O1, O0 = ring(c['zr'], 0), ring(c['zf'], 0), ring(c['zr'], t), ring(c['zf'] - 0.002, t); T = [strip(I1, I0), strip(O1, O0)]; ctr = I0.mean(0); T.append(np.stack([np.tile(ctr, (len(I0), 1)), I0, np.roll(I0, -1, 0)], 1))
    ms = [mesh(np.concatenate(T), col, oid), mesh(strip(I1, O1), col if colrim is None else colrim, oid)]
    if lip: ms.append(mesh(strip(ring(c['zr'], -lip), I1), col, oid))
    if rimw: R1 = ring(c['zr'], t + rimw); R0 = R1 - [0, 0, 0.003]; ms.append(mesh(np.concatenate([strip(O1, R1), strip(R1, R0), strip(R0, O1 - [0, 0, 0.003])]), col, oid))
    return join(*ms)
def box_mesh(c, h, R, col, oid):
    c, h = np.array(c, float), np.array(h, float); v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * h @ np.asarray(R).T + c; F_ = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]; return mesh([t for f in F_ for t in quad(*v[list(f)])], col, oid)
def tube(pts, rad, col, oid, n=12, cap=True):
    pts = np.array(pts, float); rad = np.broadcast_to(rad, len(pts)); T = []; prev = None
    for k in range(len(pts)):
        d = pts[min(k + 1, len(pts) - 1)] - pts[max(k - 1, 0)]; d /= np.linalg.norm(d) + 1e-12; u = np.cross(d, [0, 0, 1.] if abs(d[2]) < 0.9 else [1., 0, 0]) if prev is None else prev - d * (prev @ d); u /= np.linalg.norm(u); prev = u; w = np.cross(d, u); a = np.arange(n) * 2 * np.pi / n
        ring = pts[k] + rad[k] * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * w)
        if k: T.append(strip(last, ring))
        if cap and k in (0, len(pts) - 1): T.append(np.stack([np.tile(pts[k], (n, 1)), ring, np.roll(ring, -1, 0)], 1))
        last = ring
    return mesh(np.concatenate(T), col, oid)

SC_COL = (0.175, 0.222, 0.197)
def scoop_mesh(th=0.0012):
    H, L, R, T, B = SCOOP; T1, T2 = T + [-0.004, -0.0045, 0], T + [-0.004, 0.0045, 0]; rim = np.array([H + [0, -0.004, 0], L, T1, T2, R, H + [0, 0.004, 0]]); up = np.array([0, 0, 1.0]); ctr = rim.mean(0); inn = rim + (ctr - rim) / np.linalg.norm(ctr - rim, axis=1)[:, None] * 0.0025
    Bi = B + up * 0.003; tri = lambda ring, b: np.stack([ring, np.roll(ring, -1, 0), np.tile(b, (len(ring), 1))], 1)
    return mesh(np.concatenate([tri(rim, B), tri(inn, Bi), strip(rim, inn)]), SC_COL, 20)

def tray_mesh(c, col=None):
    col = TRAYCOL if col is None else col; m = [cup_mesh(c, col, 2, rimw=0.002, lip=0.0045)]; z = c['zr'] - 0.002
    for s in (-1, 1): # the two handles: a frame with a slot
        a0, a1 = c['ax'] + 0.003, c['ax'] + 0.0235; w0, w1 = 0.0185, 0.0150; b0, b1 = c['ax'] + 0.009, c['ax'] + 0.017; u = 0.011
        q = [[(a0, -w0), (a1, -w1), (b1, -u), (b0, -u)], [(a1, -w1), (a1, w1), (b1, u), (b1, -u)], [(a1, w1), (a0, w0), (b0, u), (b1, u)], [(a0, w0), (a0, -w0), (b0, -u), (b0, u)]]
        for f in q:
            p = cup_world(c, np.array([[s * a, b] for a, b in f])); p = np.column_stack([p, np.full(4, z)]); m.append(mesh(quad(*p), col, 2))
    return join(*m)
BOXCOL = (0.70, 0.74, 0.78); TRAYCOL = (0.12, 0.10, 0.62)
def static_mesh(tray, box=BOX): return join(cup_mesh(box, BOXCOL, 1), tray_mesh(tray))
SCM = scoop_mesh()

class Masker:
    """visible peas in the recorded camera"""
    def __init__(self, tray, box=BOX, w=640, h=480):
        self.v = View(w, h, False).cam(F, CX, CY, RC, C0); self.b = View(w, h, False).cam(F, CX, CY, RC, C0).clear().tris(static_mesh(tray, box))
    def __call__(self, x, rad, R, p, extra=None, scale=1.15):  # 1.15: a half pea seen from above is wider than the sphere of its volume
        v = self.v.copy(self.b).tris(move(SCM if extra is None else extra, R, p)); n = len(x); k = v.ell(x, np.tile(np.eye(3), (n, 1, 1)), np.repeat(rad[:, None] * scale, 3, 1), np.zeros((n, 3))).ids(); return k
