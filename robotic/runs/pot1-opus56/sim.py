#!/usr/bin/env python
"""Contact simulation of a robot arm, a toy pot, a stove and a sink.  python sim.py IN OUT [--render]
Lengths here are robot units (0.1 m); MuJoCo runs in metres."""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_v, '1')
import sys, json
import numpy as np, cv2, mujoco
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Ro
cv2.setNumThreads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
SC = json.load(open(os.path.join(HERE, 'scene.json')))
K = SC['K']; H = K['h']
R1, R0, HP, ZR, LH, WH, TR = SC['pot']      # rim radius, base radius, height, ring top, handle reach, handle half width, ring thickness
PAR = dict(SC['par'])
RPY0 = np.array([1.8, -.2, .9])              # hand orientation of the calibration (units of 100 deg)


# ---------------------------------------------------------------- camera
class Cam:
    def __init__(s, fx, fy, R, t, k=0., size=224):
        s.fx, s.fy, s.R, s.t, s.k, s.size = fx, fy, np.asarray(R), np.asarray(t), k, size; s.C = -s.R.T @ s.t
    def proj(s, X):
        Y = np.asarray(X) @ s.R.T + s.t; r = Y[:, :2] / Y[:, 2:]
        return np.c_[r * (1 + s.k * np.minimum((r ** 2).sum(1, keepdims=True), .5)) * [s.fx, s.fy] + s.size / 2, Y[:, 2]]
    def rays(s, u, v):
        """world directions with unit depth"""
        d = np.stack([(u - s.size / 2) / s.fx, (v - s.size / 2) / s.fy], -1); r = d.copy()
        for _ in range(4): r = d / (1 + s.k * (r ** 2).sum(-1, keepdims=True))
        return np.concatenate([r, np.ones(r.shape[:-1] + (1,))], -1) @ s.R
    def ground(s, u, v, z=H):
        d = s.rays(np.array([u], float), np.array([v], float))[0]; return s.C + d * (z - s.C[2]) / d[2]


_c = SC['cam']
CAM = Cam(_c[0], _c[1], Ro.from_rotvec(_c[2:5]).as_matrix(), _c[5:8], _c[8])


# ---------------------------------------------------------------- meshes: lists of (verts, tris, material)
def box(lo, hi, mat):
    lo, hi = np.array(lo, float), np.array(hi, float)
    V = np.array([[(lo, hi)[(i >> a) & 1][a] for a in range(3)] for i in range(8)])
    F = [(0, 2, 3), (0, 3, 1), (4, 5, 7), (4, 7, 6), (0, 1, 5), (0, 5, 4), (2, 6, 7), (2, 7, 3), (0, 4, 6), (0, 6, 2), (1, 3, 7), (1, 7, 5)]
    return V, np.array(F), mat


def lathe(prof, mat, n=36, sq=None):
    """surface of revolution of (r, z) points; sq = (sx, sy, power) turns the circle into a rounded box"""
    th = np.arange(n) * 2 * np.pi / n; c, s = np.cos(th), np.sin(th)
    if sq: c, s = sq[0] * np.sign(c) * abs(c) ** sq[2], sq[1] * np.sign(s) * abs(s) ** sq[2]
    V = np.vstack([np.c_[r * c, r * s, np.full(n, z)] for r, z in prof]); F = []
    for k in range(len(prof) - 1):
        for i in range(n):
            a, b = k * n + i, k * n + (i + 1) % n; F += [(a, b, b + n), (a, b + n, a + n)]
    return V, np.array(F), mat


def tube(pts, rad, mat, n=12):
    pts = np.array(pts, float); V = []; F = []; rad = np.broadcast_to(rad, len(pts)); m = len(pts)
    for i in range(m):
        d = pts[min(i + 1, m - 1)] - pts[max(i - 1, 0)]; d /= np.linalg.norm(d)
        a = np.cross(d, [1, 0, 0] if abs(d[0]) < .8 else [0, 1, 0]); a /= np.linalg.norm(a); b = np.cross(d, a)
        V += [pts[i] + rad[i] * (np.cos(t) * a + np.sin(t) * b) for t in np.arange(n) * 2 * np.pi / n]
    for k in range(m - 1):
        for i in range(n):
            p, q = k * n + i, k * n + (i + 1) % n; F += [(p, q, q + n), (p, q + n, p + n)]
    V += [pts[0], pts[-1]]
    for i in range(n): F += [(m * n, (i + 1) % n, i), (m * n + 1, (m - 1) * n + i, (m - 1) * n + (i + 1) % n)]
    return np.array(V), np.array(F), mat


def capsule(a, b, r, mat, n=16):
    a, b = np.array(a, float), np.array(b, float); d = (b - a) / np.linalg.norm(b - a); w = np.linspace(0, np.pi / 2, 7)[1:]
    return tube([a - d * r * np.cos(t) for t in w] + [b + d * r * np.cos(t) for t in w[::-1]], [r * np.sin(t) for t in w] + [r * np.sin(t) for t in w[::-1]], mat, n)


def xf(m, R, p): return m[0] @ np.asarray(R).T + p, m[1], m[2]


def pot_mesh():
    b = .08
    M = [lathe([(0, 0), (R0 - b, 0), (R0 - .02, .05), (R0, .12), (R1, HP - .02), (R1 - .02, HP)], 'pot'),
         lathe([(R1 - .02, HP), (R1 - .05, HP - .01), (R0 - .05, .1), (0, .06)], 'potin'),
         lathe([(R1 - .01, ZR - TR), (R1 + .035, ZR - TR), (R1 + .035, ZR), (R1 - .01, ZR)], 'wood')]
    for s in (1, -1):
        xs = [R1 * .97, LH - .05, LH]; ws = [WH * 1.25, WH, WH * .75]; V = []
        for z in (ZR - TR, ZR):
            V += [(s * x, w, z) for x, w in zip(xs, ws)] + [(s * x, -w, z) for x, w in zip(xs[::-1], ws[::-1])]
        F = [(6, 6 + i, 7 + i) for i in range(1, 5)] + [(0, i + 1, i) for i in range(1, 5)]
        for i in range(6): j = (i + 1) % 6; F += [(i, j, j + 6), (i, j + 6, i + 6)]
        M.append((np.array(V), np.array(F), 'wood'))
    return M


# hand frame: origin at the lowest corner line of the fingers, x = closing direction, y = finger width, z = up along the hand
TILT = Ro.from_rotvec([np.radians(20), 0, 0]).as_matrix()   # 20 deg pitch of the recorded orientation
def hand_mesh():
    o = np.array([.40 + 1.7 * (PAR['oz'] + 1.29) + PAR['dx'], .36 - 3.4 * (PAR['oz'] + 1.29) + PAR['dy'], PAR['oz']]); B = PAR['rs'] * (np.array(SC['bolts']) - o) @ TILT   # bolts in the hand frame
    cx = B[:, 0].mean() + .01; f = B[:, 1].mean(); zz = (B[[0, 3], 2].mean(), B[[2, 5], 2].mean()); k = (zz[0] - zz[1]) / .555; zm = lambda z: zz[1] + (z - .925) * k
    sq = (.505, .30, .45); L = lambda pr, mat, n=32, q=None: lathe([(r, zm(z)) for r, z in pr], mat, n, q)
    M = [L([(.78, .645), (.90, .67), (.98, .8), (1.0, 1.25), (.95, 1.6), (.86, 1.70), (0, 1.72)], 'white', 44, sq), L([(0, .645), (.78, .645)], 'black', 44, sq),
         L([(.41, 1.64), (.44, 1.70), (.44, 1.76)], 'black'), L([(.43, 1.76), (.44, 2.36)], 'metal'), L([(.40, 2.03), (.445, 2.04), (.445, 2.055), (.40, 2.06)], 'metal2'),
         L([(.46, 2.36), (.48, 3.1), (.46, 3.3), (.36, 3.5), (.2, 3.6), (0, 3.62)], 'white')]
    global AXIS; AXIS = np.array([cx, f + .29, 2.95]); M = [xf(m, np.eye(3), AXIS * [1, 1, 0]) for m in M]
    for x, y, z in B: M.append(box([x - .02, f - .02, z - .02], [x + .02, f + .1, z + .02], 'black'))
    return M
def finger_mesh(s):
    """s = -1 left, +1 right; x = 0 is the pad surface"""
    a, b = sorted((0, s * .03)); c, d = sorted((s * .03, s * .10)); e, f = sorted((s * .05, s * .17))
    return [box([a, .0, 0], [b, .25, .42], 'pad'), box([c, 0, 0], [d, .25, .5], 'black'), box([e, .03, .42], [f, .22, .72], 'black')]


def hand_rot(rpy):
    f = lambda r: Ro.from_euler('xyz', np.asarray(r) * 100, degrees=True)
    return (f(rpy) * f(RPY0).inv()).as_matrix()


# ---------------------------------------------------------------- rasteriser
def raster(meshes, cam, ss, base=None):
    """z-buffer. returns depth (inf = empty), material index, normal"""
    n = cam.size * ss
    if base is None: Z = np.full((n, n), np.inf); I = np.full((n, n), -1, np.int16); N = np.zeros((n, n, 3), np.float32)
    else: Z, I, N = (a.copy() for a in base)
    for V, F, mat in meshes:
        P = cam.proj(V); uv = P[:, :2] * ss - .5; iz = 1 / P[:, 2]; A, B, C = (uv[F[:, k]] for k in range(3))
        W = V[F]; nr = np.cross(W[:, 1] - W[:, 0], W[:, 2] - W[:, 0]); nr /= np.linalg.norm(nr, axis=1, keepdims=True) + 1e-12
        den = (B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (C[:, 0] - A[:, 0]) * (B[:, 1] - A[:, 1])
        T = uv[F]; lo = np.maximum(np.ceil(T.min(1)), 0).astype(int); hi = np.minimum(np.floor(T.max(1)), n - 1).astype(int)
        flip = ((W[:, 0] - cam.C) * nr).sum(1) > 0; nr[flip] *= -1; mi = MAT[mat]
        for k in np.nonzero((abs(den) > 1e-9) & (hi >= lo).all(1) & (P[F, 2] > .5).all(1))[0]:
            x = np.arange(lo[k, 0], hi[k, 0] + 1); y = np.arange(lo[k, 1], hi[k, 1] + 1)[:, None]
            a, b, c = A[k], B[k], C[k]
            w1 = ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (y - a[1])) / den[k]
            w2 = ((b[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b[1] - a[1])) / den[k]; w0 = 1 - w1 - w2
            i0, i1, i2 = iz[F[k]]; inv = w0 * i0 + w1 * i1 + w2 * i2
            sl = np.s_[lo[k, 1]:hi[k, 1] + 1, lo[k, 0]:hi[k, 0] + 1]
            with np.errstate(divide='ignore'): z = 1 / inv
            m = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6) & (z < Z[sl])
            if m.any(): Z[sl][m] = z[m]; I[sl][m] = mi; N[sl][m] = nr[k]
    return Z, I, N


MATS = ['pot', 'potin', 'wood', 'white', 'black', 'metal', 'metal2', 'pad', 'counter', 'stove', 'post', 'front', 'sink', 'faucet', 'wall', 'floor', 'edge']
MAT = {m: i for i, m in enumerate(MATS)}


# ---------------------------------------------------------------- static scene
ZS = PAR.get('zs', -1.12)                                                   # sink floor
RC = .42                                                     # sink corner radius
def sink_outline(shrink=0., n=8):
    P = []
    for cx, cy, a0 in ((K['u1'] - RC, K['v1'] - RC, 0), (K['u0'] + RC, K['v1'] - RC, 90), (K['u0'] + RC, K['v0'] + RC, 180), (K['u1'] - RC, K['v0'] + RC, 270)):
        for a in np.radians(a0 + np.linspace(0, 90, n)): P.append((cx + (RC - shrink) * np.cos(a), cy + (RC - shrink) * np.sin(a)))
    return np.array(P)
XL, XR = K['cx'] - K['w'] - .25, K['cx'] + K['w'] + .25       # counter ends
def static_mesh():
    o = sink_outline(); n = len(o); M = []
    y0, y1 = K['yf'], K['yb']; c = o.mean(0); x0, x1 = XL, XR
    quad = lambda p, m: (np.array(p, float), np.array([(0, 1, 2), (0, 2, 3)]), m); u0, u1, v0, v1 = K['u0'], K['u1'], K['v0'], K['v1']
    for a0, b0, a1, b1 in ((x0, y0, u0, y1), (u1, y0, x1, y1), (u0, y0, u1, v0), (u0, v1, u1, y1)): M.append(quad([(a0, b0, H), (a1, b0, H), (a1, b1, H), (a0, b1, H)], 'counter'))
    for k, q in enumerate(((u1, v1), (u0, v1), (u0, v0), (u1, v0))):    # rounded corners of the hole
        p = o[k * n // 4:(k + 1) * n // 4]; M.append((np.vstack([np.c_[p, np.full(len(p), H)], [[*q, H]]]), np.array([(len(p), i, i + 1) for i in range(len(p) - 1)]), 'counter'))
    lv = [(0, H), (.03, H - .1), (.06, ZS + .15), (.2, ZS)]; V = np.vstack([np.c_[sink_outline(s), np.full(n, z)] for s, z in lv] + [[[*c, ZS]]]); F = []
    for k in range(len(lv) - 1):
        for i in range(n): a, b = k * n + i, k * n + (i + 1) % n; F += [(a, b, b + n), (a, b + n, a + n)]
    k = len(lv) - 1; F += [(k * n + i, k * n + (i + 1) % n, len(V) - 1) for i in range(n)]
    M.append((V, np.array(F), 'sink'))
    M.append(quad([(K['x0'], K['y0'], H + .012), (K['x1'], K['y0'], H + .012), (K['x1'], K['y1'], H + .012), (K['x0'], K['y1'], H + .012)], 'stove'))
    e = H - .2
    M += [quad([(x0, y0, e), (x1, y0, e), (x1, y0, H), (x0, y0, H)], 'edge'), quad([(x1, y0, e), (x1, y1, e), (x1, y1, H), (x1, y0, H)], 'edge')]
    M += [quad([(x0, y0 + .08, -5.), (x1, y0 + .08, -5.), (x1, y0 + .08, e), (x0, y0 + .08, e)], 'front'), quad([(x1, y0 + .08, -5.), (x1, y1, -5.), (x1, y1, e), (x1, y0 + .08, e)], 'edge')]
    M.append(box([POST[0] - .09, POST[1], H], [POST[0], POST[2], 5.5], 'post'))
    yw = K['yb'] + 1.2; 
    X, Y = np.meshgrid(np.arange(-20, 31.), np.arange(-6, 15.)); nx = X.shape[1]; V = np.c_[X.ravel(), np.full(X.size, yw), Y.ravel()]
    M.append((V, np.array([t for j in range(X.shape[0] - 1) for i in range(nx - 1) for a in [j * nx + i] for t in ((a, a + 1, a + nx), (a + 1, a + nx, a + nx + 1))]), 'wall'))
    X, Y = np.meshgrid(np.arange(-20, 31.), yw - np.arange(0, 17.)); nx = X.shape[1]; V = np.c_[X.ravel(), Y.ravel(), np.full(X.size, -6.)]
    M.append((V, np.array([t for j in range(X.shape[0] - 1) for i in range(nx - 1) for a in [j * nx + i] for t in ((a, a + 1, a + nx), (a + 1, a + nx, a + nx + 1))]), 'floor'))
    f = FAU; z = H
    M += [tube([(*f, z), (*f, z + .05)], [.27, .25], 'faucet', 20), tube([(*f, z + .05), (*f, z + .82)], .17, 'faucet', 16)]
    arc = [(f[0], f[1], z + .8), (f[0], f[1], z + 1.35)] + [(f[0] - .02 * (1 - np.cos(a)), f[1] - .24 * (1 - np.cos(a)), z + 1.35 + .28 * np.sin(a)) for a in np.linspace(.3, np.pi, 8)] + [(f[0] - .04, f[1] - .48, z + 1.05)]
    M.append(tube(arc, .085, 'faucet')); M.append(tube([(f[0] + .1, f[1], z + .52), (f[0] + .5, f[1], z + .52)], .11, 'faucet')); M.append(tube([(f[0] + .47, f[1], z + .22), (f[0] + .47, f[1], z + .82)], .04, 'faucet', 8))
    return M
_a = CAM.ground(24.2, 80); _b = CAM.ground(49.8, 65.4)
POST = ((_a[0] + _b[0]) / 2, _a[1], _b[1])
FAU = CAM.ground(179.3, 82)[:2]


# ---------------------------------------------------------------- physics
def geom_box(lo, hi, extra=''):
    lo, hi = np.array(lo) * .1, np.array(hi) * .1
    return '<geom type="box" pos="%g %g %g" size="%g %g %g" %s/>' % (*((lo + hi) / 2), *((hi - lo) / 2), extra)


def build(p, pot0):
    """pot0 = x, y, yaw on the counter"""
    n = 28; g = []; th = np.arange(n) * 2 * np.pi / n; w = .012; zb = .1; el = 'friction="%g .005 .0001" rgba=".3 .6 .7 1"' % p['mu_grip']; bot = 'priority="1" friction="%g .003 .0001"' % p['mu_table']
    for t in th:
        q = 'euler="0 0 %g"' % t; rm = (R1 + R0) / 2 - w
        rr = rm + w; g.append('<geom type="box" pos="%g %g %g" size="%g %g %g" %s %s/>' % (rm * np.cos(t) * .1, rm * np.sin(t) * .1, (HP + zb) * .05, w * .1, np.tan(np.pi / n) * rr * .1, (HP - zb) * .05, q, el))
        rr = R1 + .01; g.append('<geom type="box" pos="%g %g %g" size="%g %g %g" %s %s/>' % (rr * np.cos(t) * .1, rr * np.sin(t) * .1, (ZR - TR / 2) * .1, .0022, np.tan(np.pi / n) * (R1 + .03) * .1, TR * .05, q, el))
    g.append('<geom type="cylinder" pos="0 0 %g" size="%g %g" %s/>' % (.006, (R0 - .04) * .1, .006, bot))
    for s in (1, -1): a, b = sorted((s * (R1 - .02), s * LH)); g.append(geom_box((a, -WH, ZR - TR), (b, WH, ZR), el))
    stat = []; far = 3.; u0, u1, v0, v1 = K['u0'], K['u1'], K['v0'], K['v1']; tb = bot
    for lo, hi in (((-far, K['yf'], -5), (u0, K['yb'], H)), ((u1, K['yf'], -5), (XR, K['yb'], H)), ((u0, K['yf'], -5), (u1, v0, H)), ((u0, v1, -5), (u1, K['yb'], H))): stat.append(geom_box(lo, hi, tb))
    a = p['slope']; c = np.array([(u0 + u1) / 2, v0 + .7, p['zs']]) - .5 * np.array([0, -np.sin(a), np.cos(a)])   # sink floor, slopes down to the front
    stat.append('<geom type="box" pos="%g %g %g" size=".14 .22 .05" euler="%g 0 0" priority="2" friction="%g .003 .0001"/>' % (*(c * .1), a, p['mu_sink']))
    for sx, sy, x, y in ((1, 1, u0, v0), (-1, 1, u1, v0), (1, -1, u0, v1), (-1, -1, u1, v1)):    # sink corners
        d = RC * .29; c = np.array([x + sx * (d - .15), y + sy * (d - .15)])
        stat.append('<geom type="box" pos="%g %g %g" size=".015 .06 %g" euler="0 0 %g" %s/>' % (c[0] * .1, c[1] * .1, (H + p['zs']) * .05, (H - p['zs']) * .05, np.arctan2(sy, sx), tb))
    stat.append(geom_box((POST[0] - .18, POST[1], H), (POST[0], POST[2], 5)))
    stat.append('<geom type="cylinder" pos="%g %g %g" size=".017 .05"/>' % (FAU[0] * .1, FAU[1] * .1, (H + .5) * .1))
    fg = 'priority="2" friction="%g .01 .0001" mass=".015"' % p['mu_grip']; ft = 'priority="1" friction="%g .005 .0001" mass=".015"' % p['mu_tip']; e = .015
    fl = geom_box((-.03, .01, e), (0, .24, .5), fg) + geom_box((-.09, 0, 0), (-e, .25, .5), ft); fr = geom_box((0, .01, e), (.03, .24, .5), fg) + geom_box((e, 0, 0), (.09, .25, .5), ft)
    q = Ro.from_matrix(TILT).as_quat(); quat = '%g %g %g %g' % (q[3], q[0], q[1], q[2])
    return '''<mujoco><compiler angle="radian"/><option timestep=".001" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="4"/>
<default><geom condim="4" solref="%g 1" solimp=".95 .99 .0005" friction="%g .005 .0001"/></default><size memory="50M"/>
<worldbody>%s
<body name="pot" pos="%g %g %g" euler="0 0 %g"><freejoint/><inertial pos="0 0 %g" mass="%g" diaginertia="%g %g %g"/>%s</body>
<body name="hand" gravcomp="1"><inertial pos="0 0 .05" mass=".4" diaginertia=".001 .001 .001"/>
<joint name="hx" type="slide" axis="1 0 0"/><joint name="hy" type="slide" axis="0 1 0"/><joint name="hz" type="slide" axis="0 0 1"/>
<joint name="rx" type="hinge" axis="1 0 0"/><joint name="ry" type="hinge" axis="0 1 0"/><joint name="rz" type="hinge" axis="0 0 1"/>
<body quat="%s" gravcomp="1"><geom type="box" pos="0 .016 .115" size=".045 .028 .05" mass=".1"/>
<body name="fl" gravcomp="1"><joint name="jl" type="slide" axis="1 0 0" damping="2"/>%s</body>
<body name="fr" gravcomp="1"><joint name="jr" type="slide" axis="1 0 0" damping="2"/>%s</body></body></body>
</worldbody>
<contact><exclude body1="fl" body2="fr"/><exclude body1="fl" body2="hand"/><exclude body1="fr" body2="hand"/></contact></mujoco>''' % (
        p['solref'], p['mu_table'], '\n'.join(stat), pot0[0] * .1, pot0[1] * .1, H * .1 + .0002, pot0[2], p['com'] * HP * .1, p['mass'], *(np.array([.0022, .0022, .0036]) * p['mass']), '\n'.join(g), quat, fl, fr)


def ref(t, state, p):
    """hand target (finger corner line, robot units) in continuous time"""
    fps = np.median(np.diff(t)) if len(t) > 1 else .2; o = np.array([.40 + 1.7 * (p['oz'] + 1.29) + p['dx'], .36 - 3.4 * (p['oz'] + 1.29) + p['dy'], p['oz']])   # finger tip, on its line of sight
    def f(tt):
        s = np.array([np.interp(tt - p['lag'] * fps, t, state[:, k]) for k in range(7)]); return CAM.C + p['rs'] * (s[:3] + o - CAM.C), s[3:6], s[6]
    return f


def simulate(t, state, pot0, p, sub=1):
    """returns per frame: pot pos, pot R, hand pos, hand R, left pad x, right pad x"""
    m = mujoco.MjModel.from_xml_string(build(p, pot0)); d = mujoco.MjData(m); f = ref(t, state, p); dt = m.opt.timestep
    jid = [m.joint(n).qposadr[0] for n in ('hx', 'hy', 'hz', 'rx', 'ry', 'rz', 'jl', 'jr')]; vid = [m.joint(n).dofadr[0] for n in ('hx', 'hy', 'hz', 'rx', 'ry', 'rz', 'jl', 'jr')]
    kp = np.array([p['kxy']] * 2 + [p['kz']] + [60.] * 3 + [p['kf']] * 2); kd = 2 * np.sqrt(kp * np.array([.6, .6, .6, .004, .004, .004, .04, .04])) ; m.dof_damping[vid] = kd
    def target(tt):
        x, r, o = f(tt); e = Ro.from_matrix(hand_rot(r)).as_euler('XYZ') if np.abs(r - RPY0).max() > 1e-3 else np.zeros(3)
        gap = p['g0'] + p['g1'] * o; return np.r_[x * .1, e, -gap * .05, gap * .05]
    ts = t - t[0]; N = int(round(ts[-1] / dt)) + 1; grid = t[0] + np.arange(0, N + 20, 10) * dt; G = np.array([target(x) for x in grid]); G[:, 3:6] = np.unwrap(G[:, 3:6], axis=0)
    d.qpos[jid] = G[0]; pb = m.body('pot').id; out = []; fi = 0; fm = p['fmax']
    for i in range(N + 1):
        tt = i * dt
        while fi < len(ts) and tt >= ts[fi] - 1e-9:
            q = d.qpos[jid]; mujoco.mj_kinematics(m, d); out.append((d.xpos[pb] * 10, d.xmat[pb].reshape(3, 3).copy(), q[:3] * 10, Ro.from_euler('XYZ', q[3:6]).as_matrix(), q[6] * 10, q[7] * 10)); fi += 1
        if fi >= len(ts): break
        k = i // 10; a = (i % 10) / 10; g = G[k] * (1 - a) + G[k + 1] * a; v = (G[k + 1] - G[k]) / (10 * dt)
        fo = kp * (g - d.qpos[jid]); fo[6:] = np.clip(fo[6:], -fm, fm); d.qfrc_applied[vid] = fo + kd * v
        mujoco.mj_step(m, d)
    while len(out) < len(t): out.append(out[-1])
    return out


def pose_meshes(o, pot=True, hand=True):
    M = []
    if pot: M += [xf(m, o[1], o[0]) for m in POTM]
    if hand:
        R = o[3] @ TILT; M += [xf(m, R, o[2]) for m in HANDM]
        M += [xf(m, R, o[2] + R[:, 0] * o[4]) for m in FL] + [xf(m, R, o[2] + R[:, 0] * o[5]) for m in FR]
    return M
POTM, HANDM, FL, FR = pot_mesh(), hand_mesh(), finger_mesh(-1), finger_mesh(1)


# ---------------------------------------------------------------- start pose of the pot from the first mask
def fit_pot(mask, state0, p):
    f = ref(np.arange(2.), np.stack([state0] * 2), p); x, r, op = f(0.); gap = p['g0'] + p['g1'] * op
    _, I, _ = raster(pose_meshes((None, None, x, hand_rot(r), -gap / 2, gap / 2), pot=False), CAM, 1); free = cv2.dilate((I >= 0).astype(np.uint8), np.ones((3, 3))) == 0
    mask = mask.astype(np.float32); s = 4
    parts = [np.vstack([m[0] for m in POTM[:3]])] + [np.vstack([m[0]]) for m in POTM[3:]]
    def loss(q):
        c, sn = np.cos(q[2]), np.sin(q[2]); R = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]]); im = np.zeros((224 * s, 224 * s), np.uint8)
        for P in parts: cv2.fillConvexPoly(im, cv2.convexHull(np.round(CAM.proj(P @ R.T + [q[0], q[1], H])[:, :2] * s - .5).astype(np.int32)), 1)
        return (np.abs(cv2.resize(im.astype(np.float32), (224, 224), interpolation=cv2.INTER_AREA) - mask) * free).sum()
    y, xx = np.nonzero(mask); c0 = CAM.ground(xx.mean(), y.mean() + 1, H + .25)[:2]; best = None
    for a in np.arange(6) * np.pi / 6:
        q = np.r_[c0, a]; st = .15
        for _ in range(3):
            r = minimize(loss, q, method='Nelder-Mead', options=dict(initial_simplex=np.vstack([q] + [q + e for e in np.diag([st, st, 2 * st])]), maxfev=90)); q = r.x; st *= .5
        if best is None or r.fun < best.fun: best = r
    return best.x, best.fun


def masks(out):
    base = raster([m for m in static_mesh() if m[2] in ('counter', 'edge', 'front', 'faucet')], CAM, 2); P = []
    for o in out:
        _, I, _ = raster(pose_meshes(o), CAM, 2, base); P.append(cv2.resize(((I >= 0) & (I < 3)).astype(np.float32), (224, 224), interpolation=cv2.INTER_AREA) >= .5)
    return np.array(P)


def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; IN, OUT = a[:2]; os.makedirs(OUT, exist_ok=True)
    first = cv2.imread(os.path.join(IN, 'first.png')); m0 = cv2.imread(os.path.join(IN, 'mask_pot.png'), 0) > 127; r = np.load(os.path.join(IN, 'robot.npz')); t, st = r['t'].astype(float), r['state'].astype(float)
    pot0, e = fit_pot(m0, st[0], PAR); print('pot start', pot0, 'misfit px', e)
    out = simulate(t, st, pot0, PAR); P = masks(out); np.savez_compressed(os.path.join(OUT, 'masks.npz'), pot=P)
    if '--render' in sys.argv:
        import render; render.render(first, m0, out, OUT)


if __name__ == '__main__': main()
