"""Geometry, robot kinematics, camera and a small convex ray caster (no OpenGL needed)."""
import json, os
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
W_IMG, H_IMG = 640, 480


def load_params(path=None):
    with open(path or os.path.join(HERE, 'params.json')) as f:
        return json.load(f)


# ------------------------------------------------------------------ robot kinematics (public WidowX AI model)
AXES = np.array([[0, 0, 1], [0, 1, 0], [0, -1, 0], [0, -1, 0], [0, 0, -1], [1, 0, 0]], float)
OFFS = np.array([[0, 0, .05525], [.02, 0, .04825], [-.264, 0, 0], [.245, 0, .06], [.06775, 0, 0], [.03751, 0, 0]])
HAND = np.array([.14751, 0, 0])


def base_pose(P, side):
    if side == 'left':
        return np.eye(3), np.zeros(3)
    b = P['base_right']
    return Rot.from_euler('ZYX', [b['yaw'], b['pitch'], b['roll']]).as_matrix(), np.array([b['x'], b['y'], b['z']])


def link_frames(P, side, Q):
    """world rotation (n,3,3) and origin (n,3) of base + 6 links for joint rows Q (n,6)"""
    B, t = base_pose(P, side)
    n = len(Q)
    R = np.tile(B, (n, 1, 1)); p = np.tile(t, (n, 1))
    out = [(R, p)]
    for i in range(6):
        p = p + R @ OFFS[i]
        R = R @ Rot.from_rotvec(Q[:, i:i + 1] * AXES[i]).as_matrix()
        out.append((R, p))
    return out


# ------------------------------------------------------------------ shapes: every solid is a convex point set
def box(x0, x1, y0, y1, z0, z1):
    return np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)


def prism(poly, axis, a, b):
    """extrude a 2D polygon along `axis` from a to b (poly gives the two other coordinates in order)"""
    r = []
    for c in (a, b):
        for u, v in poly:
            r.append(np.insert(np.array([u, v], float), axis, c))
    return np.array(r)


def cyl(axis, c, r, a, b, n=10):
    th = np.arange(n) * 2 * np.pi / n
    return prism([(c[0] + r * np.cos(t), c[1] + r * np.sin(t)) for t in th], axis, a, b)


NFLAP = 2


def flap_line(P):
    """where the bending part of the right wall starts: y along the wall, z of its foot"""
    f = P['foam']; return float(np.clip(f.get('fy', .17), f['ry1'] + .006, f['ry2'] - .006)), float(np.clip(f.get('fz', .02), .004, .06))


def flap_pose(P, R, p, th):
    """pose of the flap when it is bent by th about its foot line (body y axis)"""
    h = np.array([(P['foam']['xrf'] + P['foam']['xo']) / 2, 0, flap_line(P)[1]]); c, s = np.cos(th), np.sin(th); Q = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return R @ Q, p + R @ (h - Q @ h)


def foam_world(P, solids, R, p, th=0.):
    """world solids of the box at pose R, p with flap angle th"""
    R2, p2 = flap_pose(P, R, p, th); n = len(solids) - NFLAP
    return [S.world(R, p) if i < n else S.world(R2, p2) for i, S in enumerate(solids)]


def foam_parts(P):
    """foam box, body frame: x left->right wall, y near->far, z up when it lies flat; origin = near-left-bottom corner"""
    g = P['foam']
    L, W, H, H2 = g['L'], g['W'], g['H'], g['H2']
    c = g['round']
    y1, y2, zn = g['yn1'], g['yn2'], g['zn']
    xs, xw, xp1, xp2, hp, hf = g['xs'], g['xw'], g['xp1'], g['xp2'], g['hp'], g['hf']
    xr, yn, hl = g['xr'], g['ynear'], g['hl']
    S = []
    # left wall: base strip under the notch, near part, far part (outer edges slightly rounded)
    fy, fz = flap_line(P)
    S.append(box(0, xw, 0, L, 0, zn))
    xb, zb = g.get('xb', .002), g.get('zb', .002)                               # bevel along the outer top edge
    S.append(np.vstack([prism([(c, 0), (xw, 0), (xw, y1 - c), (xw - c, y1), (0, y1), (0, c)], 2, zn, H - zb),
                        prism([(xb, 0), (xw, 0), (xw, y1 - c), (xb, y1 - c)], 2, H - .001, H)]))
    y3, xd = g.get('y3', y2 + .001), g.get('xd', .01)                             # shallow step beside the notch
    S.append(prism([(0, y3), (xs, y3), (xs, L), (0, L)], 2, zn, g['Hf'])); S.append(box(xd, xs, y2, y3 + .001, zn, g['Hf']))
    S.append(box(xs, xw, y2, L - .01, zn, hl))
    # channel floors with their through holes
    h1, h2 = g['yh1'], g['yh2']
    S.append(box(xw, xp1, 0, h1, 0, hl)); S.append(box(xw, xp1, h2, L, 0, hf))
    S.append(box(xp2, xr, 0, h1, 0, hf)); S.append(box(xp2, xr, h2, g['Lc'], 0, hf))
    # middle block, near rim, right wall
    S.append(box(xp1, xp2, 0, g['Lp'], 0, hp))
    xq = g['xq']
    S.append(box(xq, xr, 0, yn, hf, H2))
    a, b = g['ry1'], g['ry2']
    e = g['cut']; S.append(np.vstack([prism([(xr, 0), (W - c, 0), (W, c), (W, a), (xr, a)], 2, 0, H2 - e), prism([(xr, 0), (W - e, 0), (W - e * .6, a), (xr, a)], 2, H2 - .001, H2)]))
    S.append(box(xr, g['xm'], a, fy, 0, g['rzn'])); S.append(box(g['xrf'], g['xo'], fy, g['Lr'], 0, fz))
    # last NFLAP parts: far end of the right wall, an elastic flap (see physics)
    S.append(box(xr, g['xm'], fy, b, fz, g['rzn'])); S.append(box(g['xrf'], g['xo'], b, g['Lr'], fz, g['hr']))
    return S


def robot_parts(P, side):
    """list of (link index, vertices, name); link 6 = hand (frame moved to the point between the finger tips)"""
    f = P['finger_' + side]
    out = []
    h = HAND
    # fingers: wedges that end in a short blade
    for sg in (1, -1):
        d = f['gap']; x1 = f['x']; zc = f['z']; w = f['w']
        x0 = -.072
        v = [[x1, sg * d, zc - w], [x1, sg * d, zc + w], [x1, sg * (d + .003), zc - w], [x1, sg * (d + .003), zc + w],
             [x0, sg * d, zc - w - .003], [x0, sg * d, zc + w + .003], [x0, sg * (d + f['b']), zc - w - .003], [x0, sg * (d + f['b']), zc + w + .003]]
        out.append((6, np.array(v) + h, 'finger'))
    for l, n, k, p in P['robot_shapes']:
        V = box(*p) if k == 'b' else cyl(int(p[0]), (p[1], p[2]), p[3], p[4], p[5])
        out.append((l, V + h if l == 6 else V, n))
    return out


# ------------------------------------------------------------------ camera
class Camera:
    def __init__(s, R, c, f, cx, cy, k1=0., k2=0., w=W_IMG, h=H_IMG, scale=1.):
        s.R, s.c, s.f, s.cx, s.cy, s.k1, s.k2 = np.asarray(R, float), np.asarray(c, float), f * scale, cx * scale, cy * scale, k1, k2
        s.w, s.h = int(w * scale), int(h * scale)
        o = .5 * scale - .5 if scale != 1 else 0.
        u, v = np.meshgrid((np.arange(s.w) - s.cx - o) / s.f, (np.arange(s.h) - s.cy - o) / s.f)
        x, y = u.copy(), v.copy()
        for _ in range(6):
            r2 = x * x + y * y; d = 1 + k1 * r2 + k2 * r2 * r2; x, y = u / d, v / d
        s.rays = (np.stack([x, y, np.ones_like(x)], -1) @ s.R).astype(np.float32)      # world directions, depth 1

    def project(s, X):
        Y = (X - s.c) @ s.R.T
        z = np.maximum(Y[..., 2:], 1e-3); u = Y[..., :2] / z; r2 = (u ** 2).sum(-1, keepdims=True)
        u = u * (1 + s.k1 * r2 + s.k2 * r2 * r2)
        return u * s.f + np.array([s.cx, s.cy]), Y[..., 2]


def real_camera(P, scale=1.):
    c = P['camera']
    return Camera(Rot.from_rotvec(c['rotvec']).as_matrix(), c['pos'], c['f'], 320 + c['px'], 240 + c['py'], c['k1'], c['k2'], scale=scale)


# ------------------------------------------------------------------ convex solids and ray casting
class Solid:
    def __init__(s, V):
        s.V = np.asarray(V, float); h = ConvexHull(s.V)
        eq = np.unique(np.round(h.equations, 6), axis=0)
        s.n, s.d = eq[:, :3], eq[:, 3]          # inside: n.x + d <= 0

    def world(s, R, p):
        n = s.n @ R.T
        return n, s.d - n @ p, s.V @ R.T + p


def cast(cam, solids, zbuf, idbuf, nbuf=None, ids=None, roi=None):
    """solids: list of (n,d,V) in the world. Keeps the nearest hit in zbuf (depth) / idbuf / nbuf."""
    for k, (n, d, V) in enumerate(solids):
        uv, z = cam.project(V)
        if z.min() < .05: continue
        x0, y0 = np.floor(uv.min(0)).astype(int); x1, y1 = np.ceil(uv.max(0)).astype(int) + 1
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, cam.w), min(y1, cam.h)
        if roi is not None: x0, y0, x1, y1 = max(x0, roi[0]), max(y0, roi[1]), min(x1, roi[2]), min(y1, roi[3])
        if x0 >= x1 or y0 >= y1: continue
        D = cam.rays[y0:y1, x0:x1]
        num = -(n @ cam.c + d); den = D @ n.T.astype(np.float32)
        front = num < 0                              # camera outside of this plane
        tin = np.full(D.shape[:2], -1e9, np.float32); arg = np.zeros(D.shape[:2], np.int16); tout = np.full(D.shape[:2], 1e9, np.float32)
        for j in range(len(d)):
            dj = den[..., j]
            if front[j]:
                t = np.where(dj < -1e-9, num[j] / np.minimum(dj, -1e-9), 1e9).astype(np.float32)
                m = t > tin; tin[m] = t[m]; arg[m] = j
            else:
                t = np.where(dj > 1e-9, num[j] / np.maximum(dj, 1e-9), 1e9).astype(np.float32)
                np.minimum(tout, t, out=tout)
        zb = zbuf[y0:y1, x0:x1]
        m = (tin <= tout) & (tin > 0) & (tin < zb)
        if not m.any(): continue
        zb[m] = tin[m]; idbuf[y0:y1, x0:x1][m] = k if ids is None else ids[k]
        if nbuf is not None: nbuf[y0:y1, x0:x1][m] = n[arg[m]]
