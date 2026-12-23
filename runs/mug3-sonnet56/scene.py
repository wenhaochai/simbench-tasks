"""Scene constants (fitted to the dev videos), geometry, camera and start-state fit."""
import numpy as np, cv2
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Rot

# camera: x_cam = R x_world + t ; pixel = F * x/z + (320,180)
CAM_R = Rot.from_rotvec([2.39349, -0.85622, 0.19414]).as_matrix()
CAM_T = np.array([0.32830, -0.54405, 1.20999])
F = 375.19
ZT = 0.0059                      # table height in the arm base frame
LAG = -1.7                       # video frame k shows robot row k+LAG
MUG = dict(rt=.04215, rb=.04009, H=.0822, hd=.0252, hw=.0191, hz=.0088)
TREE = dict(half=.0733, base_h=.0182, post=.0145, post_h=.36, branch_r=.0062, base_yaw=1.544,
            br=[(.3063, 4.671, .368, .0909), (.2241, -.061, .256, .0877),     # height, azimuth, elevation, length
                (.1531, 1.458, .399, .0819), (.1439, 4.318, .184, .0766)])
TREE_YAW = -1.515
# TREE['br'] is what one camera view gives and is used to locate the tree. The second branch, on which the
# mug is hung, has a poorly determined depth: its values below were fitted by running the simulation on dev.
BR_SIM = [TREE['br'][0], (.2015, .035, .22, .082)] + TREE['br'][2:]
FINGER_L, FINGER_OFF = .236, .0018   # finger tip below the flange, sideways offset

def project(X):
    Xc = X @ CAM_R.T + CAM_T
    return F * Xc[:, :2] / Xc[:, 2:] + [320, 180]

def backproject(uv, z):
    C = -CAM_R.T @ CAM_T
    d = CAM_R.T @ np.r_[(np.asarray(uv) - [320, 180]) / F, 1]
    return C + d * (z - C[2]) / d[2]

# ---------------- convex parts (vertex arrays) ----------------
def box(c, half, R=np.eye(3)):
    s = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    return (s * half) @ np.asarray(R).T + c

def cyl(p, q, r, n=16, r2=None):
    p, q = np.asarray(p, float), np.asarray(q, float)
    z = (q - p) / np.linalg.norm(q - p)
    x = np.cross(z, [1, 0, 0] if abs(z[0]) < .9 else [0, 1, 0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c = np.outer(np.cos(a), x) + np.outer(np.sin(a), y)
    return np.vstack([p + r * c, q + (r if r2 is None else r2) * c])

def mug_radius(z):
    return MUG['rb'] + (MUG['rt'] - MUG['rb']) * z / MUG['H']

def handle_segments():
    """(p, q, thickness) in the handle's x-z plane."""
    H, r = MUG['H'], mug_radius
    zt = H - MUG['hz']; o = r(zt) + MUG['hd']
    pts = [(r(zt) - .002, zt), (o, zt), (o, .55 * H), (r(0) + MUG['hd'] * .55, .22 * H), (r(.08 * H) - .001, .08 * H)]
    segs = [(p, q, .007) for p, q in zip(pts[:-1], pts[1:])]
    segs.append(((r(.52 * H) - .002, .52 * H), (o, .55 * H), .006))
    return segs

def mug_parts(wall=.003, n=32):
    """Convex pieces of the hollow mug, origin at the bottom centre, handle along +x."""
    H = MUG['H']; parts = []
    a = np.linspace(0, 2 * np.pi, n + 1)
    for a0, a1 in zip(a[:-1], a[1:]):
        v = []
        for z in (0, H):
            for r in (mug_radius(z), mug_radius(z) - wall):
                v += [[r * np.cos(a0), r * np.sin(a0), z], [r * np.cos(a1), r * np.sin(a1), z]]
        parts.append(np.array(v))
    parts.append(cyl([0, 0, 0], [0, 0, .004], MUG['rb'] - wall * .5, n))
    for (x1, z1), (x2, z2), th in handle_segments():
        v = np.array([x2 - x1, z2 - z1]); v /= np.linalg.norm(v); nx, nz = -v[1] * th / 2, v[0] * th / 2
        parts.append(np.array([[x + s * nx, sy * MUG['hw'] / 2, z + s * nz] for x, z in ((x1, z1), (x2, z2))
                               for s in (-1, 1) for sy in (-1, 1)]))
    return parts

def tree_parts(px, py, yaw, br=None):
    o = np.array([px, py, ZT]); hb = TREE['base_h']
    Ry = lambda a: Rot.from_euler('z', a).as_matrix()
    parts = [box(o + [0, 0, hb / 2], [TREE['half']] * 2 + [hb / 2], Ry(yaw + TREE['base_yaw'])),
             box(o + [0, 0, (hb + TREE['post_h']) / 2], [TREE['post'], TREE['post'], (TREE['post_h'] - hb) / 2], Ry(yaw))]
    branches = []
    for z, az, el, L in (BR_SIM if br is None else br):
        d = np.array([np.cos(yaw + az), np.sin(yaw + az), 0])
        J = o + TREE['post'] * d + [0, 0, z]
        E = J + L * (np.cos(el) * d + [0, 0, np.sin(el)])
        branches.append((J - .008 * d, E))
    parts += [cyl(J, E, TREE['branch_r'], 12) for J, E in branches]
    return parts, branches

# ---------------- start state from the first frame ----------------
def silhouette(parts, R=np.eye(3), t=np.zeros(3)):
    im = np.zeros((360, 640), np.uint8)
    for P in parts:
        Xc = (P @ R.T + t) @ CAM_R.T + CAM_T
        if Xc[:, 2].min() < .05:
            continue
        uv = F * Xc[:, :2] / Xc[:, 2:] + [320, 180]
        cv2.fillConvexPoly(im, cv2.convexHull((uv * 8).astype(np.int32)), 1, 8, 3)
    return im > 0

def iou(a, b):
    return (a & b).sum() / max(1, (a | b).sum())

def fit_mug(mask):
    """(x, y, yaw) of the upright mug on the table that best covers the mask."""
    solid = [cyl([0, 0, 0], [0, 0, MUG['H']], MUG['rb'], 32, MUG['rt'])] + mug_parts()[-5:]
    loss = lambda p: 1 - iou(silhouette(solid, Rot.from_euler('z', p[2]).as_matrix(), np.array([p[0], p[1], ZT])), mask)
    c = backproject(np.argwhere(mask).mean(0)[::-1], ZT + MUG['H'] * .55)
    start = sorted(((loss([c[0], c[1], y]), y) for y in np.linspace(-np.pi, np.pi, 48, endpoint=False)))[:3]
    best = None
    for _, y in start:
        p0 = np.array([c[0], c[1], y])
        sim = [p0] + [p0 + d for d in np.diag([.015, .015, .25])]
        r = minimize(loss, p0, method='Nelder-Mead', options=dict(initial_simplex=sim, maxiter=250, xatol=1e-4, fatol=1e-5))
        if best is None or r.fun < best.fun:
            best = r
    return best.x, 1 - best.fun

def wood_mask(img):
    h = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((h[..., 0] >= 10) & (h[..., 0] <= 32) & (h[..., 1] > 55) & (h[..., 2] > 130)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
    if n <= 1:
        return None
    return lab == 1 + np.argmax(st[1:, 4])

def fit_tree(img):
    """(x, y, yaw) of the mug tree from the colour of its wood."""
    default = np.array([-.643, -.074, TREE_YAW])
    m = wood_mask(img)
    if m is None or m.sum() < 800:
        return default, 0.
    loss = lambda p: 1 - iou(silhouette(tree_parts(*p, br=TREE['br'])[0]), m) + .05 * ((p[2] - TREE_YAW) / .3) ** 2
    # the base is the widest, lowest part of the wood
    ys, xs = np.nonzero(m); low = ys > ys.max() - 45
    uv = [(xs[low].min() + xs[low].max()) / 2, ys.max() - 30]
    c = backproject(uv, ZT + TREE['base_h'])
    cands = [np.array([c[0] + dx, c[1] + dy, TREE_YAW + dw]) for dx in (-.03, 0, .03) for dy in (-.03, 0, .03) for dw in (-.15, 0, .15)]
    best = None
    for p0 in sorted(cands, key=loss)[:2]:
        sim = [p0] + [p0 + d for d in np.diag([.02, .02, .12])]
        r = minimize(loss, p0, method='Nelder-Mead', options=dict(initial_simplex=sim, maxiter=300, xatol=1e-4, fatol=1e-6))
        if best is None or r.fun < best.fun:
            best = r
    q = iou(silhouette(tree_parts(*best.x, br=TREE['br'])[0]), m)
    return (best.x, q) if q > .3 else (default, q)

# ---------------- UR5 kinematics ----------------
def fk(q):
    d = [.089159, 0, 0, .10915, .09465, .0823]; a = [0, -.425, -.39225, 0, 0, 0]
    al = [np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0]
    T = np.eye(4); out = [T]
    for qi, di, ai, li in zip(q, d, a, al):
        c, s, ca, sa = np.cos(qi), np.sin(qi), np.cos(li), np.sin(li)
        T = T @ np.array([[c, -s * ca, s * sa, ai * c], [s, c * ca, -c * sa, ai * s], [0, sa, ca, di], [0, 0, 0, 1]])
        out.append(T)
    return out
