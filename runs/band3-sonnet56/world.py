"""Scene: camera, robot kinematics and shapes, pillars, band initial state, rendering."""
import os, ctypes, numpy as np, cv2
from ctypes import c_int, c_double, c_void_p
HERE = os.path.dirname(os.path.abspath(__file__))
LIB = ctypes.CDLL(os.path.join(HERE, 'core.so'))
def ptr(a): return a.ctypes.data_as(c_void_p)

# ---------------- parameters (fitted on dev, overridden by params.json) ----------------
P0 = dict(
    # camera: rotation vector, translation, focal length (px)
    cr0=2.12275, cr1=2.18033, cr2=-0.17016, ct0=-0.00763, ct1=-0.22802, ct2=0.46565, f=626.31,
    xw=0.355, plen=0.0563, rc=0.01646, rs=0.0100, capt=0.008,
    # pillars: image position of the free end, and height z
    u1=193., v1=335., z1=0.030, u2=259., v2=347., z2=0.115, u3=446., v3=345., z3=0.080,
    zf=-0.068, rb=0.0025, width=0.011, mur=1.0, mup=0.4, muf=0.7,
    ks=0.35, kcomp=0.15, kb=0.012, damp=8.0, h=0.0005, Ls=1.0,
    jr=1.0, jgap=0.0, jang=1.1, jz=0.0, jx=0.0, jy=0.0, mx=0.08, my=0.005, mz=-0.028, mtilt=0.0, msx=0.023, msy=0.025, mid=1.0, armw=1.0, fw=1.0, ox=0.0, oy=0.0, oz=0.0, lag=0.0, thick=0.002, o0=0.0, o1=0.0, o2=0.0, o3=0.0, o4=0.0, kl=0.3, kd=0.15, kfar=0.0,
)

def camera(P):
    Rm = cv2.Rodrigues(np.array([P['cr0'], P['cr1'], P['cr2']]))[0]
    return Rm, np.array([P['ct0'], P['ct1'], P['ct2']]), P['f']

def project(cam, X):
    Rm, t, f = cam
    c = X @ Rm.T + t
    z = np.maximum(c[..., 2:], 1e-3)
    return np.concatenate([c[..., :2] / z * f + [320, 240], c[..., 2:]], -1)

def unproject(cam, uv, z):
    """Points where the pixel rays meet the plane of height z."""
    Rm, t, f = cam
    eye = -Rm.T @ t
    uv = np.atleast_2d(uv)
    d = np.c_[(uv - [320, 240]) / f, np.ones(len(uv))] @ Rm
    return eye + d * ((np.broadcast_to(z, len(uv)) - eye[2]) / d[:, 2])[:, None]

def pillars(P):
    cam = camera(P)
    xc = P['xw'] - P['plen']
    out = []
    for i in '123':
        X = unproject(cam, [P['u' + i], P['v' + i]], P['z' + i])[0]
        out.append([X[1], X[2], X[0], P['capt'], P['rs'], P['rc'], P['xw']])
    return np.array(out)

# ---------------- kinematics of the SO-101 (public model) ----------------
def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr], [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr], [-sp, cp*sr, cp*cr]])
CHAIN = [((0.0388353, 0, 0.0624), (np.pi, 0, -np.pi)),
         ((-0.0303992, -0.0182778, -0.0542), (-np.pi/2, -np.pi/2, 0)),
         ((-0.11257, -0.028, 0), (0, 0, np.pi/2)),
         ((-0.1349, 0.0052, 0), (0, 0, -np.pi/2)),
         ((0, -0.0611, 0.0181), (np.pi/2, 0.0486795, np.pi))]

def joint_offsets(P):
    return np.array([P['o%d' % i] for i in range(5)])

def fk(q):
    M = np.eye(4); out = []
    for (p, r), a in zip(CHAIN, np.radians(q)):
        T = np.eye(4); T[:3, :3] = _rpy(*r); T[:3, 3] = p
        Z = np.eye(4); Z[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        M = M @ T @ Z; out.append(M)
    return out

PIVOT = np.array([0.0202, 0.0, -0.0234])
def jaw_open(P, g):
    return np.radians((g - 1.3) * P['jang'])

def moving(P, pts, g):
    a = jaw_open(P, g)
    R = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    return (pts - PIVOT) @ R.T + PIVOT

def jaw_sections(P):
    # (z, x_inner, x_outer, half width in y) along each jaw, in the wrist-roll frame
    j = P['jgap']
    fixed = [(-0.035, -0.007, -0.028, .013), (-0.070, -0.006, -0.020, .009), (-0.104, -0.006, -0.0125, .004)]
    mov = [(-0.035, 0.008, 0.030, .012), (-0.070, 0.000, 0.015, .008), (-0.104, -0.006+j, 0.001+j, .004)]
    return fixed, mov

def robot_capsules(P, joints, grip):
    """Collision shape per frame: tapered capsules (n, K, 2, 3) and end radii (K, 2)."""
    fixed, mov = jaw_sections(P)
    off = np.array([P['jx'], P['jy'], P['jz']])
    local, radii, ism = [], [], []
    for secs, m in ((fixed, False), (mov, True)):
        for side in (-1, 1):
            pts, rr = [], []
            for z, xi, xo, hy in secs:
                r = max(abs(xo - xi) / 2, 0.003)
                r = min(r, 0.007) * P['jr']
                xc = xi + (r if m else -r)
                pts.append(np.array([xc, side * max(hy - r, 0.0015), z])); rr.append(r)
            for k in range(2):
                local.append((pts[k], pts[k+1])); radii.append((rr[k], rr[k+1])); ism.append(m)
    body = [((0, 0, -0.005), (-0.012, 0, -0.038), .019), ((0.022, 0, -0.022), (0.0, 0, -0.022), .014),
            ((P['mx'], P['my'] - 0.012, P['mz']), (P['mx'], P['my'] + 0.012, P['mz']), .014), ((0, 0, 0.045), (0, 0, -0.005), .022)]
    for a, b, r in body:
        local.append((np.array(a, float), np.array(b, float))); radii.append((r, r)); ism.append(False)
    local = np.array(local) + off
    out = np.zeros((len(joints), len(local), 2, 3))
    for i, (q, g) in enumerate(zip(joints, grip)):
        M = fk(q + joint_offsets(P))[-1]
        L = local.copy()
        L[ism] = moving(P, L[ism], g)
        out[i] = L @ M[:3, :3].T + M[:3, 3] + [P['ox'], P['oy'], P['oz']]
    return out, np.array(radii)

# ---------------- band initial state from the first mask ----------------
def centreline(mask, N):
    """Closed curve through a ring-shaped mask (elastic net), in pixels, plus local mask width."""
    pts = np.argwhere(mask)[:, ::-1].astype(float)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n > 2:   # drop tiny specks
        keep = np.flatnonzero(stats[:, 4] > 25); keep = keep[keep != 0]
        pts = np.argwhere(np.isin(lab, keep))[:, ::-1].astype(float)
    mid = (pts.min(0) + pts.max(0)) / 2
    ang = np.arctan2(*(pts - mid).T[::-1])
    a = np.linspace(-np.pi, np.pi, N, endpoint=False)
    rad = np.linalg.norm(pts - mid, axis=1)
    rr = np.full(N, np.nan)
    for i in range(N):
        s = np.abs(np.angle(np.exp(1j * (ang - a[i])))) < np.pi / N * 1.5
        if s.any(): rr[i] = np.median(rad[s])
    ok = ~np.isnan(rr)
    rr = np.interp(a, a[ok], rr[ok], period=2*np.pi)
    y = mid + rr[:, None] * np.c_[np.cos(a), np.sin(a)]
    def resample(y):
        c = np.r_[y, y[:1]]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
        t = np.linspace(0, s[-1], N, endpoint=False)
        return np.c_[np.interp(t, s, c[:, 0]), np.interp(t, s, c[:, 1])]
    for sig in np.geomspace(14, 2.5, 60):
        y = resample(y)
        d2 = ((pts[:, None] - y[None])**2).sum(-1)
        w = np.exp(-(d2 - d2.min(1, keepdims=True)) / (2 * sig**2))
        w /= w.sum(1, keepdims=True)
        G = w.sum(0)
        L = 2*np.eye(N) - np.roll(np.eye(N), 1, 0) - np.roll(np.eye(N), -1, 0)
        lam = G.mean() * 0.6 + 0.3
        y = np.linalg.solve(np.diag(G + 1e-3) + lam * L, w.T @ pts + 1e-3 * y)
    y = resample(y)
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    width = np.zeros(N)
    for i, p in enumerate(y):
        x0, y0 = np.clip(p.astype(int), [3, 3], [636, 476])
        width[i] = 2 * dt[y0-3:y0+4, x0-3:x0+4].max()
    width = np.convolve(np.r_[width[-2:], width, width[:2]], np.ones(5)/5, 'valid')
    return y, width

def init_band(P, mask, N=64, rows=3):
    cam = camera(P)
    uv, wpx = centreline(mask, N)
    Z = P['zf'] + P['rb']
    w = P['width']
    mpp = (-cam[0].T @ cam[1])[2] / cam[2]     # rough metres per pixel on the table
    flat = np.clip((wpx * mpp - 0.002) / w, 0, 1)   # 0: stands on edge, 1: lies flat
    zc = Z + 0.5 * w * np.sqrt(1 - flat**2)
    c = unproject(cam, uv, zc)
    tg = np.roll(c, -1, 0) - np.roll(c, 1, 0)
    tg /= np.linalg.norm(tg, axis=1, keepdims=True)
    nrm = np.c_[-tg[:, 1], tg[:, 0], np.zeros(N)]
    wdir = flat[:, None] * nrm + np.sqrt(1 - flat**2)[:, None] * np.array([0, 0, 1.])
    offs = np.linspace(-0.5, 0.5, rows) * w
    X = np.array([c + o * wdir for o in offs])
    # rest state: the same loop, unrolled with a constant flat width
    wrest = nrm
    rest = np.array([c + o * wrest for o in offs])
    return X.reshape(-1, 3), rest.reshape(-1, 3), N, rows

def simulate(P, t, joints, grip, mask):
    n = len(t)
    if P['lag']:
        joints = np.array([np.interp(t - P['lag'], t, j) for j in joints.T]).T
        grip = np.interp(t - P['lag'], t, grip)
    caps, rad = robot_capsules(P, joints, grip)
    init, rest, N, rows = init_band(P, mask)
    par = np.array([P[k] for k in ('zf', 'xw', 'rb', 'mur', 'mup', 'muf', 'ks', 'kcomp', 'kb', 'damp', 'h', 'Ls', 'kl', 'kd', 'kfar')], float)
    pil = np.ascontiguousarray(pillars(P))
    out = np.zeros((n, rows*N, 3))
    tt = np.ascontiguousarray(t, float)
    LIB.simulate(ptr(par), c_int(n), ptr(tt), c_int(len(rad)), ptr(np.ascontiguousarray(caps)), ptr(np.ascontiguousarray(rad, float)),
                 ptr(pil), c_int(rows), c_int(N), ptr(np.ascontiguousarray(init)), ptr(np.ascontiguousarray(rest)), ptr(out))
    return out.reshape(n, rows, N, 3)
