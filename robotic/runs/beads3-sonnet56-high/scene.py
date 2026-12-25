"""Robot kinematics, camera, robot/brush geometry and the bead simulation glue."""
import os, json, ctypes
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
C = json.load(open(os.path.join(HERE, 'calib.json')))


def rodrigues(w):
    """rotation vectors (...,3) -> matrices (...,3,3)"""
    w = np.asarray(w, float)
    th = np.linalg.norm(w, axis=-1)[..., None, None]
    k = w / (th[..., 0] + 1e-300)
    K = np.zeros(w.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K[..., 1, 0], K[..., 2, 0], K[..., 2, 1] = k[..., 2], -k[..., 1], k[..., 0]
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


# ------------------------------------------------------------------ camera
class Camera:
    def __init__(self, R, t, f, c, k1=0.0, size=224):
        self.R, self.t, self.f, self.c, self.k1, self.size = np.asarray(R, float), np.asarray(t, float), np.asarray(f, float), np.asarray(c, float), float(k1), size
        self.pos = -self.R.T @ self.t

    def project(self, X, near=0.04):
        Xc = X @ self.R.T + self.t
        z = np.maximum(Xc[..., 2], near)
        xy = Xc[..., :2] / z[..., None]
        r2 = np.minimum((xy ** 2).sum(-1, keepdims=True), 3.0)
        return self.f * xy * (1 + self.k1 * r2) + self.c

    def depth(self, X):
        return X @ self.R[2] + self.t[2]

    def rays(self, uv):
        xyd = (uv - self.c) / self.f
        xy = xyd.copy()
        for _ in range(20):
            xy = xyd / (1 + self.k1 * (xy ** 2).sum(-1, keepdims=True))
        d = np.concatenate([xy, np.ones(xy.shape[:-1] + (1,))], -1)
        return d @ self.R

    def on_plane(self, uv, z):
        d = self.rays(uv)
        s = (z - self.pos[2]) / d[..., 2]
        return self.pos + d * s[..., None]

    def packed(self):
        return np.array(list(self.R.ravel()) + list(self.t) + list(self.f) + list(self.c) + [self.k1], np.float32)


def recorded_camera():
    c = C['cam']
    return Camera(rodrigues(c['rv']), c['tv'], c['f'], c['c'], c['k1'])


# ------------------------------------------------------------------ robot
class Robot:
    """Poses of both arms at the video frame times, from the recorded joints and hand poses."""

    def __init__(self, data, lag):
        self.d = {k: np.asarray(data[k]) for k in data.keys()}
        self.n = len(self.d['t'])
        t = np.clip(np.arange(self.n) + lag, 0, self.n - 1)
        i = np.floor(t).astype(int)
        self.i, self.j, self.w = i, np.minimum(i + 1, self.n - 1), t - i
        self._hand, self._links = {}, {}

    def interp(self, key):
        a = self.d[key]
        w = self.w.reshape((-1,) + (1,) * (a.ndim - 1))
        return a[self.i] * (1 - w) + a[self.j] * w

    def hand(self, a):
        if a not in self._hand:
            name = 'left' if a == 'L' else 'right'
            Rb, tb = np.array(C['base'][a]['R']), np.array(C['base'][a]['t'])
            R = self.interp('hand_rot_' + name)
            u, _, vt = np.linalg.svd(R)
            self._hand[a] = (Rb @ (u @ vt), self.interp('hand_' + name) @ Rb.T + tb)
        return self._hand[a]

    def links(self, a):
        """world pose of links 0..6 (fitted product-of-exponentials model of the arm)"""
        if a not in self._links:
            name = 'left' if a == 'L' else 'right'
            x = np.array(C['kin'][name])
            q = self.interp('joints_' + name)
            Rb, tb = np.array(C['base'][a]['R']), np.array(C['base'][a]['t'])
            T = np.tile(np.eye(3), (self.n, 1, 1))
            p = np.zeros((self.n, 3))
            out = [(Rb @ T, p @ Rb.T + tb)]
            for j in range(6):
                w = x[6 * j:6 * j + 3]
                w = w / np.linalg.norm(w)
                c = x[6 * j + 3:6 * j + 6]
                Rj = rodrigues(w[None] * q[:, j:j + 1])
                p = p + np.einsum('nij,nj->ni', T, c - Rj @ c)
                T = T @ Rj
                out.append((Rb @ T, p @ Rb.T + tb))
            self._links[a] = out
        return self._links[a]


# ------------------------------------------------------------------ geometry
def prism(p0, p1, r, k=10):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    d = d / (np.linalg.norm(d) + 1e-9)
    a = np.cross(d, [0, 0, 1] if abs(d[2]) < 0.9 else [1, 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(d, a)
    t = np.arange(k) * 2 * np.pi / k
    ring = abs(r) * (np.cos(t)[:, None] * a + np.sin(t)[:, None] * b)
    return np.vstack([p0 + ring, p1 + ring])


def box(c, h):
    c, h = np.asarray(c, float), np.abs(h)
    return np.array([c + h * np.array((i, j, k)) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])


def prim_vertices(kind, p):
    p = np.asarray(p, float)
    return prism(p[0:3], p[3:6], p[6]) if kind == 'cyl' else box(p[0:3], p[3:6])


def arm_vertices(robot, a):
    """list of (name, colour, (n,k,3) world vertices) of the convex parts of one arm"""
    links = robot.links(a)
    hand = robot.hand(a)
    out = []
    for name, link, kind, col, p in C['prims']:
        V = prim_vertices(kind, p)
        R, t = hand if link == 6 else links[link]
        out.append((name, col, np.einsum('nij,kj->nki', R, V) + t[:, None]))
    return out


# brush outline in its own plane: u across the width, v from the bristle tip towards the handle (metres)
FERRULE = np.array([(-.049, .033), (.049, .033), (.046, .060), (-.046, .060)])
WOOD = np.array([(-.046, .059), (.046, .059), (.045, .064), (.027, .079), (.019, .095), (.012, .110), (.011, .165),
                 (-.011, .165), (-.012, .110), (-.018, .095), (-.027, .079), (-.045, .064)])
BR_TIP_HALF, BR_ROOT_HALF, BR_LEN = .055, .049, .033
THICK = {'ferrule': .016, 'wood': .010, 'bristle': .014}


def brush_axes(a):
    o, u, v, n = [np.array(x) for x in C['brush'][a]]
    return o, u, v, n


def brush_solids(robot, a):
    """rigid parts of the brush (wood handle, ferrule): world vertices (n,2 faces,k,3)"""
    o, u, v, n = brush_axes(a)
    R, t = robot.hand(a)
    out = {}
    for name, poly in (('wood', WOOD), ('ferrule', FERRULE)):
        X = o + poly[:, :1] * u + poly[:, 1:] * v
        V = np.stack([X + n * THICK[name] / 2, X - n * THICK[name] / 2])
        out[name] = np.einsum('mij,skj->mski', R, V) + t[:, None, None]
    return out


def strand_points(robot, a, ns, prm):
    """roots and straight-rest tips of the bristle strands: (n, ns, 3) each, world.
    Also returns the contact-geometry correction (calibration error left after fitting the camera)."""
    o, u, v, n = brush_axes(a)
    R, t = robot.hand(a)
    s = np.linspace(-1, 1, ns)[:, None]
    k = a.lower()
    du, dv, dn = prm['du_' + k], prm['dv_' + k], prm['dn_' + k]
    skew, twist = prm['skew_' + k], prm['twist_' + k]
    root = o + u * (s * BR_ROOT_HALF * prm['width'] + du) + v * (BR_LEN + dv * prm['rootfollow'] + skew * s) + n * (dn + twist * s)
    tip = o + u * (s * BR_TIP_HALF * prm['width'] + du) + v * (BR_LEN - BR_LEN * prm['blen'] + dv + skew * s) + n * (dn + twist * s)
    uneven = np.random.default_rng(11 if a == 'L' else 12).uniform(-1, 1, (ns, 1))
    tip = tip + v * (uneven * prm['rough'])
    shift = np.array([prm['dx_' + k], prm['dy_' + k], prm['dz_' + k]])
    base = np.array(C['base'][a]['t'])
    c, sn = np.cos(prm['yaw_' + k]), np.sin(prm['yaw_' + k])
    Y = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1.0]])
    out, corr = [], []
    for pts in (root, tip):
        W0 = np.einsum('mij,sj->msi', R, pts) + t[:, None]
        W = (W0 - base) @ Y.T + base + shift
        W[..., 0] *= 1 + prm['kx']
        W[..., 1] *= 1 + prm['ky']
        # residual table tilt / height error of this arm, linear in the position on the table
        W[..., 2] += prm['sx_' + k] * W[..., 0] + prm['sy_' + k] * W[..., 1]
        out.append(W)
        corr.append(W - W0)
    return out[0], out[1], corr[0], corr[1]


# ------------------------------------------------------------------ simulation
_lib = None


def lib():
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(os.path.join(HERE, 'beads.so'))
    return _lib


def fp(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def initial_beads(mask, cam, prm):
    """fill the red area of the first frame with a few layers of spheres resting on the table"""
    r, zt = prm['radius'], prm['ztable']
    rng = np.random.default_rng(int(prm.get('seed', 1)))
    m = (mask > 0).astype(np.uint8)
    if not m.any():
        return np.zeros((0, 3), np.float32)
    up = cv2.resize(m * 255, None, fx=4, fy=4, interpolation=cv2.INTER_LINEAR)
    dist = cv2.distanceTransform((up > 127).astype(np.uint8), cv2.DIST_L2, 5) / 4.0
    outside = cv2.distanceTransform((up <= 127).astype(np.uint8), cv2.DIST_L2, 5) / 4.0
    sd = dist - outside
    ys, xs = np.nonzero(m)
    P = cam.on_plane(np.stack([xs, ys], 1).astype(float), zt + r)
    lo, hi = P.min(0)[:2] - 0.01, P.max(0)[:2] + 0.01
    sp = 2 * r * prm['spacing']
    out = []
    nl = prm['layers']
    for k in range(int(np.ceil(nl))):
        frac = min(1.0, nl - k)
        ox, oy = [(0, 0), (.5, .29), (0, .58)][k % 3]
        ny = np.arange(lo[1] + oy * sp, hi[1], sp * np.sqrt(3) / 2)
        pts = []
        for row, y in enumerate(ny):
            xx = np.arange(lo[0] + (ox + .5 * (row % 2)) * sp, hi[0], sp)
            pts.append(np.stack([xx, np.full(len(xx), y)], 1))
        pts = np.vstack(pts)
        pts = pts + rng.uniform(-1, 1, pts.shape) * sp * prm['jitter']
        z = zt + r + k * 1.65 * r
        X = np.column_stack([pts, np.full(len(pts), z)])
        uv = cam.project(X)
        q = np.clip(np.round(uv * 4 + 1.5).astype(int), 0, 224 * 4 - 1)
        keep = sd[q[:, 1], q[:, 0]] >= prm['erode'] + k * prm['taper']
        if frac < 1:
            keep &= rng.random(len(X)) < frac
        out.append(X[keep])
    return np.vstack(out).astype(np.float32)


def bead_radii(n, prm):
    u = np.random.default_rng(7).uniform(-1, 1, n)
    return (prm['radius'] * (1 + prm['rvar'] * u)).astype(np.float32)


def run_physics(robot, pos0, rad, prm):
    ns = int(prm['nstrands'])
    roots, tips, stiffmul, corr = [], [], [], []
    for a in 'LR':
        r, t, cr, ct = strand_points(robot, a, ns, prm)
        roots.append(r)
        tips.append(t)
        stiffmul.append(np.ones(ns) * (prm['stiffL'] if a == 'L' else 1.0))
        corr.append((cr, ct))
    roots = np.ascontiguousarray(np.concatenate(roots, 1), np.float32)
    tips = np.ascontiguousarray(np.concatenate(tips, 1), np.float32)
    stiffmul = np.concatenate(stiffmul).astype(np.float32)
    n, nf = len(pos0), robot.n
    par = np.array([prm['radius'], prm['ztable'], prm['mu_table'], prm['mu_bead'], prm['mu_brush'], prm['stiff'], prm['yield'],
                    prm['rb'], prm['drag'], prm['damp'], prm['substeps'], prm['iters'], 0.1, prm['curve'], prm['cohesion'], prm['creach'], prm['stick'], prm['down']], np.float32)
    pos = np.zeros((nf, n, 3), np.float32)
    bt = np.zeros((nf, 2 * ns, 3), np.float32)
    bm = np.zeros((nf, 2 * ns, 3), np.float32)
    pos0 = np.ascontiguousarray(pos0, np.float32)
    lib().simulate(ctypes.c_int(n), fp(pos0), fp(rad), ctypes.c_int(nf), ctypes.c_int(2 * ns), fp(roots), fp(tips), fp(stiffmul), fp(par), fp(pos), fp(bt), fp(bm))
    # The contact offsets are a fitted correction of the contact geometry only: the bristles are drawn (masks and
    # videos) where the camera calibration puts the brush, so that they stay attached to its ferrule.
    strands = {}
    for i, a in enumerate('LR'):
        s = slice(i * ns, (i + 1) * ns)
        cr, ct = corr[i]
        strands[a] = (roots[:, s] - cr, bm[:, s] - (cr + ct) / 2, bt[:, s] - ct)
    return pos, strands


def bead_coverage(cam, pos, rvis):
    rvis = np.ascontiguousarray(rvis, np.float32)
    cov = np.zeros((224, 224), np.float32)
    p = np.ascontiguousarray(pos, np.float32)
    cp = cam.packed()
    lib().render_beads(ctypes.c_int(len(p)), fp(p), fp(cp), fp(rvis), fp(cov))
    return cov


class Occluder:
    """silhouette of the robot (arms, brushes) in the recorded camera"""

    def __init__(self, robot, cam):
        self.n = robot.n
        self.polys = [[] for _ in range(self.n)]
        for a in 'LR':
            for name, col, W in arm_vertices(robot, a):
                q = np.round(cam.project(W, near=0.06) * 8).astype(np.int32)
                vis = cam.depth(W).max(1) > 0.06
                for f in np.nonzero(vis)[0]:
                    self.polys[f].append(q[f])
            for name, W in brush_solids(robot, a).items():
                q = np.round(cam.project(W) * 8).astype(np.int32)
                k = q.shape[2]
                for f in range(self.n):
                    for j in range(k):
                        self.polys[f].append(np.array([q[f, 0, j], q[f, 0, (j + 1) % k], q[f, 1, (j + 1) % k], q[f, 1, j]]))
                    self.polys[f].append(('poly', q[f, 0]))
                    self.polys[f].append(('poly', q[f, 1]))
        self.strands = None

    def add_strands(self, cam, strands):
        self.strands = [[np.round(cam.project(x.astype(float)) * 8).astype(np.int32) for x in strands[a]] for a in 'LR']

    def mask(self, f, thick=1):
        m = np.zeros((224, 224), np.uint8)
        for p in self.polys[f]:
            if isinstance(p, tuple):
                cv2.fillPoly(m, [p[1]], 1, 8, 3)
            elif len(p):
                cv2.fillConvexPoly(m, cv2.convexHull(p), 1, 8, 3)
        if self.strands is not None:
            for root, mid, tip in self.strands:
                for A, B in ((root, mid), (mid, tip)):
                    for j in range(len(A[f]) - 1):
                        quad = np.array([A[f, j], A[f, j + 1], B[f, j + 1], B[f, j]])
                        cv2.fillConvexPoly(m, quad, 1, 8, 3)
        return m > 0


def simulate(data, mask0, prm, frames=None):
    """full run; returns (masks of the chosen frames, bead positions, strands, robot, occluder)"""
    cam = recorded_camera()
    robot = Robot(data, C['lag'] + prm['dlag'])
    # red pixels of the first frame that lie on the robot itself (the stripe on the right brush) are not beads
    occ = Occluder(robot, cam)
    on_robot = cv2.dilate(occ.mask(0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    pos0 = initial_beads(np.where(on_robot, 0, mask0), cam, prm)
    rad = bead_radii(len(pos0), prm)
    robot.bead_radius = rad
    pos, strands = run_physics(robot, pos0, rad, prm)
    occ.add_strands(cam, strands)
    fr = range(robot.n) if frames is None else frames
    masks = np.zeros((len(fr), 224, 224), bool)
    for k, f in enumerate(fr):
        cov = bead_coverage(cam, pos[f], rad * (prm['rvis'] / prm['radius']))
        if prm['blur'] > 0.05:   # the camera and its segmentation see a slightly blurred image
            cov = cv2.GaussianBlur(cov, (0, 0), prm['blur'])
        o = occ.mask(f)
        if prm['occ_erode'] > 0.5:
            o = cv2.erode(o.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        masks[k] = (cov > prm['thr']) & ~o
    return masks, pos, strands, robot, occ


DEFAULT = dict(
    radius=0.0035, ztable=-0.03, spacing=1.0, layers=2.0, erode=0.6, taper=1.0,
    mu_table=0.5, mu_bead=0.3, mu_brush=0.3, stiff=8.0, stiffL=1.0, **{'yield': 0.3}, rb=0.004, drag=0.0001, damp=3.0, curve=0.3,
    substeps=20, iters=2, nstrands=20,
    width=1.0, blen=1.0, rootfollow=0.0,
    du_l=0.0, dv_l=0.0, dn_l=0.0, du_r=0.0, dv_r=0.0, dn_r=0.0,
    dx_l=0.0, dy_l=0.0, dz_l=0.0, dx_r=0.0, dy_r=0.0, dz_r=0.0,
    sx_l=0.0, sy_l=0.0, sx_r=0.0, sy_r=0.0,
    skew_l=0.0, skew_r=0.0, twist_l=0.0, twist_r=0.0, yaw_l=0.0, yaw_r=0.0, kx=0.0, ky=0.0,
    dlag=0.0, rvis=0.0038, thr=0.45, occ_erode=0.0, jitter=0.12, rvar=0.0, cohesion=0.0, creach=0.5, rough=0.0, stick=0.0, down=1.0, blur=0.0)


def load_params():
    p = dict(DEFAULT)
    f = os.path.join(HERE, 'params.json')
    if os.path.exists(f):
        p.update(json.load(open(f)))
    return p
