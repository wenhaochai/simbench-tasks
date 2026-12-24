"""Scene model: camera and arm calibration, robot geometry, rope start state from the first frame, masks."""
import os, json, ctypes, numpy as np, cv2
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
HERE = os.path.dirname(os.path.abspath(__file__))
C = json.load(open(HERE + '/calib.json'))
P = json.load(open(HERE + '/params.json')) if os.path.exists(HERE + '/params.json') else {}
DEFAULT = dict(dx=0., dy=0., dz=0., dth=0., ext=0.001, kg=0.0006, g0=2.5, rf=0.0042, spread=0.008, lag=0.0,
               kb=0.08, kt=0.08, mug=0.6, muf=1.0, damp=4.0, soft=0.5, tors=0.5, srat=1.2, bdamp=0.1,
               curv=0.8, rscale=0.95, beadm=3.0, beadr=1.0, dt=0.002, iters=4, body_r=0.018, pad=0.003, smooth=5)
def params(over=None):
    p = dict(DEFAULT); p.update(P); p.update(over or {}); return p

lib = ctypes.CDLL(HERE + '/core.so')
_d = np.ctypeslib.ndpointer(np.float64, flags='C'); _i = np.ctypeslib.ndpointer(np.int32, flags='C')
lib.simulate.argtypes = [ctypes.c_int, _d, _d, _d, _d, _d, ctypes.c_int, _d, _d, _d, ctypes.c_double, _d]
lib.raster.argtypes = [ctypes.c_int, _d, _i, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]

# ---------- camera (frame = the paper: x along its far edge, y towards the viewer, z into the table) ----------
CAM = np.array(C['cam']); F = CAM[0]; Rc = cv2.Rodrigues(CAM[1:4])[0]; tc = CAM[4:7]
th, tx, ty, tz = C['reg'][:4]
_c, _s = np.cos(th), np.sin(th)
M = np.diag([1., -1., -1.]) @ np.array([[_c, _s, 0], [-_s, _c, 0], [0, 0, 1]])   # base -> paper
T = np.array([tx, ty, tz])
R = Rc @ M; t = tc - R @ T                    # base -> camera
CENTER = -R.T @ t

def project(X, cam=None):
    Rr, tt, f = cam or (R, t, F)
    Y = X @ Rr.T + tt
    z = np.maximum(Y[..., 2], 0.02)
    return np.stack([Y[..., 0] / z * f + 320, Y[..., 1] / z * f + 240, Y[..., 2]], -1)

def rays(uv):
    d = np.c_[(uv[:, 0] - 320) / F, (uv[:, 1] - 240) / F, np.ones(len(uv))]
    return d @ R                              # in base frame

def on_plane(uv, z):
    d = rays(uv); s = (z - CENTER[2]) / d[:, 2]
    return CENTER + d * s[:, None]

# ---------- arm ----------
def arm(joints_deg, offsets=True):
    """joint positions and hand frame for every row of joints"""
    p = np.array(C['fk']); sg = C['sg']
    J = np.radians(joints_deg)
    if offsets: J = J + np.r_[C['reg'][4:8], 0]
    pan, q1, q2, q3, roll = J.T
    x0, y0, phi0, r0, z0, L1, o1, L2, o2, lx, lz, o3 = p[:12]
    phi = sg[0] * pan + phi0
    t1 = sg[1] * q1 + o1; t2 = t1 + sg[2] * q2 + o2; t3 = t2 + sg[3] * q3 + o3
    zero = 0 * phi
    er = np.stack([np.cos(phi), np.sin(phi), zero], 1); lat = np.stack([-np.sin(phi), np.cos(phi), zero], 1); ez = np.array([0, 0, 1.])
    d = lambda a: np.cos(a)[:, None] * er + np.sin(a)[:, None] * ez
    base = np.array([x0, y0, 0.])
    sh = base + r0 * er + z0 * ez
    el = sh + L1 * d(t1); wr = el + L2 * d(t2)
    hand = wr + np.cos(t3)[:, None] * lx * er + np.sin(t3)[:, None] * lx * ez + lz * d(t3 + np.pi / 2)
    a = t3 + np.arctan2(lz, lx)
    ax = d(a); up = d(a + np.pi / 2)
    jr = -roll + 3.138
    n = np.cos(jr)[:, None] * lat + np.sin(jr)[:, None] * up
    return dict(base=np.tile(base, (len(J), 1)), sh=sh, el=el, wr=wr, hand=hand, ax=ax, n=n, m=np.cross(ax, n), er=er, lat=lat)

def tool_poses(rob, p):
    """world poses of the two finger capsules and the gripper body; the only thing the robot does to the rope"""
    t_ = rob['t']
    tq = t_ + p['lag']
    J = np.stack([np.interp(tq, t_, rob['joints'][:, k]) for k in range(5)], 1)
    g = np.interp(tq, t_, rob['gripper'])
    A = arm(J)
    c, s = np.cos(p['dth']), np.sin(p['dth'])
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    off = np.array([p['dx'], p['dy'], p['dz']])
    rot = lambda v: v @ Rz.T
    hand = rot(A['hand']) + off; ax = rot(A['ax']); n = rot(A['n'])
    sep = np.maximum(p['kg'] * (g - p['g0']), 0) + 2 * p['rf']
    out = []
    m = np.cross(ax, n)
    for side in (-1, 1):                              # two capsules side by side make one flat finger pad
        for sg in (-1, 1):
            tip = hand + ax * p['ext'] + n * (sg * sep / 2)[:, None] + m * (side * p['pad'])
            base = tip - ax * 0.055 + sg * n * p['spread']
            out += [tip, base]
    out += [hand - ax * 0.075, hand - ax * 0.12]
    out = np.stack(out, 1)
    out[..., 2] = np.maximum(out[..., 2], 0.001)      # a finger cannot go into the table
    return out

# ---------- rope start state ----------
def centreline(mask):
    """pixel path through the rope mask, end to end, along its ridge"""
    n_, lab, stat, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    big = 1 + np.argmax(stat[1:, 4])
    # join small pieces (split by thresholding) to the main one
    m = mask.astype(np.uint8)
    if n_ > 2: m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n_, lab, stat, _ = cv2.connectedComponentsWithStats(m, 8)
    big = 1 + np.argmax(stat[1:, 4]); m = lab == big
    dist = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    pts = np.argwhere(m); idx = -np.ones(m.shape, int); idx[tuple(pts.T)] = np.arange(len(pts))
    I, J, W, U = [], [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        q = pts + (dy, dx)
        ok = (q[:, 0] >= 0) & (q[:, 0] < 480) & (q[:, 1] >= 0) & (q[:, 1] < 640)
        a = np.arange(len(pts))[ok]; q = q[ok]; b = idx[tuple(q.T)]; a = a[b >= 0]; b = b[b >= 0]
        L = np.hypot(dy, dx)
        cost = L * (1 / (dist[tuple(pts[a].T)] + .3) ** 3 + 1 / (dist[tuple(pts[b].T)] + .3) ** 3)
        I += [a, b]; J += [b, a]; W += [cost, cost]; U += [np.full(len(a), L)] * 2
    I, J = np.concatenate(I), np.concatenate(J)
    G = coo_matrix((np.concatenate(W), (I, J)), (len(pts),) * 2).tocsr()
    Gu = coo_matrix((np.concatenate(U), (I, J)), (len(pts),) * 2).tocsr()
    far = lambda s: np.where(np.isfinite(d := dijkstra(Gu, indices=s)), d, -1).argmax()
    a = far(0); b = far(a); a = far(b)
    _, pre = dijkstra(G, indices=a, return_predecessors=True)
    path = [b]
    while path[-1] != a and pre[path[-1]] >= 0: path.append(pre[path[-1]])
    path = pts[path][:, ::-1].astype(float)
    return path, dist, m

def rope_init(first_bgr, mask, p, n_part=None):
    path, dist, m = centreline(mask)
    k = np.ones(5) / 5
    sm = np.stack([np.convolve(np.pad(path[:, i], 2, 'edge'), k, 'valid') for i in range(2)], 1)
    iu = np.clip(path.round().astype(int), 0, [639, 479])
    hw = dist[iu[:, 1], iu[:, 0]]
    gray = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2GRAY).astype(float)
    dark = ((gray < 75) & (mask | m)).astype(np.float32)
    dk = cv2.blur(dark, (9, 9))[iu[:, 1], iu[:, 0]]
    # to 3-D: each path point at the height of its own radius above the table
    r = np.full(len(sm), 0.005)
    for _ in range(3):
        X = on_plane(sm, r)
        depth = (X @ R.T + t)[:, 2]
        r = np.clip((hw - 0.3) * depth / F, 0.0025, 0.009)
    # the ends of the mask are the rope surface: pull in by one radius
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
    s0, s1 = min(r[:8].max() * .7, s[-1] * .1), s[-1] - min(r[-8:].max() * .7, s[-1] * .1)
    L = s1 - s0
    n = n_part or int(np.clip(round(L / 0.008) + 1, 12, 60))
    u = np.linspace(s0, s1, n)
    Xp = np.stack([np.interp(u, s, X[:, i]) for i in range(3)], 1)
    win = L / (n - 1) / 2
    rad = np.array([np.mean(r[np.abs(s - v) <= win + 1e-3]) for v in u])
    bead = np.array([np.mean(dk[np.abs(s - v) <= win + 1e-3]) for v in u])
    isbead = bead > max(0.12, bead.max() * 0.6)
    w_ = int(p['smooth']) | 1
    if w_ > 1:                                        # the rest shape should not copy pixel noise
        Xp = np.stack([np.convolve(np.pad(Xp[:, i], w_ // 2, 'reflect', reflect_type='odd'), np.ones(w_) / w_, 'valid') for i in range(3)], 1)
    rad = rad * p['rscale']
    rad[isbead] = np.maximum(rad[isbead], 0.0075 * p['beadr'])
    Xp[:, 2] = np.maximum(Xp[:, 2], rad)
    # equal segment lengths
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Xp, axis=0), axis=1))]
    Xp = np.stack([np.interp(np.linspace(0, s[-1], n), s, Xp[:, i]) for i in range(3)], 1)
    mass = (rad / np.mean(rad)) ** 2
    mass[isbead] *= p['beadm']
    return Xp, rad, 1 / mass, isbead

def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])

def frames_of(X, curv):
    d = np.diff(X, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]
    def arc(a, b):
        q = np.r_[1 + a @ b, np.cross(a, b)]; return q / np.linalg.norm(q)
    q = [arc(np.array([0, 0, 1.]), d[0])]
    for i in range(1, len(d)): q.append(qmul(arc(d[i-1], d[i]), q[-1]))
    q = np.array(q)
    rest = np.zeros((len(d) - 1, 4))
    for i in range(len(d) - 1):
        r = qmul(q[i] * [1, -1, -1, -1], q[i+1])
        if r[0] < 0: r = -r
        r = (1 - curv) * np.array([1., 0, 0, 0]) + curv * r
        rest[i] = r / np.linalg.norm(r)
    return q, rest

def simulate(first_bgr, mask, rob, p):
    X, rad, invm, isbead = rope_init(first_bgr, mask, p)
    q, rest = frames_of(X, p['curv'])
    tool = np.ascontiguousarray(tool_poses(rob, p), np.float64)
    nf = len(rob['t'])
    out = np.zeros((nf, len(X), 3))
    P_ = np.array([p['dt'], p['iters'], p['kb'], p['kt'], p['mug'], p['muf'], p['damp'], p['soft'], p['rf'], p['tors'], p['srat'], p['bdamp']], float)
    err = lib.simulate(len(X), np.ascontiguousarray(X), np.ascontiguousarray(q), np.ascontiguousarray(rad), np.ascontiguousarray(invm),
                       np.ascontiguousarray(rest), nf, np.ascontiguousarray(rob['t'], np.float64), tool.reshape(-1), P_, p['body_r'], out)
    if err: raise RuntimeError('simulation failed %d' % err)
    return out, rad, isbead

# ---------- robot geometry (triangles with colours, BGR) ----------
WHITE, BLACK, GREEN, GREY, PCB = (206, 214, 218), (30, 28, 28), (50, 130, 100), (120, 122, 125), (70, 120, 40)
_BOXF = [(0,1,3,2), (4,6,7,5), (0,4,5,1), (2,3,7,6), (0,2,6,4), (1,5,7,3)]
def prism(p0, p1, e1, e2, w0, h0, w1=None, h1=None):
    w1 = w0 if w1 is None else w1; h1 = h0 if h1 is None else h1
    v = [p + e1 * a * w / 2 + e2 * b * h / 2 for p, w, h in ((p0, w0, h0), (p1, w1, h1)) for a in (-1, 1) for b in (-1, 1)]
    v = np.array(v)
    return [v[[f[0], f[1], f[2]]] for f in _BOXF] + [v[[f[0], f[2], f[3]]] for f in _BOXF]

def robot_mesh(A, g, p, k, static=False, column=True):
    """triangles (n,3,3) and colours (n,3) of the arm at frame k"""
    T_, C_ = [], []
    def add(tr, col): T_.extend(tr); C_.extend([col] * len(tr))
    hand, ax, n, m, lat = A['hand'][k], A['ax'][k], A['n'][k], A['m'][k], A['lat'][k]
    sh, el, wr, base, er = A['sh'][k], A['el'][k], A['wr'][k], A['base'][k], A['er'][k]
    sep = max(p['kg'] * (g - p['g0']), 0) + 0.009
    for s in (-1, 1):
        tip = hand + n * s * sep / 2 + ax * 0.002
        mid = tip - ax * 0.035 + n * s * 0.007
        top = tip - ax * 0.066 + n * s * 0.011
        add(prism(tip, mid, n, m, .006, .007, .012, .013), WHITE)
        add(prism(mid, top, n, m, .012, .013, .017, .022), WHITE)
        for side in (-1, 1):   # green tape on both broad faces
            o = m * side
            a_, b_, c_ = tip - ax * .006 + o * .0043, mid + o * .0073 + n * .0048, mid + o * .0073 - n * .0048
            add([np.array([a_, b_, c_])], GREEN)
    add(prism(hand - ax * .062, hand - ax * .100, n, m, .048, .030), WHITE)
    add(prism(hand - ax * .068, hand - ax * .095, n, m, .022, .034), BLACK)
    mid_w = hand - ax * .115
    add(prism(hand - ax * .100, mid_w, n, m, .032, .034), WHITE)
    add(prism(mid_w, wr, n, m, .026, .040), BLACK)
    side = lambda a, b: np.cross(lat, (b - a) / np.linalg.norm(b - a))
    for a, b in ((el, wr), (sh, el)):
        add(prism(a, b, lat, side(a, b), .046, .030), WHITE)
        u = (b - a) / np.linalg.norm(b - a)
        for c in (a, b): add(prism(c - u * .016, c + u * .016, lat, side(a, b), .052, .036), BLACK if c is b else WHITE)
    ez = np.array([0, 0, 1.])
    if column: add(prism(base + ez * .06, sh + ez * .015, er, lat, .045, .060), WHITE)
    if static:
        e1, e2 = np.array([1., 0, 0]), np.array([0, 1., 0])
        add(prism(base + ez * .0, base + ez * .012, e1, e2, .11, .12), PCB)
        add(prism(base + ez * .012, base + ez * .062, e1, e2, .072, .090), WHITE)
    return np.array(T_), np.array(C_, np.int32)

def robot_depth(rob, p):
    """per frame depth image of the arm, cropped to what the camera sees; for hiding the rope"""
    A = arm(rob['joints'])
    out = []
    ids = np.zeros(1, np.int32)
    for k in range(len(rob['t'])):
        tri, col = robot_mesh(A, rob['gripper'][k], p, k)
        S = np.ascontiguousarray(project(tri.reshape(-1, 3)).reshape(-1, 9))
        S = np.ascontiguousarray(S[(S[:, 2::3] > 0.05).all(1)])
        z = np.full((480, 640), 1e3, np.float32)
        lib.raster(len(S), S, np.zeros((len(S), 3), np.int32), 640, 480, z.ctypes.data, None, None)
        out.append(z)
    return out

def rope_mask(X, rad, zr=None, grow=0.0):
    S = np.nan_to_num(project(np.clip(np.nan_to_num(X), -3, 3)))
    u, v, z = np.clip(S[:, 0], -2000, 2000), np.clip(S[:, 1], -2000, 2000), S[:, 2]
    rp = np.clip(rad * F / np.maximum(z, .05) + grow, 0.6, 60)
    img = np.zeros((480, 640), np.float32)
    zm = (z[:-1] + z[1:]) / 2
    for i in np.argsort(-zm):
        if z[i] < .05 or z[i+1] < .05: continue
        if max(u[i], u[i+1]) < -40 or min(u[i], u[i+1]) > 680 or max(v[i], v[i+1]) < -40 or min(v[i], v[i+1]) > 520: continue
        a = (u[i], v[i]); b = (u[i+1], v[i+1]); dx, dy = b[0]-a[0], b[1]-a[1]; L = (dx*dx+dy*dy) ** .5 + 1e-9
        nx, ny = -dy / L, dx / L
        poly = np.array([(a[0]+nx*rp[i], a[1]+ny*rp[i]), (b[0]+nx*rp[i+1], b[1]+ny*rp[i+1]),
                         (b[0]-nx*rp[i+1], b[1]-ny*rp[i+1]), (a[0]-nx*rp[i], a[1]-ny*rp[i])])
        val = float(zm[i] - rad[i])
        cv2.fillConvexPoly(img, (poly * 16).astype(np.int32), val, 8, 4)
        for c, rr in ((a, rp[i]), (b, rp[i+1])):
            cv2.circle(img, (int(round(c[0]*16)), int(round(c[1]*16))), int(round(rr*16)), val, -1, 8, 4)
    m = img > 0
    if zr is not None: m &= img < zr
    return m
