"""Towel-folding simulator.  python sim.py IN OUT [--render]"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, json, ctypes as ct, subprocess, tempfile
import numpy as np, cv2

cv2.setNumThreads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
CAL = json.load(open(os.path.join(HERE, 'calib.json')))
PAR = json.load(open(os.path.join(HERE, 'params.json'))) if os.path.exists(os.path.join(HERE, 'params.json')) else {}
DEF = dict(substeps=80, iters=2, mu_table=0.5, mu_finger=1.0, mu_self=0.6, stretch=0.9, shear=0.5, bend=0.03,
           radius=0.004, self_dist=0.011, air=1.0, table_z=-0.008, damp=0.1, spacing=0.017,
           fing_x=0.02, fing_len=0.07, fing_z=0.0, fing_hz=0.012, fing_th=0.007, open=0.038, squeeze=0.0012,
           dxl=0.0, dyl=0.0, dxr=0.0, dyr=0.0, delay=0.0)
DEF.update(PAR)

# ---- arm kinematics (fitted to the recorded hand positions; exact to 1e-11 m) ----
OFF = np.array([[0, 0, -0.4137], [0.02, -0.0768, 0.5177], [-0.264, 0.0785, 0], [0.245, 0.0181, 0.06],
                [0.074, -0.0198, -0.0058], [0.8991, 0, 0.0058], [-0.7291, 0, 0]])
AX = np.array([[0, 0, 1], [0, 1, 0], [0, -1, 0], [0, -1, 0], [0, 0, -1], [1, 0, 0]], float)


def rodr(a, q):
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * K @ K


def chain(q, side, P):
    """World pose (R, p) of the base, the six joints' child links; last entry = hand frame."""
    bx, by, yaw = CAL['base_' + side]
    bx += P['dx' + side[0]]; by += P['dy' + side[0]]
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    p = np.array([bx, by, 0.0]) + R @ OFF[0]
    out = [(R, p)]
    for k in range(6):
        R = R @ rodr(AX[k], q[k])
        out.append((R, p))
        p = p + R @ OFF[k + 1]
    out.append((out[-1][0], p))      # hand point
    return out


# ---- camera ----
CR = cv2.Rodrigues(np.array(CAL['rvec']))[0]
CT = np.array(CAL['tvec'])
F = CAL['f']


def project(X, R=CR, t=CT, f=F):
    c = (X - t) @ R
    return f * c[..., :2] / c[..., 2:] + [320, 240]


def backproject(uv, z):
    d = np.c_[(uv[:, 0] - 320) / F, (uv[:, 1] - 240) / F, np.ones(len(uv))] @ CR.T
    return CT + d * ((z - CT[2]) / d[:, 2])[:, None]


# ---- towel start state from the first mask ----
def quad_from_mask(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    for e in np.linspace(1, 60, 240):
        q = cv2.approxPolyDP(hull, e, True)
        if len(q) <= 4:
            break
    if len(q) != 4:
        q = cv2.boxPoints(cv2.minAreaRect(c)).reshape(4, 1, 2)
    q = q.reshape(4, 2).astype(float)
    pts = c.reshape(-1, 2).astype(float)
    ang = np.arctan2(*(q - q.mean(0)).T[::-1])
    q = q[np.argsort(ang)]           # tl, tr, br, bl (image coordinates)
    lines = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        d = (b - a) / np.linalg.norm(b - a)
        s = (pts - a) @ d / np.linalg.norm(b - a)
        dist = np.abs((pts - a) @ np.array([-d[1], d[0]]))
        sel = pts[(s > 0.06) & (s < 0.94) & (dist < 8)]
        if len(sel) < 10:
            sel = np.array([a, b])
        vx, vy, x0, y0 = cv2.fitLine(sel.astype(np.float32), cv2.DIST_HUBER, 0, .01, .01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
    out = []
    for i in range(4):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        M = np.c_[d1, -d2]
        if abs(np.linalg.det(M)) < 0.1:
            out.append(q[i]); continue
        out.append(p1 + d1 * np.linalg.solve(M, p2 - p1)[0])
    out = np.array(out)
    return np.where(np.linalg.norm(out - q, axis=1, keepdims=True) < 15, out, q)


def init_cloth(mask, P):
    z = P['table_z'] + P['radius']
    q = backproject(quad_from_mask(mask), z)
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    nx = int(np.clip(round(w / P['spacing']), 8, 60)) + 1
    ny = int(np.clip(round(h / P['spacing']), 6, 50)) + 1
    u = np.linspace(0, 1, nx)[None, :, None]
    v = np.linspace(0, 1, ny)[:, None, None]
    X = (q[0] * (1 - u) + q[1] * u) * (1 - v) + (q[3] * (1 - u) + q[2] * u) * v
    return nx, ny, X.reshape(-1, 3)


# ---- colliders: two fingers and the gripper body of each arm, placed only by the recorded robot motion ----
def boxes_for(rob, P):
    T = len(rob['t'])
    B = np.zeros((T, 6, 15), np.float32)
    for a, side in enumerate(('left', 'right')):
        J, G = rob['joints_' + side], rob['gripper_' + side]
        for f in range(T):
            R, p = chain(J[f], side, P)[-1]
            g = float(np.clip(G[f], 0, 1))
            shut = P['radius'] - P['squeeze']
            inner = shut + (P['open'] - shut) * (1 - g)
            items = []
            for s in (1, -1):
                c = [P['fing_x'] - P['fing_len'] / 2, s * (inner + P['fing_th']), P['fing_z']]
                items.append((c, [P['fing_len'] / 2, P['fing_th'], P['fing_hz']]))
            items.append(([P['fing_x'] - P['fing_len'] - 0.025, 0, 0.005], [0.025, 0.062, 0.022]))
            for k, (c, h) in enumerate(items):
                B[f, 3 * a + k] = np.r_[p + R @ c, R.ravel(), h]
    return B


def load_core():
    so = os.path.join(HERE, 'core.so')
    try:
        lib = ct.CDLL(so)
    except OSError:
        so = os.path.join(tempfile.mkdtemp(), 'core.so')
        subprocess.check_call(['g++', '-O3', '-ffast-math', '-shared', '-fPIC', os.path.join(HERE, 'core.cpp'), '-o', so])
        lib = ct.CDLL(so)
    lib.simulate.restype = ct.c_int
    lib.raster.restype = None
    return lib


LIB = None


def ptr(a):
    return a.ctypes.data_as(ct.c_void_p)


def run(mask, rob, P):
    """One forward simulation from the first frame to the last."""
    global LIB
    LIB = LIB or load_core()
    nx, ny, X = init_cloth(mask, P)
    X = np.ascontiguousarray(X, np.float32)
    t = np.asarray(rob['t'], float)
    T = len(t)
    B = boxes_for(rob, P)
    if P['delay']:            # recorded robot state vs camera exposure offset (s)
        ts = np.clip(t + P['delay'], t[0], t[-1])
        i = np.clip(np.searchsorted(t, ts, 'right') - 1, 0, T - 2)
        w = ((ts - t[i]) / (t[i + 1] - t[i]))[:, None, None]
        B = np.ascontiguousarray(B[i] * (1 - w) + B[i + 1] * w, np.float32)
    par = np.array([P[k] for k in ('substeps', 'iters', 'mu_table', 'mu_finger', 'mu_self', 'stretch', 'shear',
                                   'bend', 'radius', 'self_dist', 'air', 'table_z', 'damp')], np.float32)
    out = np.zeros((T, nx * ny, 3), np.float32)
    dtf = float(np.median(np.diff(t))) if T > 1 else 0.1
    n = LIB.simulate(nx, ny, ptr(X), T, 6, ptr(B), ptr(par), ct.c_float(dtf), ptr(out))
    if n < T:
        out[n:] = out[n - 1]
    return nx, ny, out


# ---- geometry for drawing ----
def hull_tris(pts):
    """Triangles of a prism given as two matching rings (pts: 2 x n x 3)."""
    a, b = pts
    n = len(a)
    tr = []
    for i in range(n):
        j = (i + 1) % n
        tr += [(a[i], a[j], b[j]), (a[i], b[j], b[i])]
    for i in range(1, n - 1):
        tr += [(a[0], a[i], a[i + 1]), (b[0], b[i + 1], b[i])]
    return tr


def box(c, h):
    c, h = np.array(c, float), np.array(h, float)
    ring = np.array([[0, -1, -1], [0, 1, -1], [0, 1, 1], [0, -1, 1]])
    return np.array([c + ring * h + [-h[0], 0, 0], c + ring * h + [h[0], 0, 0]])


def tube(a, b, r, n=10):
    a, b = np.array(a, float), np.array(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    u = np.cross(d, [0, 0, 1] if abs(d[2]) < 0.9 else [1, 0, 0]); u /= np.linalg.norm(u)
    v = np.cross(d, u)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = r * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v)
    return np.array([a + ring, b + ring])


BLACK, WHITE, DARK, SILVER = (30, 29, 28), (205, 205, 208), (48, 46, 45), (170, 170, 175)
_LINKS = None


def links(P):
    global _LINKS
    if _LINKS is None:
        L = [(0, tube((0, 0, .41), (0, 0, .47), .055), BLACK), (1, tube((0, 0, .46), (.02, -.0, .52), .042), BLACK),
             (2, tube((0, 0, 0), (-.264, 0, 0), .027), WHITE), (2, tube((0, -.035, 0), (0, .035, 0), .045), BLACK),
             (3, tube((0, -.05, 0), (0, .05, 0), .047), BLACK), (3, box((.135, 0, .06), (.105, .028, .033)), WHITE),
             (3, tube((0, 0, 0), (.05, 0, .06), .03), BLACK),
             (4, tube((0, -.035, 0), (0, .035, 0), .032), BLACK), (4, tube((0, 0, 0), (.07, 0, -.005), .028), DARK),
             (5, tube((0, 0, -.035), (0, 0, .035), .032), BLACK), (7, tube((-.155, 0, 0), (-.105, 0, 0), .033), BLACK),
             ]
        _LINKS = L
    return _LINKS


# gripper body, wrist camera and cable loop in the hand frame; sizes fitted to the robot's outline
GEO = CAL.get('geo') or [-.086, .004, .024, .06, .02, -.105, -.005, .077, .014, .045, .022,
                         -.082, -.035, .055, -.091, .066, -.026, -.026, -.042, -.027, -.092, .09, .026, -.162, .065, -.035,
                         .007, .026, -.055]


def spline(Q):
    Q = np.vstack([2 * Q[0] - Q[1], Q, 2 * Q[-1] - Q[-2]])
    out = []
    for i in range(1, len(Q) - 2):
        a, b, c, d = Q[i - 1:i + 3]
        for t in (0, .33, .67):
            out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    out.append(Q[-2])
    return np.array(out)


def hand_parts(g):
    bx, bz, bh0, bh1, bh2, cx, cy, cz, ch0, ch1, ch2 = g[:11]
    out = [(7, box((bx, 0, bz), (bh0, bh1, bh2)), BLACK), (7, box((cx, cy, cz), (ch0, ch1, ch2)), DARK),
           (7, box((cx + ch0 + .003, cy, cz), (.003, ch1 * .9, ch2 * .8)), SILVER),
           (7, box(((cx + bx) / 2, 0, (cz + bz) / 2), (.012, .02, abs(cz - bz) / 2)), BLACK)]
    q = spline(np.array(g[11:26]).reshape(5, 3))
    out += [(7, tube(q[i], q[i + 1], g[26], 5), BLACK) for i in range(len(q) - 1)]
    return out


def robot_tris(rob, f, P, video=False):
    tris, cols = [], []
    light = np.array([0.2, -0.3, 0.93])
    for side in ('left', 'right'):
        ch = chain(rob['joints_' + side][f], side, P)
        g = float(np.clip(rob['gripper_' + side][f], 0, 1))
        inner = P['open'] * (1 - g)
        parts = list(links(P)) + hand_parts(GEO)
        for s in (1, -1):    # triangular fingers and their carriages
            prof = np.array([[.022, 0], [GEO[28], max(GEO[27], .024) if video else GEO[27]], [GEO[28], 0]])
            ring = np.array([[x, s * (inner + y), 0] for x, y in prof])
            parts.append((7, np.array([ring + [0, 0, -.011], ring + [0, 0, .011]]), BLACK))
            parts.append((7, box((-.062, s * (inner + .012), 0), (.012, .016, .013)), BLACK))
        for k, rings, col in parts:
            R, p = ch[k]
            if k == 2 or (k == 3 and col == BLACK and np.ptp(rings[..., 1]) > .08):
                p = p + ch[2][0][:, 1] * (.045 if side == 'left' else -.045)
            for tr in hull_tris(rings @ R.T + p):
                tr = np.array(tr)
                n = np.cross(tr[1] - tr[0], tr[2] - tr[0]); n /= np.linalg.norm(n) + 1e-12
                tris.append(tr)
                cols.append(np.array(col[::-1], float) * (0.75 + 0.35 * abs(n @ light)))
    return np.array(tris), np.array(cols)


def cloth_tris(nx, ny, X):
    idx = np.arange(nx * ny).reshape(ny, nx)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
    return np.r_[np.c_[a, b, c], np.c_[a, c, d]]


def raster(groups, R, t, f, W, H, tex=None, img=None):
    """groups: list of (tris (n,3,3) world, uv (n,6) or None, colour (n,3), id)."""
    P = np.ascontiguousarray(np.concatenate([(g[0] - t) @ R for g in groups]).reshape(-1, 9), np.float32)
    n = len(P)
    UV = np.ascontiguousarray(np.concatenate([g[1] if g[1] is not None else -np.ones((len(g[0]), 6)) for g in groups]), np.float32)
    col = np.ascontiguousarray(np.concatenate([g[2] for g in groups]), np.float32)
    ids = np.concatenate([np.full(len(g[0]), g[3], np.uint8) for g in groups])
    z = np.full((H, W), 1e9, np.float32)
    out = np.zeros((H, W), np.uint8)
    LIB.raster(W, H, ct.c_float(f), n, ptr(P), ptr(UV), ptr(col), ptr(ids),
               ptr(tex) if tex is not None else None, 0 if tex is None else tex.shape[1], 0 if tex is None else tex.shape[0],
               ptr(img) if img is not None else None, ptr(z), ptr(out))
    return out


def predict_masks(rob, P, nx, ny, X):
    tri = cloth_tris(nx, ny, X[0])
    masks = np.zeros((len(X), 480, 640), bool)
    for f in range(len(X)):
        rt, rc = robot_tris(rob, f, P)
        C = X[f][tri].astype(float)
        ids = raster([(C, None, np.zeros((len(C), 3)), 1), (rt, None, rc, 2)], CR, CT, F, 640, 480)
        masks[f] = ids == 1
    return masks


# ---- videos ----
def writer(path, size=(640, 480)):
    import imageio_ffmpeg
    w = imageio_ffmpeg.write_frames(path, size, fps=10, quality=7, macro_block_size=8,
                                    output_params=['-threads', '1'])
    w.send(None)
    return w


def render(out, first, mask, rob, P, nx, ny, X):
    tri = cloth_tris(nx, ny, X[0])
    uv0 = project(X[0].astype(float))[tri].reshape(-1, 6)
    # table picture: first frame with the resting grippers and the towel painted out
    rt, rc = robot_tris(rob, 0, P)
    ids = raster([(rt, None, rc, 2)], CR, CT, F, 640, 480)
    near = cv2.dilate((ids == 2).astype(np.uint8), np.ones((31, 31), np.uint8))
    dark = (cv2.cvtColor(first, cv2.COLOR_BGR2GRAY) < 70) & (near > 0)
    dark[455:] = False
    hole = cv2.dilate(((ids == 2) | dark).astype(np.uint8), np.ones((7, 7), np.uint8))
    hole |= cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8))
    bg = cv2.inpaint(first, hole * 255, 5, cv2.INPAINT_TELEA)
    tex = np.ascontiguousarray(first)
    light = np.array([0.15, -0.2, 0.97])

    def cloth_group(x):
        C = x[tri].astype(float)
        n = np.cross(C[:, 1] - C[:, 0], C[:, 2] - C[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        sh = 0.62 + 0.38 * np.abs(n @ light) / abs(light[2])
        return (C, uv0, np.repeat(np.clip(sh, 0, 1.05)[:, None], 3, 1), 1)

    # second viewpoint: from the far side of the table, looking back at the robot, about 40 degrees off the real one
    target = X[0].mean(0).astype(float)
    pos = target + np.array([0.48, 0.58, 0.66])
    zc = target - pos; zc /= np.linalg.norm(zc)
    xc = np.cross(zc, [0, 0, 1]); xc /= np.linalg.norm(xc)
    NR, NT, NF = np.c_[xc, np.cross(zc, xc), zc], pos, 600.0
    # table for the second view: the table picture, continued smoothly beyond its border
    M_ = 640
    clean = bg[:455]
    small = cv2.copyMakeBorder(cv2.resize(clean, (160, 114)), M_ // 4, M_ // 4, M_ // 4, M_ // 4, cv2.BORDER_REPLICATE)
    small = cv2.GaussianBlur(small, (0, 0), 14)
    big = cv2.resize(small, ((160 + M_ // 2) * 4, (114 + M_ // 2) * 4))[:455 + 2 * M_, :640 + 2 * M_].astype(float)
    big = cv2.resize(big, (640 + 2 * M_, 455 + 2 * M_))
    alpha = np.zeros(big.shape[:2], np.float32)
    alpha[M_ + 12:M_ + 443, M_ + 12:M_ + 628] = 1
    alpha = cv2.GaussianBlur(alpha, (0, 0), 7)[..., None]
    full = np.zeros_like(big)
    full[M_:M_ + 455, M_:M_ + 640] = clean
    big = np.ascontiguousarray((full * alpha + big * (1 - alpha)).astype(np.uint8))
    zt = P['table_z']
    gx, gy = np.linspace(target[0] - 0.9, target[0] + 0.9, 73), np.linspace(target[1] - 0.7, target[1] + 0.7, 57)
    G = np.stack(np.meshgrid(gx, gy), -1)
    G = np.dstack([G, np.full(G.shape[:2], zt - 0.001)]).reshape(-1, 3)
    T3 = G[cloth_tris(73, 57, G)]
    guv = (project(T3) + M_).reshape(-1, 6)
    gcol = np.ones((len(T3), 3))
    pad = np.zeros((480, big.shape[1], 3), np.uint8)
    pad[:, :640] = first
    both = np.ascontiguousarray(np.vstack([pad, big]))
    guv_n = guv.copy(); guv_n[:, 1::2] += 480

    cam = writer(os.path.join(out, 'camera.mp4'))
    nov = writer(os.path.join(out, 'novel.mp4'))
    for f in range(len(X)):
        rt, rc = robot_tris(rob, f, P, video=True)
        cg = cloth_group(X[f])
        img = np.ascontiguousarray(bg.copy())
        # soft shadow of the arms and the towel on the table
        sun = np.array([0.35, 0.15, 1.0])
        sh = rt - sun * (rt[..., 2:] - zt)
        sm = raster([(sh, None, rc, 2)], CR, CT, F, 640, 480)
        sm = cv2.GaussianBlur((sm == 2).astype(np.float32), (31, 31), 8)
        img = (img * (1 - 0.35 * sm[..., None])).astype(np.uint8)
        raster([cg, (rt, None, rc, 2)], CR, CT, F, 640, 480, tex, img)
        cam.send(np.ascontiguousarray(img[:, :, ::-1]))
        im2 = np.full((960, 1280, 3), 90, np.uint8)
        raster([(T3, guv_n, gcol, 3), cg, (rt, None, rc, 2)], NR, NT, NF * 2, 1280, 960, both, im2)
        im2 = cv2.resize(im2, (640, 480), interpolation=cv2.INTER_AREA)
        nov.send(np.ascontiguousarray(im2[:, :, ::-1]))
    cam.close(); nov.close()


def main():
    inp, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    first = cv2.imread(os.path.join(inp, 'first.png'))
    mask = cv2.imread(os.path.join(inp, 'mask_towel.png'), 0) > 127
    rob = dict(np.load(os.path.join(inp, 'robot.npz')))
    nx, ny, X = run(mask, rob, DEF)
    np.savez_compressed(os.path.join(out, 'masks.npz'), towel=predict_masks(rob, DEF, nx, ny, X))
    if '--render' in sys.argv:
        render(out, first, mask, rob, DEF, nx, ny, X)


if __name__ == '__main__':
    main()
