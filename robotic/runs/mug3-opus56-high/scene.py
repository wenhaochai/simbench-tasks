"""Camera model and start state: finds the mug and the mug tree in the first frame."""
import numpy as np, cv2
from scipy.spatial.transform import Rotation as Ro
from physics import MUG, TREE, handle_path

# camera in the base frame of the arm: f, k1, rotation vector, translation, cx, cy
CAM = np.array([371.160151, .0385, 2.374901, -.864186, .195249, .322841, -.520293, 1.21052, 318.906642, 170.016389])
CR = Ro.from_rotvec(CAM[2:5]).as_matrix(); CAMPOS = -CR.T @ CAM[5:8]
W, H = 640, 360

def proj(X):
    Y = np.asarray(X) @ CR.T + CAM[5:8]; z = np.maximum(Y[..., 2:], .02); x = Y[..., :2] / z; r2 = (x**2).sum(-1, keepdims=True)
    return CAM[0] * x * (1 + CAM[1] * r2) + CAM[8:10]
def ray_dirs(u, v):
    """unit viewing directions of pixels in the base frame"""
    x = np.stack([(u - CAM[8]) / CAM[0], (v - CAM[9]) / CAM[0]], -1); y = x.copy()
    for _ in range(4): y = x / (1 + CAM[1] * (y**2).sum(-1, keepdims=True))
    d = np.concatenate([y, np.ones(y.shape[:-1] + (1,))], -1) @ CR; return d / np.linalg.norm(d, axis=-1, keepdims=True)
def on_plane(u, v, z):
    d = ray_dirs(np.array(u, float), np.array(v, float)); return CAMPOS + d * ((z - CAMPOS[2]) / d[..., 2:])

def fill(polys, box, AA=4):
    """anti-aliased coverage of the union of convex hulls"""
    x0, y0, w, h = box; im = np.zeros((h * AA, w * AA), np.uint8)
    for p in polys:
        q = ((p - [x0, y0] + .5) * AA - .5); hu = cv2.convexHull(np.round(q * 16).astype(np.int32)); cv2.fillConvexPoly(im, hu, 1, cv2.LINE_8, 4)
    return cv2.resize(im.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)

def gn(fun, x, step, it=25, lam=1e-3):
    """Levenberg-Marquardt with central differences"""
    x = np.array(x, float); f = fun(x); C = f @ f
    for _ in range(it):
        J = np.stack([(fun(x + e) - fun(x - e)) / (2 * h) for h, e in zip(step, np.diag(step))], 1); A = J.T @ J; g = J.T @ f; ok = False
        for _ in range(7):
            dx = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), g); f2 = fun(x + dx); C2 = f2 @ f2
            if C2 < C: ok = (C - C2) / C > 1e-4; x, f, C = x + dx, f2, C2; lam = max(lam / 4, 1e-6); break
            lam *= 6
        if not ok: break
    return x, C

# ------------------------------------------------------------------ mug
_a = np.linspace(0, 2 * np.pi, 40, endpoint=False); _c = np.c_[np.cos(_a), np.sin(_a)]
def mug_hulls():
    m = MUG; A = np.r_[np.c_[(m['Rb'] - .003) * _c, 0 * _a], np.c_[m['Rb'] * _c, 0 * _a + .004], np.c_[m['Rt'] * _c, 0 * _a + m['H']]]
    p = handle_path(); p = np.r_[p, [[m['Rb'] - .004, .012]]]; o = []
    # the handle seen as a filled shape (the masks fill the finger hole)
    q = np.array([[m['Rt'] - .004, m['hz']], [m['Rt'] + m['ho'] - .005, m['hz']], [m['Rt'] + m['ho'], m['hz'] - .006], [m['Rt'] + m['ho2'], (m['hz'] + m['hl']) / 2 + .008], [m['Rb'] + .004, m['hl']], [m['Rb'] - .004, m['hl'] + .01]])
    B = np.r_[np.c_[q[:, 0], 0 * q[:, 0] - m['w'] / 2, q[:, 1]], np.c_[q[:, 0], 0 * q[:, 0] + m['w'] / 2, q[:, 1]]]
    return A, B
_MH = mug_hulls(); _K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
def mug_sil(T, R, box, dil=.9):
    im = fill([proj(X @ R.T + T) for X in _MH], box); return im + (cv2.dilate(im, _K) - im) * dil
def find_mug(mask):
    m = mask > 0; ys, xs = np.where(m); p = 12
    x0, y0, x1, y1 = max(xs.min() - p, 0), max(ys.min() - p, 0), min(xs.max() + p, W), min(ys.max() + p, H); b = (x0, y0, x1 - x0, y1 - y0); t = m[y0:y1, x0:x1].astype(np.float32)
    c = on_plane(xs.mean(), ys.mean(), .042); best = None
    f = lambda q: (mug_sil(np.array([q[0], q[1], 0.]), Ro.from_euler('z', q[2]).as_matrix(), b) - t).ravel()
    for yaw in np.arange(0, 2 * np.pi, np.pi / 6):
        q, C = gn(f, [c[0], c[1], yaw], [5e-4, 5e-4, .02], it=6)
        if best is None or C < best[1]: best = (q, C)
    return gn(f, best[0], [4e-4, 4e-4, .015])

# ------------------------------------------------------------------ mug tree
def tree_parts(pose):
    x, y, w = pose; T = TREE; Rb = Ro.from_euler('z', w).as_matrix(); Rp = Ro.from_euler('z', w + T['yawoff']).as_matrix(); t = np.array([x, y, 0]); o = {}
    a = T['a']; rc = .008; ang = np.linspace(0, np.pi / 2, 5)
    pts = np.array([[sx * (a - rc) + rc * np.cos(q + k * np.pi / 2), sy * (a - rc) + rc * np.sin(q + k * np.pi / 2)] for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))) for q in ang])
    top = np.c_[pts, 0 * pts[:, 0] + T['tb']]; o['base'] = np.r_[np.c_[pts, 0 * pts[:, 0]], top] @ Rb.T + t; o['top'] = top @ Rb.T + t
    p = T['p']; o['post'] = np.array([[i * p, j * p, z] for i in (-1, 1) for j in (-1, 1) for z in (T['tb'], .40)]) @ Rp.T + t
    q = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    for i, (h, e, L, d) in enumerate(T['dowels']):
        d = np.array([*d, 0.]); r = d * p + [0, 0, h]; v = d * np.cos(e) + [0, 0, np.sin(e)]; s = np.cross(v, [0, 0, 1.]); s /= np.linalg.norm(s); u = np.cross(s, v)
        c = (np.cos(q)[:, None] * s + np.sin(q)[:, None] * u) * T['r']; o[f'dowel{i}'] = np.r_[c + r, c + r + v * L] @ Rp.T + t
    return o
def wood_mask(im):
    b, g, r = [im[..., k].astype(int) for k in range(3)]
    m = ((r - b) > 28) & (r > 110) & (g - b > 10) & (r - g > 4)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)); n, l, s, _ = cv2.connectedComponentsWithStats(m)
    return (l == 1 + np.argmax(s[1:, 4])).astype(np.float32) if n > 1 else m.astype(np.float32)

def edge_refine(gray, pose, it=12, reach=5.):
    """move the projected outline of the tree onto the strongest image edges"""
    gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1); s = np.arange(-reach, reach + .01, .25)
    def samples(q):
        P = []; N = []
        for n, X in tree_parts(q).items():
            if n == 'base': continue
            h = cv2.convexHull(proj(X).astype(np.float32))[:, 0].astype(float); d = np.roll(h, -1, 0) - h; L = np.linalg.norm(d, axis=1)
            for a, dd, l in zip(h, d, L):
                if l < 8: continue
                k = max(int(l / 3), 2); f = (np.arange(k) + .5) / k; P.append(a + f[:, None] * dd); N.append(np.repeat([[dd[1] / l, -dd[0] / l]], k, 0))
        return np.concatenate(P), np.concatenate(N)
    q = np.array(pose, float)
    for i in range(it):
        P, N = samples(q); ok = (P[:, 0] > 8) & (P[:, 0] < W - 9) & (P[:, 1] > 3) & (P[:, 1] < H - 9); P, N = P[ok], N[ok]
        rch = max(reach * .8**i, 1.5); ss = s[np.abs(s) <= rch]; Q = (P[:, None] + ss[None, :, None] * N[:, None]).astype(np.float32)
        G = np.abs(cv2.remap(gx, Q[..., 0], Q[..., 1], 1) * N[:, None, 0] + cv2.remap(gy, Q[..., 0], Q[..., 1], 1) * N[:, None, 1])
        k = np.argmax(G - .02 * G.max() * np.abs(ss), 1); g = G[np.arange(len(k)), k]; off = ss[k]
        J = []
        for a, e in enumerate((1e-4, 1e-4, 1e-3)):
            q2 = q.copy(); q2[a] += e; P2, _ = samples(q2)
            if len(P2) != len(ok): return q
            J.append(((P2[ok] - P) * N).sum(1) / e)
        J = np.stack(J, 1); w = np.minimum(g / (np.median(g) + 1e-6), 2) * (g > 30) * (1 / (1 + (off / 1.5)**2)); A = J.T @ (w[:, None] * J); dq = np.linalg.solve(A + np.eye(3) * 1e-6 * np.trace(A), J.T @ (w * off)); q = q + dq
        if np.abs(dq).max() < 1e-5: break
    return q

def find_tree(img, mug_mask):
    im = img.copy(); m = wood_mask(im); m[cv2.dilate((mug_mask > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0] = 0
    ys, xs = np.where(m > 0); p = 10; x0, y0, x1, y1 = max(xs.min() - p, 0), max(ys.min() - p, 0), min(xs.max() + p, W), min(ys.max() + p, H); b = (x0, y0, x1 - x0, y1 - y0); t = m[y0:y1, x0:x1]
    # the base is the wide lower part
    rows = m.sum(1); wide = np.where(rows > .5 * rows.max())[0]; yy = np.median(ys[ys >= wide.min()]); xx = np.median(xs[ys >= wide.min()]); c = on_plane(xx, yy, .015); best = None
    def f(q, sg):
        g = fill([proj(X) for X in tree_parts(q).values()], b); return ((cv2.GaussianBlur(g - t, (0, 0), sg) * sg) if sg else g - t).ravel()
    for yaw in np.pi + np.arange(16) * np.pi / 8:
        q, C = gn(lambda q: f(q, 5.), [c[0], c[1], yaw], [2e-3, 2e-3, .03], it=10); q, C = gn(lambda q: f(q, 1.5), q, [1e-3, 1e-3, .02], it=6)
        if best is None or C < best[1]: best = (q, C)
    q, C = gn(lambda q: f(q, 0), best[0], [1e-3, 1e-3, .01], it=15)
    return edge_refine(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), q), q, C
