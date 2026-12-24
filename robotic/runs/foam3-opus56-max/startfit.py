"""Start pose of the box (x, y, yaw, flat on the table) from the mask of the first frame."""
import numpy as np, cv2
from simcore import foam_parts, rotvec
from raster import Camera, ZBuffer, hull_faces


def camera(P, scale=1.0): return Camera(P['cam_f'], rotvec(P['cam_r']), P['cam_t'], P['cam_c'], scale=scale)


def foam_solids(P): return [(V, hull_faces(V)) for _, V in foam_parts(P)]


def foam_mask(solids, cam, pos, rot):
    """Silhouette of the whole box, with nothing in front of it, and its depth buffer."""
    z = ZBuffer(cam)
    for k, (V, F) in enumerate(solids):
        X = V @ rot.T + pos
        for n, f in enumerate(F): z.poly(X[list(f)], 0, k * 16 + n)
    return z


def rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def contour(mask, robot_mask):
    """Outline of the box in the image without the parts where the robot is what cuts it off (x, y in pixels)."""
    M = cv2.resize(mask, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR); cn, _ = cv2.findContours((M > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    p = max(cn, key=len)[:, 0]; near = cv2.dilate(robot_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    h, w = mask.shape; ok = ~near[np.clip(p[:, 1] // 2, 0, h - 1), np.clip(p[:, 0] // 2, 0, w - 1)] & (p.min(1) > 2) & (p[:, 0] < 2 * w - 3) & (p[:, 1] < 2 * h - 3)
    return p[ok]


def contour_error(sil, pts, scale):
    """Signed distance (px of the photo) from each outline point to the edge of the silhouette sil, which is drawn at the given scale."""
    x, y = (pts.T * scale / 2).round().astype(int); s = sil.astype(np.uint8)
    y0, y1, x0, x1 = max(y.min() - 60, 0), y.max() + 60, max(x.min() - 60, 0), x.max() + 60; s = s[y0:y1, x0:x1]
    x = np.clip(x - x0, 0, s.shape[1] - 1); y = np.clip(y - y0, 0, s.shape[0] - 1)
    if not s.any(): return np.full(len(x), 60.)
    d = np.where(s > 0, .5 - cv2.distanceTransform(s, cv2.DIST_L2, 5), cv2.distanceTransform(1 - s, cv2.DIST_L2, 5) - .5); return d[y, x] / scale


def refine(P, q, pts, pose, steps, scale=2.0, iters=8, prior=None, soft=1.5):
    """Gauss-Newton on the outline distance. pose(q) -> (position, rotation)."""
    cam = camera(P, scale); sol = foam_solids(P); q = np.array(q, float); n = len(q); pts = pts[::max(1, len(pts) // 350)]
    f = lambda a: contour_error(foam_mask(sol, cam, *pose(a)).obj >= 0, pts, scale); best = (1e9, q)
    for it in range(iters + 1):
        r = f(q); w = 1 / (1 + (r / soft) ** 2); c = (np.log1p((r / soft) ** 2)).mean() + (0 if prior is None else prior(q)[0])
        if c < best[0]: best = (c, q.copy(), np.sqrt((np.minimum(np.abs(r), 4) ** 2).mean()))
        if it == iters: break
        J = np.stack([(f(q + steps * e) - f(q - steps * e)) / (2 * s) for e, s in zip(np.eye(n), steps)], 1)
        A = (J.T * w) @ J + 1e-2 * np.diag(1 / steps ** 2); b = -(J.T * w) @ r
        if prior is not None: A = A + prior(q)[1]; b = b + prior(q)[2]
        q = q + np.linalg.solve(A, b)
    return best[1], best[0], best[2]


def fit_start(P, mask, robot_mask):
    """Search over the heading, then refine. Returns (x, y, yaw) of the box frame and the other candidates."""
    sol = foam_solids(P); pts = contour(mask, robot_mask); C = np.array([P['W'] / 2, P['L'] / 2, 0]); sc = 0.25; cam = camera(P, sc)
    pose = lambda q: (np.array([q[0], q[1], P['zt']]) - rz(q[2]) @ C, rz(q[2]))
    m = mask > 127; v, u = np.nonzero(m); c1 = camera(P); d = np.array([(u.mean() - c1.c[0]) / c1.f, (v.mean() - c1.c[1]) / c1.f, 1.]) @ c1.R; ctr = c1.o + d * (P['zt'] + .05 - c1.o[2]) / d[2]
    res = []
    for yaw in np.deg2rad(np.arange(-180, 180, 15)):
        q, c, e = refine(P, [ctr[0], ctr[1], yaw], pts, pose, np.array([.008, .008, .05]), 0.5, 6, soft=6.); res.append((c, q))
    res.sort(key=lambda a: a[0]); fin = []
    for c, q in res[:4]:
        q, c, e = refine(P, q, pts, pose, np.array([.003, .003, .015]), 2.0, 7); fin.append((c, e, q))
    fin.sort(key=lambda a: a[0]); q = fin[0][2]; p, R = pose(q); return np.array([p[0], p[1], q[2]]), fin
