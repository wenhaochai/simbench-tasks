"""Start state from the first frame: pose (x, y, yaw) of a cube that stands on the table, from its silhouette."""
import numpy as np, cv2
from scipy.optimize import minimize
from scene import BOX

SS = 4


def cube_verts(q, size, h):
    c, s = np.cos(q[2]), np.sin(q[2]); v = BOX * np.asarray(size) / 2
    return np.c_[q[0] + c * v[:, 0] - s * v[:, 1], q[1] + s * v[:, 0] + c * v[:, 1], h + size[2] / 2 + v[:, 2]]


def fit_cube(cam, mask, size, h, ignore=None):
    """Smallest area between the silhouette of the model and the mask; `ignore` marks pixels that say nothing."""
    ys, xs = np.nonzero(mask); m = 14
    x0, x1, y0, y1 = max(xs.min() - m, 0), min(xs.max() + m, mask.shape[1]), max(ys.min() - m, 0), min(ys.max() + m, mask.shape[0])
    M = cv2.resize(mask[y0:y1, x0:x1].astype(np.float32), None, fx=SS, fy=SS, interpolation=cv2.INTER_LINEAR) > .5
    ok = np.ones_like(M) if ignore is None else ~(cv2.resize(ignore[y0:y1, x0:x1].astype(np.uint8), None, fx=SS, fy=SS, interpolation=cv2.INTER_NEAREST) > 0)

    def cost(q):
        uv, z = cam.project(cube_verts(q, size, h))
        if z.min() < .05: return 1e6
        P = np.round(((uv - [x0, y0] + .5) * SS - .5) * 16).astype(np.int32)
        im = np.zeros(M.shape, np.uint8); cv2.fillConvexPoly(im, cv2.convexHull(P), 1, cv2.LINE_8, 4)
        return float(((im > 0) != M)[ok].sum()) / SS ** 2
    base = cam.on_plane(np.array([xs.mean(), ys.max() - (ys.max() - ys.min()) * .22]), h)[:2] + [size[0] * .3, 0]
    best = None
    for yaw in np.radians(np.arange(-45, 45, 11.25)):
        q0 = np.r_[base, yaw]; S = np.array([q0, q0 + [.006, 0, 0], q0 + [0, .006, 0], q0 + [0, 0, .2]])
        r = minimize(cost, q0, method='Nelder-Mead', options=dict(initial_simplex=S, maxiter=90))
        if best is None or r.fun < best.fun: best = r
    for _ in range(2):
        q0 = best.x; S = np.array([q0, q0 + [.002, 0, 0], q0 + [0, .002, 0], q0 + [0, 0, .06]])
        r = minimize(cost, q0, method='Nelder-Mead', options=dict(initial_simplex=S, maxiter=150))
        if r.fun <= best.fun: best = r
    q = best.x.copy(); q[2] = (q[2] + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return q, best.fun


def find_black(img, robot):
    """Mask of the black cube: a compact dark blob on the table that is not the robot; None if there is none."""
    dark = (img.max(2) < 78).astype(np.uint8); dark[:300] = 0
    dark[cv2.dilate(robot.astype(np.uint8), np.ones((9, 9))) > 0] = 0
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark); best = None
    for k in range(1, n):
        x, y, w, h, a = st[k]
        if a > 150 and a > .5 * w * h and max(w, h) < 140 and (best is None or a > best[0]): best = (a, k)
    return None if best is None else lab == best[1]
