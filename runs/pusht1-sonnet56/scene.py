"""Calibrated constants (fitted on the dev video), camera model and block silhouette.
World = robot base frame. z = 0 is the plane of the measured stick tip; the table is at z = -DZ."""
import numpy as np, cv2
from scipy.optimize import least_squares

CAM = np.array([-2.451479, -2.487043, 0.858231, 0.088269, -0.39361, 1.193269, 275.961155])          # rvec(3), tvec(3), focal length (px); principal point = image centre
GEOM = np.array([0.16183, 0.04306, 0.11753, 0.04293, 0.03164])        # bar length, bar width, stem length, stem width, height (m)
DZ = 0.00983                      # height of the stick tip above the table (m)
PARAMS = {'c': 0.08797, 'mu': 0.2632, 'r': 0.01234, 'ox': -0.00024, 'oy': 0.00225, 'com': -0.00092, 'lag': 0.00045, 'comx': -0.00637}

def camera(cam=CAM, size=(320, 240)):
    R = cv2.Rodrigues(cam[:3])[0]
    return R, cam[3:6], cam[6], np.array(size) / 2.

def project(X, cam=CAM):
    R, t, f, c = camera(cam)
    q = X @ R.T + t
    return f * q[:, :2] / q[:, 2:] + c

def footprint(pose, g=GEOM):
    """The two rectangles of the block, world (x, y) corners."""
    Lb, wb, ls, ws = g[:4]; x, y, th = pose
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    out = []
    for x0, x1, y0, y1 in [(-Lb/2, Lb/2, -wb/2, wb/2), (-ws/2, ws/2, wb/2, wb/2 + ls)]:
        out.append(np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]) @ R.T + (x, y))
    return out

def coverage(pose, S=4):
    """Fraction of each pixel covered by the block."""
    m = np.zeros((240*S, 320*S), np.uint8)
    for q in footprint(pose):
        W = np.array([(a, b, z) for a, b in q for z in (-DZ, -DZ + GEOM[4])])
        uv = project(W) * S - 0.5
        cv2.fillConvexPoly(m, cv2.convexHull(np.round(uv*16).astype(np.int32)), 255, 8, 4)
    return cv2.resize(m, (320, 240), interpolation=cv2.INTER_AREA) / 255.

def _unproject(uv, z):
    R, t, f, c = camera()
    o = -R.T @ t; d = R.T @ np.r_[(np.asarray(uv) - c) / f, 1]
    return (o + d * (z - o[2]) / d[2])[:2]

def initial_pose(mask, image=None):
    """Block pose (x, y, theta) from its mask in the first frame. Pixels hidden by the robot
    (neither red nor bright table) do not count against a pose that covers them."""
    mask = mask > 127
    if not mask.any(): raise ValueError('the block mask of the first frame is empty')
    w = np.ones(mask.shape)
    if image is not None:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        table = (hsv[..., 1] < 60) & (hsv[..., 2] > 120)
        red = ((hsv[..., 0] < 10) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 120)
        near = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        w[~table & ~red & ~near] = 0.15
    target = mask.astype(float)
    res = lambda p, S=4: ((coverage(p, S) - target) * w).ravel()
    y, x = np.nonzero(mask)
    cen = _unproject((x.mean() + .5, y.mean() + .5), -DZ + GEOM[4])
    Lb, wb, ls, ws = GEOM[:4]
    off = ws*ls*(wb/2 + ls/2) / (Lb*wb + ws*ls)
    starts = []
    for th in np.linspace(-np.pi, np.pi, 49)[:-1]:
        p = np.array([cen[0] + np.sin(th)*off, cen[1] - np.cos(th)*off, th])
        starts.append((np.abs(res(p, 2)).sum(), th, p))
    starts.sort(key=lambda s: s[0])
    steps = np.diag([.002, .002, .01])
    jac = lambda q: np.stack([(res(q + d) - res(q - d)) / (2*d.sum()) for d in steps], 1)
    best = None
    for _, _, p in starts[:4]:
        s = least_squares(res, p, jac=jac, x_scale=[.01, .01, .05], max_nfev=30)
        if best is None or s.cost < best.cost: best = s
    return best.x
