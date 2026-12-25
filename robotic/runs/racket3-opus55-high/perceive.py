"""Estimate the start state (ball and racket poses) from the first frame only."""
import numpy as np, cv2
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
import calib as C

def ball_start(mask):
    m = (mask > 127).astype(np.uint8)
    ys, xs = np.nonzero(m)
    if len(xs) < 10:
        return None
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    P = max(cnts, key=len)[:, 0, :].astype(np.float32)
    (cx, cy), r = cv2.minEnclosingCircle(P)
    # ray through the centre of the image disc, intersect with the plane z = table + R
    X = C.backproject([cx], [cy], C.Z_TABLE + C.BALL_R)[0]
    return X

def racket_mask(im):
    h = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    m = ((h[..., 0] >= 92) & (h[..., 0] <= 118) & (h[..., 1] >= 35) & (h[..., 2] > 90)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros(n, bool); keep[1:] = st[1:, 4] > 300
    return keep[lab].astype(np.uint8)

def _hole(r):
    inv = 1 - r
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(inv)
    best = None
    for j in range(1, n2):
        x, y, w, hh, a = st2[j]
        if x == 0 or y == 0 or x + w >= r.shape[1] or y + hh >= r.shape[0] or a < 5000:
            continue
        if best is None or a > st2[best, 4]:
            best = j
    return None if best is None else (lab2 == best).astype(np.uint8)

def hole_points(im, ballmask):
    r = racket_mask(im)
    rb = np.maximum(r, (ballmask > 127).astype(np.uint8))
    hole = None
    for k in [1, 5, 9, 15, 21, 31]:
        r2 = cv2.dilate(rb, np.ones((k, k), np.uint8)) if k > 1 else rb
        hole = _hole(r2)
        if hole is not None:
            if k > 1:
                hole = cv2.dilate(hole, np.ones((k, k), np.uint8)) & (1 - rb)
            break
    if hole is None:
        return None
    cnts, _ = cv2.findContours(hole, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    P = max(cnts, key=len)[:, 0, :]
    near = cv2.dilate(r, np.ones((5, 5), np.uint8)) > 0
    return P[near[P[:, 1], P[:, 0]]].astype(float)

def racket_start(im, ballmask, default=(0.70, 0.17, -np.pi / 2)):
    """planar pose (x, y, yaw) of the racket lying on the table; yaw = direction of +x (toward handle)."""
    P = hole_points(im, ballmask)
    z = C.Z_TABLE + C.RK_RIM
    th = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    M = np.c_[C.RK_AI * np.cos(th), C.RK_BI * np.sin(th)]
    if P is None or len(P) < 100:
        return np.array(default)
    P = P[::2]
    # initial guess: centre from back-projected hole centroid; yaw such that the handle points to image-left
    c0 = C.backproject([P[:, 0].mean()], [P[:, 1].mean()], z)[0]
    def res(v):
        x, y, yaw = v
        cs, sn = np.cos(yaw), np.sin(yaw)
        X = np.c_[x + cs * M[:, 0] - sn * M[:, 1], y + sn * M[:, 0] + cs * M[:, 1], np.full(len(M), z)]
        uv, _ = C.project(X)
        uv2 = np.vstack([uv + (np.roll(uv, -1, 0) - uv) * q / 4 for q in range(4)])
        d, _ = cKDTree(uv2).query(P)
        return d
    best = None
    for yaw0 in [np.pi / 2, np.pi / 2 + 0.3, np.pi / 2 - 0.3]:
        r = least_squares(res, [c0[0], c0[1], yaw0], loss='soft_l1', f_scale=2.0)
        if best is None or r.cost < best.cost:
            best = r
    x, y, yaw = best.x
    # the ellipse is symmetric under yaw+pi: choose the handle direction pointing to the robot's left (+y), where the
    # left hand holds it
    if np.sin(yaw) < 0:
        yaw += np.pi
    return np.array([x, y, yaw])
