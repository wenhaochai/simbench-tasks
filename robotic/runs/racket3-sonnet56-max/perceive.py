"""Start state from the first frame: ball position and radius from its mask, racket position and heading on the
table from the blue rim and its screw holes."""
import cv2
import numpy as np
from scipy.optimize import least_squares

from view import H, W, Scene, ball_mask


def blue_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(int)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = ((h >= 98) & (h <= 118) & (s > 55) & (v > 90)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return m
    return (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8)


def rim_holes(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    ring = ((hsv[..., 0] >= 95) & (hsv[..., 0] <= 118) & (hsv[..., 1] > 25) & (g > 80)).astype(np.uint8)
    ring = cv2.morphologyEx(ring, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    ring = cv2.erode(ring, np.ones((3, 3), np.uint8))
    m = ((bh > 16) & (ring > 0)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    pts = []
    for j in range(1, n):
        a, w, h = st[j, 4], st[j, 2], st[j, 3]
        if 3 <= a <= 45 and w <= 9 and h <= 9 and a / (w * h) > 0.5:
            yy, xx = np.nonzero(lab == j)
            wg = bh[yy, xx].astype(float)
            pts.append(((xx * wg).sum() / wg.sum(), (yy * wg).sum() / wg.sum()))
    return np.array(pts).reshape(-1, 2)


def find_ball(mask, cam, z_table):
    """Position on the table and radius of the sphere whose silhouette has the mask's centre and area."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return None
    u, v, area = xs.mean(), ys.mean(), len(xs)
    d = cam.rays[min(int(round(v)), H - 1), min(int(round(u)), W - 1)]
    r = 0.027
    for _ in range(8):
        t = (z_table + r - cam.C[2]) / d[2]
        c = cam.C + t * d
        pred = ball_mask(cam, c, r, Scene()).sum()
        if pred == 0:
            break
        r = float(np.clip(r * np.sqrt(area / pred), 0.015, 0.045))
    t = (z_table + r - cam.C[2]) / d[2]
    c = cam.C + t * d
    return c[:2], r


def find_racket(img, cam, prm):
    """(x, y, yaw) of the racket lying flat: coarse search around the usual place, then a fit to the rim holes."""
    holes = np.array(prm['holes'])
    z = prm['z_r']
    x0, y0, a0 = prm['T0_mean']
    det = rim_holes(img)
    blue = blue_mask(img)
    near = cv2.distanceTransform((blue == 0).astype(np.uint8), cv2.DIST_L2, 5)
    th = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    ring = np.c_[0.110 * np.cos(th), 0.110 * np.sin(th)]
    grip = np.c_[np.linspace(-0.255, -0.185, 8), np.zeros(8)]
    throat = np.array([[-0.125, 0.030], [-0.125, -0.030], [-0.155, 0.015], [-0.155, -0.015]])
    body = np.vstack([ring, grip, throat])

    def world(p, pose):
        c, s = np.cos(pose[2]), np.sin(pose[2])
        return np.c_[pose[0] + c * p[:, 0] - s * p[:, 1], pose[1] + s * p[:, 0] + c * p[:, 1], np.full(len(p), z - 0.005)]

    def top(p, pose):
        w = world(p, pose)
        w[:, 2] = z
        return w

    def score(pose):
        uv = np.round(cam.project(world(body, pose))[0]).astype(int)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        dist = np.full(len(uv), 30.0)
        dist[ok] = near[uv[ok, 1], uv[ok, 0]]
        sc = 12 * np.mean(np.exp(-(dist / 4.0) ** 2))
        if len(det):
            h = cam.project(top(holes, pose))[0]
            d = np.linalg.norm(h[:, None] - det[None], axis=2).min(1)
            sc += np.sum(np.exp(-(d / 4.0) ** 2))
        return sc

    best = (-1, np.array([x0, y0, a0]))
    for dx in np.arange(-0.06, 0.0601, 0.012):
        for dy in np.arange(-0.08, 0.0801, 0.012):
            for da in np.arange(-0.4, 0.401, 0.08):
                p = np.array([x0 + dx, y0 + dy, a0 + da])
                sc = score(p)
                if sc > best[0]:
                    best = (sc, p)
    pose = best[1]
    step = np.array([0.006, 0.006, 0.04])
    for _ in range(40):
        improved = False
        for i in range(3):
            for sgn in (1, -1):
                p = pose.copy()
                p[i] += sgn * step[i]
                sc = score(p)
                if sc > best[0]:
                    best, pose, improved = (sc, p), p, True
        if not improved:
            step *= 0.6
    # final fit to the matched holes
    if len(det):
        for gate in (8.0, 5.0, 4.0):
            h = cam.project(top(holes, pose))[0]
            d = np.linalg.norm(h[:, None] - det[None], axis=2)
            ids = np.nonzero(d.min(1) < gate)[0]
            if len(ids) < 4:
                break
            obs = det[d[ids].argmin(1)]
            pose = least_squares(lambda p: (cam.project(top(holes[ids], p))[0] - obs).ravel(), pose,
                                 loss='cauchy', f_scale=1.5).x
    return pose


def initial_state(img, mask, cam, prm, z_table):
    ball = find_ball(mask, cam, z_table)
    if ball is None:                      # no usable mask: the usual place
        ball = (np.array([0.63, -0.12]), 0.0274)
    return dict(ball_xy=[float(ball[0][0]), float(ball[0][1])], ball_radius=float(ball[1]),
                racket=[float(x) for x in find_racket(img, cam, prm)])
