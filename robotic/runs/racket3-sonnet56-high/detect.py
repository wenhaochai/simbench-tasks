"""Start state from the first frame: ball position (from its mask), racket pose on the table (x, y, yaw, by
matching the projected racket to the blue pixels) and the colours of the two objects."""
import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Rot
import arm
import hands
import params as P
import physics
import render


def ball_start(cam, mask):
    """the point at ball-radius above the table whose drawn silhouette is centred on the mask"""
    ys, xs = np.nonzero(mask)
    z = P.TABLE_Z + P.BALL_R
    if len(xs) == 0:                       # no ball in the first frame: the usual place
        return np.array([0.725, -0.02, z])
    want = np.array([xs.mean(), ys.mean()])
    aim = want.copy()
    for _ in range(3):
        c = cam.on_plane([aim], z)[0]
        drawn = render.cast(cam, [render.ball_prim(c, {'ball': (0, 0, 0)})]).idx == 0
        yy, xx = np.nonzero(drawn)
        if not len(xx):
            break
        aim += want - [xx.mean(), yy.mean()]
    return cam.on_plane([aim], z)[0]


def blue_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    b, r = img[..., 0].astype(int), img[..., 2].astype(int)
    m = ((hsv[..., 0] >= 92) & (hsv[..., 0] <= 118) & (hsv[..., 1] > 32) & (hsv[..., 2] > 60) & (b - r > 25))
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return m > 0
    return lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])


def draw_capsules(cam, caps, mask=None):
    """caps: [(a, b, radius)] in the world; fills their outlines (sub-pixel)"""
    mask = np.zeros((cam.h, cam.w), np.uint8) if mask is None else mask
    th = np.linspace(-np.pi / 2, np.pi / 2, 9)
    for a, b, r in caps:
        pts = np.stack([a, b])
        z = cam.depth(pts)
        if z.min() < 0.05:
            continue
        uv = cam.project(pts)
        rad = r * cam.f / z
        d = uv[1] - uv[0]
        phi = np.arctan2(d[1], d[0])
        end = uv[1] + rad[1] * np.c_[np.cos(phi + th), np.sin(phi + th)]
        start = uv[0] + rad[0] * np.c_[np.cos(phi + np.pi + th), np.sin(phi + np.pi + th)]
        poly = np.round((np.vstack([end, start]) - 0.5) * 16).astype(np.int32)
        cv2.fillConvexPoly(mask, cv2.convexHull(poly), 1, cv2.LINE_8, 4)
    return mask


def racket_pose_matrix(x, y, yaw):
    z, pitch = physics.racket_rest_tilt()
    R = Rot.from_euler('ZY', [yaw, pitch]).as_matrix()
    return np.array([x, y, z]), R


def racket_silhouette(cam, x, y, yaw):
    pos, R = racket_pose_matrix(x, y, yaw)
    return draw_capsules(cam, [(pos + R @ np.array(a, float), pos + R @ np.array(b, float), r)
                               for _, a, b, r, _, _ in physics.racket_parts()])


def robot_mask(cam, rec, k=0):
    """pixels the robot covers at frame k (from the recording alone)"""
    caps = []
    for side in ('left', 'right'):
        pos, rot = hands.wrist_poses(rec, side)
        Rw, pw = rot[k].as_matrix(), pos[k]
        frames = hands.fk(side, rec['fingers_' + side][k])
        for a, b, r, _ in hands.palm(side):
            caps.append((pw + Rw @ a, pw + Rw @ b, r))
        for (pl, Rl), link in zip(frames, hands.links(side)):
            for a, b, r, _ in link['caps']:
                caps.append((pw + Rw @ (pl + Rl @ a), pw + Rw @ (pl + Rl @ b), r))
        pts = arm.joint_points(side, rec['joints_' + side][k:k + 1])[0]
        for i, r in enumerate([0.050, 0.046, 0.040, 0.036, 0.034, 0.030]):
            caps.append((pts[i], pts[i + 1], r))
    return draw_capsules(cam, caps) > 0


def screw_refine(cam, img, pose):
    """the nine dark screw heads around the rim fix the pose (mostly the yaw) much better than the outline"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dots = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    dots = cv2.GaussianBlur(np.minimum(dots, 60).astype(np.float32), (0, 0), 1.0)
    screws = np.c_[np.array(P.SCREWS), np.full(len(P.SCREWS), P.SCREW_Z)]

    def score(p):
        pos, R = racket_pose_matrix(*p)
        uv = cam.project(pos + screws @ R.T).astype(np.float32)
        v = cv2.remap(dots, uv[:, :1], uv[:, 1:], cv2.INTER_LINEAR)[:, 0]
        return float(np.sort(v)[1:].mean())          # one screw may be hidden or missed

    starts = [(pose[0] + dx, pose[1] + dy, pose[2] + dw) for dx in (-0.004, 0, 0.004) for dy in (-0.004, 0, 0.004)
              for dw in np.radians(np.arange(-9, 9.1, 0.75))]
    best = max(starts, key=score)
    simplex = np.array(best) + np.array([[0, 0, 0], [0.002, 0, 0], [0, 0.002, 0], [0, 0, 0.01]])
    res = minimize(lambda p: -score(p), best, method='Nelder-Mead',
                   options=dict(initial_simplex=simplex, xatol=1e-4, fatol=1e-4, maxiter=200))
    # accept only if the dots are really there and the outline agrees
    if -res.fun < 8.0 or np.hypot(*(res.x[:2] - pose[:2])) > 0.012:
        return np.array(pose)
    return res.x


def racket_start(cam, img, rec):
    target = blue_mask(img)
    care = np.ones(target.shape, bool)
    x0, y0, yaw0 = P.RACKET_POSE_PRIOR
    if target.sum() < 500:
        return np.array(P.RACKET_POSE_PRIOR, float)

    def cost(p, tgt=None):
        tgt = target if tgt is None else tgt
        m = (racket_silhouette(cam, *p) > 0) & care
        inter = np.count_nonzero(m & tgt)
        return 1.0 - inter / max(np.count_nonzero(m | tgt), 1)

    grid = [(x0 + i * 0.016, y0 + j * 0.016, yaw0 + k * 0.08)
            for i in range(-4, 5) for j in range(-5, 6) for k in range(-4, 5)]
    best = min(grid, key=cost)
    # refine, ignoring blue pixels (pale cloth squares) that are not next to the current estimate
    for scale, reach in ((1.0, 15), (0.5, 9), (0.3, 7)):
        near = cv2.dilate(racket_silhouette(cam, *best), np.ones((reach, reach), np.uint8)) > 0
        tgt = target & near
        simplex = np.array(best) + scale * np.array([[0, 0, 0], [0.008, 0, 0], [0, 0.008, 0], [0, 0, 0.05]])
        res = minimize(cost, best, args=(tgt,), method='Nelder-Mead',
                       options=dict(initial_simplex=simplex, xatol=2e-4, fatol=1e-5, maxiter=300))
        best = res.x
    return screw_refine(cam, img, np.array(best))


def colours(img, ball_mask):
    """base colours for drawing, sampled from the first frame"""
    def pick(mask, default, q):
        if mask.sum() < 50:
            return default
        return tuple(float(v) for v in np.percentile(img[mask], q, axis=0))
    core = cv2.erode(ball_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return dict(ball=pick(core, (30, 195, 230), 75), racket=pick(blue_mask(img), (215, 165, 105), 65))
