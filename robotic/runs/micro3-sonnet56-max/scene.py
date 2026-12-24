"""Camera, microwave registration and door geometry.

World frame: origin at the camera centre, x to the right in the image, y forward
(away from the robot), z up.  All calibration numbers come from calib.npz and were
fitted offline on the dev videos (see NOTES.md).
"""
import os
import numpy as np
import cv2
from scipy.optimize import least_squares

C = dict(np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'calib.npz')))
F, CX, CY, K1 = float(C['f']), float(C['cx']), float(C['cy']), float(C['k1'])
R_WC = C['R_wc']                      # world <- camera
W_IMG, H_IMG = 640, 480


# ---------------------------------------------------------------- camera
def project(P):
    """world points (N,3) -> pixels (N,2), depth (N,)"""
    Pc = P @ R_WC
    z = np.maximum(Pc[:, 2], 0.05)
    xy = Pc[:, :2] / z[:, None]
    r2 = np.minimum((xy ** 2).sum(1, keepdims=True), 1.5)
    return xy * (1 + K1 * r2) * F + [CX, CY], Pc[:, 2]


def pixel_rays():
    """world direction (H,W,3), with unit camera depth, of every pixel of the recorded camera"""
    u, v = np.meshgrid(np.arange(W_IMG), np.arange(H_IMG))
    d = np.stack([(u - CX) / F, (v - CY) / F], -1)
    xy = d.copy()
    for _ in range(8):
        xy = d / (1 + K1 * (xy ** 2).sum(-1, keepdims=True))
    return np.concatenate([xy, np.ones_like(xy[..., :1])], -1) @ R_WC.T


# ---------------------------------------------------------------- door geometry
def _rrect(u0, u1, z0, z1, r0, r1, n=5):
    """outline of a rounded rectangle in (u,z); r0 hinge-side radius, r1 free side"""
    pts = []
    for cu, cz, a0, r in ((u1 - r1, z1 - r1, 0, r1), (u0 + r0, z1 - r0, 90, r0),
                          (u0 + r0, z0 + r0, 180, r0), (u1 - r1, z0 + r1, 270, r1)):
        for a in np.radians(np.linspace(a0, a0 + 90, n)):
            pts.append((cu + r * np.cos(a), cz + r * np.sin(a)))
    pts = np.array(pts)
    out = []
    for i in range(len(pts)):
        p, q = pts[i], pts[(i + 1) % len(pts)]
        m = max(1, int(np.linalg.norm(q - p) / 0.03))
        for t in np.arange(m) / m:
            out.append(p * (1 - t) + q * t)
    return np.array(out)


def door_layers(shape):
    """three outline loops of the convex door solid in door coords (u,n,z):
    back face, side wall end, chamfered front face"""
    if len(shape) == 7:
        shape = (*shape, shape[5])
    W, Hd, T, a, b, r0, c, r1 = shape
    r0, r1, c = np.clip(r0, .001, .05), np.clip(r1, .001, .05), np.clip(c, 0., .03)
    T = max(T, c + 0.001)
    loops = []
    for n, ins in ((b - T, 0.), (b - c, 0.), (b, c)):
        o = _rrect(-a + ins, W - a - ins, -Hd + ins, -ins, max(r0 - ins, .001), max(r1 - ins, .001))
        loops.append(np.c_[o[:, 0], np.full(len(o), n), o[:, 1]])
    return loops


def door_axes(pose, tilt, th):
    """pose = (hinge x, hinge y, door top z, yaw).  returns width, outward normal, up axes"""
    psi = pose[3]
    k = np.array([tilt[0], tilt[1], 1.])
    k /= np.linalg.norm(k)
    uc = np.array([np.cos(psi), np.sin(psi), 0.])
    uc -= k * (uc @ k)
    uc /= np.linalg.norm(uc)
    nc = np.cross(uc, k)
    u = np.cos(th) * uc + np.sin(th) * nc
    n = -np.sin(th) * uc + np.cos(th) * nc
    return u, n, k


def door_world(P, pose, tilt, th):
    u, n, k = door_axes(pose, tilt, th)
    return pose[:3] + P[:, 0:1] * u + P[:, 1:2] * n + P[:, 2:3] * k


# ---------------------------------------------------------------- microwave registration
REG_SHAPE = tuple(C['reg_shape'])
REG_TILT = C['reg_tilt']
REG_Q = C['reg_Q']          # 3D points (microwave coords) of small image patches
REG_T = C['reg_tmpl']       # their appearance (25x25 grey)


def _contour(mask, n=300):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=len).reshape(-1, 2).astype(np.float32)
    return c[np.linspace(0, len(c) - 1, n).astype(int)]


def _resample(h, n=200):
    h = np.vstack([h, h[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(h, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n)
    return np.c_[np.interp(t, s, h[:, 0]), np.interp(t, s, h[:, 1])]


def fit_pose_mask(mask):
    """rough microwave pose from the closed-door silhouette of the first frame"""
    P = np.concatenate(door_layers(REG_SHAPE))
    cp = _contour(mask)
    edge = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    dt = cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 5)

    def res(p):
        h = cv2.convexHull(project(door_world(P, p, REG_TILT, 0.))[0].astype(np.float32)).reshape(-1, 2)
        r1 = np.array([cv2.pointPolygonTest(h.astype(np.float32), (float(q[0]), float(q[1])), True) for q in cp])
        s = _resample(h)
        q = np.clip(np.round(s).astype(int), 0, [639, 479])
        r2 = np.minimum(dt[q[:, 1], q[:, 0]], 25)
        return np.r_[r1 / 2, r2 / 2, (p[3] + .025) / np.radians(2.5), (p[1] - .564) / .012, (p[2] + .306) / .008]

    s = least_squares(res, [-0.205, 0.56, -0.307, -0.02], loss='soft_l1', f_scale=1.0,
                      x_scale=[.01, .01, .01, .03], diff_step=1e-6, max_nfev=80)
    return s.x


def _match(gray, pred, rad):
    HS = REG_T.shape[1] // 2
    out, score = [], []
    for t, p in zip(REG_T, pred):
        win = cv2.getRectSubPix(gray, (2 * (HS + rad) + 1, 2 * (HS + rad) + 1), (float(p[0]), float(p[1])))
        r = cv2.matchTemplate(win, t, cv2.TM_CCOEFF_NORMED)
        _, mx, _, (lx, ly) = cv2.minMaxLoc(r)
        dx = dy = 0.
        if 0 < lx < r.shape[1] - 1:
            a, b, c = r[ly, lx - 1], r[ly, lx], r[ly, lx + 1]
            dx = 0.5 * (a - c) / (a - 2 * b + c - 1e-9)
        if 0 < ly < r.shape[0] - 1:
            a, b, c = r[ly - 1, lx], r[ly, lx], r[ly + 1, lx]
            dy = 0.5 * (a - c) / (a - 2 * b + c - 1e-9)
        out.append((p[0] + lx - rad + dx, p[1] + ly - rad + dy))
        score.append(mx)
    return np.array(out), np.array(score)


def register(gray, mask):
    """microwave pose from the first frame: silhouette fit, then patch matching"""
    p0 = fit_pose_mask(mask)
    p = np.array(p0, float)
    for it in range(2):
        u, n, k = door_axes(p, REG_TILT, 0.)
        pred = project(p[:3] + REG_Q @ np.array([u, n, k]))[0]
        obs, sc = _match(gray, pred, 14 if it == 0 else 6)
        good = sc > 0.6
        if good.sum() < 6:
            return p0

        def res(q):
            u, n, k = door_axes(q, REG_TILT, 0.)
            pr = project(q[:3] + REG_Q[good] @ np.array([u, n, k]))[0]
            return np.r_[((pr - obs[good]) * np.clip(sc[good] - .5, .05, .5)[:, None] / .4).ravel(),
                         (q[3] - p0[3]) / np.radians(3), (q[1] - p0[1]) / .015,
                         (q[2] - p0[2]) / .01, (q[0] - p0[0]) / .01]

        p = least_squares(res, p, loss='soft_l1', f_scale=1.0, x_scale=[.01, .01, .01, .03],
                          diff_step=1e-6, max_nfev=60).x
    if np.linalg.norm(p[:3] - p0[:3]) > 0.06 or abs(p[3] - p0[3]) > 0.15:
        return p0
    return p


# ---------------------------------------------------------------- final microwave model
_D = C['door']      # Hd T a b r_hinge chamfer r_free tilt_x tilt_y open_angle dx dy dz dyaw
SHAPE = (0.350, _D[0], _D[1], _D[2], _D[3], _D[4], _D[5], _D[6])
TILT = _D[7:9]


# registration of the reference video; displacements from it are rescaled (fitted on dev)
REG_REF = np.array([-0.2043, 0.5599, -0.3047, -0.0274])
REG_GAIN = np.array([1.15, 0.85, 0.85, 1.0])
DZ_EXTRA, DYAW_EXTRA = 0.0012, -0.0037
BUTTON_FOLLOW = 0.25


class Microwave:
    """pose of this video's microwave (hinge position, door-top height, yaw)"""

    @staticmethod
    def _hinge(reg):
        dx, dy, dz, dpsi = _D[10:14]
        u = np.array([np.cos(reg[3]), np.sin(reg[3]), 0])
        n = np.array([np.sin(reg[3]), -np.cos(reg[3]), 0])
        p = reg.copy()
        p[:3] = reg[:3] + dx * u + dy * n + [0, 0, dz + DZ_EXTRA]
        p[3] = reg[3] + dpsi + DYAW_EXTRA
        return p

    def __init__(self, gray, mask):
        reg = REG_REF + REG_GAIN * (register(gray, mask) - REG_REF)
        self.pose = self._hinge(reg)
        # the button sits on the same case, but its few-millimetre depth cannot be read off
        # one picture, so it follows the measured displacement only partly
        ref = self._hinge(REG_REF)
        self.button_pose = ref + BUTTON_FOLLOW * (self.pose - ref)
        self.reg = reg
        self.W, self.Hd, self.T, self.a, self.b = SHAPE[:5]

    def axes(self, th=0.):
        return door_axes(self.pose, TILT, th)

    def to_world(self, P, th=0.):
        """points in (u, n, z) microwave coords; the door (angle th) if th != 0"""
        return door_world(P, self.pose, TILT, th)
