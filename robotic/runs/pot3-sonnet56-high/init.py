"""Start state: pot position and yaw from the first frame's mask."""
import cv2
import numpy as np
from scipy.optimize import minimize
import params as P
import meshes
import masks
import raster


def yaw_mat(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def backproject(u, v, z):
    d = P.CAM_R.T @ np.array([(u - P.CAM_C[0]) / P.CAM_F, (v - P.CAM_C[1]) / P.CAM_F, 1.0])
    return P.CAM_POS + d * (z - P.CAM_POS[2]) / d[2]


def supports(x, y):
    """Height of the surface under a point of the kitchen."""
    sx0, sy0, sx1, sy1, _ = P.SINK
    return P.Z_SINK if (sx0 < x < sx1 and sy0 < y < sy1) else P.Z_COUNTER


class Fit:
    def __init__(self, mask, gripper_tris):
        self.m = mask.astype(np.float32)
        self.cam = raster.Camera(ss=3)
        self.static = masks.static_depth(self.cam)
        if gripper_tris is not None:
            raster.raster(self.cam, gripper_tris, self.static)
        self.pot = meshes.pot()[0]

    def cover(self, x, y, yaw, z):
        return masks.pot_coverage(self.cam, self.static, masks.place(self.pot, [x, y, z], yaw_mat(yaw)))

    def loss(self, x, y, yaw, z):
        return float(np.abs(self.cover(x, y, yaw, z) - self.m).sum())


def nelder(f, x0, steps, iters):
    x0 = np.array(x0, float)
    sim = np.vstack([x0, x0 + np.diag(steps)])
    return minimize(f, x0, method='Nelder-Mead',
                    options=dict(initial_simplex=sim, maxiter=iters, xatol=2e-3, fatol=0.05))


def front_handle(image, mask, x, y, z):
    """Azimuth of a handle that points towards the camera, or None.

    Such a handle does not change the outline, but it shows on the band as a light end face
    with a dark side edge. Unwrap the band's brightness around the side facing the camera
    and look for that sharp step down."""
    grey = np.asarray(image, np.float32).mean(2)
    big = cv2.resize(grey, None, fx=8, fy=8, interpolation=cv2.INTER_CUBIC)
    offs = np.radians(np.arange(-70, 71, 2))
    az = np.arctan2(P.CAM_POS[1] - y, P.CAM_POS[0] - x)
    phi, r = az + offs, P.POT_R + 0.03
    lum, inside = [], np.ones(len(offs), bool)
    for h in np.linspace(0.70, 0.93, 9):                     # heights across the band
        pts = np.stack([x + r*np.cos(phi), y + r*np.sin(phi), np.full(len(phi), z + h*P.POT_H)], 1)
        q = (pts - P.CAM_POS) @ P.CAM_R.T
        u = P.CAM_F * q[:, 0] / q[:, 2] + P.CAM_C[0]
        v = P.CAM_F * q[:, 1] / q[:, 2] + P.CAM_C[1]
        lum.append(cv2.remap(big, (u*8 - 0.5).astype(np.float32)[None],
                             (v*8 - 0.5).astype(np.float32)[None], cv2.INTER_LINEAR)[0])
        ui = np.clip(u.astype(int), 0, mask.shape[1] - 1)
        vi = np.clip(v.astype(int), 0, mask.shape[0] - 1)
        inside &= mask[vi, ui]
    lum = np.mean(lum, 0)
    best, where = 0.0, None
    for k in range(2, len(offs) - 2):
        if not (np.radians(-45) <= offs[k] <= np.radians(55)) or not (inside[k-2] and inside[k+2]):
            continue
        step = (lum[k-2] - lum[k+2]) / max(lum[k-2], 1.0)
        if step > best:
            best, where = step, k
    if best < 0.14:
        return None
    half_width = np.arctan(P.TAB_W / P.POT_R)               # the step is the handle's right edge
    return float(az + offs[where] - half_width)


def fit_pot(mask, state0=None, image=None):
    """Returns (x, y, yaw, z, iou) of the pot's bottom centre."""
    mask = np.asarray(mask) > 0
    gt = None
    if state0 is not None:
        from physics import Motion, hand_pose, half_gap
        mot = Motion(state0[None])
        pos, _, op, rv, _ = mot(0)
        hp, R = hand_pose(pos, rv)
        g = half_gap(op)
        gt = masks.place(meshes.gripper(g, g)[0], hp, R.as_matrix())
    fit = Fit(mask, gt)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:                                   # no pot visible: put it on the stove
        return 1.3, 3.0, np.pi/2, P.Z_COUNTER, 0.0
    u, v = xs.mean() + 0.5, ys.mean() + 0.5

    def search(z, zfree):
        p = backproject(u, v, z + 0.33)
        best = None
        for yaw in (0.0, 0.5, 1.1, np.pi/2, 2.05, 2.65):
            val = fit.loss(p[0], p[1], yaw, z)
            if best is None or val < best[0]:
                best = (val, yaw)
        starts = [best[1], best[1] + 1.2]
        out = None
        for yaw in starts:
            r = nelder(lambda q: fit.loss(q[0], q[1], q[2], z), [p[0], p[1], yaw], [0.2, 0.2, 0.35], 160)
            if out is None or r.fun < out.fun:
                out = r
        sol = [out.x[0], out.x[1], out.x[2], z]
        val = out.fun
        if zfree:
            r = nelder(lambda q: fit.loss(*q), sol, [0.2, 0.3, 0.35, 0.2], 250)
            sol, val = list(r.x), r.fun
        return val, sol

    val, sol = search(P.Z_COUNTER, False)
    # tabs pointing to the camera or away do not show in the outline: keep them across then
    side = fit.loss(sol[0], sol[1], np.pi/2, P.Z_COUNTER)
    if side <= val * 1.03 + 2:
        sol[2], val = np.pi/2, min(side, val)

    def iou(s):
        c = fit.cover(s[0], s[1], s[2], s[3]) > 0.5
        return (c & mask).sum() / max((c | mask).sum(), 1)

    # where the outline leaves the yaw open, the handle's appearance can settle it
    if image is not None:
        angles = np.arange(0.0, 180.0, 5.0)
        losses = np.array([fit.loss(sol[0], sol[1], np.radians(a), sol[3]) for a in angles])
        open_ = angles[losses <= min(losses.min(), val) * 1.03 + 4]
        if len(open_) > 4:
            phi = front_handle(image, mask, sol[0], sol[1], sol[3])
            if phi is not None:
                a = np.degrees(phi) % 180
                if np.min(np.abs((open_ - a + 90) % 180 - 90)) <= 5:
                    sol[2] = np.radians(a)

    q = iou(sol)
    if q < 0.75:           # the outline does not fit a pot standing on the counter
        for z in (P.Z_SINK, P.Z_COUNTER):
            v2, s2 = search(z, True)
            if v2 < 0.7 * val:
                s2[3] = float(np.clip(s2[3], P.Z_SINK, 2.0))
                val, sol, q = v2, s2, iou(s2)
    x, y, yaw, z = sol
    return float(x), float(y), float(yaw % np.pi), float(z), float(q)
