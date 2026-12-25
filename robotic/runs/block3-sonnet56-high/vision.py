"""Start state from the first frame, and the model of how the true masks are segmented."""
import numpy as np
import cv2
from scipy.optimize import minimize

import calib as C
import geom
import physics


def _soft(first_bgr, test, S=4):
    big = cv2.resize(first_bgr, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
    hsv = cv2.cvtColor(big, cv2.COLOR_BGR2HSV)
    m = test(hsv[..., 0], hsv[..., 1], hsv[..., 2]).astype(np.uint8) * 255
    return cv2.resize(m, (C.IMG, C.IMG), interpolation=cv2.INTER_AREA) / 255.0


def _largest(a):
    n, lab, st, _ = cv2.connectedComponentsWithStats((a > 0.25).astype(np.uint8))
    if n <= 1:
        return a * 0
    return a * (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA]))


def outline_and_top(first_bgr, mask0):
    """Physical outline of the block (without its reflection) and its brighter, more orange top."""
    near = cv2.dilate(mask0.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(float)
    # brightness thresholds relative to the block itself (about 250 in the dev videos)
    bright = float(np.percentile(cv2.cvtColor(first_bgr, cv2.COLOR_BGR2HSV)[..., 2][mask0], 90))
    body = _largest(_soft(first_bgr, lambda h, s, v: ((h <= 22) | (h >= 165)) & (s >= 110)
                          & (v >= 0.56 * bright)) * near)
    top = _largest(_soft(first_bgr, lambda h, s, v: (h >= 8) & (h <= 26) & (s >= 90)
                         & (v >= 0.72 * bright)) * near)
    return body, top


def _ground_point(cam, uv, z):
    d = cam.R.T @ np.r_[(uv - cam.cxy) / cam.f, 1.0]
    return cam.c + d * (z - cam.c[2]) / d[2]


def fit_start(first_bgr, mask0):
    """(x, y, yaw) of the block standing on the table that best explains the first frame."""
    mask0 = mask0.astype(bool)
    cam = geom.recorded_camera()
    body, top = outline_and_top(first_bgr, mask0)
    if body.sum() < 30:
        body, top = mask0.astype(float), top * 0
    use_top = top.sum() > 15
    ys, xs = np.nonzero(body > 0.5)
    xy = _ground_point(cam, np.array([xs.mean(), ys.mean()]), C.TABLE_Z + C.BLOCK_H / 2)[:2]

    def loss(p):
        pos, q = physics.rest_pose(*p)
        solid = geom.hex_solid(pos, geom.quat2mat(q))
        e = ((geom.coverage(cam, solid, ss=6) - body) ** 2).sum()
        if use_top:
            e += ((geom.coverage(cam, solid, ss=6, faces=[6]) - top) ** 2).sum()
        return e

    best = None
    for yaw in np.arange(6) * np.pi / 18:          # the prism repeats every 60 degrees
        x0 = np.r_[xy, yaw]
        e = loss(x0)
        if best is None or e < best[0]:
            best = (e, x0)
    res = None
    for yaw_step in (0.2, -0.2):
        x0 = best[1]
        r = minimize(loss, x0, method='Nelder-Mead',
                     options={'initial_simplex': x0 + np.vstack([np.zeros(3), np.diag([0.08, 0.15, yaw_step])]),
                              'maxiter': 250, 'xatol': 1e-3, 'fatol': 1e-3})
        if res is None or r.fun < res.fun:
            res = r
    return res.x


class MaskModel:
    """Turns the simulated block into the mask a colour segmentation of the video would give.

    Geometry gives the visible pixels of the block. The colour threshold behind the true masks
    differs from that in two ways while the block stands in the open: it drops the pale middle of
    the lit top face and takes in the block's reflection on the glossy table below it. Both are
    measured once, on the first frame, and follow the simulated block. This only changes how the
    block is drawn; it never touches the simulated state.
    """

    def __init__(self, first_bgr, mask0, motion, state0):
        self.cam = geom.recorded_camera()
        self.motion = motion
        cov, _ = self.geometry(state0, 0)
        g = cov > 0.5
        mask0 = mask0.astype(bool)
        near = cv2.dilate(g.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool)
        self.add = (mask0 & ~g & near).astype(np.float32)
        self.rem = (g & ~mask0).astype(np.float32)
        self.ref = self.cam.project(state0['pos'])

    def gripper(self, state, frame):
        pos, quat, g = self.motion.at(frame)
        _, z0 = geom.finger_offsets(g)
        return geom.gripper_solids(pos, geom.quat2mat(quat), state['half'], z0), pos

    def geometry(self, state, frame):
        solids, tcp = self.gripper(state, frame)
        block = geom.hex_solid(state['pos'], state['R'])
        return geom.coverage(self.cam, block, solids, ss=4), tcp

    def weights(self, state, tcp):
        """How much the lit-top and the reflection corrections apply to this state (0..1)."""
        lowest = (geom.hex_vertices() @ state['R'].T + state['pos'])[:, 2].min()
        upright = np.clip((state['R'][2, 2] - 0.9) / 0.08, 0, 1)
        resting = np.clip(1 - (lowest - C.TABLE_Z - 0.02) / 0.15, 0, 1) * upright
        # the gripper above the block shades the top face, which then passes the colour threshold
        dist = np.hypot(*(tcp[:2] - state['pos'][:2]))
        lit = np.clip((dist - 0.15) / 0.10, 0, 1)
        return float(resting * lit), float(resting)

    def mask(self, state, frame):
        cov, tcp = self.geometry(state, frame)
        w_top, w_ref = self.weights(state, tcp)
        if cov.sum() == 0:
            return cov > 0.5
        shift = self.cam.project(state['pos']) - self.ref
        M = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
        move = lambda a: cv2.warpAffine(a, M, (C.IMG, C.IMG), flags=cv2.INTER_LINEAR)
        out = cov.copy()
        if w_top > 0:
            rem = move(self.rem)
            out = np.where(rem > 0, out * (1 - w_top * rem), out)
        if w_ref > 0:
            add = move(self.add) * w_ref
            solids, _ = self.gripper(state, frame)
            ys, xs = np.nonzero(add > 0)
            if len(ys):
                d = np.stack([(xs - self.cam.cxy) / self.cam.f, (ys - self.cam.cxy) / self.cam.f,
                              np.ones(len(xs))], 1) @ self.cam.R
                hidden = np.zeros(len(xs), bool)
                for s in solids:
                    hidden |= np.isfinite(s.cast(self.cam.c, d)[0])
                add[ys[hidden], xs[hidden]] = 0
            out = np.maximum(out, add)
        return out > 0.5
