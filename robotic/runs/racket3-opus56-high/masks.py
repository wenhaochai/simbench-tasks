"""Visible part of the ball: rays through the pixels of its disc against every other body of the simulated scene."""
import numpy as np, mujoco
from model import project, pixel_rays, CAM_T


def ball_masks(o, hw=(480, 640), sub=1, frames=None):
    m = o['model']; d = mujoco.MjData(m); K = len(o['xpos']); frames = range(K) if frames is None else frames
    M = np.zeros((len(frames),) + hw, bool); gb = m.geom('ball').id; r = m.geom_size[gb, 0]
    for a, k in enumerate(frames):
        d.geom_xpos[:], d.geom_xmat[:] = o['gpos'][k], o['gmat'][k].reshape(-1, 9)
        c = o['gpos'][k, gb]; (u, v), z = project(c)
        if z < .05: continue
        R = 600 * r / (z - r) * 1.15 + 3
        x = np.arange(max(0, int(u - R)), min(hw[1], int(u + R) + 1), sub); y = np.arange(max(0, int(v - R)), min(hw[0], int(v + R) + 1), sub)
        if not len(x) or not len(y): continue
        X, Y = np.meshgrid(x, y); X, Y = X.ravel(), Y.ravel(); D = pixel_rays(np.c_[X, Y])
        b = D @ (c - CAM_T); q = b * b - ((c - CAM_T) ** 2).sum() + r * r; h = q > 0; X, Y, D = X[h], Y[h], D[h]
        if not len(X): continue
        t = b[h] - np.sqrt(q[h]); gid = np.zeros(len(X), np.int32); dist = np.zeros(len(X))
        mujoco.mj_multiRay(m, d, CAM_T, D.ravel(), None, 1, m.geom_bodyid[gb], gid, dist, None, len(X), 10.)
        vis = (dist < 0) | (dist > t - .0005); M[a, Y[vis], X[vis]] = True
    return M
