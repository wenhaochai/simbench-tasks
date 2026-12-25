"""Visible silhouette of the red cube: depth test against the fingers and the black cube."""
import numpy as np
from scene import raster
from shapes import finger_parts, box_parts


def cube_masks(cam, out, p, parts=None, frames=None):
    W, H = cam.size; n = len(out['t']); M = np.zeros((n, H, W), bool); parts = parts or finger_parts(p['pad_w'], p['pad_z'])
    rv, rf = box_parts([p['red']] * 3); bv, bf = box_parts(p['black'])
    for i in (range(n) if frames is None else frames):
        zb = np.zeros((H, W)); ids = np.zeros((H, W), np.uint8)
        R, T = out['red'][0][i, 0], out['red'][1][i, 0]
        uv, z = cam.project(rv @ R.T + T); raster(uv, z, rf, zb, ids, 1)
        lo, hi = uv.min(0) - 2, uv.max(0) + 2
        for ln, V, Fc, _ in parts:
            R, T = out['links'][ln]; u, z = cam.project(V @ R[i, 0].T + T[i, 0])
            if (u.max(0) > lo).all() and (u.min(0) < hi).all(): raster(u, z, Fc, zb, ids, 2)
        if 'black' in out:
            u, z = cam.project(bv @ out['black'][0][i, 0].T + out['black'][1][i, 0])
            if (u.max(0) > lo).all() and (u.min(0) < hi).all(): raster(u, z, bf, zb, ids, 3)
        M[i] = ids == 1
    return M
