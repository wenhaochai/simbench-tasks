"""Camera and T geometry shared by initial pose fitting and rendering.

Coordinates on the table are (tip_y, tip_x - 0.55), in metres, with +z up.
The origin of the visual mesh lies 55 mm from the back of the crossbar.
"""
import numpy as np
import cv2
from scipy.optimize import least_squares


def project(M, xyz):
    v = xyz @ M[:, :3].T + M[:, 3]
    return v[..., :2] / v[..., 2:]


def unproject(M, uv, z):
    H = M[:, [0, 1, 3]].copy()
    H[:, 2] += z * M[:, 2]
    v = np.linalg.inv(H) @ np.r_[uv, 1.]
    return v[:2] / v[2]


def shape(d):
    length, span, bar, stem, height = d
    a, b = span / 2, stem / 2
    return np.array([[-a, 0], [a, 0], [a, bar], [b, bar],
                     [b, length], [-b, length], [-b, bar], [-a, bar]]) - [0, .055]


def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, s], [-s, c]])


def vertices(d, pose):
    xy = shape(d) @ rot(pose[2]) + pose[:2]
    return np.column_stack((np.tile(xy, (2, 1)), np.repeat([0, d[4]], 8)))


PARTS = [[0, 1, 2, 7, 8, 9, 10, 15], [3, 4, 5, 6, 11, 12, 13, 14]]


def polys(M, d, pose):
    uv = project(M, vertices(d, pose)).astype(np.float32)
    return [cv2.convexHull(uv[i]).reshape(-1, 2).astype(float) for i in PARTS]


def edges(m):
    """Midpoints of pixel pairs that straddle the silhouette."""
    y, x = np.where(m[:, 1:] != m[:, :-1])
    v, u = np.where(m[1:, :] != m[:-1, :])
    return np.vstack([np.c_[x+.5, y], np.c_[u, v+.5]])


def distance(p, uv):
    # Maximum signed distance to the supporting lines of a convex polygon.
    q = np.roll(p, -1, axis=0) - p
    n = q[:, ::-1] * [1, -1] / np.sqrt((q*q).sum(1))[:, None]
    return np.max(n @ uv.T - (p*n).sum(1)[:, None], axis=0)


def posefit(M, d, m):
    uv = edges(m)
    xy = unproject(M, np.argwhere(m).mean(0)[::-1], d[-1]/2)

    def err(p):
        a, b = polys(M, d, p)
        return np.minimum(distance(a, uv), distance(b, uv))

    def jac(p):
        h = np.array([1e-5, 1e-5, 1e-4])
        e = err(p)
        return np.array([(err(p+v)-e)/s for v, s in zip(np.diag(h), h)]).T

    # Rank rotations around the backprojected image centroid. For clipped
    # shapes also try additional seeds if the first local fit is poor.
    seeds = [np.r_[xy, t] for t in np.arange(0, 6.28, .1)]
    seeds.sort(key=lambda p: np.sum(err(p)**2))
    best = np.inf
    for p0 in seeds[:1] + seeds[1::3]:
        fit = least_squares(err, p0, jac=jac, xtol=1.e-6, max_nfev=30)
        rms = np.sqrt(np.mean(fit.fun**2))
        if rms < best:
            pose, best = fit.x, rms
        if best < .45:
            break
    return pose, best


def silhouette(M, d, pose):
    # Evaluate the union of the two projected prisms at pixel centers.
    mask = np.zeros((240, 320), bool)
    for p in polys(M, d, pose):
        x, y = np.maximum(0, np.floor(p.min(0)).astype(int))
        u, v = np.minimum([320, 240], np.ceil(p.max(0)).astype(int)+1)
        if x < u and y < v:
            yy, xx = np.mgrid[y:v, x:u]
            ds = distance(p, np.stack([xx.ravel(), yy.ravel()], 1))
            mask[y:v, x:u] |= (ds <= 0).reshape(v-y, u-x)
    return mask
