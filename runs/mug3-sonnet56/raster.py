"""Small z-buffer rasteriser for convex parts (no OpenGL needed)."""
import numpy as np
from scipy.spatial import ConvexHull

def triangles(verts):
    """Outward oriented triangles of the convex hull: (n,3,3)."""
    h = ConvexHull(verts)
    T = verts[h.simplices]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    flip = (n * h.equations[:, :3]).sum(1) < 0
    T[flip] = T[flip][:, [0, 2, 1]]
    return T

class Camera:
    def __init__(s, R, t, f, w, h):
        s.R, s.t, s.f, s.w, s.h = R, t, f, w, h
        s.C = -R.T @ t

def draw(cam, tris, colors, ids, zb, col, idb, light=True):
    """tris (n,3,3) in world coordinates; zb holds 1/z (larger = nearer)."""
    if not len(tris):
        return
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ln = np.linalg.norm(nrm, axis=1)
    front = ((nrm * (cam.C - tris[:, 0])).sum(1) > 0) & (ln > 1e-12)
    tris, colors, ids, nrm = tris[front], colors[front], ids[front], nrm[front] / ln[front, None]
    X = tris @ cam.R.T + cam.t
    keep = (X[..., 2] > .03).all(1)
    X, colors, ids, nrm = X[keep], colors[keep], ids[keep], nrm[keep]
    uv = cam.f * X[..., :2] / X[..., 2:] + [cam.w / 2, cam.h / 2]
    iz = 1 / X[..., 2]
    if light:
        L = np.array([-.35, -.25, .9]); L /= np.linalg.norm(L)
        colors = np.clip(colors * (.62 + .45 * np.clip(nrm @ L, 0, 1))[:, None], 0, 255)
    lo = np.maximum(np.ceil(uv.min(1) - .5), 0).astype(int)
    hi = np.minimum(np.floor(uv.max(1) - .5), [cam.w - 1, cam.h - 1]).astype(int)
    vis = (hi >= lo).all(1)
    for i in np.nonzero(vis)[0]:
        (ax, ay), (bx, by), (cx, cy) = uv[i].tolist()
        d = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(d) < 1e-9:
            continue
        x0, y0 = lo[i]; x1, y1 = hi[i]
        px = np.arange(x0, x1 + 1) + .5
        py = (np.arange(y0, y1 + 1) + .5)[:, None]
        w1 = ((px - ax) * (cy - ay) - (py - ay) * (cx - ax)) / d
        w2 = ((bx - ax) * (py - ay) - (by - ay) * (px - ax)) / d
        w0 = 1 - w1 - w2
        z = w0 * iz[i, 0] + w1 * iz[i, 1] + w2 * iz[i, 2]
        sl = (slice(y0, y1 + 1), slice(x0, x1 + 1))
        m = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6) & (z > zb[sl])
        zb[sl][m] = z[m]
        idb[sl][m] = ids[i]
        if col is not None:
            col[sl][m] = colors[i]
