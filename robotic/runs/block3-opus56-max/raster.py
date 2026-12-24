"""Small software rasteriser (z-buffer, numpy) - no GPU or display needed."""
import numpy as np

def rasterize(cam, tris, ids, ss=1, near=0.02, want_bary=False):
    """tris (N,3,3) world triangles, ids (N,) labels.  Returns label image (-1: nothing), depth and optionally triangle index
    and barycentric weights, all at ss times the resolution of the camera."""
    w, h = cam.size[0]*ss, cam.size[1]*ss
    lab = np.full((h, w), -1, np.int32); zb = np.zeros((h, w)); idx = np.full((h, w), -1, np.int32) if want_bary else None
    bar = np.zeros((h, w, 3)) if want_bary else None
    q = cam.to_cam(np.asarray(tris, float)); ids = np.asarray(ids)
    keep = (q[..., 2] > near).all(1); uv = q[..., :2]/np.maximum(q[..., 2:3], near)*cam.f + cam.c; uv = (uv+0.5)*ss-0.5; iz = 1/np.maximum(q[..., 2], near)
    lo, hi = np.floor(uv.min(1)).astype(int), np.ceil(uv.max(1)).astype(int)
    for k in np.where(keep & (hi[:, 0] >= 0) & (hi[:, 1] >= 0) & (lo[:, 0] < w) & (lo[:, 1] < h))[0]:
        (x0, y0), (x1, y1), (x2, y2) = uv[k]; area = (x1-x0)*(y2-y0)-(x2-x0)*(y1-y0)
        if abs(area) < 1e-9: continue
        a, b = max(lo[k, 0], 0), min(hi[k, 0]+1, w); c, d = max(lo[k, 1], 0), min(hi[k, 1]+1, h)
        if a >= b or c >= d: continue
        X, Y = np.arange(a, b)[None, :], np.arange(c, d)[:, None]
        w0 = ((x1-X)*(y2-Y)-(x2-X)*(y1-Y))/area; w1 = ((x2-X)*(y0-Y)-(x0-X)*(y2-Y))/area; w2 = 1-w0-w1
        z = w0*iz[k, 0]+w1*iz[k, 1]+w2*iz[k, 2]; s = zb[c:d, a:b]
        m = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9) & (z > s)
        if not m.any(): continue
        s[m] = z[m]; lab[c:d, a:b][m] = ids[k]
        if want_bary:
            idx[c:d, a:b][m] = k; bb = np.stack(np.broadcast_arrays(w0*iz[k, 0], w1*iz[k, 1], w2*iz[k, 2]), -1)[m]; bar[c:d, a:b][m] = bb/bb.sum(1, keepdims=True)
    return (lab, zb, idx, bar) if want_bary else (lab, zb)

BOX_Q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
def box(lo, hi):
    """triangles (outward normals) of an axis aligned box"""
    v = np.array([[(lo, hi)[i][0], (lo, hi)[j][1], (lo, hi)[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)
    return np.array([[v[q[a]] for a in t] for q in BOX_Q for t in ((0, 1, 2), (0, 2, 3))])
def prism(ring, z0, z1):
    """triangles of a vertical prism over a counter-clockwise ring (n,2)"""
    n = len(ring); r = np.asarray(ring, float); lo, hi = np.c_[r, np.full(n, z0)], np.c_[r, np.full(n, z1)]; T = []
    for i in range(n):
        j = (i+1) % n; T += [[lo[i], lo[j], hi[j]], [lo[i], hi[j], hi[i]]]
    for i in range(1, n-1): T += [[hi[0], hi[i], hi[i+1]], [lo[0], lo[i+1], lo[i]]]
    return np.array(T)
def quat_mat(q):
    w, x, y, z = q; return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
