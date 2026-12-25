"""Tiny z-buffer triangle rasterizer (numpy). Pixel centres at integer coordinates."""
import numpy as np

def project(K, Rc, tc, P):
    """P (...,3) world -> (u,v,z) camera."""
    pc = P @ Rc.T + tc
    z = pc[..., 2]
    zz = np.where(z > 1e-4, z, 1e-4)
    u = K[0] * pc[..., 0] / zz + K[2]
    v = K[1] * pc[..., 1] / zz + K[3]
    return u, v, z

def zbuffer(U, V, Z, ids, H, W, roi=None, return_tri=False):
    """U,V,Z: (N,3) per-vertex screen coords and depth. ids (N,) int >=1.
    returns id buffer (H,W) int32 (0 = background) [and the front triangle index buffer, -1 = none]."""
    if roi is None:
        roi = (0, 0, W, H)
    x0r, y0r, x1r, y1r = roi
    idb = np.zeros((H, W), np.int32)
    wb = np.zeros((H, W), np.float64)  # 1/z, larger is closer
    tb = np.full((H, W), -1, np.int32) if return_tri else None
    ok = (Z > 1e-3).all(1)
    umin = np.floor(U.min(1)); umax = np.ceil(U.max(1))
    vmin = np.floor(V.min(1)); vmax = np.ceil(V.max(1))
    ok &= (umax >= x0r) & (umin < x1r) & (vmax >= y0r) & (vmin < y1r)
    area = (U[:, 1] - U[:, 0]) * (V[:, 2] - V[:, 0]) - (U[:, 2] - U[:, 0]) * (V[:, 1] - V[:, 0])
    ok &= np.abs(area) > 1e-9
    for k in np.nonzero(ok)[0]:
        xa = int(max(umin[k], x0r)); xb = int(min(umax[k], x1r - 1))
        ya = int(max(vmin[k], y0r)); yb = int(min(vmax[k], y1r - 1))
        if xb < xa or yb < ya:
            continue
        xs = np.arange(xa, xb + 1, dtype=np.float64)
        ys = np.arange(ya, yb + 1, dtype=np.float64)[:, None]
        u0, u1, u2 = U[k]; v0, v1, v2 = V[k]
        a = area[k]
        w0 = ((u1 - xs) * (v2 - ys) - (u2 - xs) * (v1 - ys)) / a
        w1 = ((u2 - xs) * (v0 - ys) - (u0 - xs) * (v2 - ys)) / a
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        if not inside.any():
            continue
        iz = w0 / Z[k, 0] + w1 / Z[k, 1] + w2 / Z[k, 2]
        sub = wb[ya:yb + 1, xa:xb + 1]
        upd = inside & (iz > sub)
        sub[upd] = iz[upd]
        idb[ya:yb + 1, xa:xb + 1][upd] = ids[k]
        if tb is not None:
            tb[ya:yb + 1, xa:xb + 1][upd] = k
    if tb is not None:
        return idb, tb
    return idb
