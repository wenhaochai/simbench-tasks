"""Visible-box masks: exact ray/box intersection per pixel, robot occlusion from projected
robot polygons (depth per polygon)."""
import numpy as np, cv2
import softrender


class RayGrid:
    def __init__(self, cam, shape=(480, 640)):
        H, W = shape
        v, u = np.mgrid[0:H, 0:W].astype(np.float64)
        xd = (u - cam.cx) / cam.f; yd = (v - cam.cy) / cam.f
        x, y = xd.copy(), yd.copy()
        for _ in range(20):  # invert x_d = x (1 + k1 r^2)
            r2 = x * x + y * y; x = xd / (1 + cam.k1 * r2); y = yd / (1 + cam.k1 * r2)
        dc = np.stack([x, y, np.ones_like(x)], -1)          # camera-frame ray, z=1
        self.dw = dc @ cam.R                                  # world-frame direction (cam.R: world->cam)
        self.C = cam.C; self.cam = cam; self.shape = shape


def box_depth(rg, pos, R, half, bbox):
    """depth (camera z) of the front surface of box for pixels in bbox; inf where no hit"""
    x0, y0, x1, y1 = bbox
    D = rg.dw[y0:y1, x0:x1] @ R          # ray dir in box frame (z_cam=1 scaling kept)
    O = (rg.C - pos) @ R
    with np.errstate(divide='ignore', invalid='ignore'):
        inv = 1.0 / D
        t1 = (-half - O) * inv; t2 = (half - O) * inv
    tmin = np.nanmax(np.minimum(t1, t2), -1); tmax = np.nanmin(np.maximum(t1, t2), -1)
    hit = (tmax >= tmin) & (tmax > 0)
    out = np.full(hit.shape, np.inf); out[hit] = np.maximum(tmin[hit], 0)  # t == camera depth since dc_z=1
    return out


def visible_box(rg, pos, R, half, robot_polys):
    cam = rg.cam; H, W = rg.shape
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half
    uv, z = cam.proj(corners @ R.T + pos)
    m = np.zeros(rg.shape, bool)
    if (z < 0.05).any(): return m
    x0 = int(max(0, np.floor(uv[:, 0].min()) - 2)); x1 = int(min(W, np.ceil(uv[:, 0].max()) + 3))
    y0 = int(max(0, np.floor(uv[:, 1].min()) - 2)); y1 = int(min(H, np.ceil(uv[:, 1].max()) + 3))
    if x1 <= x0 or y1 <= y0: return m
    bd = box_depth(rg, pos, R, half, (x0, y0, x1, y1))
    occ = np.full(bd.shape, np.inf)
    for P in robot_polys:
        puv, pz = cam.proj(P)
        if (pz < 0.05).any(): continue
        if puv[:, 0].max() < x0 or puv[:, 0].min() > x1 or puv[:, 1].max() < y0 or puv[:, 1].min() > y1: continue
        px0 = int(max(x0, np.floor(puv[:, 0].min()))); px1 = int(min(x1, np.ceil(puv[:, 0].max()) + 1))
        py0 = int(max(y0, np.floor(puv[:, 1].min()))); py1 = int(min(y1, np.ceil(puv[:, 1].max()) + 1))
        if px1 <= px0 or py1 <= py0: continue
        patch = np.zeros((py1 - py0, px1 - px0), np.uint8)
        pts = np.round((puv - [px0, py0]) * 4).astype(np.int32)
        cv2.fillConvexPoly(patch, cv2.convexHull(pts), 1, cv2.LINE_8, 2)
        sub = occ[py0 - y0:py1 - y0, px0 - x0:px1 - x0]
        np.minimum(sub, np.where(patch > 0, pz.mean(), np.inf), out=sub)
    m[y0:y1, x0:x1] = np.isfinite(bd) & (bd < occ)
    return m
