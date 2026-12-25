"""Pinhole camera and a small numpy ray caster for convex polyhedra (exact per-pixel occlusion)."""
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as R
import scene as S


class Camera:
    def __init__(self, pos, Rwc, f, cx, cy, k1=0.0, width=S.W, height=S.H):
        """Rwc maps world to camera coordinates (x right, y down, z forward)."""
        self.pos, self.Rwc, self.f, self.cx, self.cy, self.k1, self.W, self.H = pos, Rwc, f, cx, cy, k1, width, height
        u, v = np.meshgrid((np.arange(width) - cx) / f, (np.arange(height) - cy) / f)
        ux, uy = u.copy(), v.copy()
        for _ in range(8):
            s = 1 + k1 * (ux * ux + uy * uy)
            ux, uy = u / s, v / s
        d = np.stack([ux, uy, np.ones_like(ux)], -1)
        self.rays = d @ Rwc                     # world directions; ray parameter = depth along the axis

    @staticmethod
    def recorded():
        Rwc = R.from_rotvec(S.CAM['rvec']).as_matrix()
        return Camera(-Rwc.T @ S.CAM['tvec'], Rwc, S.CAM['f'], S.CAM['cx'], S.CAM['cy'], S.CAM['k1'])

    @staticmethod
    def look_at(pos, target, f, width=S.W, height=S.H):
        fwd = np.asarray(target, float) - pos; fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0, 0, 1]); right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        return Camera(np.asarray(pos, float), np.stack([right, down, fwd]), f, width / 2, height / 2, 0.0, width, height)

    def project(self, P):
        X = (P - self.pos) @ self.Rwc.T
        u = X[:, :2] / np.maximum(X[:, 2:], 1e-3)
        u = u * (1 + self.k1 * np.minimum((u ** 2).sum(1, keepdims=True), 1.0))
        return u * self.f + [self.cx, self.cy]


class Solid:
    """Convex polyhedron given by its vertices in a body frame."""
    def __init__(self, verts, color=(128, 128, 128), name=''):
        self.V = np.asarray(verts, float)
        eq = ConvexHull(self.V).equations
        _, i = np.unique(np.round(eq, 7), axis=0, return_index=True)
        eq = eq[np.sort(i)]
        self.N, self.D = eq[:, :3], -eq[:, 3]
        self.color = np.array(color, float)
        self.name = name


def box(center, half, color=(128, 128, 128), name=''):
    c, h = np.asarray(center, float), np.asarray(half, float)
    V = [c + h * np.array([a, b, d]) for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)]
    return Solid(V, color, name)


def prism(poly_yz, x0, x1, color=(128, 128, 128), name=''):
    """Extrude a polygon given in (y, z) from x0 to x1."""
    return Solid([[x, y, z] for x in (x0, x1) for y, z in poly_yz], color, name)


def hit(cam, solid, Rm, t, rect=None, origin=None, dirs=None):
    """Intersect camera rays with one posed solid. Returns (slice_y, slice_x, depth, normal) or None."""
    if rect is None:
        pts = solid.V @ Rm.T + t
        depth = (pts - cam.pos) @ cam.Rwc[2]
        if depth.max() < 0.02:
            return None
        uv = cam.project(pts)
        x0, y0 = np.floor(uv.min(0)).astype(int) - 1
        x1, y1 = np.ceil(uv.max(0)).astype(int) + 2
        if depth.min() < 0.02:
            x0, y0, x1, y1 = 0, 0, cam.W, cam.H
    else:
        x0, y0, x1, y1 = rect
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, cam.W), min(y1, cam.H)
    if x0 >= x1 or y0 >= y1:
        return None
    sy, sx = slice(y0, y1), slice(x0, x1)
    o = (cam.pos - t) @ Rm
    d = cam.rays[sy, sx] @ Rm
    den = d @ solid.N.T
    num = solid.D - solid.N @ o
    with np.errstate(divide='ignore', invalid='ignore'):
        tt = num / den
    enter = np.where(den < -1e-12, tt, -np.inf)
    leave = np.where(den > 1e-12, tt, np.inf)
    leave = np.where((np.abs(den) <= 1e-12) & (num < 0), -np.inf, leave)
    k = enter.argmax(-1)
    tin = np.take_along_axis(enter, k[..., None], -1)[..., 0]
    tout = leave.min(-1)
    ok = (tin < tout) & (tin > 0.02)
    if not ok.any():
        return None
    depth = np.where(ok, tin, np.inf)
    return sy, sx, depth, (solid.N @ Rm.T)[k]


def depth_map(cam, posed, depth=None):
    """posed: iterable of (solid, R, t). Returns the depth image (inf = empty)."""
    if depth is None:
        depth = np.full((cam.H, cam.W), np.inf)
    for s, Rm, t in posed:
        h = hit(cam, s, Rm, t)
        if h is not None:
            sy, sx, z, _ = h
            np.minimum(depth[sy, sx], z, out=depth[sy, sx])
    return depth
