"""A small z-buffer rasteriser in numpy (no OpenGL is needed)."""
import numpy as np
from scipy.spatial import ConvexHull


class Mesh:
    """triangles (M,3,3) with one base colour (M,3, BGR) each"""

    def __init__(self, tris, colors):
        self.t = np.asarray(tris, float).reshape(-1, 3, 3)
        c = np.asarray(colors, float)
        self.c = np.tile(c, (len(self.t), 1)) if c.ndim == 1 else c

    @staticmethod
    def join(meshes):
        meshes = [m for m in meshes if len(m.t)]
        return Mesh(np.concatenate([m.t for m in meshes]), np.concatenate([m.c for m in meshes]))

    def moved(self, R, t):
        return Mesh(self.t @ R.T + t, self.c)


def hull(points, color):
    """convex solid spanned by points"""
    p = np.asarray(points, float)
    h = ConvexHull(p)
    tris = p[h.simplices]
    cen = p[h.vertices].mean(0)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    flip = ((tris[:, 0] - cen) * n).sum(1) < 0
    tris[flip] = tris[flip][:, ::-1]
    return Mesh(tris, color)


def box(lo, hi, color):
    return hull([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], color)


def circle(c, axis, r, n=16):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    a = np.cross(axis, [0, 0, 1.] if abs(axis[2]) < 0.9 else [1., 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(axis, a)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.asarray(c, float) + r * (np.cos(th)[:, None] * a + np.sin(th)[:, None] * b)


def cylinder(p0, p1, r0, color, r1=None, n=16):
    ax = np.subtract(p1, p0)
    return hull(np.r_[circle(p0, ax, r0, n), circle(p1, ax, r0 if r1 is None else r1, n)], color)


def capsule(p0, p1, r, color, n=10):
    ax = np.subtract(p1, p0).astype(float)
    ax /= np.linalg.norm(ax)
    pts = [circle(p0, ax, r, n), circle(p1, ax, r, n),
           circle(p0 - 0.6 * r * ax, ax, 0.75 * r, n), circle(p1 + 0.6 * r * ax, ax, 0.75 * r, n),
           [p0 - r * ax, p1 + r * ax]]
    return hull(np.concatenate(pts), color)


class Camera:
    """pinhole camera with optional radial distortion.  R: world <- camera, c: centre"""

    def __init__(self, f, cx, cy, k1, R, c=(0, 0, 0), size=(640, 480)):
        self.f, self.cx, self.cy, self.k1 = f, cx, cy, k1
        self.R, self.c = np.asarray(R, float), np.asarray(c, float)
        self.w, self.h = size

    def project(self, P):
        Pc = (P - self.c) @ self.R
        z = Pc[..., 2]
        xy = Pc[..., :2] / np.maximum(z, 1e-3)[..., None]
        r2 = np.minimum((xy ** 2).sum(-1, keepdims=True), 1.5)
        return xy * (1 + self.k1 * r2) * self.f + [self.cx, self.cy], z


class Buffer:
    """depth buffer plus, optionally, colour"""

    def __init__(self, cam, color=None):
        self.cam = cam
        self.z = np.full((cam.h, cam.w), np.inf)
        self.img = None if color is None else color.astype(float).copy()

    def copy(self):
        b = Buffer(self.cam)
        b.z = self.z.copy()
        b.img = None if self.img is None else self.img.copy()
        return b

    def draw(self, mesh, shade=None, texture=None):
        """shade: unit light direction (flat shading); texture: f(world points (N,3)) -> BGR (N,3)"""
        if not len(mesh.t):
            return
        uv, z = self.cam.project(mesh.t)
        col = mesh.c
        if shade is not None:
            n = np.cross(mesh.t[:, 1] - mesh.t[:, 0], mesh.t[:, 2] - mesh.t[:, 0])
            n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
            view = mesh.t.mean(1) - self.cam.c
            n[(n * view).sum(1) > 0] *= -1
            col = col * (0.55 + 0.45 * np.clip(n @ shade, 0, 1))[:, None]
        lo = np.maximum(np.floor(uv.min(1)).astype(int), 0)
        hi = np.minimum(np.ceil(uv.max(1)).astype(int), [self.cam.w - 1, self.cam.h - 1])
        ok = (z > 0.02).all(1) & (hi >= lo).all(1)
        e1, e2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
        area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        ok &= np.abs(area) > 1e-9
        for i in np.nonzero(ok)[0]:
            x0, y0 = lo[i]
            x1, y1 = hi[i]
            xs = np.arange(x0, x1 + 1) - uv[i, 0, 0]
            ys = (np.arange(y0, y1 + 1) - uv[i, 0, 1])[:, None]
            w1 = (xs * e2[i, 1] - ys * e2[i, 0]) / area[i]
            w2 = (ys * e1[i, 0] - xs * e1[i, 1]) / area[i]
            w0 = 1 - w1 - w2
            inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
            if not inside.any():
                continue
            iz = w0 / z[i, 0] + w1 / z[i, 1] + w2 / z[i, 2]
            depth = 1.0 / np.where(inside, iz, 1.0)
            zb = self.z[y0:y1 + 1, x0:x1 + 1]
            win = inside & (depth < zb)
            if not win.any():
                continue
            zb[win] = depth[win]
            if self.img is None:
                continue
            if texture is None:
                self.img[y0:y1 + 1, x0:x1 + 1][win] = col[i]
            else:
                W = np.stack([w0[win] / z[i, 0], w1[win] / z[i, 1], w2[win] / z[i, 2]], 1) * depth[win][:, None]
                self.img[y0:y1 + 1, x0:x1 + 1][win] = texture(W @ mesh.t[i])

    def frame(self):
        return np.clip(self.img, 0, 255).astype(np.uint8)
