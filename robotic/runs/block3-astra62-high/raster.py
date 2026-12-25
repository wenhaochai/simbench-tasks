"""A small software rasterizer. Face coverage is rasterized by OpenCV, with
ray/plane intersections for depth, surface position and projective textures."""
import cv2
import numpy as np
from dataclasses import dataclass

@dataclass
class Mesh:
    v: np.ndarray
    f: np.ndarray
    colors: np.ndarray

def rings(xyz, colors):
    a = np.array(xyz)
    k, n, _ = a.shape
    f = []
    c = []
    for r in range(k - 1):
        for i in range(n):
            j = (i + 1) % n
            v = r * n
            f.extend([(v + i, v + j, v + j + n), (v + i, v + j + n, v + i + n)])
            c.extend([colors[r], colors[r]])
    for i in range(1, n - 1):
        f.append((0, i + 1, i))
        c.append(colors[0])
        o = (k - 1) * n
        f.append((o, o + i, o + i + 1))
        c.append(colors[-1])
    return Mesh(a.reshape(-1, 3), np.array(f), np.array(c, float))

def loft(sections, colors, n=32, exponent=1.0):
    th = np.arange(n) * 2 * np.pi / n
    xy = np.array([np.cos(th), np.sin(th)]).T
    xy = np.sign(xy) * np.abs(xy) ** exponent
    return rings([np.c_[xy * np.array([rx, ry]) + [x, y], np.full(n, z)] for x, y, z, rx, ry in sections], colors)

def box(hx, hy, hz, color):
    xy = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
    return rings([np.c_[xy, np.full(4, z)] for z in [-hz, hz]], [color])

def norm(a):
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-30)

class Canvas:
    def __init__(self, cam, scale):
        self.cam = cam
        self.scale = scale
        n = 224 * scale
        y, x = np.mgrid[:n, :n]
        self.uv = (np.stack([x, y], axis=-1) + 0.5) / scale - 0.5
        self.ray = cam.rays(self.uv)
        self.clear()

    def clear(self):
        h, w = self.uv.shape[:2]
        self.z = np.full((h, w), 1000000.0)
        self.id = np.zeros((h, w), np.int16)
        self.local = np.zeros((h, w, 3))
        self.color = np.zeros((h, w, 3), np.float32)
        self.normal = np.zeros_like(self.color)

    def draw(self, mesh, pos, rot, tag, shade=True):
        cam = self.cam
        v = mesh.v @ rot.T + pos
        tri = v[mesh.f]
        normal = norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
        dot = np.sum(normal * (tri[:, 0] - cam.pos), axis=1)
        facing = np.flatnonzero(dot < -1e-08)
        if not len(facing):
            return
        coord = (v - cam.pos) @ cam.matrix.T
        if coord[:, 2].min() < 0.1:
            return
        q = coord[:, :2] * cam.focal / coord[:, 2:] + cam.principal
        q = (q + 0.5) * self.scale - 0.5
        upper = self.z.shape[0]
        lo = np.maximum(0, np.floor(q.min(0)).astype(int) - 1)
        hi = np.minimum(upper, np.ceil(q.max(0)).astype(int) + 2)
        w, h = hi - lo
        if w < 1 or h < 1:
            return

        index = np.zeros((h, w), np.int32)
        polys = np.round((q - lo) * 256).astype(np.int32)[mesh.f]
        depths = coord[mesh.f[facing], 2].mean(1)
        for j in facing[np.argsort(-depths)]:
            cv2.fillConvexPoly(index, polys[j], int(j + 1), shift=8)
        iy, ix = np.where(index)
        idx = index[iy, ix] - 1
        iy += lo[1]
        ix += lo[0]
        ns = normal[idx]
        ray = self.ray[iy, ix]
        cos = np.sum(ns * ray, axis=1)
        depth = dot[idx] / np.minimum(-1e-09, cos)
        # Edges tangent to the view can cover a sample just outside a face.
        ok = (depth < self.z[iy, ix]) & (depth > coord[:, 2].min() - 0.1) & (depth < coord[:, 2].max() + 0.1)
        iy, ix, ns, ray, depth, idx = (iy[ok], ix[ok], ns[ok], ray[ok], depth[ok], idx[ok])
        self.z[iy, ix] = depth
        self.id[iy, ix] = tag
        self.local[iy, ix] = (cam.pos + ray * depth[:, None] - pos) @ rot
        self.normal[iy, ix] = ns
        colors = mesh.colors[idx]
        light = np.clip(ns @ np.array([-0.35, -0.43, 0.82]), -0.55, 1)
        if shade:
            colors = colors * (0.95 + 0.085 * light[:, None])
        self.color[iy, ix] = colors
