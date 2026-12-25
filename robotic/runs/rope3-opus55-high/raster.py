"""Tiny z-buffer rasterizer for capsules, spheres, boxes and planar polygons (numpy only)."""
import numpy as np
import cv2

LIGHT = np.array([0.3, -0.5, 0.8]); LIGHT = LIGHT / np.linalg.norm(LIGHT)


class Raster:
    def __init__(self, cam, background=None, want_color=True):
        self.cam = cam
        H, W = cam.h, cam.w
        self.z = np.full((H, W), np.inf, np.float32)
        self.id = np.zeros((H, W), np.int16)
        self.want_color = want_color
        if want_color:
            self.col = np.zeros((H, W, 3), np.float32) if background is None else background.astype(np.float32).copy()

    def _put(self, ys, xs, depth, ident, color):
        sel = depth < self.z[ys, xs]
        if not sel.any():
            return
        ys, xs, depth = ys[sel], xs[sel], depth[sel]
        self.z[ys, xs] = depth
        self.id[ys, xs] = ident
        if self.want_color and color is not None:
            c = np.asarray(color, np.float32)
            self.col[ys, xs] = c if c.ndim == 1 else c[sel]

    def _mag(self, uv):
        # local magnification of the radial distortion
        if not self.cam.k1:
            return np.ones(len(uv))
        x = (uv - self.cam.c) / self.cam.f
        return 1 + self.cam.k1 * (x ** 2).sum(-1)

    def capsule(self, p0, p1, r, ident, color=(200, 200, 200), shade=True):
        cam = self.cam
        (uv, z) = cam.project(np.array([p0, p1], float))
        if (z < 0.02).any():
            return
        m = self._mag(uv)
        r0, r1 = cam.f * r / z[0] * m[0], cam.f * r / z[1] * m[1]
        rmax = max(r0, r1)
        x0 = int(max(0, np.floor(min(uv[:, 0]) - rmax - 1))); x1 = int(min(cam.w - 1, np.ceil(max(uv[:, 0]) + rmax + 1)))
        y0 = int(max(0, np.floor(min(uv[:, 1]) - rmax - 1))); y1 = int(min(cam.h - 1, np.ceil(max(uv[:, 1]) + rmax + 1)))
        if x1 < x0 or y1 < y0:
            return
        ys, xs = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        ys = ys.ravel(); xs = xs.ravel()
        P = np.stack([xs + 0.0, ys + 0.0], 1)
        d = uv[1] - uv[0]; L2 = d @ d
        t = np.clip(((P - uv[0]) @ d) / L2, 0, 1) if L2 > 1e-9 else np.zeros(len(P))
        Q = uv[0] + t[:, None] * d
        dist = np.linalg.norm(P - Q, axis=1)
        rad = r0 + t * (r1 - r0)
        inside = dist <= rad
        if not inside.any():
            return
        ys, xs, t, dist, rad = ys[inside], xs[inside], t[inside], dist[inside], rad[inside]
        h = np.sqrt(np.clip(1 - (dist / rad) ** 2, 0, 1))
        depth = z[0] + t * (z[1] - z[0]) - r * h
        col = None
        if self.want_color:
            if shade:
                k = (0.55 + 0.45 * h)[:, None]
                col = np.asarray(color, np.float32)[None] * k
            else:
                col = np.asarray(color, np.float32)
        self._put(ys, xs, depth.astype(np.float32), ident, col)

    def sphere(self, c, r, ident, color=(200, 200, 200)):
        self.capsule(c, c, r, ident, color)

    def polygon3d(self, V, ident, color, shade_normal=None):
        """convex planar polygon V (n,3) in world"""
        cam = self.cam
        uv, z = cam.project(V)
        if (z < 0.02).any():
            # clip crudely: skip polygons crossing the camera plane
            return
        x0 = int(max(0, np.floor(uv[:, 0].min()))); x1 = int(min(cam.w - 1, np.ceil(uv[:, 0].max())))
        y0 = int(max(0, np.floor(uv[:, 1].min()))); y1 = int(min(cam.h - 1, np.ceil(uv[:, 1].max())))
        if x1 < x0 or y1 < y0:
            return
        mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
        pts = np.round((uv - [x0, y0]) * 4).astype(np.int32)
        cv2.fillConvexPoly(mask, pts, 1, lineType=cv2.LINE_8, shift=2)
        ys, xs = np.nonzero(mask)
        if len(ys) == 0:
            return
        # 1/z affine in screen coords (exact for pinhole)
        A = np.c_[uv[:3], np.ones(3)]
        try:
            coef = np.linalg.solve(A, 1.0 / z[:3])
        except np.linalg.LinAlgError:
            return
        iz = coef[0] * (xs + x0) + coef[1] * (ys + y0) + coef[2]
        depth = 1.0 / np.maximum(iz, 1e-6)
        col = None
        if self.want_color:
            k = 1.0
            if shade_normal is not None:
                k = 0.45 + 0.55 * abs(float(shade_normal @ LIGHT))
            col = np.asarray(color, np.float32) * k
        self._put(ys + y0, xs + x0, depth.astype(np.float32), ident, col)

    def box(self, center, R, half, ident, color=(230, 230, 230), face_colors=None):
        center = np.asarray(center, float); R = np.asarray(R, float); half = np.asarray(half, float)
        C = self.cam.center
        for ax in range(3):
            for sgn in (-1, 1):
                n = R[:, ax] * sgn
                fc = center + n * half[ax]
                if n @ (C - fc) <= 0:
                    continue
                a1, a2 = [k for k in range(3) if k != ax]
                e1 = R[:, a1] * half[a1]; e2 = R[:, a2] * half[a2]
                V = np.array([fc - e1 - e2, fc + e1 - e2, fc + e1 + e2, fc - e1 + e2])
                col = color
                if face_colors is not None and (ax, sgn) in face_colors:
                    col = face_colors[(ax, sgn)]
                self.polygon3d(V, ident, col, shade_normal=n)

    def image(self):
        return np.clip(self.col, 0, 255).astype(np.uint8)
