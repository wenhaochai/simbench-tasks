"""Visible part of the red cube: depth test of the cube against everything in front of it."""
import numpy as np, cv2
from scene import W, H, CORNERS, fill_hull
from shapes import meshes

CF = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


def depth(uv, z, F, x0, x1, y0, y1):
    """Nearest inverse depth of triangles in a pixel window (perspective: 1/z is linear in the image)."""
    out = np.zeros((y1 - y0, x1 - x0)); iz = 1 / z; T = uv[F]; lo, hi = T.min(1), T.max(1); e, f = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    ok = (hi[:, 0] >= x0) & (lo[:, 0] < x1) & (hi[:, 1] >= y0) & (lo[:, 1] < y1) & (e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0] < 0)   # in the window, facing the camera
    for a, b, c in F[ok]:
        A, B, C = uv[a], uv[b], uv[c]; lo = np.minimum(np.minimum(A, B), C); hi = np.maximum(np.maximum(A, B), C)
        u0, u1, v0, v1 = max(x0, int(np.ceil(lo[0]))), min(x1, int(np.floor(hi[0])) + 1), max(y0, int(np.ceil(lo[1]))), min(y1, int(np.floor(hi[1])) + 1)
        if u0 >= u1 or v0 >= v1: continue
        d = (B[0] - A[0]) * (C[1] - A[1]) - (B[1] - A[1]) * (C[0] - A[0])
        if abs(d) < 1e-9: continue
        X = np.arange(u0, u1)[None, :]; Y = np.arange(v0, v1)[:, None]
        w1 = ((X - A[0]) * (C[1] - A[1]) - (Y - A[1]) * (C[0] - A[0])) / d; w2 = ((B[0] - A[0]) * (Y - A[1]) - (B[1] - A[1]) * (X - A[0])) / d
        I = np.where((w1 >= -1e-9) & (w2 >= -1e-9) & (w1 + w2 <= 1 + 1e-9), iz[a] + w1 * (iz[b] - iz[a]) + w2 * (iz[c] - iz[a]), 0)
        s = out[v0 - y0:v1 - y0, u0 - x0:u1 - x0]; np.maximum(s, I, out=s)
    return out


class Masker:
    def __init__(self, cam, red_size, black_size):
        self.cam, self.rs, self.bs = cam, red_size, black_size; self.mesh = [m for m in meshes() if m[0] in ('fixed', 'moving', 'wrist', 'lower')]; self.cache = None

    def cover(self, bodies):
        """Silhouette of the robot alone."""
        out = np.zeros((H, W), np.uint8)
        for n, _, V, F in meshes():
            if n not in bodies: continue
            uv, z = self.cam.project(V @ bodies[n][1].T + bodies[n][0])
            for f in F[z[F].min(1) > .02]: cv2.fillConvexPoly(out, np.round(np.clip(uv[f], -4000, 4000) * 16).astype(np.int32), 1, cv2.LINE_8, 4)
        return out

    def frame(self, bodies):
        """bodies: name -> (position, rotation)."""
        key = np.concatenate([np.r_[p, R.ravel()] for p, R in bodies.values()])
        if self.cache is not None and np.abs(key - self.cache[0]).max() < 1e-7: return self.cache[1]
        uv, z = self.cam.project(CORNERS * self.rs @ bodies['red'][1].T + bodies['red'][0]); m = np.zeros((H, W), bool)
        if z.min() > .02:
            m = fill_hull(uv).astype(bool); ys, xs = np.nonzero(m)
            if len(xs):
                x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1; D = depth(uv, z, CF, x0, x1, y0, y1); near = np.zeros_like(D)
                todo = [(n, V, F) for n, _, V, F in self.mesh]
                if 'black' in bodies: todo.append(('black', CORNERS * self.bs, CF))
                for n, V, F in todo:
                    u2, z2 = self.cam.project(V @ bodies[n][1].T + bodies[n][0])
                    if z2.min() < .02 or u2[:, 0].max() < x0 or u2[:, 0].min() > x1 or u2[:, 1].max() < y0 or u2[:, 1].min() > y1: continue
                    np.maximum(near, depth(u2, z2, F, x0, x1, y0, y1), out=near)
                m[y0:y1, x0:x1] &= ~(near > np.where(D > 0, D, 1e9))
        self.cache = (key, m); return m
