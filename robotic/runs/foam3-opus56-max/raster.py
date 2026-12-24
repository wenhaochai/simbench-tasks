"""Camera model and a small z-buffer rasteriser for convex solids (numpy + opencv, no OpenGL)."""
import numpy as np, cv2


class Camera:
    def __init__(self, f, R, t, c=(320., 240.), size=(640, 480), scale=1.0):
        self.f, self.R, self.t, self.c = f * scale, np.asarray(R, float), np.asarray(t, float), np.array(c, float) * scale + (scale - 1) / 2
        self.w, self.h = int(round(size[0] * scale)), int(round(size[1] * scale))
        self.o = -self.R.T @ self.t

    def cam(self, X): return np.asarray(X) @ self.R.T + self.t

    def project(self, X):
        Y = self.cam(X); return self.f * Y[..., :2] / Y[..., 2:] + self.c

    @staticmethod
    def look_at(eye, target, f, up=(0, 0, 1), **k):
        z = np.array(target, float) - eye; z /= np.linalg.norm(z); x = np.cross(z, up); x /= np.linalg.norm(x); y = np.cross(z, x)
        R = np.stack([x, y, z]); return Camera(f, R, -R @ np.array(eye, float), **k)



def hull_faces(V):
    """Merged planar faces of the convex hull of V, as ordered vertex lists."""
    from scipy.spatial import ConvexHull
    h = ConvexHull(V); groups = {}
    for s, e in zip(h.simplices, h.equations): groups.setdefault(tuple(np.round(e, 4)), set()).update(s.tolist())
    out = []
    for e, idx in groups.items():
        n = np.array(e[:3]); idx = list(idx); c = V[idx].mean(0); a = V[idx[0]] - c; a /= np.linalg.norm(a); b = np.cross(n, a)
        ang = np.arctan2((V[idx] - c) @ b, (V[idx] - c) @ a); out.append(tuple(np.array(idx)[np.argsort(ang)]))
    return out


SH = 4


def cross(a, b): return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


class ZBuffer:
    """Per pixel: inverse depth, id of the object and id of the face."""
    def __init__(self, cam):
        self.c = cam; self.iz = np.zeros((cam.h, cam.w), np.float32); self.obj = np.full((cam.h, cam.w), -1, np.int16); self.face = np.full((cam.h, cam.w), -1, np.int32)
        self.tmp = np.zeros((cam.h, cam.w), np.uint8)

    def poly(self, X, obj, face, cull=True):
        """X: ordered corners of a planar convex face, counter-clockwise seen from outside."""
        c = self.c; Y = c.cam(X)
        if Y[:, 2].min() < 0.02: return
        n = cross(Y[1] - Y[0], Y[2] - Y[0]); k = n @ Y[0]
        if len(Y) > 3 and abs(k) < 1e-9: n = cross(Y[2] - Y[0], Y[3] - Y[0]); k = n @ Y[0]
        if cull and k >= 0: return            # faces away from the camera
        if abs(k) < 1e-12: return
        u = c.f * Y[:, :2] / Y[:, 2:] + c.c
        x0, y0 = np.floor(u.min(0)).astype(int); x1, y1 = np.ceil(u.max(0)).astype(int) + 1
        x0 = max(x0, 0); y0 = max(y0, 0); x1 = min(x1, c.w); y1 = min(y1, c.h)
        if x0 >= x1 or y0 >= y1: return
        tmp = self.tmp[y0:y1, x0:x1]; tmp[:] = 0
        q = np.round((np.clip(u, -5000, 5000) - [x0, y0]) * (1 << SH)).astype(np.int32)
        cv2.fillConvexPoly(tmp, q, 1, cv2.LINE_8, SH)
        # 1/z is linear in the image: n.Y = k with Y = z*((u-cx)/f, (v-cy)/f, 1)
        gx = (np.arange(x0, x1) - c.c[0]) / c.f; gy = (np.arange(y0, y1) - c.c[1]) / c.f
        iz = ((n[0] * gx)[None] + (n[1] * gy)[:, None] + n[2]) / k
        Z = self.iz[y0:y1, x0:x1]; m = (tmp > 0) & (iz > Z)
        Z[m] = iz[m]; self.obj[y0:y1, x0:x1][m] = obj; self.face[y0:y1, x0:x1][m] = face
