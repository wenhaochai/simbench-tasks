"""Small vectorised z-buffer rasteriser (numpy only; no OpenGL needed)."""
import numpy as np


class Camera:
    """Pinhole camera with one radial term.  Xc = R X + t  (x right, y down, z forward)."""
    def __init__(self, R, t, f, cx, cy, k1=0.0, w=640, h=480):
        self.R = np.asarray(R, float); self.t = np.asarray(t, float)
        self.f, self.cx, self.cy, self.k1, self.w, self.h = f, cx, cy, k1, w, h

    @property
    def pos(self):
        return -self.R.T @ self.t

    def to_cam(self, P):
        return np.asarray(P, float) @ self.R.T + self.t

    def cam_to_pix(self, Xc):
        xn = Xc[..., :2] / Xc[..., 2:3]
        r2 = np.minimum((xn ** 2).sum(-1, keepdims=True), 1.5)
        return xn * (1 + self.k1 * r2) * self.f + [self.cx, self.cy]

    def project(self, P):
        return self.cam_to_pix(self.to_cam(P))

    def rays(self):
        """World-space ray direction through every pixel (z_cam = 1)."""
        v, u = np.mgrid[0:self.h, 0:self.w]
        n = np.stack([(u - self.cx) / self.f, (v - self.cy) / self.f], -1)
        m = n.copy()
        for _ in range(8):
            m = n / (1 + self.k1 * (m ** 2).sum(-1, keepdims=True))
        d = np.concatenate([m, np.ones(m.shape[:2] + (1,))], -1)
        return d @ self.R


def look_at(pos, target, up=(0, 0, 1)):
    pos = np.asarray(pos, float)
    z = np.asarray(target, float) - pos; z /= np.linalg.norm(z)
    x = np.cross(z, up); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, -R @ pos


NEAR = 0.03


def _clip_near(V, A):
    """V: (n,3,3) camera-space triangles, A: (n,3,k) vertex attributes. Clip at z = NEAR."""
    inside = V[..., 2] > NEAR
    cnt = inside.sum(1)
    keep = cnt == 3
    outV, outA, src = [V[keep]], [A[keep]], [np.nonzero(keep)[0]]
    for i in np.nonzero((cnt > 0) & (cnt < 3))[0]:
        poly = []
        for a in range(3):
            b = (a + 1) % 3
            if inside[i, a]:
                poly.append((V[i, a], A[i, a]))
            if inside[i, a] != inside[i, b]:
                s = (NEAR - V[i, a, 2]) / (V[i, b, 2] - V[i, a, 2])
                poly.append((V[i, a] + s * (V[i, b] - V[i, a]), A[i, a] + s * (A[i, b] - A[i, a])))
        for j in range(1, len(poly) - 1):
            tri = (poly[0], poly[j], poly[j + 1])
            outV.append(np.array([[p[0] for p in tri]])); outA.append(np.array([[p[1] for p in tri]]))
            src.append(np.array([i]))
    return np.concatenate(outV), np.concatenate(outA), np.concatenate(src)


def rasterize(cam, tris, attrs=None, chunk=1_500_000, roi=None):
    """tris: (n,3,3) world triangles.  attrs: (n,3,k) per-vertex attributes.
    roi = (x0, y0, x1, y1) limits the pixels that are computed.
    Returns (depth (h,w), triangle index (h,w) or -1, attribute buffer (h,w,k))."""
    n = len(tris)
    h, w = cam.h, cam.w
    k = 0 if attrs is None else attrs.shape[2]
    depth = np.full(h * w, np.inf); tid = np.full(h * w, -1, np.int64)
    abuf = np.zeros((h * w, k))
    if n == 0:
        return depth.reshape(h, w), tid.reshape(h, w), abuf.reshape(h, w, k)
    V = cam.to_cam(tris)
    A = np.zeros((n, 3, 0)) if attrs is None else attrs
    V, A, src = _clip_near(V, A)
    P = cam.cam_to_pix(V)
    iz = 1.0 / V[..., 2]
    rx0, ry0, rx1, ry1 = (0, 0, w, h) if roi is None else roi
    x0 = np.clip(np.ceil(P[..., 0].min(1)), rx0, rx1).astype(np.int64)
    x1 = np.clip(np.floor(P[..., 0].max(1)) + 1, rx0, rx1).astype(np.int64)
    y0 = np.clip(np.ceil(P[..., 1].min(1)), ry0, ry1).astype(np.int64)
    y1 = np.clip(np.floor(P[..., 1].max(1)) + 1, ry0, ry1).astype(np.int64)
    bw = np.maximum(x1 - x0, 0); bh = np.maximum(y1 - y0, 0)
    d = ((P[:, 1, 1] - P[:, 2, 1]) * (P[:, 0, 0] - P[:, 2, 0]) +
         (P[:, 2, 0] - P[:, 1, 0]) * (P[:, 0, 1] - P[:, 2, 1]))
    good = (bw > 0) & (bh > 0) & (np.abs(d) > 1e-9)
    idx = np.nonzero(good)[0]
    if len(idx) == 0:
        return depth.reshape(h, w), tid.reshape(h, w), abuf.reshape(h, w, k)
    area = bw[idx] * bh[idx]
    cum = np.cumsum(area)
    start = 0
    while start < len(idx):
        base = cum[start - 1] if start else 0
        end = max(start + 1, int(np.searchsorted(cum, base + chunk, 'right')))
        ids = idx[start:end]; a = area[start:end]
        start = end
        t = np.repeat(ids, a)
        loc = np.arange(a.sum()) - np.repeat(np.cumsum(a) - a, a)
        px = x0[t] + loc % bw[t]; py = y0[t] + loc // bw[t]
        p0, p1, p2 = P[t, 0], P[t, 1], P[t, 2]
        l0 = ((p1[:, 1] - p2[:, 1]) * (px - p2[:, 0]) + (p2[:, 0] - p1[:, 0]) * (py - p2[:, 1])) / d[t]
        l1 = ((p2[:, 1] - p0[:, 1]) * (px - p2[:, 0]) + (p0[:, 0] - p2[:, 0]) * (py - p2[:, 1])) / d[t]
        l2 = 1 - l0 - l1
        m = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
        t, l0, l1, l2 = t[m], l0[m], l1[m], l2[m]
        pix = py[m] * w + px[m]
        q = np.stack([l0, l1, l2], 1) * iz[t]
        z = 1.0 / q.sum(1)
        near = z < depth[pix]
        t, pix, z, q = t[near], pix[near], z[near], q[near]
        order = np.argsort(-z, kind='stable')          # far first, nearest written last
        t, pix, z, q = t[order], pix[order], z[order], q[order]
        depth[pix] = z; tid[pix] = src[t]
        if k:
            abuf[pix] = np.einsum('ni,nik->nk', q * z[:, None], A[t])
    return depth.reshape(h, w), tid.reshape(h, w), abuf.reshape(h, w, k)


# ---------------------------------------------------------------- primitive meshes
def box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    v = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    return hull_mesh(v)


def hull_mesh(v):
    from scipy.spatial import ConvexHull
    v = np.asarray(v, float)
    h = ConvexHull(v)
    tris = v[h.simplices]
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    flip = (nrm * h.equations[:, :3]).sum(1) < 0
    tris[flip] = tris[flip][:, ::-1]
    return tris


def cylinder(p0, p1, r, r1=None, n=16, caps=True):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    r1 = r if r1 is None else r1
    a = p1 - p0; a /= np.linalg.norm(a)
    u = np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0]); u /= np.linalg.norm(u)
    v = np.cross(a, u)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.cos(th)[:, None] * u + np.sin(th)[:, None] * v
    A, B = p0 + r * ring, p1 + r1 * ring
    out = []
    for i in range(n):
        j = (i + 1) % n
        out += [[A[i], A[j], B[j]], [A[i], B[j], B[i]]]
        if caps:
            out += [[p0, A[j], A[i]], [p1, B[i], B[j]]]
    return np.array(out)


def normals(tris):
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def shade(cam, tris, colors, light=(-0.35, 0.25, 0.9)):
    """Flat two-sided shading with a key light, fill from the viewer and a little gloss."""
    n = normals(tris)
    c = tris.mean(1)
    view = cam.pos - c; view /= np.linalg.norm(view, axis=1, keepdims=True)
    n = np.where(((n * view).sum(1) < 0)[:, None], -n, n)
    l = np.asarray(light, float); l /= np.linalg.norm(l)
    diff = np.clip(n @ l, 0, 1)
    fill = np.clip((n * view).sum(1), 0, 1)
    half = view + l; half /= np.linalg.norm(half, axis=1, keepdims=True)
    spec = np.clip((n * half).sum(1), 0, 1) ** 30
    return np.clip(colors * (0.50 + 0.38 * diff + 0.22 * fill)[:, None] + 35 * spec[:, None], 0, 255)
