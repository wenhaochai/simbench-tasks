"""Geometry shared by physics and rendering: SO-100 kinematics, camera, small z-buffer rasteriser."""
import numpy as np, cv2
from scipy.interpolate import PchipInterpolator

SIGN = np.array([-1, -1, 1, 1, -1.])


def rot(ax, a):
    a = np.asarray(a, float); c, s = np.cos(a), np.sin(a); o = np.zeros_like(a); i = np.ones_like(a)
    R = {'x': [[i, o, o], [o, c, -s], [o, s, c]], 'y': [[c, o, s], [o, i, o], [-s, o, c]],
         'z': [[c, -s, o], [s, c, o], [o, o, i]]}[ax]
    return np.moveaxis(np.array(R), -1, 0)


XP = rot('x', np.array([np.pi / 2]))[0]
XM = XP.T
YP = rot('y', np.array([np.pi / 2]))[0]


def links(J, jaw, off):
    """Forward kinematics of the SO-100 (public model). J (n,5) deg, jaw (n,) rad -> {link: (R, T)} in the base frame."""
    q = np.radians(J * SIGN + off); n = len(q); out = {}
    e = lambda v: np.array(v, float)
    R = np.repeat(np.eye(3)[None], n, 0); T = np.zeros((n, 3)); out['base'] = (R, T)
    T = T + e([0, -.0452, .0165]); R = R @ XP @ rot('y', q[:, 0]); out['rot'] = (R, T)
    T = T + R @ e([0, .1025, .0306]); R = R @ XP @ rot('x', q[:, 1]); out['upper'] = (R, T)
    T = T + R @ e([0, .11257, .028]); R = R @ XM @ rot('x', q[:, 2]); out['lower'] = (R, T)
    T = T + R @ e([0, .0052, .1349]); R = R @ XM @ rot('x', q[:, 3]); out['wrist'] = (R, T)
    T = T + R @ e([0, -.0601, 0]); R = R @ YP @ rot('y', q[:, 4]); out['jaw'] = (R, T)
    T = T + R @ e([-.0202, -.0244, 0]); R = R @ np.diag([-1., 1, -1]) @ rot('z', jaw); out['mov'] = (R, T)
    return out


class Motion:
    """Recorded robot motion as a continuous function of time (held constant outside the recording)."""
    def __init__(s, rob, p):
        t = np.asarray(rob['t'], float); s.t0, s.t1 = t[0], t[-1]; s.p = p
        Y = np.c_[np.asarray(rob['joints'], float), np.asarray(rob['gripper'], float)]
        s.f = PchipInterpolator(t, Y) if len(t) > 1 else (lambda x: np.repeat(Y, len(x), 0))

    def __call__(s, t):
        y = s.f(np.clip(t, s.t0, s.t1)); g = s.f(np.clip(np.asarray(t) + s.p['lead'], s.t0, s.t1))[:, 5]
        return links(y[:, :5], s.p['jaw_a'] + s.p['jaw_b'] * g, np.array(s.p['off']))


class Camera:
    def __init__(s, R, t, f, k1=0., size=(640, 480)):
        s.R, s.t, s.f, s.k1, s.size = np.asarray(R, float), np.asarray(t, float), f, k1, size
        s.c = np.array([(size[0] - 1) / 2, (size[1] - 1) / 2]); s.eye = -s.R.T @ s.t

    @classmethod
    def look(cls, eye, target, f, size=(640, 480)):
        z = np.array(target, float) - eye; z /= np.linalg.norm(z); x = np.cross(z, [0, 0, 1.]); x /= np.linalg.norm(x)
        R = np.stack([x, np.cross(z, x), z]); return cls(R, -R @ np.asarray(eye, float), f, 0., size)

    def project(s, X):
        """-> pixel coordinates (...,2) and depth (...)"""
        Y = np.asarray(X) @ s.R.T + s.t; z = Y[..., 2]; x = Y[..., :2] / z[..., None]
        return s.f * x * (1 + s.k1 * (x * x).sum(-1, keepdims=True)) + s.c, z

    def ray(s, uv):
        x = (np.asarray(uv, float) - s.c) / s.f; y = x.copy()
        for _ in range(8): y = x / (1 + s.k1 * (y * y).sum(-1, keepdims=True))
        return np.concatenate([y, np.ones_like(y[..., :1])], -1) @ s.R

    def on_plane(s, uv, h):
        d = s.ray(uv); return s.eye + d * ((h - s.eye[2]) / d[..., 2])[..., None]


BOX = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
BOX_FACES = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]  # -x +x -y +y -z +z


def prism(poly, z0, z1):
    """Simple polygon (x, y) in mm extruded along z -> (vertices m, faces)."""
    p = np.array(poly, float); n = len(p)
    if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) < 0: p = p[::-1]
    V = np.r_[np.c_[p, np.full(n, z0)], np.c_[p, np.full(n, z1)]] / 1000.
    return V, [list(range(n))[::-1], list(range(n, 2 * n))] + [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]


SH = 4


def raster(uv, z, faces, zbuf, ids, idv, color=None, img=None, planes=None):
    """Draw planar faces in a buffer of inverse depth. ids gets idv; img gets the face colours (affine in 1/z is exact).
    planes: known coefficients of 1/z in pixels, if any."""
    H, W = zbuf.shape
    for k, f in enumerate(faces):
        q = uv[f]; zz = z[f]
        if zz.min() < .03: continue
        a = q[2:] - q[0]; e1 = q[1:-1] - q[0]
        if (e1[:, 0] * a[:, 1] - e1[:, 1] * a[:, 0]).sum() >= 0: continue  # back face
        x0, y0 = np.floor(q.min(0)).astype(int); x1, y1 = np.ceil(q.max(0)).astype(int) + 1
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if x1 <= x0 or y1 <= y0: continue
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [np.round((q - [x0, y0]) * (1 << SH)).astype(np.int32)], 1, cv2.LINE_8, SH)
        if planes is None: A = np.c_[q - q[0], np.ones(len(q))]; c = np.linalg.lstsq(A, 1 / zz, rcond=None)[0]
        else: a = planes[k]; c = a[0], a[1], a[2] + a[0] * q[0, 0] + a[1] * q[0, 1]
        iz = c[2] + c[0] * (np.arange(x0, x1) - q[0, 0])[None] + c[1] * (np.arange(y0, y1) - q[0, 1])[:, None]
        zb = zbuf[y0:y1, x0:x1]; m = (m > 0) & (iz > zb)
        if not m.any(): continue
        zb[m] = iz[m]; ids[y0:y1, x0:x1][m] = idv
        if img is not None: img[y0:y1, x0:x1][m] = color[k]
