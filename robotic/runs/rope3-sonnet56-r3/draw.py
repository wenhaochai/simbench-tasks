"""Small painter's-algorithm rasteriser (the recorded camera with lens distortion, or another view)."""
import numpy as np, cv2
from calib import *

class Cam:
    def __init__(self, R_=R, t=TVEC, f=F, k1=K1):
        self.R, self.t, self.f, self.k1 = R_, t, f, k1
        self.pos = -R_.T @ t
    def proj(self, X):
        return project(X, self.R, self.t, self.f, self.k1)

def items_solid(cam, parts, label):
    out = []
    light = np.array([0.2, -0.5, 0.85]); light /= np.linalg.norm(light)
    for V, tri, col in parts:
        uv, z = cam.proj(V)
        A, B, C_ = V[tri[:, 0]], V[tri[:, 1]], V[tri[:, 2]]
        N = np.cross(B - A, C_ - A); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
        front = ((cam.pos - A) * N).sum(1) > 0
        zt = z[tri]
        front &= zt.min(1) > 0.04
        shade = 0.68 + 0.34 * np.clip(N @ light, 0, 1)
        for k in np.nonzero(front)[0]:
            out.append((zt[k].mean(), 0, uv[tri[k]], tuple(float(min(255, c * shade[k])) for c in col), label))
    return out

def items_rope(cam, prims, label=1):
    A = np.array([q[0] for q in prims]); B = np.array([q[1] for q in prims])
    ua, za = cam.proj(A); ub, zb = cam.proj(B)
    out = []
    for k, (_, _, r, col) in enumerate(prims):
        z = (za[k] + zb[k]) / 2
        if z > 0.04:
            out.append((z - r, 1, (ua[k], ub[k], cam.f * r / z), col, label))
    return out

def paint(img, items, colour=True, shift=4):
    """draw far to near; colour=False draws labels into a uint8 image"""
    s = 1 << shift
    for z, kind, g, col, lab in sorted(items, key=lambda q: -q[0]):
        c = col if colour else lab
        aa = cv2.LINE_AA if colour else 8
        if kind == 0:
            if np.abs(g).max() < 5000:
                cv2.fillConvexPoly(img, np.round(g * s).astype(np.int32), c, aa, shift)
        else:
            a, b, r = g
            if np.abs(a).max() > 5000 or np.abs(b).max() > 5000:
                continue
            a = tuple(np.round(a * s).astype(int).tolist()); b = tuple(np.round(b * s).astype(int).tolist())
            th = max(1, int(round(2 * r - 0.5)))
            if a != b:
                cv2.line(img, a, b, c, th, aa, shift)
            for e in (a, b):
                cv2.circle(img, e, max(1, int(round((r - 0.25) * s))), c, -1, aa, shift)
            if colour and r > 2.5:
                hi = tuple(min(255, v * 1.12) for v in col)
                if a != b:
                    cv2.line(img, a, b, hi, max(1, th // 3), aa, shift)
    return img
