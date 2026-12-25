"""Silhouette of the rope as the camera sees it, robot parts in front removed (depth test)."""
import numpy as np, cv2
from scipy.interpolate import CubicSpline
from geom import *

def hull_faces(V):
    from scipy.spatial import ConvexHull
    h = ConvexHull(V); T = h.simplices.copy(); c = V[h.vertices].mean(0)
    for t, e in zip(T, h.equations):
        if np.dot(np.cross(V[t[1]] - V[t[0]], V[t[2]] - V[t[0]]), e[:3]) < 0: t[1], t[2] = t[2], t[1]
    return T

def depth_convex(D, X, T, cam, o=(0, 0)):
    """draw the front faces of a convex body into the depth image D (keeps the nearest)"""
    Y = cam.cam(X)
    if (Y[:, 2] < .03).any(): return
    u = cam.proj(X) - o; h, w = D.shape
    for t in T:
        a, b, c = X[t]; n = np.cross(b - a, c - a)
        if n @ (cam.C - a) <= 0: continue
        q = u[t]; x0, y0 = np.floor(q.min(0)).astype(int) - 1; x1, y1 = np.ceil(q.max(0)).astype(int) + 2
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if x1 <= x0 or y1 <= y0 or abs(q).max() > 4000: continue
        m = np.zeros((y1 - y0, x1 - x0), np.uint8); cv2.fillConvexPoly(m, np.round((q - [x0, y0]) * 8).astype(np.int32), 1, 8, 3)
        A = np.c_[q, np.ones(3)]
        if abs(np.linalg.det(A)) < 1e-3: iz = np.full(m.shape, 1 / Y[t, 2].min())
        else:
            k = np.linalg.solve(A, 1 / Y[t, 2]); iz = k[0] * np.arange(x0, x1)[None] + k[1] * np.arange(y0, y1)[:, None] + k[2]; iz = np.clip(iz, 1 / Y[t, 2].max(), 1 / Y[t, 2].min())
        S = D[y0:y1, x0:x1]; g = m > 0; S[g] = np.minimum(S[g], 1 / iz[g])

def fine_line(X, G, nf=64):
    n = len(X); s = np.linspace(0, G['L'], nf); return s, CubicSpline(np.linspace(0, G['L'], n), X)(s)

_ja, _jb = jaw_sections()
def box(x, y, z): return np.array([[a, b, c] for a in x for b in y for c in z]) * 1e-3
PARTS = [(5, _ja[:2].reshape(-1, 3)), (5, _ja[1:].reshape(-1, 3)), (6, _jb[:2].reshape(-1, 3)), (6, _jb[1:].reshape(-1, 3)),
         (5, box((-2, 42), (-46, 0), (-12, 24))), (5, box((-40, 0), (-38, 0), (-8, 24))), (6, box((-15, 15), (-20, 12), (6, 13)))]
PARTS = [(k, V, hull_faces(V)) for k, V in PARTS]

def frame_mask(X, bc, bR, q, G, cam=CAM):
    """visible rope + ring silhouette of one frame"""
    s, Xf = fine_line(X, G); rad = rope_radius(s, G); im = np.zeros((H, W), np.uint8)
    draw_tube(im, Xf, rad, cam=cam); B = hex_points(G) @ bR.T + bc; draw_hull(im, B, cam=cam)
    ys, xs = np.where(im)
    if not len(ys): return im > 0
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    D = np.full((y1 - y0, x1 - x0), 9., np.float64); fr = fk(q); hit = False
    for k, V, T in PARTS:
        P = V @ fr[k][:3, :3].T + fr[k][:3, 3]; u = cam.proj(P)
        if u[:, 0].max() < x0 or u[:, 0].min() > x1 or u[:, 1].max() < y0 or u[:, 1].min() > y1: continue
        depth_convex(D, P, T, cam, (x0, y0)); hit = True
    if hit and (D < 8).any():
        # rope depth: nearest centre-line depth per pixel, painted far to near
        Z = np.zeros(D.shape, np.float32); z = cam.cam(Xf)[:, 2]; u = (cam.proj(Xf) - [x0, y0]) * 8; pr = rad * cam.f / z
        for i in np.argsort(-z):
            if abs(u[i]).max() < 30000: cv2.circle(Z, (int(u[i, 0]), int(u[i, 1])), int((pr[i] + 2) * 8), float(z[i] - rad[i] * .5), -1, 8, 3)
        zb = cam.cam(bc[None])[0, 2]; t = np.zeros(D.shape, np.uint8); draw_hull(t, B, cam=cam, o=(x0, y0)); Z[(t > 0) & (Z == 0)] = zb - .006
        c = im[y0:y1, x0:x1]; c[D < Z] = 0
    return im > 0
