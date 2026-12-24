"""A small z-buffer rasteriser for convex polygons (cv2 fills, depth per plane)."""
import numpy as np
import cv2
from model import CAM, project

H, W = 480, 640


class Buf:
    def __init__(self, h=H, w=W):
        self.h, self.w = h, w
        self.inv = np.zeros((h, w), np.float32)          # inverse depth, 0 = empty
        self.col = None

    def enable_color(self, background):
        self.col = background.copy()
        return self


def prepare(verts, faces):
    """verts (N,3); faces grouped by corner count for vector maths"""
    groups = {}
    for f in faces:
        groups.setdefault(len(f), []).append(f)
    return [np.array(g) for g in groups.values()]


def draw(buf, V, groups, cam=CAM, color=None, light=None, ambient=0.55, diffuse=None):
    """rasterise the front faces of one convex part given in world coordinates"""
    uv, z = project(V, cam)
    if z.min() < 0.05:
        return
    Xc = (V - cam['C']) @ cam['R'].T
    f, cx, cy = cam['f'], cam['cx'], cam['cy']
    for F in groups:
        P = Xc[F]                                        # (nf, k, 3)
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        d = (n * P[:, 0]).sum(1)
        front = d < 0                                    # camera on the outer side
        if not front.any():
            continue
        for fi in np.nonzero(front)[0]:
            poly = uv[F[fi]]
            x0, y0 = np.floor(poly.min(0)).astype(int)
            x1, y1 = np.ceil(poly.max(0)).astype(int) + 1
            x0, y0 = max(x0, 0), max(y0, 0)
            x1, y1 = min(x1, buf.w), min(y1, buf.h)
            if x1 <= x0 or y1 <= y0:
                continue
            m = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillConvexPoly(m, np.round((poly - [x0, y0]) * 16).astype(np.int32), 1, 8, 4)
            a = n[fi, 0] / (f * d[fi])
            b = n[fi, 1] / (f * d[fi])
            c = n[fi, 2] / d[fi] - a * cx - b * cy
            inv = (a * np.arange(x0, x1) + b * np.arange(y0, y1)[:, None] + c).astype(np.float32)
            roi = buf.inv[y0:y1, x0:x1]
            win = (m > 0) & (inv > roi * 1.00002)
            if not win.any():
                continue
            roi[win] = inv[win]
            if color is not None:
                nw = np.cross(V[F[fi][1]] - V[F[fi][0]], V[F[fi][2]] - V[F[fi][0]])
                nw /= np.linalg.norm(nw) + 1e-12
                dif = 1 - np.asarray(ambient) if diffuse is None else np.asarray(diffuse)
                k = np.asarray(ambient) + dif * max(0.0, float(nw @ light))
                buf.col[y0:y1, x0:x1][win] = np.clip(np.array(color, float) * k, 0, 255).astype(np.uint8)
