"""Pinhole camera (world = robot frame, z up)."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import params as P


class Camera:
    def __init__(self, R, pos, f, w=P.IMG_W, h=P.IMG_H):
        self.R = np.asarray(R, float)          # world -> camera (x right, y down, z forward)
        self.pos = np.asarray(pos, float)
        self.f, self.w, self.h = float(f), w, h
        yy, xx = np.mgrid[0:h, 0:w]
        d = np.stack([(xx - w / 2) / f, (yy - h / 2) / f, np.ones(xx.shape)], -1) @ self.R
        self.rays = d / np.linalg.norm(d, axis=-1, keepdims=True)

    def project(self, X):
        Y = (np.asarray(X, float) - self.pos) @ self.R.T
        return self.f * Y[..., :2] / np.maximum(Y[..., 2:], 1e-6) + [self.w / 2, self.h / 2]

    def depth(self, X):
        return (np.asarray(X, float) - self.pos) @ self.R[2]

    def on_plane(self, uv, z):
        """world points where the rays through pixels uv (n, 2) meet the plane z"""
        uv = np.atleast_2d(np.asarray(uv, float))
        d = np.c_[(uv - [self.w / 2, self.h / 2]) / self.f, np.ones(len(uv))] @ self.R
        return self.pos + d * ((z - self.pos[2]) / d[:, 2])[:, None]


def recorded():
    """the calibrated camera of the videos"""
    R = Rot.from_rotvec(P.CAM_RVEC).as_matrix()
    return Camera(R, -R.T @ np.array(P.CAM_TVEC), P.CAM_F)


def look_at(pos, target, f):
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    z = target - pos
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return Camera(np.stack([x, y, z]), pos, f)
