"""Pinhole camera of the recorded videos, calibrated by bundle adjustment on the pins and screws of the gripper (dev videos)."""
import numpy as np, cv2

class Camera:
    def __init__(self, f, c, R, t, size=(224, 224)):
        self.f, self.c, self.R, self.t, self.size = np.asarray(f, float), np.asarray(c, float), np.asarray(R, float), np.asarray(t, float), size
    @property
    def pos(self): return -self.R.T @ self.t
    def to_cam(self, P): return np.asarray(P, float) @ self.R.T + self.t
    def project(self, P):
        q = self.to_cam(P); return q[..., :2]/q[..., 2:3]*self.f + self.c
    def ray_plane(self, uv, axis, value):
        """intersection of the pixel rays with the plane  X[axis] = value"""
        uv = np.atleast_2d(np.asarray(uv, float)); d = np.c_[(uv-self.c)/self.f, np.ones(len(uv))] @ self.R
        o = self.pos; return o + d*((value-o[axis])/d[:, axis])[:, None]
    @staticmethod
    def look_at(pos, target, f, size):
        pos, target = np.asarray(pos, float), np.asarray(target, float); z = target-pos; z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1.]); x /= np.linalg.norm(x); R = np.stack([x, np.cross(z, x), z])
        return Camera((f, f), ((size[0]-1)/2, (size[1]-1)/2), R, -R @ pos, size)

RECORDED = Camera((412.71539, 410.73720), (54.27164, 55.71083), cv2.Rodrigues(np.array([1.8999109, 0.1084357, -0.1496113]))[0], (-0.2652114, 0.1684231, 1.1727083))
