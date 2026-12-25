import numpy as np

def unit(v):
    norm = np.linalg.norm(v)
    return v / norm if norm > 1e-10 else np.array([1.0, 0.0, 0.0])

class Camera:

    def __init__(self, R, center, f, pp=(111.5, 111.5)):
        self.R = R
        self.center = center
        self.f = f
        self.pp = np.asarray(pp)

    def project(self, xyz):
        cam = (np.asarray(xyz) - self.center) @ self.R.T
        return cam[..., :2] * (self.f / cam[..., 2, None]) + self.pp

    def ray(self, uv):
        uv = np.asarray(uv)
        return np.concatenate(((uv - self.pp) / self.f, np.ones(uv.shape[:-1] + (1,))), axis=-1) @ self.R

    def hit(self, uv, z):
        ray = self.ray(uv)
        return self.center + ray * ((z - self.center[2]) / ray[..., 2, None])

    @classmethod
    def recorded(cls):
        a, b, c = (0.337896, 0.364026, 0.000899)
        right = np.array([np.cos(a), np.sin(a), 0])
        back = np.array([-np.sin(a), np.cos(a), 0])
        up = np.array([0, 0, 1])
        down = -np.sin(b) * back - np.cos(b) * up
        forward = np.cos(b) * back - np.sin(b) * up
        R = np.array([right * np.cos(c) + down * np.sin(c), down * np.cos(c) - right * np.sin(c), forward])
        center = -np.array([-3.980971, 0.247764, 13.287482]) @ R - np.array([-0.121, 0.393, -0.659])
        return cls(R, center, 473.479)

    @classmethod
    def lookat(cls, center, at, f):
        forward = unit(np.array(at) - center)
        right = unit(np.cross(forward, [0, 0, 1]))
        return cls(np.array([right, np.cross(forward, right), forward]), np.array(center), f)
CAM = Camera.recorded()
