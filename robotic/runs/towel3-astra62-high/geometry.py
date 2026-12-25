"""Rigid arm and camera calibration, expressed in metres in the left base frame."""
import numpy as np
from scipy.spatial.transform import Rotation

AXES = np.array([[0, 0, 1], [0, 1, 0], [0, -1, 0], [0, -1, 0], [0, 0, -1], [1, 0, 0]])
LINKS = np.array([[.020, 0, .104], [-.264, 0, 0], [.245, 0, .060],
                  [.074, 0, 0], [.055, 0, 0], [.115, 0, 0]])
CAMERA_ROTATION = [1.89555021, -1.92695236, .56426413]
CAMERA_TRANSLATION = [-.27204211, .27910219, .40851667]
RIGHT_BASE = np.array([-.01294544, -.56384152, -.01122694])
RIGHT_YAW = -.00423199
TOOL_Y = .0015


def fk(q):
    n = len(q)
    angles = (q[:, :, None] * AXES).reshape(-1, 3)
    joints = Rotation.from_rotvec(angles).as_matrix().reshape(n, 6, 3, 3)
    p, r = np.zeros((n, 3)), np.tile(np.eye(3), (n, 1, 1))
    points, orientations = [p], [r]
    for i, length in enumerate(LINKS):
        r = r @ joints[:, i]
        p = p + r @ length
        points.append(p)
        orientations.append(r)
    return np.stack(points, axis=1), np.stack(orientations, axis=1)


def arm(q, hand, side):
    p, r = fk(q)
    # Register the chain to the measured hand at the first pose. The installed
    # base stays fixed while joint angles interpolate between camera exposures.
    p += hand[0] - p[0, -1]
    if side:
        base = Rotation.from_euler('z', RIGHT_YAW).as_matrix()
        p = p @ base.T + RIGHT_BASE
        r = base @ r
    return p, r


class Camera:
    def __init__(self):
        self.r = Rotation.from_rotvec(CAMERA_ROTATION).as_matrix()
        self.t = np.array(CAMERA_TRANSLATION)
        self.f = 388.22465222
        self.k = -.00054779
        self.c = np.array([331.19354365, 232.30167424])

    def project(self, points):
        view = points @ self.r.T + self.t
        uv = view[..., :2] / view[..., 2:]
        return uv * (1 + self.k * np.sum(uv * uv, axis=-1, keepdims=True)) * self.f + self.c

    def to_plane(self, pixels, height):
        distorted = (pixels - self.c) / self.f
        uv = distorted.copy()
        for _ in range(15):
            uv = distorted / (1 + self.k * np.sum(uv * uv, axis=-1, keepdims=True))
        rays = np.concatenate([uv, np.ones_like(uv[..., :1])], axis=-1) @ self.r
        origin = -self.t @ self.r
        return origin + rays * ((height - origin[2]) / rays[..., 2:])
