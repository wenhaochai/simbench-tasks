"""Calibration (Z up) and fit of upright frusta to the input silhouette."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from physics import PARAMS

W, H = 640, 480
FLOOR = PARAMS['table']
HEIGHT = PARAMS['height']
R0, R1 = PARAMS['lip'], PARAMS['rTop']


def unit(v):
    return v/np.maximum(1.e-12, np.linalg.norm(v, axis=-1, keepdims=True))


class Camera:
    def __init__(self, center, view_rotation, f, cx=319.5, cy=239.5, k1=0.):
        self.eye = np.array(center, float)
        self.R = np.array(view_rotation, float)
        self.f = f
        self.pp = np.array([cx, cy])
        self.k1 = k1

    def project(self, p):
        pc = (p-self.eye) @ self.R.T
        a = pc[..., :2]/pc[..., 2:]
        return self.pp+self.f*a*(1+self.k1*(a*a).sum(-1, keepdims=True))

    def rays(self, pixels):
        q = (pixels-self.pp)/self.f
        d = q
        for i in range(5 if self.k1 else 0):
            d = q/(1+self.k1*(d*d).sum(-1, keepdims=True))
        return np.concatenate((d, np.ones_like(d[..., :1])), -1) @ self.R

    def unproject(self, pixels, z):
        rays = self.rays(pixels)
        dist = (z-self.eye[2])/rays[..., 2]
        return self.eye+rays*dist[..., None]

    def coefficients(self):
        return np.r_[self.eye, self.R.ravel(), self.f, self.pp, self.k1]


def look_at(eye, target, focal):
    view = unit(np.subtract(target, eye))
    right = unit(np.cross(view, [0., 0., 1.]))
    return Camera(eye, np.stack((right, np.cross(view, right), view)), focal)


# Fitted jointly from the wrist-camera fasteners, the base, frame and cup outlines.
_r = (Rotation.from_euler('xz', [-24.8268, -.2671], degrees=True).as_matrix()
      @ np.array([[0., 1, 0], [1., 0, 0], [0., 0, -1.]])
      @ Rotation.from_euler('z', -.2032, degrees=True).as_matrix())
CAMERA = Camera([586.7754, -4.976, 580.9204], _r, 610.804, 324.0594, 227.773, .0573)


def edge_points(mask):
    # Midpoints between in and out pixels (pixel coordinates denote centers).
    m = np.pad(mask.astype('uint8'), 1)
    y, x = np.nonzero(m[1:, :] != m[:-1, :])
    edge = np.c_[x-1, y-.5]
    y, x = np.nonzero(m[:, 1:] != m[:, :-1])
    return np.r_[edge, np.c_[x-.5, y-1]]


def find_cups(mask):
    """Two-plane circular voting followed by a joint contour fit in world XY."""
    a = np.arange(192)*(np.pi/96.)
    directions = np.stack([np.cos(a), np.sin(a)], axis=-1)
    # Preserve curves between touching instances for the initial circle votes.
    raw = edge_points(mask)
    domain = CAMERA.unproject(raw, FLOOR)[:, :2]
    lo = np.floor(domain.min(0)-55.)
    shape = np.ceil(domain.max(0)+55.-lo).astype(int)
    accumulator = np.zeros(tuple(shape), dtype='f')
    for z, radius in [(FLOOR, R0), (FLOOR+HEIGHT, R1)]:
        x = CAMERA.unproject(raw, z)[:, :2]-lo
        centers = (x[:, None]+directions*radius).reshape(-1, 2).round().astype(int)
        keep = np.all((centers>=0)&(centers<shape), axis=-1)
        np.add.at(accumulator, tuple(centers[keep].T), 1.)
    acc = cv2.GaussianBlur(accumulator, (13, 13), 2.)
    locations = []
    for _ in range(3):
        peak = np.unravel_index(acc.argmax(), acc.shape)
        locations.append(peak+lo)
        cv2.circle(acc, tuple(peak[::-1]), int(1.62*R0), 0., -1)
    xy = np.array(locations)

    # Each sample of the silhouette is matched to the nearest cup, then to a
    # supporting line of its image hull. Refit, repeating the correspondences.
    closed = cv2.morphologyEx(mask.astype('uint8'), cv2.MORPH_CLOSE, np.ones((3,3),'uint8'))
    pts = edge_points(closed)
    walls = np.r_[np.c_[directions*R0, 0.*a], np.c_[directions*R1, 0.*a+HEIGHT]]
    pupil = pts@directions.T
    for _ in range(6):
        base = np.c_[xy, np.full(3,FLOOR)]
        projection = CAMERA.project(base[:,None]+walls)@directions.T
        support = np.max(projection,1)
        distance = np.stack([np.max(pupil-s, axis=1) for s in support])
        owner = distance.argmin(0)
        k = (pupil-support[owner]).argmax(1)
        rim = walls[np.argmax(projection,axis=1)[owner,k]]
        normal = directions[k]

        def objective(p):
            x = p.reshape(3,2)
            pos = np.c_[x,np.full(3,FLOOR)]
            errors = CAMERA.project(pos[owner]+rim)-pts
            clearances = np.linalg.norm(x-np.roll(x,1,axis=0), axis=1)-2*R0
            return np.r_[(normal*errors).sum(-1), np.minimum(clearances,0)*20.]
        fit = least_squares(objective,xy.ravel(), loss='soft_l1', f_scale=1.8, max_nfev=7)
        xy = fit.x.reshape(3,2)
    return xy[np.argsort(xy[:,1])]
