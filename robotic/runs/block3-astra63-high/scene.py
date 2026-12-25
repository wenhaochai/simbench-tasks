"""Calibrated camera and scene geometry. Geometry here uses robot units (dm)."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.special import ndtr
from scipy.ndimage import gaussian_filter1d


class Camera:
    def __init__(self, eye, yaw, dip, roll, f, principal=(111.5, 111.5)):
        self.eye = np.array(eye)
        r = Rotation.from_euler('ZX', [yaw, -dip]).as_matrix()
        self.R = Rotation.from_euler('z', roll).as_matrix() @ np.array([r[:, 0], -r[:, 2], r[:, 1]])
        self.f = f
        self.pp = np.array(principal)

    def project(self, p):
        q = (p - self.eye) @ self.R.T
        return self.pp + self.f*q[..., :2]/q[..., 2:]

    def intersect(self, xy, z):
        ray = np.concatenate(((xy - self.pp)/self.f, np.ones((*np.shape(xy)[:-1], 1))), axis=-1) @ self.R
        return self.eye + (z - self.eye[2])*ray/ray[..., 2:]

# The tracked white motor housing was the optical calibration reference.
REFERENCE = np.array([.006, 0., 1.12])
CAM = Camera(np.array([4.44603, -9.34670, 3.85772]) + REFERENCE, .023754, .475748, -.00091, 386.242, (111.355, 111.722))
RADIUS = .214
HEIGHT = .415
PAD_DEPTH = .435
PAD_THICKNESS = .096


def vertices(radius=RADIUS, height=HEIGHT):
    az = np.pi/6 + np.arange(6)*np.pi/3
    xy = radius*np.array([np.cos(az), np.sin(az)]).T
    return np.vstack([np.c_[xy, np.full(6, z)] for z in [-height/2, height/2]])


def init_block(img, mask):
    """Fit an upright prism. Predict blurred transitions at silhouette and top edges."""
    y, x = np.where(mask)
    cy, cx = y.mean(), x.mean()
    Y, X = np.indices(img.shape[:2])
    region = (abs(Y - cy) < 22) & (abs(X - cx) < 15)
    pts = np.array([X[region], Y[region]]).T
    B, G, R = img[region].astype(float).T
    sel = (R > 140) & (R - B > 85) & (R - G > 40)
    if sel.sum() < 10:
        return CAM.intersect(np.array([cx, cy - 3]), HEIGHT/2), 0.
    sx, sy = pts[sel].mean(0)
    bkg = np.median(R[(pts[:, 1] < sy) & ~sel])
    gtop = np.clip(np.percentile(G[sel], 94), 115, 165)
    bg = bkg + (82 - bkg)*ndtr((pts[:, 1] - sy - 9)/2)
    p = CAM.intersect(np.array([sx, sy]), HEIGHT/2)
    local = vertices()

    def edge_distance(u):
        edges = np.roll(u, 1, 0) - u
        n = edges[:, ::-1]*[-1, 1]
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        d = pts @ n.T - (u*n).sum(1)
        return d.min(1) if ((u.mean(0) - u)*n).sum() > 0 else -d.max(1)

    def err(par):
        x, y, theta = par
        c = CAM.project(local @ Rotation.from_euler('z', theta).as_matrix().T + [x, y, p[2]])
        ids = cv2.convexHull(c.astype('float32'), returnPoints=False).flatten()
        d = edge_distance(c[ids])
        q = edge_distance(c[6:])
        pr = bg + (252 - bg)*ndtr(d/.95)
        pg = 34 + 35*ndtr(d/.72) + (gtop - 69)*ndtr(q/.68)
        return np.r_[(pr - R)/37, (pg - G)/14]

    # Multiple initial yaw estimates for this first-image fit only.
    fits = [least_squares(err, [*p[:2], a], loss='soft_l1', f_scale=.8, max_nfev=100) for a in [-.35, 0., .35]]
    x, y, theta = min(fits, key=lambda res: res.cost).x
    return np.array([x, y, p[2]]), (theta + np.pi/6)%(np.pi/3) - np.pi/6


def motion(s):
    # Smooth the resampled tracker data and align robot time with camera exposure.
    p = gaussian_filter1d(s[:, :3].astype(float), .70, axis=0, mode='nearest')
    if len(p) > 1:
        p -= .123*np.gradient(p, axis=0)
    angles = np.unwrap((s[:, 3:6] - [1.8, 0, .9])*np.pi/1.8, axis=0)
    w = .1*s[:, 6].astype(float)
    # Relative frame timing of the jaw sensor.
    opening = .70*w + .30*np.r_[w[:1], w[:-1]]
    return np.c_[p, angles, opening]
