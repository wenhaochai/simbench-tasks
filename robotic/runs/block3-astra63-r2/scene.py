"""Scene coordinates are in decimetres; x right, y away, z up. Table z=0."""
from dataclasses import dataclass
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.special import ndtr


@dataclass
class Camera:
    eye: np.ndarray
    axes: np.ndarray       # rows: right, down, forward in world coordinates
    focal: np.ndarray
    pp: np.ndarray
    radial: float
    size: int

    def project(self, points, depth=False):
        xyz = (np.asarray(points) - self.eye) @ self.axes.T
        uv = xyz[..., :2] / xyz[..., 2:]
        if self.radial:
            uv *= 1 + self.radial * (uv * uv).sum(axis=-1, keepdims=True)
        xy = self.pp + uv * self.focal
        if depth:
            return xy, xyz[..., 2]
        return xy

    def rays(self, uv):
        q = (np.asarray(uv) - self.pp) / self.focal
        r = q
        if self.radial:
            for _ in range(4):
                r = q / (1 + self.radial * (r * r).sum(axis=-1, keepdims=True))
        return np.concatenate([r, np.ones_like(r[..., :1])], -1) @ self.axes

    def at_height(self, xy, z):
        ray = self.rays(xy)
        return self.eye + ray * ((z - self.eye[2]) / ray[..., 2:])


def view_axes(a, b, roll=0.):
    u = np.array([np.cos(a), np.sin(a), 0])
    v = np.array([np.sin(a)*np.sin(b), -np.cos(a)*np.sin(b), -np.cos(b)])
    c, s = np.cos(roll), np.sin(roll)
    return np.stack((c*u-s*v, s*u+c*v, np.cross(u, v)))


# Photogrammetry from six housing screws and the two pads tracked across dev.
CAM = Camera(np.array([4.5258, -9.9744, 5.266]), view_axes(.1042, .3478, -.0327),
             np.array([418.73, 413.29]), np.array([82.135, 61.532]), -.0345, 224)
HEIGHT = .404
WIDTH = .362                 # between flats
PAD_WIDTH = .115
PAD_DEPTH = .260
PAD_HEIGHT = .420


def prism(width=WIDTH, height=HEIGHT, n=6):
    a = (np.arange(n) * 2 + 1) * np.pi / n
    r = .5 * width / np.cos(np.pi / n)
    ring = np.stack([r*np.cos(a), r*np.sin(a), np.zeros(n)], -1)
    return np.vstack((ring + [0, 0, height/2], ring - [0, 0, height/2]))


BLOCK = prism()


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def signed_distance(poly, xy):
    """Inside positive for a clockwise convex polygon in (u,v)."""
    a = np.roll(poly, -1, 0) - poly
    n = np.stack([a[:, 1], -a[:, 0]], axis=1)
    n /= np.maximum(1e-8, np.linalg.norm(n, axis=1, keepdims=True))
    return np.min(xy @ n.T - np.sum(n * poly, axis=1), -1)


def fit_initial(image, mask):
    """Fit the orange top and red silhouette, not the reflection on the table.

    Only image/mask measurements enter here. Project a resting prism, convolve
    the face/outline edges with a camera PSF, and robustly fit red and green.
    """
    my, mx = np.nonzero(mask)
    cx, cy = np.mean(mx), np.mean(my)
    y, x = np.mgrid[max(0,int(cy)-22):min(224,int(cy)+18),
                    max(0,int(cx)-16):min(224,int(cx)+17)]
    xy = np.stack((x.ravel(), y.ravel()), -1).astype(float)
    rgb = image[y,x,::-1].astype(float).reshape(-1, 3)
    orange = (rgb[:,0] > 175) & (rgb[:,1] > 89) & (rgb[:,2] < 144) & (rgb[:,0]-rgb[:,1] > 43)
    start = CAM.project(CAM.at_height([cx, cy-3], HEIGHT/2) + [0, 0, HEIGHT/2])
    green = 139.
    if orange.sum() > 38:
        start = xy[orange].mean(0)
        green = np.clip(np.percentile(rgb[orange,1], 82), 90., 205.)
    bg = np.median(rgb[np.abs(xy[:,0] - cx) > 12], axis=0)
    bg = np.clip(bg, 12, 95)

    def residual(t):
        u, v, theta, blur, edge, gtop, gside, red, refl = t
        center = CAM.at_height([u, v], HEIGHT) - [0, 0, HEIGHT/2]
        uv = CAM.project(BLOCK @ rz(theta).T + center)
        hull = cv2.convexHull(uv.astype('float32'), clockwise=True, returnPoints=False)
        area = ndtr(signed_distance(uv[hull.ravel()], xy) / blur)
        top = ndtr(signed_distance(uv[:6], xy) / edge)
        shine = np.exp(-((xy[:,0]-u)/8)**2) * np.clip(.15 * (xy[:,1]-v-9), 0, 1)
        rr = (bg[0] + refl*shine)*(1-area) + red*area + (256-red)*top
        gg = bg[1]*(1-area) + gside*area + (gtop-gside)*top
        reg = [(blur-.84)/.32, (edge-.65)/.31, (red-244)/10, (refl-54)/22,
               (gside-64)/8, (gtop-green)/14]
        return np.concatenate(((rr-rgb[:,0])/14., (gg-rgb[:,1])/9., reg))

    fits = []
    for a in [-.32, 0., .32]:
        t = [*start, a, .88, .6, green, 64., 244., 54.]
        fits.append(least_squares(residual, t, x_scale='jac', loss='soft_l1',
                                  bounds=([start[0]-4, start[1]-4, -1, .35, .18, 74, 40, 200, 0],
                                          [start[0]+4, start[1]+4, 1, 1.8, 1.6, 216, 97, 260, 100]),
                                  max_nfev=36))
    u, v, yaw = min(fits, key=lambda z: z.cost).x[:3]
    return CAM.at_height([u, v], HEIGHT) - [0, 0, HEIGHT/2], yaw
