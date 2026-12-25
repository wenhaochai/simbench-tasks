"""Scene and camera calibration. Lengths in decimetres, pixels at sample centers."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from scipy.special import expit

class Camera:
    def __init__(self, pos, matrix, focal, principal):
        self.pos = np.asarray(pos)
        self.matrix = np.asarray(matrix)
        self.focal = np.asarray(focal)
        self.principal = np.asarray(principal)

    def project(self, xyz):
        q = (xyz - self.pos) @ self.matrix.T
        return q[..., :2] * self.focal / q[..., 2:] + self.principal

    def rays(self, uv):
        xy = (uv - self.principal) / self.focal
        return np.concatenate([xy, np.ones_like(xy[..., :1])], axis=-1) @ self.matrix

    def at_z(self, uv, z):
        ray = self.rays(uv)
        return self.pos + ray * ((z - self.pos[2]) / ray[..., 2:])

CAM = Camera([4.572,-10.256,4.739],
             np.array([[1,0,0],[0,0,-1],[0,1,0]]) @ Rotation.from_rotvec([.446,.002,-.046]).as_matrix(),
             [443.509,439.165],[106.026,103.015])
GROUND = -0.708

def prism(radius, height, count=6):
    theta = np.arange(count) * (2 * np.pi / count)
    xy = radius * np.column_stack([np.cos(theta), np.sin(theta)])
    return np.column_stack([np.tile(xy, (2, 1)), np.repeat([-0.5 * height, 0.5 * height], count)])

def zrot(yaw):
    return Rotation.from_rotvec([0, 0, yaw]).as_matrix()

def fit_block(im, mask, count=6, ground=GROUND, prior=None):
    yy, xx = np.where(mask)
    x0, x1 = (max(0, xx.min() - 4), min(im.shape[1], xx.max() + 5))
    y0, y1 = (max(0, yy.min() - 4), min(im.shape[0], yy.max() + 5))
    y, x = np.mgrid[y0:y1, x0:x1]
    pix = np.stack([x.ravel(), y.ravel()], axis=1)
    b, g, r = np.moveaxis(im[y0:y1, x0:x1].astype(float), 2, 0)
    chroma = r - np.minimum(g, b)
    solid = np.clip((chroma - 57) / 136, 0, 1)
    side = np.percentile(g[solid > 0.72], 30) if np.any(solid > 0.72) else 68
    top = max(side + 18, np.percentile(g[solid > 0.72], 93) if np.any(solid > 0.72) else 144)
    top_image = np.clip((g - side) / (top - side), 0, 1) * solid
    center = CAM.at_z(np.array([xx.mean(), yy.mean() - 2.4]), ground + 0.2)
    def occ(uv):
        hull = ConvexHull(uv)
        dist = np.max(pix @ hull.equations[:, :2].T + hull.equations[:, 2], axis=1)
        return expit(-dist / 0.5)
    def residual(params):
        cx, cy, yaw, rad, h = params
        verts = prism(rad, h, count) @ zrot(yaw).T + [cx, cy, ground + h / 2]
        uv = CAM.project(verts)
        res = np.r_[occ(uv) - solid.ravel(), 0.9 * (occ(uv[count:]) - top_image.ravel())]
        if prior is not None:
            res = np.r_[res, (rad - prior[0]) * 200, (h - prior[1]) * 100]
        return res
    sols = []
    for angle in [0, 0.27, 0.54]:
        a = least_squares(residual, [*center[:2], angle, 0.205, 0.4], bounds=([-20, -20, -4, 0.1, 0.2], [20, 20, 4, 0.4, 0.7]), max_nfev=70, loss='soft_l1', f_scale=0.22)
        sols.append(a)
    best = min(sols, key=lambda a: a.cost)

    return best.x
