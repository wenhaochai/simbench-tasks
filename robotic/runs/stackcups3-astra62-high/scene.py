"""Calibrated camera and silhouette-based first-frame fit."""
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize
from itertools import combinations


class Camera:
    def __init__(self, eye, matrix, focal, center=(320., 240.), distortion=0.):
        self.eye = np.array(eye)
        self.matrix = np.array(matrix)
        self.focal = np.asarray(focal)
        self.center = np.array(center)
        self.distortion = distortion

    def project(self, points):
        local = (points - self.eye) @ self.matrix.T
        uv = local[..., :2] / np.maximum(local[..., 2:], .025)
        uv *= 1 + self.distortion * (uv * uv).sum(axis=-1, keepdims=True)
        return uv * self.focal + self.center

    def on_plane(self, pixels, z):
        uv = (np.asarray(pixels) - self.center) / self.focal
        undistorted = uv
        for _ in range(6):
            r2 = (undistorted * undistorted).sum(axis=-1, keepdims=True)
            undistorted = uv / (1 + self.distortion * r2)
        rays = np.concatenate([undistorted, np.ones_like(undistorted[..., :1])], axis=-1) @ self.matrix
        return self.eye + rays * ((z - self.eye[2]) / rays[..., 2:])


# The optical fit resolves a small inclination of the mat in the base frame.
# Work in mat coordinates so that its physical collision plane is horizontal.
BASE_TO_TABLE = Rotation.from_rotvec([.00282, -.01666, 0.]).as_matrix()
TABLE_PIVOT = np.array([.36, .10, -.012])

def table_points(base_points):
    return (np.asarray(base_points) - TABLE_PIVOT) @ BASE_TO_TABLE.T + TABLE_PIVOT

CAM = Camera(
    table_points([.59027, -.00214, .58905]),
    Rotation.from_rotvec([1.97293, 1.97418, -.44643]).as_matrix() @ BASE_TO_TABLE.T,
    [620.77016, 622.50211], [330.42152, 220.55687], .08471,
)
THETA = np.arange(80) * (2 * np.pi / 80)
CIRCLE = np.stack([np.cos(THETA), np.sin(THETA), np.zeros_like(THETA)], axis=1)


def cup_cloud(rt, rb, h):
    return np.vstack([CIRCLE * rb, CIRCLE * rt + np.array([0, 0, h])])


def top_seeds(image, mask):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    bright = (gray >= np.percentile(gray[mask > 0], 65)) & (mask > 0)
    distance = cv2.distanceTransform(bright.astype(np.uint8), cv2.DIST_L2, 5)
    seeds = []
    for _ in range(3):
        y, x = np.unravel_index(distance.argmax(), distance.shape)
        seeds.append([x, y])
        cv2.circle(distance, (x, y), 51, 0, -1)
    return np.array(seeds, dtype=float)


def initial_centers(image, mask, z, rt, rb, h):
    seeds = top_seeds(image, mask)
    cloud = cup_cloud(rt, rb, h)
    xy = CAM.on_plane(seeds, z + h)[:, :2]
    edges = cv2.Canny(cv2.GaussianBlur(image, (3, 3), 0), 14, 35)
    distance = cv2.distanceTransform(1 - (edges > 0).astype('uint8'), cv2.DIST_L2, 5)
    x, y, width, height = cv2.boundingRect(mask)
    x0, y0 = max(0, x - 20), max(0, y - 20)
    target = mask[y0:y0 + height + 45, x0:x0 + width + 45] > 0
    origin = np.array([x0, y0])

    def loss(mm):
        positions = np.column_stack((mm.reshape(3, 2) * .001, np.full(3, z)))
        projected = CAM.project(positions[:, None, :] + cloud)
        predicted = np.zeros(target.shape, np.uint8)
        edge_cost = 0.
        for cup in projected:
            hull = cv2.convexHull(np.int32(np.rint((cup - origin) * 16)))
            cv2.fillConvexPoly(predicted, hull, 1, shift=4)
            ring = np.int32(np.rint(cup[len(CIRCLE):]))
            xs = np.clip(ring[:, 0], 0, 639)
            ys = np.clip(ring[:, 1], 0, 479)
            edge_cost += np.minimum(distance[ys, xs], 6).sum()
        return np.count_nonzero(target != predicted) + 1.2 * edge_cost

    def refine(guess):
        return minimize(loss, guess.ravel() * 1000, method='Powell',
                        options={'xtol': .15, 'ftol': .0001, 'maxiter': 12})

    result = refine(xy)
    if result.fun > max(320, .055 * target.sum()):
        # In a crowded arrangement a foreground cup may hide the bright cap
        # of its neighbor. Search the silhouette for all three projected cups.
        ypix, xpix = np.nonzero(mask[::4, ::4])
        xy_grid = CAM.on_plane(np.column_stack([xpix, ypix]) * 4, z + h)[:, :2]
        base = np.column_stack([xy_grid, np.full(len(xy_grid), z)])
        ring = CAM.project(base[:, None, :] + cloud[len(CIRCLE)::4])
        ix, iy = np.rint(ring).astype(int).transpose(2, 0, 1)
        cost = np.minimum(distance[iy.clip(0, 479), ix.clip(0, 639)], 8).mean(axis=1)
        candidates = list(xy)
        for idx in np.argsort(cost):
            point = xy_grid[idx]
            if min(np.linalg.norm(point - other) for other in candidates) > .015:
                candidates.append(point)
                if len(candidates) == 20:
                    break
        candidates = np.array(candidates)
        small = np.uint8(target[::4, ::4])
        shapes = []
        for point in candidates:
            hull = (CAM.project(cloud + np.r_[point, z]) - origin) / 4
            shape = np.zeros_like(small)
            cv2.fillConvexPoly(shape, cv2.convexHull(np.rint(hull * 16).astype(np.int32)), 1, shift=4)
            shapes.append(shape)
        best = np.inf
        guess = xy
        for i, j, k in combinations(range(len(candidates)), 3):
            proposed = candidates[[i, j, k]]
            gaps = np.linalg.norm(proposed - np.roll(proposed, 1, axis=0), axis=1)
            if gaps.min() < 1.75 * rb:
                continue
            error = np.count_nonzero((shapes[i] | shapes[j] | shapes[k]) != small)
            if error < best:
                best = error
                guess = proposed
        alternative = refine(guess)
        if alternative.fun < result.fun:
            result = alternative
    return np.column_stack([result.x.reshape(3, 2) * .001, np.full(3, z)])
