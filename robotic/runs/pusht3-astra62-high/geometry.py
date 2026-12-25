from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

with np.load(Path(__file__).with_name('geometry.npz')) as calibration:
    CAM = calibration['C']
    DIMS = calibration['D']  # length, width, bar depth, stem width, height in metres


def project(points, cam=CAM):
    image = points @ cam[:, :3].T + cam[:, 3]
    return image[..., :2] / image[..., 2:3]


def table_points(pixels, elevation, cam=CAM):
    homography = cam[:, [0, 1, 3]].copy()
    homography[:, 2] += elevation * cam[:, 2]
    table = np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(homography).T
    return table[:, :2] / table[:, 2:]


def polygon(dims):
    length, width, bar, stem, _ = dims
    return np.array([[0, -width/2], [bar, -width/2], [bar, -stem/2], [length, -stem/2],
                     [length, stem/2], [bar, stem/2], [bar, width/2], [0, width/2]])


def vertices(pose, dims=DIMS):
    x, y, angle = pose
    c, s = np.cos(angle), np.sin(angle)
    points = polygon(dims) @ np.array([[c, s], [-s, c]]) + [x, y]
    return np.concatenate((np.c_[points, np.zeros(8)], np.c_[points, np.full(8, dims[-1])]))


BOXES = [[0, 1, 6, 7, 8, 9, 14, 15], [2, 3, 4, 5, 10, 11, 12, 13]]


def hulls(image_points):
    return [cv2.convexHull(image_points[indices].astype(np.float32))[:, 0] for indices in BOXES]


def edge_equations(hull):
    edges = np.roll(hull, -1, axis=0) - hull
    normals = np.column_stack([edges[:, 1], -edges[:, 0]])
    normals /= np.maximum(np.linalg.norm(edges, axis=1, keepdims=True), 1.e-9)
    return normals, np.sum(hull * normals, axis=1)


def silhouette(pose, dims=DIMS, cam=CAM):
    result = np.zeros((240, 320), bool)
    corners = project(vertices(pose, dims), cam)
    left, top = np.clip(np.floor(corners.min(0))-2, [0, 0], [320, 240]).astype(int)
    right, bottom = np.clip(np.ceil(corners.max(0))+3, [0, 0], [320, 240]).astype(int)
    if left >= right or top >= bottom:
        return result
    ys, xs = np.mgrid[top:bottom, left:right]
    pixels = np.c_[xs.ravel(), ys.ravel()]
    for hull in hulls(corners):
        normals, offset = edge_equations(hull)
        # Calibration uses the centers of boundary pixels. Include the remaining
        # fraction of a boundary pixel when rasterizing the projected surface.
        border = .47 * np.max(np.abs(normals), axis=1)
        inside = (pixels @ normals.T <= offset + border).all(axis=1)
        result[top:bottom, left:right] |= inside.reshape(ys.shape)
    return result


def boundary(mask):
    contours = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not contours:
        return np.empty((0, 2))
    return max(contours, key=cv2.contourArea)[:, 0].astype(float)


def residual(pose, points, dims, cam):
    distances = []
    for hull in hulls(project(vertices(pose, dims), cam)):
        normals, offset = edge_equations(hull)
        distances.append(np.max(points @ normals.T - offset, axis=1))
    return np.minimum(*distances)


def fit_pose(mask, dims=DIMS, cam=CAM):
    points = boundary(mask)
    if not len(points):
        return None
    # Image clipping can introduce a contour along the image border.
    usable = np.all((points > [0, 0]) & (points < [319, 239]), axis=1)
    if usable.sum() >= 12:
        points = points[usable]
    ys, xs = np.where(mask)
    center = table_points(np.array([[xs.mean(), ys.mean()]]), dims[-1]/2, cam)[0]
    length, width, bar, stem, _ = dims
    offset = (bar*width*bar/2 + (length-bar)*stem*(length+bar)/2) / (bar*width + (length-bar)*stem)
    angles = np.arange(72)*np.pi/36
    candidates = np.c_[center - offset*np.c_[np.cos(angles), np.sin(angles)], angles]
    initial = min(candidates, key=lambda p: np.mean(residual(p, points[::4], dims, cam)**2))
    return least_squares(residual, initial, args=(points, dims, cam), loss='soft_l1',
                         f_scale=.8, diff_step=2.e-5, xtol=1.e-8).x
