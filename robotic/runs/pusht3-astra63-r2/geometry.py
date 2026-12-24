"""Image formation and initial registration. Lengths in mm, pixel centers at integers.

Table axes: +X to image right, +Y roughly towards the camera, +Z up.
Pose is (X,Y,angle) of the T's mass center. At zero angle its stem points +Y.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares

# Fixed pinhole camera, calibrated using the stick and the T in the dev set.
P = np.array([[.3158788841, -.1164588329, -.1288636132, 159.616913],
              [.0027719395, .1586460207, -.2997829908, 126.113481],
              [-.0000060034, -.0006920991, -.0007973115, 1.]])


def project(points, camera=P):
    v = points @ camera[:, :3].T + camera[:, 3]
    return v[..., :2] / v[..., 2:3]


def unproject(xy, z=0, camera=P):
    H = camera[:, [0, 1, 3]].copy()
    H[:, 2] += z * camera[:, 2]
    Q = np.linalg.inv(H)
    v = xy @ Q[:, :2].T + Q[:, 2]
    return v[..., :2] / v[..., 2:3]


def rotation(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, s], [-s, c]])  # row vectors


def prisms(w, l, cross, stem, height, y0):
    outlines = np.array([[[-w/2, 0], [w/2, 0], [w/2, cross], [-w/2, cross]],
                         [[-stem/2, cross], [stem/2, cross], [stem/2, l], [-stem/2, l]]])
    xyz = np.zeros((2, 8, 3))
    xyz[:, :, :2] = np.tile(outlines, (1, 2, 1))
    xyz[:, :, 1] += y0
    xyz[:, 4:, 2] = height
    return xyz


# Effective optical dimensions fitted to the supplied silhouettes. These differ
# slightly from the nominal dimensions used by the contact solver.
OPTICAL = prisms(160.24544, 160.09319, 42.12990, 42.17278, 32.87373, -54.23308)


def world_vertices(state, model=OPTICAL):
    xyz = model.copy()
    xyz[..., :2] = model[..., :2] @ rotation(state[2]) + state[:2]
    return xyz


def hulls(state):
    for vertices in project(world_vertices(state)):
        indices = cv2.convexHull(vertices.astype(np.float32), returnPoints=False)
        yield vertices[indices.ravel()]


def signed_distance(hull, points):
    # Largest signed distance to the supporting lines of a projected prism.
    edges = np.roll(hull, -1, axis=0) - hull
    normals = np.column_stack((edges[:, 1], -edges[:, 0]))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True).clip(1e-10)
    return (normals @ points.T - (normals * hull).sum(1, keepdims=True)).max(0)


def boundary(mask):
    # Subpixel samples of the interface, omitting any cuts at the image border.
    y, x = np.where(mask[:, 1:] != mask[:, :-1])
    v, u = np.where(mask[1:] != mask[:-1])
    return np.column_stack((np.r_[x+.5, u], np.r_[y, v+.5]))


def register(mask, first):
    if mask.sum() < 12:
        b, g, r = cv2.split(first.astype(float))
        mask = (r - g > 45) & (r - b > 45)
    if not mask.any():
        raise ValueError('Cannot locate the T in the first frame')
    points = boundary(mask)
    center = unproject(np.array(np.where(mask))[::-1].mean(axis=1), 16.)

    def residual(q):
        a, b = hulls(q)
        return np.minimum(signed_distance(a, points), signed_distance(b, points))

    # Coarse SO(2) search; then subpixel robust contour registration in SE(2).
    starts = [np.r_[center, t] for t in np.deg2rad(np.arange(-180, 180, 10))]
    guess = min(starts, key=lambda q: np.abs(residual(q)).mean())
    fit = least_squares(residual, guess, loss='soft_l1', f_scale=.8, max_nfev=50)
    if np.mean(abs(fit.fun)) > 1.2:  # handle partial silhouettes near a border
        fits = [least_squares(residual, q, loss='soft_l1', f_scale=.8, max_nfev=60)
                for q in starts[::3]]
        fit = min([fit] + fits, key=lambda f: f.cost)
    return fit.x


def silhouette(state):
    # Union in screen space includes the visible vertical sides; never subtract
    # the robot, since the requested mask is amodal.
    image = np.zeros((240, 320), bool)
    for poly in hulls(state):
        x0, y0 = np.maximum(np.floor(poly.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(poly.max(0)).astype(int)+1, (320, 240))
        if x0 >= x1 or y0 >= y1:
            continue
        y, x = np.mgrid[y0:y1, x0:x1]
        d = signed_distance(poly, np.column_stack((x.ravel(), y.ravel())))
        image[y0:y1, x0:x1] |= (d <= 0).reshape(x.shape)
    return image
