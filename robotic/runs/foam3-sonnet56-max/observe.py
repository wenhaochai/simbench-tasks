"""Things the camera model needs: robot depth per frame, the foam mask of a
pose, and the fit of the start pose to the first frame."""
import numpy as np
import cv2
from scipy.optimize import minimize
from model import (CAM, link_poses, base_matrix, robot_parts, foam_cuboids, box_verts,
                   hull_faces, project, backproject, finger_shape)
from render import Buf, prepare, draw, H, W

SIDES = ('left', 'right')
_parts_cache = {}


def robot_world(robot, k, contact=None):
    """[(world vertices, face groups, colour, side, link)] of both arms at frame k
    (`contact`: place the bases and shape the fingers as the physics does)"""
    out = []
    for side in SIDES:
        opening = max(0.0, float(robot['gripper_' + side][k]))
        key = (side, round(opening, 3), contact is not None)
        if key not in _parts_cache:
            parts = []
            for link, V, col, _ in robot_parts(side, opening):
                if contact is not None and link == 6 and len(V) == 12:
                    V = finger_shape(V, contact)
                parts.append((link, V, prepare(V, hull_faces(V)), col))
            _parts_cache[key] = parts
        lp = link_poses(robot['joints_' + side][k])
        Ry, pos = base_matrix(side, contact)
        for link, V, groups, col in _parts_cache[key]:
            R, t = lp[link]
            out.append(((V @ R.T + t) @ Ry.T + pos, groups, col, side, link))
    return out


def robot_depth(robot, k):
    buf = Buf()
    for V, groups, *_ in robot_world(robot, k):
        draw(buf, V, groups)
    return buf.inv


class Foam:
    def __init__(self, size, inner=(1.0, 1.0, 1.0)):
        self.parts = []
        for c in foam_cuboids(*size, inner=inner):
            V = box_verts(*c)
            self.parts.append((V, prepare(V, hull_faces(V))))
        self.size = size

    def depth(self, R, p):
        buf = Buf()
        for V, groups in self.parts:
            draw(buf, V @ R.T + p, groups)
        return buf.inv

    def visible(self, R, p, rdepth):
        inv = self.depth(R, p)
        return (inv > 0) & (inv >= rdepth)

    def silhouette(self, R, p):
        """fast silhouette without depth"""
        m = np.zeros((H, W), np.uint8)
        for V, _ in self.parts:
            uv, _z = project(V @ R.T + p)
            cv2.fillConvexPoly(m, cv2.convexHull(np.round(uv * 16).astype(np.int32)), 1, 8, 4)
        return m > 0


def flat_pose(x, y, yaw, size, z_table):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]), np.array([x, y, z_table + size[2] / 2])


def _slot_score(foam, image, care, x, y, yaw, z_table):
    """how much the two through slots of this pose look like holes (the slots
    tell a quarter turn apart, the outline alone is nearly square)"""
    Wd, L, T = foam.size
    R, p = flat_pose(x, y, yaw, foam.size, z_table)

    def X(px):
        return (px - 45) / 1500 * (Wd / 0.329) - Wd / 2

    def Y(py):
        return L / 2 - (py - 45) / 1500 * (L / 0.308)

    m = np.zeros((H, W), np.uint8)
    for x0, x1 in ((130, 158), (415, 440)):
        quad = np.array([[X(x0), Y(385), 0], [X(x1), Y(385), 0], [X(x1), Y(303), 0], [X(x0), Y(303), 0]])
        uv, _z = project(quad @ R.T + p)
        cv2.fillConvexPoly(m, np.round(uv * 16).astype(np.int32), 1, 8, 4)
    sel = (m > 0) & care
    if sel.sum() < 20:
        return 0.0
    g = image[..., :3].astype(float)
    dark = (g.mean(2) < 185) | (g[..., 2] - g[..., 0] > 12)    # BGR: wood is redder than foam
    return float(dark[sel].mean())


def fit_start(first_bgr, mask, rdepth0, size, z_table):
    """(x, y, yaw) of the flat piece that best explains the first mask"""
    foam = Foam(size)
    robot = cv2.dilate((rdepth0 > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    mask = mask > 0
    care = (~robot) | mask
    ys, xs = np.nonzero(mask)
    x0, y0, _ = backproject([xs.mean(), ys.mean()], z_table + size[2])

    def loss(v):
        m = foam.silhouette(*flat_pose(v[0], v[1], v[2], size, z_table))
        inter = (m & mask).sum()
        union = ((m | mask) & care).sum()
        return 1.0 - inter / max(union, 1)

    # coarse search over all headings
    grid = []
    for yaw in np.arange(-180, 180, 6) * np.pi / 180:
        grid.append((loss((x0, y0, yaw)), yaw))
    grid.sort()
    seeds = []
    for l, yaw in grid:
        if all(abs(np.angle(np.exp(1j * (yaw - s)))) > 0.7 for s in seeds):
            seeds.append(yaw)
        if len(seeds) == 4:
            break
    best = None
    for yaw in seeds:
        r = minimize(loss, (x0, y0, yaw), method='Powell',
                     options={'xtol': 1e-4, 'ftol': 1e-6, 'maxfev': 600,
                              'direc': np.diag([0.02, 0.02, 0.12])})
        slot = _slot_score(foam, first_bgr, ~robot, *r.x, z_table)
        # outline first, then the slots, then the usual heading of the task
        score = -r.fun + 0.06 * slot - 0.01 * abs(np.angle(np.exp(1j * r.x[2])))
        if best is None or score > best[0]:
            best = (score, r.x, r.fun, slot)
    x, l = best[1], best[2]
    r = minimize(loss, x, method='Nelder-Mead',
                 options={'xatol': 1e-5, 'fatol': 1e-7, 'maxfev': 300,
                          'initial_simplex': x + np.array([[0, 0, 0], [0.004, 0, 0], [0, 0.004, 0], [0, 0, 0.02]])})
    if r.fun < l:
        x, l = r.x, r.fun
    return np.array([x[0], x[1], np.angle(np.exp(1j * x[2]))]), 1.0 - l
