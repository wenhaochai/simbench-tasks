"""Turns a state (robot joints, gripper, cup poses) into triangles for the rasterizer."""
import numpy as np
import robot
from render import Scene, hull_faces, rasterize, pixel_rays
from phys import cup_vertices

CUP_LABEL, ROBOT_LABEL, CABLE_LABEL = 1, 2, 3


class Robot:
    def __init__(self):
        parts = robot.parts(robot.PARAMS, 0.05)
        self.frame = [p[0] for p in parts]
        self.col = [p[2] for p in parts]
        self.name = [p[3] for p in parts]
        self.faces = [hull_faces(p[1]) for p in parts]
        self._tube = None

    def add(self, scene, q, grip):
        F = robot.frames(q)
        parts = robot.parts(robot.PARAMS, grip)
        for (f, v, _, _), faces, col in zip(parts, self.faces, self.col):
            scene.add(v @ F[f][:3, :3].T + F[f][:3, 3], faces, col, ROBOT_LABEL)
        for pts, r in robot.cables(F):
            segs = robot.tube(pts, r)
            if not segs:
                continue
            if self._tube is None:
                self._tube = hull_faces(segs[0])
            v = np.array(segs)
            faces = (self._tube[None] + 12 * np.arange(len(v))[:, None, None]).reshape(-1, 3)
            scene.add(v.reshape(-1, 3), faces, (30, 30, 30), CABLE_LABEL)


class Cups:
    def __init__(self, cup):
        self.v = cup_vertices(cup)
        self.faces = hull_faces(self.v)

    def world(self, T):
        return self.v @ T[:3, :3].T + T[:3, 3]

    def add(self, scene, poses):
        for i, T in enumerate(poses):
            scene.add(self.world(T), self.faces, (200, 200, 195), CUP_LABEL)


def behind_table(cam, cfg, pix, inv):
    """of these pixels, which show something below the table top (a cup that fell off it) through the table"""
    zt, (a, b) = cfg['table_z'], cfg['table_edge']
    ray = pixel_rays(cam, (pix % cam.w).astype(float), (pix // cam.w).astype(float)) / inv[pix][:, None]
    low = cam.pos[2] + ray[:, 2] < zt - 0.012
    cross = cam.pos + ray * ((zt - cam.pos[2]) / np.minimum(ray[:, 2], -1e-9))[:, None]
    return low & (cross[:, 1] < a + b * cross[:, 0]) & (cross[:, 0] > -0.2) & (cross[:, 0] < 0.95)


def visible_cups(cam, rob, cups, q, grip, poses, cfg):
    """bool (h, w): pixels where a cup is the nearest surface"""
    sc = Scene()
    cups.add(sc, poses)
    tri, nrm, _, _ = sc.arrays()
    inv, idx = rasterize(cam, tri, nrm)
    if any(T[2, 3] < cfg['table_z'] - 0.012 for T in poses):
        pix = np.nonzero(idx >= 0)[0]
        idx[pix[behind_table(cam, cfg, pix, inv)]] = -1
    covered = idx >= 0
    if not covered.any():
        return covered.reshape(cam.h, cam.w)
    ys, xs = np.nonzero(covered.reshape(cam.h, cam.w))
    lo, hi = np.array([xs.min(), ys.min()]) - 1, np.array([xs.max(), ys.max()]) + 1
    sr = Scene()
    rob.add(sr, q, grip)
    rtri, rn, _, _ = sr.arrays()
    uv, _ = cam.project(rtri)
    sel = (uv.max(1) >= lo).all(1) & (uv.min(1) <= hi).all(1)     # only what can hide a cup
    ridx = np.full(cam.w * cam.h, -1, np.int32)
    rasterize(cam, rtri[sel], rn[sel], inv, ridx)
    return (covered & (ridx < 0)).reshape(cam.h, cam.w)
