"""Videos for the judge.
camera.mp4: the first frame as background (cube area inpainted), with the simulated cube drawn on it.
The robot is NOT modelled, so the robot pixels are missing.
novel.mp4: the simulated cube seen from a turned viewpoint (the scene turned 35 deg about the
table's vertical axis), on a plain background, no robot."""
import os
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as Rr

W, H = 640, 480


def _writer(path):
    return cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), 30.0, (W, H))


def _faces(c2d):
    # faces of the box; corner index bits are (x, y, z) as in sim.box_corners
    idx = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    return [c2d[list(f)] for f in idx]


def _novel_project(X):
    rz = Rr.from_euler('z', 35, degrees=True).as_matrix()
    centre = np.array([0.0, -0.25, 0.0])
    Y = (X - centre) @ rz.T + centre
    cam = np.array([-0.25, -0.9, 0.35])
    fwd = centre - cam
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right = right / np.linalg.norm(right)
    up = np.cross(right, fwd)
    Z = Y - cam
    x, y, zz = Z @ right, Z @ up, Z @ fwd
    f = 330.0
    return np.c_[f * x / zz + W / 2, H / 2 - f * y / zz]


def render_videos(IN, OUT, masks, corners):
    first = cv2.imread(os.path.join(IN, 'first.png'))
    cube0 = cv2.imread(os.path.join(IN, 'mask_cube.png'), cv2.IMREAD_GRAYSCALE) > 127
    bg = cv2.inpaint(first, cube0.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)
    col = np.median(first[cube0], axis=0)
    wc = _writer(os.path.join(OUT, 'camera.mp4'))
    for m in masks:
        fr = bg.copy()
        if m.any():
            fr[m] = (col * 0.85).astype(np.uint8)
            edge = m & ~cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            fr[edge] = (col * 0.5).astype(np.uint8)
        wc.write(fr)
    wc.release()
    wn = _writer(os.path.join(OUT, 'novel.mp4'))
    for c in corners:
        fr = np.full((H, W, 3), (200, 205, 210), np.uint8)
        fr[int(H * 0.62):] = (150, 170, 185)
        if np.isfinite(c).all():
            c2 = _novel_project(c)
            for face in _faces(c2):
                cv2.fillConvexPoly(fr, np.round(face).astype(np.int32), (60, 60, 200))
        wn.write(fr)
    wn.release()
