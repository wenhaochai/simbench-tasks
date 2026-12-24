"""Draws camera.mp4 (the fitted camera, background from the first frame) and novel.mp4
(a clearly different viewpoint) from the simulated geometry. Drawing only: nothing here
feeds back into the physics."""
import os
import numpy as np
import cv2
import imageio.v2 as imageio

import sim

FPS = 5
W = sim.W


def _hand_corners(hand_pos):
    hx, hy, hz = sim.HAND_HALF
    c = np.array([[sx * hx, sy * hy, sz * hz + sim.HAND_OFF_Z] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    return c / sim.S + hand_pos


def _pad_corners(p):
    c = np.array([[sx * sim.FING_HALF_T, sy * sim.FING_HALF_Y, sz * sim.FING_HALF_Z]
                  for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    return c / sim.S + p


class View:
    """A pinhole view: world (units) -> pixels."""

    def __init__(self, R, T, f, c=112.0):
        self.R, self.T, self.f, self.c = R, T, f, c

    def __call__(self, X):
        X = np.asarray(X, float)
        Xc = X @ self.R.T + self.T
        z = np.maximum(Xc[..., 2:3], 1e-3)
        return np.concatenate([self.f * Xc[..., 0:1] / z + self.c, self.f * Xc[..., 1:2] / z + self.c], -1)


def main_view():
    return View(sim.R_CAM, sim.T_CAM, sim._F, sim._CX)


def novel_view():
    # a side view from the +x side, higher and wider than the recorded camera
    target = np.array([3.6, -1.8, 0.6])
    pos = target + np.array([24.0, -6.0, 10.0])
    fwd = target - pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    T = -R @ pos
    return View(R, T, 620.0, 112.0)


def _background(first, mask0):
    """First frame with the block and the white arm removed (inpainted)."""
    img = first.copy()
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    white = (hsv[..., 2] > 170) & (hsv[..., 1] < 70)
    red = mask0.astype(np.uint8)
    red = cv2.dilate(red, np.ones((5, 5), np.uint8))
    rm = (white | (red > 0)).astype(np.uint8) * 255
    rm = cv2.dilate(rm, np.ones((3, 3), np.uint8))
    return cv2.inpaint(img, rm, 5, cv2.INPAINT_TELEA)


def _blue_objects(first):
    hsv = cv2.cvtColor(first, cv2.COLOR_BGR2HSV)
    blue = (hsv[..., 0] > 90) & (hsv[..., 0] < 115) & (hsv[..., 1] > 120) & (hsv[..., 2] > 120)
    return blue


def _fill(img, pts, color, alpha=1.0):
    pts = np.round(np.asarray(pts) * 16).astype(np.int32)
    hull = cv2.convexHull(pts)
    if alpha >= 1.0:
        cv2.fillPoly(img, [hull], color, lineType=cv2.LINE_AA, shift=4)
    else:
        over = img.copy()
        cv2.fillPoly(over, [hull], color, lineType=cv2.LINE_AA, shift=4)
        cv2.addWeighted(over, alpha, img, 1 - alpha, 0, img)


def draw_scene(view, g, bg, blue_pts=None, arm=True):
    img = bg.copy()
    if blue_pts is not None:
        # blue objects on the table (flat plates), drawn as small quads on the table plane
        z = sim.Z_REST - sim.HB / 2
        for p in blue_pts:
            quad = np.array([[p[0] - 0.25, p[1] - 0.12, z], [p[0] + 0.25, p[1] - 0.12, z],
                             [p[0] + 0.25, p[1] + 0.12, z], [p[0] - 0.25, p[1] + 0.12, z]])
            _fill(img, view(quad), (200, 120, 30))
    hand = g["hand"]
    # block: red cylinder, lighter top face
    th = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    xy = np.stack([sim.RB * np.cos(th), sim.RB * np.sin(th)], 1)
    top = np.hstack([xy, np.full((40, 1), sim.HB / 2)]) @ g["xmat"].T + g["block"]
    bot = np.hstack([xy, np.full((40, 1), -sim.HB / 2)]) @ g["xmat"].T + g["block"]
    pt = view(top)
    pb = view(bot)
    _fill(img, np.vstack([pb, pt]), (40, 30, 190))
    _fill(img, pt, (70, 80, 230))
    # arm: a light stroke from the top-left into the hand
    hp = view(_hand_corners(hand)).mean(0)
    if arm:
        # a stylised two-link arm entering from the top-left, ending at a wrist above the hand
        wrist = (int(round(hp[0])), int(round(hp[1] - 22)))
        elbow = (int(round(min(hp[0] - 30, 45))), 6)
        base = (-30, -24)
        for a, b, w in ((base, elbow, 22), (elbow, wrist, 17)):
            cv2.line(img, a, b, (120, 120, 120), w + 3, cv2.LINE_AA)
            cv2.line(img, a, b, (238, 238, 238), w, cv2.LINE_AA)
        cv2.circle(img, wrist, 9, (150, 150, 150), -1, cv2.LINE_AA)
        cv2.circle(img, elbow, 10, (170, 170, 170), -1, cv2.LINE_AA)
    # fingers (dark) and hand (white)
    for k in ("fl", "fr"):
        _fill(img, view(_pad_corners(g[k])), (30, 30, 30))
    hc = _hand_corners(hand)
    _fill(img, view(hc), (235, 235, 235))
    return img


def write_videos(out_dir, robot, first, mask0, geo):
    n = len(geo)
    bg = _background(first, mask0)
    blue = _blue_objects(first)
    ys, xs = np.nonzero(blue)
    blue_pts = []
    if len(xs):
        # a few blue blobs: back-project their centroids onto the table plane
        from scipy import ndimage
        lab, k = ndimage.label(blue)
        for j in range(1, k + 1):
            yy, xx = np.nonzero(lab == j)
            if len(xx) < 30:
                continue
            p = sim.backproject_z([xx.mean(), yy.mean()], sim.Z_REST - sim.HB / 2)
            blue_pts.append(p)
    vmain = main_view()
    vnov = novel_view()
    frames_main, frames_nov = [], []
    for g in geo:
        frames_main.append(cv2.cvtColor(draw_scene(vmain, g, bg), cv2.COLOR_BGR2RGB))
        # novel view: plain dark table with a grid, same geometry
        base = np.full((W, W, 3), (38, 40, 42), np.uint8)
        for gx in np.arange(0.0, 8.1, 1.0):
            pts = vnov(np.array([[gx, -4.0, sim.Z_REST - sim.HB / 2], [gx, 1.0, sim.Z_REST - sim.HB / 2]]))
            cv2.line(base, tuple(np.round(pts[0]).astype(int)), tuple(np.round(pts[1]).astype(int)), (70, 72, 74), 1, cv2.LINE_AA)
        for gy in np.arange(-4.0, 1.1, 1.0):
            pts = vnov(np.array([[0.0, gy, sim.Z_REST - sim.HB / 2], [8.0, gy, sim.Z_REST - sim.HB / 2]]))
            cv2.line(base, tuple(np.round(pts[0]).astype(int)), tuple(np.round(pts[1]).astype(int)), (70, 72, 74), 1, cv2.LINE_AA)
        frames_nov.append(cv2.cvtColor(draw_scene(vnov, g, base, blue_pts=blue_pts, arm=False), cv2.COLOR_BGR2RGB))
    os.makedirs(out_dir, exist_ok=True)
    for name, frames in (("camera.mp4", frames_main), ("novel.mp4", frames_nov)):
        w = imageio.get_writer(os.path.join(out_dir, name), fps=FPS, codec="libx264", quality=7,
                               pixelformat="yuv420p", macro_block_size=1)
        for f in frames:
            w.append_data(np.ascontiguousarray(f))
        w.close()
