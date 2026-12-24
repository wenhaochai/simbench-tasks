"""Writes camera.mp4 (fitted camera, robot included) and novel.mp4 (other viewpoint)."""
import os
import numpy as np
import cv2
import imageio_ffmpeg
import sim

W = 224


def _background(first_bgr, mask0):
    k = np.ones((7, 7), np.uint8)
    m = cv2.dilate(mask0.astype(np.uint8) * 255, k)
    return cv2.inpaint(first_bgr, m, 5, cv2.INPAINT_TELEA)


def _draw_robot(img, info, cam, p):
    hand = info['hand']
    travel = info['sep']                       # finger travel from its base (m)
    half = 0.06 - travel                       # finger centre distance from hand centre
    fa = np.array([np.cos(p['theta']), np.sin(p['theta']), 0.0])
    for sgn in (-1, 1):
        base = hand + sgn * fa * half
        top = base + np.array([0, 0, p['Hf']]); bot = base - np.array([0, 0, p['Hf']])
        pts = sim.project(np.stack([top, bot]), cam).round().astype(int)
        cv2.line(img, tuple(pts[0]), tuple(pts[1]), (40, 40, 40), 4, cv2.LINE_AA)
    # wrist/hand body: a light box above the fingers
    corners = np.array([[dx, dy, dz] for dx in (-0.02, 0.02) for dy in (-0.02, 0.02) for dz in (0.02, 0.05)]) + hand
    pts = sim.project(corners, cam)
    hull = cv2.convexHull(np.round(pts).astype(np.int32))
    cv2.fillConvexPoly(img, hull, (225, 225, 225), cv2.LINE_AA)
    # arm: a light link from above the frame down to the wrist (schematic)
    top_arm = hand + np.array([-0.25, 0.25, 0.6])
    a = sim.project(np.stack([top_arm, hand + np.array([0, 0, 0.03])]), cam).round().astype(int)
    cv2.line(img, tuple(a[0]), tuple(a[1]), (235, 235, 235), 9, cv2.LINE_AA)
    cv2.circle(img, tuple(a[1]), 6, (220, 220, 220), -1, cv2.LINE_AA)


def _frames(bg, masks, info, cam, p):
    for m, inf in zip(masks, info):
        img = bg.copy()
        img[m] = (0, 0, 210)
        _draw_robot(img, inf, cam, p)
        yield cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _write(path, frames):
    w = imageio_ffmpeg.write_frames(path, (W, W), fps=5, codec='libx264', pix_fmt_in='rgb24', pix_fmt_out='yuv420p', macro_block_size=1)
    w.send(None)
    for f in frames:
        w.send(np.ascontiguousarray(f, dtype=np.uint8))
    w.close()


def novel_camera(cam, angle_deg=60.0):
    """Same camera, orbited about the workspace centre (block rest area) by angle_deg."""
    S = np.array([0.40, -0.15, 0.05])          # workspace centre, sim world (m)
    C = np.asarray(cam['C'], float) - S
    a = np.radians(angle_deg); c, s = np.cos(a), np.sin(a)
    C2 = S + np.array([c * C[0] - s * C[1], s * C[0] + c * C[1], C[2]])
    return {'M': sim.cam_matrix(C2, S, cam['f']), 'C': C2.tolist(), 'T': S.tolist(), 'f': cam['f']}


def render_videos(out, first_bgr, mask0, states, xy, p, cam):
    info = []
    masks = sim.run(states, xy, p, cam, info=info)
    bg = _background(first_bgr, mask0)
    _write(os.path.join(out, 'camera.mp4'), _frames(bg, masks, info, cam, p))
    ncam = novel_camera(cam)
    info2 = []
    masks2 = sim.run(states, xy, p, ncam, info=info2)
    bg2 = np.full((W, W, 3), 30, np.uint8)
    _write(os.path.join(out, 'novel.mp4'), _frames(bg2, masks2, info2, ncam, p))
