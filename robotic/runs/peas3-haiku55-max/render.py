"""Renders camera.mp4 (recorded camera) and novel.mp4 (top-down view) from the simulated peas.

The recorded view uses the first frame as background, with the pea pile removed by
inpainting, and draws the simulated peas and the scoop on top. The novel view is a
top-down camera on a plain table. Both are drawn from the simulated state only.
"""
import math
import numpy as np
import cv2
import imageio

import sim

PEA_COLOUR = (120, 175, 215)     # BGR, dried pea
SCOOP_COLOUR = (62, 68, 72)
ARM_COLOUR = (40, 42, 45)
TABLE_COLOUR = (150, 185, 215)   # BGR, plain wood-like table for the novel view
NOVEL_S = 1100.0                 # px per metre of the novel top-down view
NOVEL_CX, NOVEL_CY = 0.28, 0.10  # world point at the image centre of the novel view


def cup_world_corners(hand, j5):
    phi = sim.PHI_SIGN * j5 + sim.PHI0
    R = np.array([[1, 0, 0],
                  [0, math.cos(phi), -math.sin(phi)],
                  [0, math.sin(phi), math.cos(phi)]])
    floor_centre = np.asarray(hand) + R @ np.array([0.0, 0.0, sim.CUP_OFF_Z])
    pts = []
    for z in (0.0, sim.CUP_H):
        for sx in (-1, 1):
            for sy in (-1, 1):
                local = np.array([sx * sim.CUP_HX, sy * sim.CUP_HY, z])
                pts.append(floor_centre + R @ local)
    return np.array(pts)


def background(first, peas0):
    """First frame with the box pea pile and the old scoop removed (inpainted)."""
    bg = first.copy()
    dark = np.zeros(bg.shape[:2], np.uint8)
    gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    dark[:130, :175] = (gray[:130, :175] < 80).astype(np.uint8)
    mask = (peas0.astype(np.uint8) | dark) * 255
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    return cv2.inpaint(bg, mask, 4, cv2.INPAINT_TELEA)


def draw_peas_camera(img, u, v, r_px):
    ok = (u >= -10) & (u < 650) & (v >= -10) & (v < 490)
    order = np.argsort(v[ok])  # draw far peas first
    uu = np.round(u[ok])[order].astype(int)
    vv = np.round(v[ok])[order].astype(int)
    for a, b in zip(uu, vv):
        shade = 0.85 + 0.15 * ((a * 7 + b * 13) % 5) / 4.0
        col = tuple(int(c * shade) for c in PEA_COLOUR)
        cv2.circle(img, (int(a), int(b)), max(2, int(round(r_px))), col, -1, lineType=cv2.LINE_AA)


def draw_scoop_camera(img, corners):
    u, v = sim.world_to_img(corners[:, 0], corners[:, 1], corners[:, 2])
    pts = np.stack([u, v], 1)
    hull = cv2.convexHull(pts.astype(np.float32)).astype(np.int32)
    cv2.fillConvexPoly(img, hull, SCOOP_COLOUR, lineType=cv2.LINE_AA)


def draw_arm_camera(img, hand):
    u, v = sim.world_to_img(hand[0], hand[1], hand[2])
    # the arm comes in from the top of the picture, the base is out of view
    cv2.line(img, (int(u - 60), 0), (int(u), int(v)), ARM_COLOUR, 9, lineType=cv2.LINE_AA)


def novel_xy(x, y):
    u = 320.0 + NOVEL_S * (np.asarray(y) - NOVEL_CY)
    v = 240.0 - NOVEL_S * (np.asarray(x) - NOVEL_CX)
    return u, v


def render_videos(out_dir, first, peas0, P, rob, region=None, box_m=None, tray_m=None):
    import os
    hand_all = np.asarray(rob["hand"], float)
    j5_all = np.asarray(rob["joints"], float)[:, 5]
    t_rob = np.asarray(rob["t"], float)
    T = len(P)
    bg = background(first, peas0)
    r_cam = sim.PEA_IMG_R
    r_nov = sim.PEA_R * NOVEL_S * 1.45
    # table outlines for the novel view: the box and tray regions, mapped to the table plane
    outl = np.zeros((480, 640, 3), np.uint8)
    base = np.full((480, 640, 3), TABLE_COLOUR, np.uint8)
    if box_m is not None:
        for m, col in ((box_m, (235, 235, 235)), (tray_m, (40, 40, 200))):
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for c in cnts:
                xs, ys = sim.img_to_world_table(c[:, 0, 0].astype(float), c[:, 0, 1].astype(float))
                nu, nv = novel_xy(xs, ys)
                cv2.fillPoly(base, [np.stack([nu, nv], 1).astype(np.int32)], col)
    w_cam = imageio.get_writer(os.path.join(out_dir, "camera.mp4"), fps=10, macro_block_size=1)
    w_nov = imageio.get_writer(os.path.join(out_dir, "novel.mp4"), fps=10, macro_block_size=1)
    try:
        for k in range(T):
            t = k * 0.1
            hand = np.array([np.interp(t, t_rob, hand_all[:, i]) for i in range(3)])
            j5 = float(np.interp(t, t_rob, j5_all))
            corners = cup_world_corners(hand, j5)
            # recorded camera
            img = bg.copy()
            u, v = sim.world_to_img(P[k, :, 0], P[k, :, 1], P[k, :, 2])
            draw_peas_camera(img, u, v, r_cam)
            draw_scoop_camera(img, corners)
            draw_arm_camera(img, hand)
            w_cam.append_data(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            # novel viewpoint: top-down on the table
            nimg = base.copy()
            nu, nv = novel_xy(P[k, :, 0], P[k, :, 1])
            ok = (nu >= -10) & (nu < 650) & (nv >= -10) & (nv < 490)
            for a, b in zip(np.round(nu[ok]).astype(int), np.round(nv[ok]).astype(int)):
                cv2.circle(nimg, (int(a), int(b)), max(2, int(round(r_nov))), PEA_COLOUR, -1, lineType=cv2.LINE_AA)
            cu, cv_ = novel_xy(corners[:, 0], corners[:, 1])
            hull = cv2.convexHull(np.stack([cu, cv_], 1).astype(np.float32)).astype(np.int32)
            cv2.fillConvexPoly(nimg, hull, SCOOP_COLOUR, lineType=cv2.LINE_AA)
            hu, hv = novel_xy(hand[0], hand[1])
            cv2.circle(nimg, (int(hu), int(hv)), 6, (200, 200, 200), -1, lineType=cv2.LINE_AA)
            w_nov.append_data(cv2.cvtColor(nimg, cv2.COLOR_BGR2RGB))
    finally:
        w_cam.close()
        w_nov.close()
