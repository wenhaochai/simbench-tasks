#!/usr/bin/env python3
"""
Pure-physics MuJoCo 3D simulator for the Airbot MMK2 tennis-racket + yellow-ball scene.

Usage:
    python sim.py IN OUT [--render]
"""
import os
import sys
import argparse

if 'MUJOCO_GL' not in os.environ:
    os.environ['MUJOCO_GL'] = 'egl'

import numpy as np
import cv2
import mujoco
from scipy.spatial.transform import Rotation, Slerp
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

# =============================================================================
# Calibrated Camera, Workspace, and Object Geometry (fitted on dev/1, 2, 3)
# =============================================================================
FX = 571.69029412
CX = 342.17924624
CY = 264.91095598
K_CAM = np.array([[FX, 0.0, CX], [0.0, FX, CY], [0.0, 0.0, 1.0]], dtype=np.float64)

R_WC = np.array([
    [ 0.02411766, -0.99825299, -0.05393800],
    [-0.90085657,  0.00169162, -0.43411355],
    [ 0.43344639,  0.05906021, -0.89924197],
], dtype=np.float64)
_u, _, _vt = np.linalg.svd(R_WC)
R_WC = _u @ _vt

CAM_POS = np.array([0.37538427, 0.01553189, 1.32000000], dtype=np.float64)
Z_TAB = 0.93920061
RX_RIM = 0.08576823
RY_RIM = 0.09484553
R_BALL = 0.0229000

# Calibrated Airbot MMK2 shoulder centers (visual-only arm kinematics)
SH_L = np.array([0.261, +0.325, 1.312])
SH_R = np.array([0.313, -0.356, 1.306])

# Left-hand nominal grip frame in hand_left coordinates
R_GRIP_L = np.array([
    [ 0.9520,  0.3019, -0.0500],
    [-0.2745,  0.9148,  0.2964],
    [ 0.1352, -0.2685,  0.9538],
], dtype=np.float64)
_u, _, _vt = np.linalg.svd(R_GRIP_L)
R_GRIP_L = _u @ _vt
P_GRIP_L_MID = np.array([0.088, -0.038, -0.008], dtype=np.float64)

# Fitted shared physical hand & material parameters (fitted on dev/1, 2, 3)
X_L = np.array([-0.00493865, -0.00173391, -0.00658707, -0.17885026, 0.06486878, -0.04686109, 0.47228161, 0.21092100, 0.03438075, 0.03591360, -0.03664644, 0.32196507, 0.02323182, 0.45000000], dtype=np.float64)
X_R = np.array([0.08309025, -0.00268034, 0.03571234, 0.40445078, 0.03464922, 0.03622750, -0.02672462, -0.01155624, 0.70000000, 0.07943550, 14.70811795, 0.13049042], dtype=np.float64)
X_M = np.array([0.00795000, 0.14100000, 0.00220000, 0.73000000, 0.85000000, 0.00260000, 0.03315000, 0.00960000, 0.02000000, 0.85000000], dtype=np.float64)


# =============================================================================
# Start-State Fitting from IN/first.png and IN/mask_ball.png
# =============================================================================
def backproject_to_z(u, v, z):
    ray_w = R_WC.T @ np.array([(u - CX) / FX, (v - CY) / FX, 1.0])
    lam = (z - CAM_POS[2]) / ray_w[2]
    return CAM_POS + lam * ray_w


def extract_racket_pts(bgr, ball_mask=None, min_br=20):
    b, g, r = bgr[:, :, 0].astype(int), bgr[:, :, 1].astype(int), bgr[:, :, 2].astype(int)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = ((b - r) >= min_br) & ((b - g) >= 5) & (hsv[:, :, 0] >= 86) & (hsv[:, :, 0] <= 128) & (b >= 60)
    # Exclude top-right decorative blue triangle toy
    mask[:95, 340:] = False
    if ball_mask is not None and ball_mask.any():
        bm = cv2.dilate(ball_mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        mask[bm] = False
    mask = mask.astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return None, mask
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    rim = (labels == largest).astype(np.uint8)
    ys, xs = np.where(rim > 0)
    if len(xs) < 400:
        return None, rim
    xmax, ymax, ymin = xs.max(), ys.max(), ys.min()
    cx0 = xmax - (ymax - ymin) * 0.58
    cy0 = 0.5 * (ymin + ymax)
    mid_pts = []
    for _ in range(2):
        mid_pts = []
        for th in np.linspace(0, 2 * np.pi, 120, endpoint=False):
            dx, dy = np.cos(th), np.sin(th)
            if abs(np.arctan2(dy, dx) - np.pi) < 0.42 or abs(np.arctan2(dy, dx) + np.pi) < 0.42:
                continue
            rs = np.arange(45, 220, 1.0)
            px = np.round(cx0 + rs * dx).astype(int)
            py = np.round(cy0 + rs * dy).astype(int)
            valid = (px >= 2) & (px < 638) & (py >= 2) & (py < 478)
            px, py, rs = px[valid], py[valid], rs[valid]
            hits = np.where(rim[py, px] > 0)[0]
            if len(hits) >= 4:
                k1 = 0
                while k1 + 1 < len(hits) and hits[k1 + 1] <= hits[k1] + 2:
                    k1 += 1
                r_in, r_out = rs[hits[0]], rs[hits[k1]]
                if 5 <= r_out - r_in <= 40:
                    mid_pts.append([cx0 + 0.5 * (r_in + r_out) * dx, cy0 + 0.5 * (r_in + r_out) * dy])
        if len(mid_pts) < 20:
            return None, rim
        cx0, cy0 = cv2.fitEllipse(np.array(mid_pts, dtype=np.float32))[0]
    pts = np.array(mid_pts, dtype=np.float64)
    for _ in range(3):
        if len(pts) < 20:
            return None, rim
        (cx, cy), (w, h), ang = cv2.fitEllipse(pts.astype(np.float32))
        a, b_ax = max(w / 2.0, 1.0), max(h / 2.0, 1.0)
        rad = np.radians(ang)
        c, s = np.cos(rad), np.sin(rad)
        dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
        u, v = dx * c + dy * s, -dx * s + dy * c
        err = np.abs(np.sqrt((u / a) ** 2 + (v / b_ax) ** 2) - 1.0) * 0.5 * (a + b_ax)
        keep = err < max(2.5, np.percentile(err, 80) * 1.5)
        if keep.sum() < 20:
            break
        pts = pts[keep]
    return pts[np.linspace(0, len(pts) - 1, 32).round().astype(int)], rim


def fit_initial_racket_pose(first_bgr, mask_ball, z_racket):
    pts, rim = extract_racket_pts(first_bgr, mask_ball, min_br=20)
    if pts is None:
        pts, rim = extract_racket_pts(first_bgr, mask_ball, min_br=13)
    if pts is None:
        return np.array([0.59, 0.13, z_racket]), 0.0
    ell = cv2.fitEllipse(pts.astype(np.float32))
    c0 = backproject_to_z(ell[0][0], ell[0][1], z_racket)
    ys, xs = np.where(rim > 0)
    left_m = xs < (ell[0][0] - ell[1][1] * 0.45)
    yaw0 = 0.0
    if left_m.sum() > 30:
        p_h = backproject_to_z(xs[left_m].mean(), ys[left_m].mean(), z_racket)
        v_h = p_h[:2] - c0[:2]
        yaw0 = float(np.arctan2(-v_h[0], v_h[1]))
    q = np.column_stack([pts, np.ones(len(pts))])

    def res(p):
        x, y, yaw = p
        cyw, syw = np.cos(yaw), np.sin(yaw)
        Rw = np.array([[cyw, -syw, 0.0], [syw, cyw, 0.0], [0.0, 0.0, 1.0]])
        Cw = np.array([x, y, z_racket])
        Rc = R_WC @ Rw
        tc = R_WC @ (Cw - CAM_POS)
        H = K_CAM @ np.column_stack([Rc[:, 0], Rc[:, 1], tc])
        pl = (np.linalg.inv(H) @ q.T).T
        xy = pl[:, :2] / (pl[:, 2:3] + 1e-12)
        s = 1.0 / (np.sqrt((xy[:, 0] / RX_RIM) ** 2 + (xy[:, 1] / RY_RIM) ** 2) + 1e-12)
        qe = (H @ np.column_stack([xy * s[:, None], np.ones(len(pts))]).T).T
        uv = qe[:, :2] / (qe[:, 2:3] + 1e-12)
        return np.concatenate([(pts - uv).ravel(), [(yaw - yaw0) * 15.0]])

    lb = np.array([0.35, -0.20, -1.2])
    ub = np.array([0.85,  0.42,  1.2])
    x0 = np.clip([c0[0], c0[1], yaw0], lb + 1e-4, ub - 1e-4)
    sol = least_squares(res, x0, bounds=(lb, ub))
    return np.array([sol.x[0], sol.x[1], z_racket]), float(sol.x[2])


def fit_initial_ball_pos(mask_ball):
    ys, xs = np.where(mask_ball)
    if len(xs) < 10:
        return np.array([0.60, -0.08, Z_TAB + R_BALL])
    return backproject_to_z(float(xs.mean()), float(ys.mean()), Z_TAB + R_BALL)


# =============================================================================
# Procedural Visual Helpers (used only when --render is enabled; group=2)
# =============================================================================
def make_plaid_texture(size=512):
    img = np.zeros((size, size, 3), dtype=np.float32)
    img[:] = [128, 132, 131]
    coords = np.arange(size) % 128

    def stripe_profile(c):
        r = np.zeros_like(c, dtype=np.float32)
        g = np.zeros_like(c, dtype=np.float32)
        b = np.zeros_like(c, dtype=np.float32)
        m_blue = c < 42
        r[m_blue], g[m_blue], b[m_blue] = -32, -14, +14
        m_w = (c >= 42) & (c < 66)
        r[m_w], g[m_w], b[m_w] = +32, +32, +30
        m_b2 = (c >= 66) & (c < 102)
        r[m_b2], g[m_b2], b[m_b2] = -18, -6, +10
        m_y = (c >= 104) & (c < 112)
        r[m_y], g[m_y], b[m_y] = +28, +18, -38
        m_d = (c >= 112) & (c < 116)
        r[m_d], g[m_d], b[m_d] = -25, -20, -10
        return np.stack([r, g, b], axis=-1)

    sx = stripe_profile(coords)[None, :, :]
    sy = stripe_profile(coords)[:, None, :]
    img = np.clip(img + 0.65 * sx + 0.65 * sy, 30, 235)
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing='ij')
    weave = ((xx + yy) % 2) * 3.0 - 1.5
    return np.clip(img + weave[:, :, None], 0, 255).astype(np.uint8)


def make_mesh_texture(size=256):
    img = np.full((size, size, 3), 232, dtype=np.uint8)
    step = 10
    for i in range(0, size, step):
        img[i:i + 6, :, :] = 175
        img[:, i:i + 6, :] = 175
    for i in range(0, size, step):
        img[i + 6:i + step, :, :] = 242
        img[:, i + 6:i + step, :] = 242
    return img


def solve_2link_elbow(p_shoulder, p_wrist, L_upper=0.28, L_fore=0.26, side='left'):
    v = p_wrist - p_shoulder
    d = float(np.linalg.norm(v))
    d_c = float(np.clip(d, 0.05, L_upper + L_fore - 0.005))
    u = v / (d + 1e-9)
    a = (L_upper ** 2 + d_c ** 2 - L_fore ** 2) / (2.0 * d_c)
    h = np.sqrt(max(L_upper ** 2 - a ** 2, 0.0))
    hint = np.array([-0.15, 0.88 if side == 'left' else -0.88, -0.50])
    perp = hint - np.dot(hint, u) * u
    perp /= (np.linalg.norm(perp) + 1e-9)
    return p_shoulder + a * u + h * perp


def seg_pose(p0, p1):
    v = p1 - p0
    L = float(np.linalg.norm(v))
    if L < 1e-6:
        return 0.5 * (p0 + p1), np.array([1.0, 0.0, 0.0, 0.0])
    z = v / L
    ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(ref, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    q = Rotation.from_matrix(np.column_stack([x, y, z])).as_quat()
    return 0.5 * (p0 + p1), np.array([q[3], q[0], q[1], q[2]])


def novel_cam_quat(cam_pos, target, up=np.array([0.0, 0.0, 1.0])):
    fwd = target - cam_pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, fwd)
    q = Rotation.from_matrix(np.column_stack([right, true_up, -fwd])).as_quat()
    return f'{q[3]:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f}'


def decorative_props_xml():
    return f'''
    <body name="decor_props" pos="0 0 {Z_TAB:.5f}">
      <geom group="2" type="cylinder" pos="0.754 0.227 0.022" size="0.022 0.022" rgba="0.72 0.48 0.24 1" contype="0" conaffinity="0"/>
      <geom group="2" type="sphere"   pos="0.754 0.227 0.044" size="0.020" rgba="0.95 0.80 0.20 1" contype="0" conaffinity="0"/>
      <geom group="2" type="box"      pos="0.760 0.162 0.016" size="0.024 0.013 0.016" euler="0 0 0.55" rgba="0.76 0.18 0.16 1" contype="0" conaffinity="0"/>
      <geom group="2" type="cylinder" pos="0.727 0.088 0.008" size="0.015 0.008" rgba="0.80 0.58 0.34 1" contype="0" conaffinity="0"/>
      <geom group="2" type="cylinder" pos="0.755 0.035 0.018" size="0.017 0.018" rgba="0.30 0.62 0.34 1" contype="0" conaffinity="0"/>
      <geom group="2" type="box"      pos="0.742 -0.014 0.010" size="0.018 0.018 0.010" euler="0 0 0.4" rgba="0.16 0.48 0.72 1" contype="0" conaffinity="0"/>
      <geom group="2" type="cylinder" pos="0.759 -0.088 0.022" size="0.022 0.022" rgba="0.70 0.44 0.22 1" contype="0" conaffinity="0"/>
      <geom group="2" type="sphere"   pos="0.759 -0.088 0.044" size="0.020" rgba="0.72 0.14 0.16 1" contype="0" conaffinity="0"/>
      <geom group="2" type="box"      pos="0.449 0.221 0.010" size="0.020 0.020 0.010" euler="0 0 0.2" rgba="0.88 0.72 0.14 1" contype="0" conaffinity="0"/>
      <geom group="2" type="box"      pos="0.415 0.171 0.010" size="0.020 0.018 0.010" euler="0 0 -0.2" rgba="0.76 0.16 0.16 1" contype="0" conaffinity="0"/>
      <geom group="2" type="cylinder" pos="0.415 0.133 0.008" size="0.018 0.008" rgba="0.38 0.26 0.18 1" contype="0" conaffinity="0"/>
      <geom group="2" type="cylinder" pos="0.415 0.104 0.008" size="0.018 0.008" rgba="0.62 0.76 0.34 1" contype="0" conaffinity="0"/>
      <geom group="2" type="box"      pos="0.428 -0.047 0.010" size="0.022 0.020 0.010" euler="0 0 0.5" rgba="0.22 0.56 0.28 1" contype="0" conaffinity="0"/>
      <geom group="2" type="cylinder" pos="0.462 -0.089 0.016" size="0.017 0.016" rgba="0.78 0.16 0.18 1" contype="0" conaffinity="0"/>
    </body>'''


def mmk2_body_xml():
    return '''
    <body name="mmk2_torso" pos="0.22 0.0 1.05">
      <geom group="2" type="capsule" fromto="0 0 -0.25 0 0 0.24" size="0.115" rgba="0.91 0.92 0.94 1" contype="0" conaffinity="0"/>
      <geom group="2" type="box" pos="0.06 0 0.14" size="0.06 0.15 0.12" rgba="0.18 0.19 0.22 1" contype="0" conaffinity="0"/>
      <geom group="2" type="capsule" fromto="0.05 -0.32 0.25 0.05 0.32 0.25" size="0.052" rgba="0.88 0.89 0.91 1" contype="0" conaffinity="0"/>
      <geom group="2" type="sphere" pos="0.041  0.325 0.262" size="0.058" rgba="0.20 0.21 0.24 1" contype="0" conaffinity="0"/>
      <geom group="2" type="sphere" pos="0.093 -0.356 0.256" size="0.058" rgba="0.20 0.21 0.24 1" contype="0" conaffinity="0"/>
      <geom group="2" type="cylinder" pos="0.03 0 0.31" size="0.042 0.045" rgba="0.22 0.23 0.26 1" contype="0" conaffinity="0"/>
      <geom group="2" type="box" pos="0.08 0 0.39" size="0.085 0.095 0.072" rgba="0.93 0.94 0.96 1" contype="0" conaffinity="0"/>
      <geom group="2" type="box" pos="0.162 0 0.385" size="0.012 0.078 0.038" rgba="0.08 0.09 0.12 1" contype="0" conaffinity="0"/>
      <geom group="2" type="sphere" pos="0.172 0.028 0.385" size="0.012" rgba="0.12 0.55 0.95 1" contype="0" conaffinity="0"/>
      <geom group="2" type="sphere" pos="0.172 -0.028 0.385" size="0.012" rgba="0.12 0.55 0.95 1" contype="0" conaffinity="0"/>
    </body>
    <body name="vis_L_upper" mocap="true" pos="0.3 0.3 1.2">
      <geom group="2" type="capsule" fromto="0 0 -0.14 0 0 0.14" size="0.035" rgba="0.90 0.91 0.93 1" contype="0" conaffinity="0"/>
      <geom group="2" type="sphere" pos="0 0 0.14" size="0.041" rgba="0.20 0.21 0.24 1" contype="0" conaffinity="0"/>
    </body>
    <body name="vis_L_fore" mocap="true" pos="0.4 0.3 1.15">
      <geom group="2" type="capsule" fromto="0 0 -0.125 0 0 0.115" size="0.027" rgba="0.22 0.23 0.26 1" contype="0" conaffinity="0"/>
      <geom group="2" type="cylinder" pos="0 0 0.115" size="0.029 0.018" rgba="0.88 0.89 0.91 1" contype="0" conaffinity="0"/>
    </body>
    <body name="vis_R_upper" mocap="true" pos="0.3 -0.3 1.2">
      <geom group="2" type="capsule" fromto="0 0 -0.14 0 0 0.14" size="0.035" rgba="0.90 0.91 0.93 1" contype="0" conaffinity="0"/>
      <geom group="2" type="sphere" pos="0 0 0.14" size="0.041" rgba="0.20 0.21 0.24 1" contype="0" conaffinity="0"/>
    </body>
    <body name="vis_R_fore" mocap="true" pos="0.4 -0.3 1.15">
      <geom group="2" type="capsule" fromto="0 0 -0.125 0 0 0.115" size="0.027" rgba="0.22 0.23 0.26 1" contype="0" conaffinity="0"/>
      <geom group="2" type="cylinder" pos="0 0 0.115" size="0.029 0.018" rgba="0.88 0.89 0.91 1" contype="0" conaffinity="0"/>
    </body>'''


# =============================================================================
# Unified MuJoCo Scene Builder
# =============================================================================
def build_scene_xml(xL, xR, xM, with_visuals=False):
    g_dx, g_dy, g_dz, L_rx, L_ry, L_rz, a0_L, da_L, L1, L2, z_k, a0_Lt, z_th_L, h_fric = xL
    x_kn, y_c, z_kn, a0_f, L1_f, L2_f, d_hook, z_th_R, a0_th, L_th, R_kp, R_ry = xR
    h_lip, mesh_slide, mesh_roll, ball_dr, mesh_dr, h_dish, racket_mass, r_tube, racket_com_y, rim_dr = xM

    ball_mass = 0.015
    ball_fric = f'{max(0.10, mesh_slide):.4f} 0.004 {max(1e-5, mesh_roll):.5f}'
    mesh_fric = f'{max(0.05, mesh_slide):.4f} 0.004 {max(1e-5, mesh_roll):.5f}'
    hand_fric_L = f'{h_fric:.3f} 0.04 0.010'
    handle_fric = f'{h_fric:.3f} 0.04 0.010'
    hand_fric_R = '2.5 0.06 0.015'
    ball_solref = f'0.015 {np.clip(ball_dr, 0.2, 1.5):.3f}'
    mesh_solref = f'0.015 {np.clip(mesh_dr, 0.2, 1.5):.3f}'
    rim_solref = f'0.015 {np.clip(rim_dr, 0.2, 1.5):.3f}'
    hand_solref = '0.012 0.90'
    L_kp = 24.0
    L_force = 18.0
    R_force = R_kp * 0.6

    N_rim = 32
    rim_geoms = []
    ths = np.linspace(0, 2 * np.pi, N_rim + 1)
    for i in range(N_rim):
        x1, y1 = RX_RIM * np.cos(ths[i]), RY_RIM * np.sin(ths[i])
        x2, y2 = RX_RIM * np.cos(ths[i + 1]), RY_RIM * np.sin(ths[i + 1])
        rim_geoms.append(
            f'<geom name="rim_{i}" type="capsule" fromto="{x1:.5f} {y1:.5f} 0 {x2:.5f} {y2:.5f} 0" '
            f'size="{r_tube:.5f}" rgba="0.46 0.68 0.84 1" friction="1.1 0.008 0.002" solref="{rim_solref}" condim="4"/>'
        )

    mesh_half_z = 0.0025
    mesh_z = r_tube - h_lip - mesh_half_z
    rx_in = RX_RIM - r_tube * 0.35
    ry_in = RY_RIM - r_tube * 0.35
    mesh_grp = 'group="3" ' if with_visuals else ''
    mesh_geoms = []
    if abs(h_dish) < 1e-4:
        for idx_s, frac in enumerate(np.linspace(-0.85, 0.85, 7)):
            yc = frac * ry_in
            hx = rx_in * np.sqrt(max(1.0 - frac ** 2, 0.05))
            hy = ry_in / 6.5
            mesh_geoms.append(
                f'<geom {mesh_grp}name="mesh_{idx_s}" type="box" pos="0 {yc:.5f} {mesh_z:.5f}" '
                f'size="{hx:.5f} {hy:.5f} {mesh_half_z:.5f}" rgba="0.92 0.93 0.95 0.65" '
                f'friction="{mesh_fric}" solref="{mesh_solref}" condim="4"/>'
            )
    else:
        mesh_geoms.append(
            f'<geom {mesh_grp}name="mesh_ctr" type="cylinder" pos="0 0 {mesh_z - h_dish:.5f}" '
            f'size="0.032 {mesh_half_z:.5f}" rgba="0.92 0.93 0.95 0.65" '
            f'friction="{mesh_fric}" solref="{mesh_solref}" condim="4"/>'
        )
        n_w = 12
        for wi in range(n_w):
            th = 2 * np.pi * wi / n_w
            r_mid = 0.55 * (rx_in * np.cos(th) ** 2 + ry_in * np.sin(th) ** 2)
            slope = np.arctan2(h_dish, 0.065)
            ax = np.array([-np.sin(th), np.cos(th), 0.0])
            q_w = Rotation.from_rotvec(-slope * ax).as_quat()
            q_w_mj = f'{q_w[3]:.6f} {q_w[0]:.6f} {q_w[1]:.6f} {q_w[2]:.6f}'
            wx, wy = r_mid * np.cos(th), r_mid * np.sin(th)
            wz = mesh_z - 0.5 * h_dish
            mesh_geoms.append(
                f'<geom {mesh_grp}name="mesh_w{wi}" type="box" pos="{wx:.5f} {wy:.5f} {wz:.5f}" quat="{q_w_mj}" '
                f'size="0.038 0.038 {mesh_half_z:.5f}" rgba="0.92 0.93 0.95 0.65" '
                f'friction="{mesh_fric}" solref="{mesh_solref}" condim="4"/>'
            )
    if with_visuals:
        mesh_geoms.append(
            f'<geom group="2" name="mesh_vis" type="ellipsoid" pos="0 0 {mesh_z:.5f}" '
            f'size="{RX_RIM - 0.006:.5f} {RY_RIM - 0.006:.5f} 0.0012" material="mesh_mat" mass="0" contype="0" conaffinity="0"/>'
        )

    y_t = RY_RIM + 0.038
    y_h = RY_RIM + 0.215
    throat_geoms = [
        f'<geom name="throat_1" type="capsule" fromto="0.034 {RY_RIM * 0.92:.5f} 0 0.008 {y_t:.5f} 0" size="0.0085" rgba="0.46 0.68 0.84 1" friction="{handle_fric}" condim="4"/>',
        f'<geom name="throat_2" type="capsule" fromto="-0.034 {RY_RIM * 0.92:.5f} 0 -0.008 {y_t:.5f} 0" size="0.0085" rgba="0.46 0.68 0.84 1" friction="{handle_fric}" condim="4"/>',
        f'<geom name="handle_box" type="box" pos="0 {0.5 * (y_t + y_h):.5f} 0.0005" size="0.0105 {0.5 * (y_h - y_t):.5f} 0.0072" rgba="0.14 0.46 0.76 1" friction="{handle_fric}" solref="{hand_solref}" condim="4"/>',
        f'<geom name="handle_el" type="capsule" fromto="-0.009 {y_t:.5f} 0.001 -0.009 {y_h:.5f} 0.001" size="0.0062" rgba="0.14 0.46 0.76 1" friction="{handle_fric}" solref="{hand_solref}" condim="4"/>',
        f'<geom name="handle_er" type="capsule" fromto="+0.009 {y_t:.5f} 0.001 +0.009 {y_h:.5f} 0.001" size="0.0062" rgba="0.14 0.46 0.76 1" friction="{handle_fric}" solref="{hand_solref}" condim="4"/>',
    ]

    # Left Hand
    R_gL = R_GRIP_L @ Rotation.from_euler('xyz', [L_rx, L_ry, L_rz]).as_matrix()
    q_gL = Rotation.from_matrix(R_gL).as_quat()
    q_gL_mj = f'{q_gL[3]:.6f} {q_gL[0]:.6f} {q_gL[1]:.6f} {q_gL[2]:.6f}'
    p_mL = P_GRIP_L_MID + R_GRIP_L @ np.array([g_dx, g_dy, g_dz])
    L_f_xml, L_a_xml = [], []
    len_scales = [1.02, 1.04, 1.00, 0.90]
    for fi, (yp, ls, (i1, i2)) in enumerate(zip([-0.030, -0.010, +0.010, +0.030], len_scales, [(4, 5), (6, 7), (8, 9), (10, 11)])):
        a_f = a0_L - fi * da_L
        u0_L = np.array([np.sin(a_f), 0.0, -np.cos(a_f)])
        p1_L = u0_L * (L1 * ls)
        p2_L = u0_L * (L2 * ls)
        L_f_xml.append(f'''
        <body name="L_f{fi}_p" pos="-0.008 {yp:.4f} {z_k:.4f}">
          <joint name="L_j{i1}" type="hinge" axis="0 -1 0" range="-0.5 2.5" damping="0.35"/>
          <inertial pos="{p1_L[0] / 2:.4f} 0 {p1_L[2] / 2:.4f}" mass="0.02" diaginertia="1e-5 1e-5 1e-5"/>
          <geom type="capsule" fromto="0 0 0 {p1_L[0]:.4f} 0 {p1_L[2]:.4f}" size="0.0065" rgba="0.18 0.19 0.21 1" friction="{hand_fric_L}" solref="{hand_solref}" condim="4"/>
          <body name="L_f{fi}_d" pos="{p1_L[0]:.4f} 0 {p1_L[2]:.4f}">
            <joint name="L_j{i2}" type="hinge" axis="0 -1 0" range="-0.5 2.8" damping="0.35"/>
            <inertial pos="{p2_L[0] / 2:.4f} 0 {p2_L[2] / 2:.4f}" mass="0.015" diaginertia="1e-5 1e-5 1e-5"/>
            <geom type="capsule" fromto="0 0 0 {p2_L[0]:.4f} 0 {p2_L[2]:.4f}" size="0.0062" rgba="0.92 0.93 0.94 1" friction="{hand_fric_L}" solref="{hand_solref}" condim="4"/>
          </body>
        </body>''')
        L_a_xml.append(f'<position joint="L_j{i1}" kp="{L_kp}" forcerange="-{L_force} {L_force}"/>')
        L_a_xml.append(f'<position joint="L_j{i2}" kp="{L_kp}" forcerange="-{L_force} {L_force}"/>')

    pt_L = np.array([0.030 * np.sin(a0_Lt), 0.0, 0.030 * np.cos(a0_Lt)])
    L_th_xml = f'''
        <body name="L_th" pos="-0.014 -0.010 {z_th_L:.4f}">
          <joint name="L_j0" type="hinge" axis="0 1 0" range="-0.5 2.5" damping="0.35"/>
          <inertial pos="{pt_L[0] / 2:.4f} 0 {pt_L[2] / 2:.4f}" mass="0.025" diaginertia="1e-5 1e-5 1e-5"/>
          <geom type="capsule" fromto="0 0 0 {pt_L[0]:.4f} 0 {pt_L[2]:.4f}" size="0.0075" rgba="0.92 0.93 0.94 1" friction="{hand_fric_L}" solref="{hand_solref}" condim="4"/>
          <geom type="capsule" fromto="{pt_L[0]:.4f} -0.016 {pt_L[2]:.4f} {pt_L[0]:.4f} 0.016 {pt_L[2]:.4f}" size="0.007" rgba="0.22 0.24 0.26 1" friction="{hand_fric_L}" solref="{hand_solref}" condim="4"/>
        </body>'''
    L_a_xml.append(f'<position joint="L_j0" kp="{L_kp}" forcerange="-{L_force} {L_force}"/>')

    # Right Hand
    u1 = np.array([np.sin(a0_f), 0.0, np.cos(a0_f)])
    u2 = np.array([np.sin(a0_f + d_hook), 0.0, np.cos(a0_f + d_hook)])
    p1 = u1 * L1_f
    p2 = u2 * L2_f
    R_f_xml, R_a_xml = [], []
    for fi, (dy, zo, (i1, i2)) in enumerate(zip([-0.022, -0.006, +0.010, +0.026], [-0.002, 0.0, -0.002, -0.005], [(4, 5), (6, 7), (8, 9), (10, 11)])):
        R_f_xml.append(f'''
        <body name="R_f{fi}_p" pos="{x_kn:.4f} {y_c + dy:.4f} {z_kn + zo:.4f}">
          <joint name="R_j{i1}" type="hinge" axis="0 1 0" range="-0.5 2.0" damping="0.25"/>
          <inertial pos="{p1[0] / 2:.4f} 0 {p1[2] / 2:.4f}" mass="0.02" diaginertia="1e-5 1e-5 1e-5"/>
          <geom type="capsule" fromto="0 0 0 {p1[0]:.4f} 0 {p1[2]:.4f}" size="0.0075" rgba="0.18 0.19 0.21 1" friction="{hand_fric_R}" solref="{hand_solref}" condim="4"/>
          <body name="R_f{fi}_d" pos="{p1[0]:.4f} 0 {p1[2]:.4f}">
            <joint name="R_j{i2}" type="hinge" axis="0 1 0" range="-0.5 2.0" damping="0.25"/>
            <inertial pos="{p2[0] / 2:.4f} 0 {p2[2] / 2:.4f}" mass="0.015" diaginertia="1e-5 1e-5 1e-5"/>
            <geom type="capsule" fromto="0 0 0 {p2[0]:.4f} 0 {p2[2]:.4f}" size="0.009" rgba="0.92 0.93 0.94 1" friction="{hand_fric_R}" solref="{hand_solref}" condim="4"/>
          </body>
        </body>''')
        R_a_xml.append(f'<position joint="R_j{i1}" kp="{R_kp:.2f}" forcerange="-{R_force:.2f} {R_force:.2f}"/>')
        R_a_xml.append(f'<position joint="R_j{i2}" kp="{R_kp:.2f}" forcerange="-{R_force:.2f} {R_force:.2f}"/>')

    pt = np.array([L_th * np.sin(a0_th), 0.0, -L_th * np.cos(a0_th)])
    R_th_xml = f'''
        <body name="R_th" pos="{x_kn:.4f} {y_c - 0.006:.4f} {z_th_R:.4f}">
          <joint name="R_j0" type="hinge" axis="0 -1 0" range="-0.5 2.2" damping="0.25"/>
          <inertial pos="{pt[0] / 2:.4f} 0 {pt[2] / 2:.4f}" mass="0.025" diaginertia="1e-5 1e-5 1e-5"/>
          <geom type="capsule" fromto="0 0 0 {pt[0]:.4f} 0 {pt[2]:.4f}" size="0.010" rgba="0.92 0.93 0.94 1" friction="{hand_fric_R}" solref="{hand_solref}" condim="4"/>
          <geom type="capsule" fromto="{pt[0]:.4f} -0.014 {pt[2]:.4f} {pt[0]:.4f} 0.014 {pt[2]:.4f}" size="0.0095" rgba="0.22 0.24 0.26 1" friction="{hand_fric_R}" solref="{hand_solref}" condim="4"/>
        </body>'''
    R_a_xml.append(f'<position joint="R_j0" kp="{R_kp:.2f}" forcerange="-{R_force:.2f} {R_force:.2f}"/>')

    q_ry = Rotation.from_euler('y', R_ry).as_quat()
    q_ry_mj = f'{q_ry[3]:.6f} {q_ry[0]:.6f} {q_ry[1]:.6f} {q_ry[2]:.6f}'
    R_mj_cam = R_WC.T @ np.diag([1.0, -1.0, -1.0])
    quat_cam = Rotation.from_matrix(R_mj_cam).as_quat()
    quat_cam_mj = f'{quat_cam[3]:.6f} {quat_cam[0]:.6f} {quat_cam[1]:.6f} {quat_cam[2]:.6f}'
    fovy_deg = float(np.degrees(2.0 * np.arctan(480.0 / (2.0 * FX))) * 1.18)

    nov_pos = np.array([1.22, -0.66, 1.50])
    nov_tgt = np.array([0.48, 0.02, 1.07])
    nov_q = novel_cam_quat(nov_pos, nov_tgt)

    assets_xml = ''
    extra_world = ''
    table_mat = 'rgba="0.65 0.72 0.76 1"'
    led_L = ''
    led_R = ''
    wrist_L = ''
    wrist_R = ''
    if with_visuals:
        assets_xml = '''
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.24 0.26 0.30" rgb2="0.12 0.13 0.16" width="64" height="64"/>
    <texture name="plaid_tex" type="2d" builtin="flat" width="512" height="512" rgb1="0.6 0.65 0.7"/>
    <material name="plaid_mat" texture="plaid_tex" texrepeat="4.5 4.9" reflectance="0.0" specular="0.03" shininess="0.1"/>
    <texture name="mesh_tex" type="2d" builtin="flat" width="256" height="256" rgb1="0.9 0.9 0.9"/>
    <material name="mesh_mat" texture="mesh_tex" texrepeat="3.5 3.5" rgba="0.95 0.96 0.97 0.78" specular="0.08"/>
  </asset>'''
        extra_world = decorative_props_xml() + mmk2_body_xml()
        table_mat = 'material="plaid_mat"'
        led_L = '<geom group="2" type="sphere" pos="-0.024 0.0 0.0" size="0.004" rgba="0.15 0.95 0.35 1" mass="0" contype="0" conaffinity="0"/>'
        led_R = f'<geom group="2" type="sphere" pos="{x_kn - 0.018:.4f} {y_c:.4f} {0.5 * (z_kn + z_th_R) + 0.025:.4f}" size="0.004" rgba="0.15 0.95 0.35 1" mass="0" contype="0" conaffinity="0"/>'
        wrist_L = f'<geom group="2" type="capsule" fromto="0 0 0 {p_mL[0]:.4f} {p_mL[1]:.4f} {p_mL[2]:.4f}" size="0.022" rgba="0.22 0.23 0.26 1" mass="0" contype="0" conaffinity="0"/>'
        wrist_R = f'<geom group="2" type="capsule" fromto="0 0 0 {x_kn - 0.022:.4f} {y_c:.4f} {0.5 * (z_kn + z_th_R):.4f}" size="0.022" rgba="0.22 0.23 0.26 1" mass="0" contype="0" conaffinity="0"/>'

    xml = f'''<mujoco model="airbot_racket_ball">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="10" iterations="60"/>
  <visual><global offwidth="800" offheight="600"/></visual>
  {assets_xml}
  <worldbody>
    <light pos="0.58 0.02 2.55" dir="0 0 -1" diffuse="0.48 0.48 0.47" ambient="0.34 0.34 0.34" specular="0.06 0.06 0.06"/>
    <light pos="1.15 -0.75 1.85" dir="-0.5 0.5 -0.7" diffuse="0.18 0.18 0.17" specular="0.03 0.03 0.03" castshadow="false"/>
    <light pos="0.30 0.50 2.00" dir="0.2 -0.3 -0.9" diffuse="0.12 0.12 0.12" specular="0.02 0.02 0.02" castshadow="false"/>
    <camera name="main_cam" pos="{CAM_POS[0]:.5f} {CAM_POS[1]:.5f} {CAM_POS[2]:.5f}" quat="{quat_cam_mj}" fovy="{fovy_deg:.4f}"/>
    <camera name="novel_cam" pos="{nov_pos[0]:.3f} {nov_pos[1]:.3f} {nov_pos[2]:.3f}" quat="{nov_q}" fovy="48"/>
    <geom name="table" type="box" pos="0.60 0.0 {Z_TAB - 0.025:.5f}" size="0.60 0.65 0.025" {table_mat} friction="0.50 0.003 0.0005" solref="0.020 0.90" condim="4"/>
    {extra_world}
    <body name="ball" pos="0.60 -0.08 {Z_TAB + R_BALL:.5f}">
      <freejoint name="bj"/>
      <inertial pos="0 0 0" mass="{ball_mass}" diaginertia="{0.4 * ball_mass * R_BALL ** 2:.8f} {0.4 * ball_mass * R_BALL ** 2:.8f} {0.4 * ball_mass * R_BALL ** 2:.8f}"/>
      <geom name="ball_geom" type="sphere" size="{R_BALL:.5f}" rgba="0.93 0.81 0.14 1" friction="{ball_fric}" solref="{ball_solref}" condim="4"/>
    </body>
    <body name="racket" pos="0.59 0.13 {Z_TAB + r_tube:.5f}">
      <freejoint name="rj"/>
      <inertial pos="0 {racket_com_y:.4f} 0" mass="{racket_mass}" diaginertia="0.00035 0.00022 0.00055"/>
      {"".join(rim_geoms)}{"".join(mesh_geoms)}{"".join(throat_geoms)}
    </body>
    <body name="L_target" mocap="true" pos="0.60 0.35 1.13"><geom type="sphere" size="0.001" contype="0" conaffinity="0" rgba="0 0 0 0"/></body>
    <body name="L_hand" pos="0.60 0.35 1.13">
      <freejoint name="Lf"/>
      <inertial pos="0.05 -0.06 -0.02" mass="0.8" diaginertia="0.003 0.003 0.003"/>
      {wrist_L}
      <body name="L_grip" pos="{p_mL[0]:.5f} {p_mL[1]:.5f} {p_mL[2]:.5f}" quat="{q_gL_mj}">
        <geom name="L_palm" type="box" pos="-0.015 0.0 0.0" size="0.008 0.042 0.024" rgba="0.93 0.94 0.95 1" friction="{hand_fric_L}" solref="{hand_solref}" condim="4"/>
        {led_L}{"".join(L_f_xml)}{L_th_xml}
      </body>
    </body>
    <body name="R_target" mocap="true" pos="0.62 -0.23 1.13"><geom type="sphere" size="0.001" contype="0" conaffinity="0" rgba="0 0 0 0"/></body>
    <body name="R_hand" pos="0.62 -0.23 1.13">
      <freejoint name="Rf"/>
      <inertial pos="0.08 0.0 -0.02" mass="0.8" diaginertia="0.003 0.003 0.003"/>
      <body name="R_mount" pos="0 0 0" quat="{q_ry_mj}">
        {wrist_R}
        <geom name="R_palm" type="box" pos="{x_kn - 0.018:.4f} {y_c:.4f} {0.5 * (z_kn + z_th_R):.4f}" size="0.014 0.032 0.024" rgba="0.93 0.94 0.95 1" friction="{hand_fric_R}" solref="{hand_solref}" condim="4"/>
        {led_R}{"".join(R_f_xml)}{R_th_xml}
      </body>
    </body>
  </worldbody>
  <equality>
    <weld body1="L_target" body2="L_hand" solref="0.004 1" solimp="0.95 0.99 0.001"/>
    <weld body1="R_target" body2="R_hand" solref="0.004 1" solimp="0.95 0.99 0.001"/>
  </equality>
  <actuator>{"".join(L_a_xml)}{"".join(R_a_xml)}</actuator>
</mujoco>'''
    return xml, fovy_deg


def make_renderer(model, height, width):
    try:
        return mujoco.Renderer(model, height=height, width=width)
    except Exception:
        os.environ['MUJOCO_GL'] = 'osmesa'
        return mujoco.Renderer(model, height=height, width=width)


def update_visual_arms(model, data, pL, pR):
    eL = solve_2link_elbow(SH_L, pL, 0.28, 0.26, 'left')
    eR = solve_2link_elbow(SH_R, pR, 0.28, 0.26, 'right')
    for bname, a, b in [('vis_L_upper', SH_L, eL), ('vis_L_fore', eL, pL),
                        ('vis_R_upper', SH_R, eR), ('vis_R_fore', eR, pR)]:
        mid_id = model.body(bname).mocapid[0]
        if mid_id >= 0:
            pos, quat = seg_pose(a, b)
            data.mocap_pos[mid_id] = pos
            data.mocap_quat[mid_id] = quat


def run_simulation(in_dir, out_dir, render=False):
    os.makedirs(out_dir, exist_ok=True)
    first_bgr = cv2.imread(os.path.join(in_dir, 'first.png'))
    if first_bgr is None:
        raise FileNotFoundError(f'Missing {os.path.join(in_dir, "first.png")}')
    mask_ball_img = cv2.imread(os.path.join(in_dir, 'mask_ball.png'), cv2.IMREAD_GRAYSCALE)
    if mask_ball_img is None:
        raise FileNotFoundError(f'Missing {os.path.join(in_dir, "mask_ball.png")}')
    mask_ball0 = mask_ball_img > 127
    rob = np.load(os.path.join(in_dir, 'robot.npz'))

    t_arr = np.asarray(rob['t'], dtype=np.float64)
    N = len(t_arr)
    # Guard against duplicate/non-monotonic timestamps
    for k in range(1, N):
        if t_arr[k] <= t_arr[k - 1]:
            t_arr[k] = t_arr[k - 1] + 1e-4

    r_tube = float(X_M[7])
    bp0 = fit_initial_ball_pos(mask_ball0)
    rp0, ry0 = fit_initial_racket_pose(first_bgr, mask_ball0, Z_TAB + r_tube)

    xml, fovy_deg = build_scene_xml(X_L, X_R, X_M, with_visuals=render)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    if render:
        for tname, rgb in [('plaid_tex', make_plaid_texture(512)), ('mesh_tex', make_mesh_texture(256))]:
            tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, tname)
            adr = model.tex_adr[tid]
            model.tex_data[adr:adr + rgb.size] = rgb.ravel()

    # Build trajectory interpolators for robot bodies only
    if N >= 2:
        hL_int = PchipInterpolator(t_arr, rob['hand_left'])
        hR_int = PchipInterpolator(t_arr, rob['hand_right'])
        fL_int = PchipInterpolator(t_arr, rob['fingers_left'])
        fR_int = PchipInterpolator(t_arr, rob['fingers_right'])
        slerp_L = Slerp(t_arr, Rotation.from_euler('xyz', rob['hand_rot_left']))
        slerp_R = Slerp(t_arr, Rotation.from_euler('xyz', rob['hand_rot_right']))
    else:
        qL0 = Rotation.from_euler('xyz', rob['hand_rot_left'][0])
        qR0 = Rotation.from_euler('xyz', rob['hand_rot_right'][0])

    id_L_mocap = model.body('L_target').mocapid[0]
    id_R_mocap = model.body('R_target').mocapid[0]
    jL_adr = model.joint('Lf').qposadr[0]
    jR_adr = model.joint('Rf').qposadr[0]
    jb_adr = model.joint('bj').qposadr[0]
    jr_adr = model.joint('rj').qposadr[0]
    L_j_adrs = [model.joint(jn).qposadr[0] for jn in ['L_j4', 'L_j5', 'L_j6', 'L_j7', 'L_j8', 'L_j9', 'L_j10', 'L_j11', 'L_j0']]
    R_j_adrs = [model.joint(jn).qposadr[0] for jn in ['R_j4', 'R_j5', 'R_j6', 'R_j7', 'R_j8', 'R_j9', 'R_j10', 'R_j11', 'R_j0']]

    def set_robot_t(tv, init=False):
        if N >= 2:
            tc = float(np.clip(tv, t_arr[0], t_arr[-1]))
            pL = hL_int(tc)
            qL_xyzw = slerp_L(tc).as_quat()
            pR = hR_int(tc)
            qR_xyzw = slerp_R(tc).as_quat()
            fL = fL_int(tc)
            fR = fR_int(tc)
        else:
            pL = rob['hand_left'][0]
            qL_xyzw = qL0.as_quat()
            pR = rob['hand_right'][0]
            qR_xyzw = qR0.as_quat()
            fL = rob['fingers_left'][0]
            fR = rob['fingers_right'][0]

        qL = np.array([qL_xyzw[3], qL_xyzw[0], qL_xyzw[1], qL_xyzw[2]])
        qR = np.array([qR_xyzw[3], qR_xyzw[0], qR_xyzw[1], qR_xyzw[2]])
        if init:
            mujoco.mj_resetData(model, data)
        data.mocap_pos[id_L_mocap] = pL
        data.mocap_quat[id_L_mocap] = qL
        data.mocap_pos[id_R_mocap] = pR
        data.mocap_quat[id_R_mocap] = qR
        Lc = np.array([fL[4], fL[5], fL[6], fL[7], fL[8], fL[9], fL[10], fL[11], fL[0]])
        Rc = np.array([fR[4], fR[5] * 0.3, fR[6], fR[7] * 0.3, fR[8], fR[9] * 0.2, fR[10], fR[11] * 0.2, fR[0]])
        data.ctrl[:9] = Lc
        data.ctrl[9:18] = Rc
        if init:
            data.qpos[jL_adr:jL_adr + 3] = pL
            data.qpos[jL_adr + 3:jL_adr + 7] = qL
            data.qpos[jR_adr:jR_adr + 3] = pR
            data.qpos[jR_adr + 3:jR_adr + 7] = qR
            for i, adr in enumerate(L_j_adrs):
                data.qpos[adr] = Lc[i]
            for i, adr in enumerate(R_j_adrs):
                data.qpos[adr] = Rc[i]
        return pL, pR

    # Initialize simulation state at frame 0
    pL0, pR0 = set_robot_t(t_arr[0], init=True)
    data.qpos[jb_adr:jb_adr + 3] = bp0
    data.qpos[jb_adr + 3:jb_adr + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[jr_adr:jr_adr + 3] = rp0
    data.qpos[jr_adr + 3:jr_adr + 7] = [np.cos(ry0 / 2.0), 0.0, 0.0, np.sin(ry0 / 2.0)]
    if render:
        update_visual_arms(model, data, pL0, pR0)
    mujoco.mj_forward(model, data)

    # Set up calibrated camera warp maps
    w_mj, h_mj = 768, 576
    fy_mj = h_mj / (2.0 * np.tan(np.radians(fovy_deg) / 2.0))
    uu, vv = np.meshgrid(np.arange(640, dtype=np.float32), np.arange(480, dtype=np.float32))
    mx = ((uu - CX) / FX * fy_mj + w_mj / 2.0).astype(np.float32)
    my = ((vv - CY) / FX * fy_mj + h_mj / 2.0).astype(np.float32)

    ball_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'ball_geom')
    seg_opt = mujoco.MjvOption()
    seg_opt.geomgroup[2] = 0  # Exclude visual-only decor/arms/mesh_vis from segmentation
    seg_opt.geomgroup[3] = 1  # Keep collision mesh wedges in segmentation
    rgb_opt = mujoco.MjvOption()
    rgb_opt.geomgroup[2] = 1  # Show visual decor/arms/seamless mesh_vis in RGB
    rgb_opt.geomgroup[3] = 0  # Hide overlapping collision mesh wedges in RGB

    ren_main = make_renderer(model, height=h_mj, width=w_mj)
    w_cam = None
    w_nov = None
    if render:
        import imageio.v2 as imageio
        w_cam = imageio.get_writer(
            os.path.join(out_dir, 'camera.mp4'), fps=10, codec='libx264',
            pixelformat='yuv420p', macro_block_size=1
        )
        w_nov = imageio.get_writer(
            os.path.join(out_dir, 'novel.mp4'), fps=10, codec='libx264',
            pixelformat='yuv420p', macro_block_size=1
        )

    dt_sim = model.opt.timestep
    masks = np.zeros((N, 480, 640), dtype=bool)
    try:
        for f in range(N):
            if f > 0:
                t0, t1 = t_arr[f - 1], t_arr[f]
                ns = max(1, int(round((t1 - t0) / dt_sim)))
                pL, pR = pL0, pR0
                for s in range(ns):
                    pL, pR = set_robot_t(t0 + (s + 1) * (t1 - t0) / ns, init=False)
                    mujoco.mj_step(model, data)
                if render:
                    update_visual_arms(model, data, pL, pR)
                mujoco.mj_kinematics(model, data)

            # 1. Render visible ball segmentation mask
            ren_main.enable_segmentation_rendering()
            ren_main.update_scene(data, camera='main_cam', scene_option=seg_opt)
            seg = ren_main.render()
            bm = ((seg[:, :, 0] == ball_gid) & (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))).astype(np.uint8) * 255
            masks[f] = cv2.remap(bm, mx, my, cv2.INTER_NEAREST) > 127

            # 2. Optionally render camera.mp4 and novel.mp4 (single GL context = 2x faster)
            if render:
                ren_main.disable_segmentation_rendering()
                ren_main.update_scene(data, camera='main_cam', scene_option=rgb_opt)
                rgb_cam = cv2.remap(ren_main.render(), mx, my, cv2.INTER_LINEAR)
                w_cam.append_data(rgb_cam)

                ren_main.update_scene(data, camera='novel_cam', scene_option=rgb_opt)
                rgb_nov = cv2.resize(ren_main.render(), (640, 480), interpolation=cv2.INTER_AREA)
                w_nov.append_data(rgb_nov)
    finally:
        ren_main.close()
        if w_cam is not None:
            w_cam.close()
        if w_nov is not None:
            w_nov.close()

    np.savez_compressed(os.path.join(out_dir, 'masks.npz'), ball=masks)


def main():
    parser = argparse.ArgumentParser(description='Pure-physics Airbot MMK2 racket-ball simulator')
    parser.add_argument('in_dir', help='Input directory containing first.png, mask_ball.png, robot.npz')
    parser.add_argument('out_dir', help='Output directory for masks.npz (and camera.mp4, novel.mp4 if --render)')
    parser.add_argument('--render', action='store_true', help='Also render camera.mp4 and novel.mp4')
    args = parser.parse_args()
    run_simulation(args.in_dir, args.out_dir, render=args.render)


if __name__ == '__main__':
    main()
