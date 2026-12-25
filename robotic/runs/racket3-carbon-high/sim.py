import os
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import cv2
import imageio_ffmpeg
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

# Calibrated camera intrinsics & extrinsics (640x480) in robot base frame (+z up)
W_IMG, H_IMG = 640, 480
F_CAM = 820.0
CX_CAM = 335.0
CY_CAM = 225.0
P_CAM = np.array([0.31547292, -0.00851135, 1.49156809], dtype=float)
R_WC = np.array([
    [ 0.05205862, -0.99708867, -0.05571438],
    [-0.84119172, -0.01371407, -0.54056305],
    [ 0.53822522,  0.07500744, -0.83945666],
], dtype=float)

# Calibrated workspace & object geometry constants
Z_TABLE = 0.97923118
R_BALL = 0.02188965
MU_ROLL = 0.0040
RIM_HALF_Z = 0.0140

JOINT_NAMES = [
    "th_j0", "th_j1", "th_j2",
    "idx_abd", "idx_mcp", "idx_pip",
    "mid_mcp", "mid_pip",
    "rng_mcp", "rng_pip",
    "pnk_mcp", "pnk_pip",
]


def pix_to_z(u, v, z_w):
    rc = np.array([(u - CX_CAM) / F_CAM, (v - CY_CAM) / F_CAM, 1.0], dtype=float)
    rw = R_WC.T @ rc
    return P_CAM + ((z_w - P_CAM[2]) / rw[2]) * rw


def detect_initial_poses(first_bgr, mask_ball_u8):
    # 1. Initial 3D ball position on table from first-frame ball mask
    ys, xs = np.where(mask_ball_u8 > 127)
    if len(xs) == 0:
        ys, xs = np.where(mask_ball_u8 > 0)
    if len(xs) == 0:
        hsv_b = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2HSV)
        ym = (hsv_b[:, :, 0] >= 18) & (hsv_b[:, :, 0] <= 36) & (hsv_b[:, :, 1] >= 90) & (hsv_b[:, :, 2] >= 90)
        ys, xs = np.where(ym)
    if len(xs) > 0:
        ub, vb = float(xs.mean()), float(ys.mean())
        p_ball0 = pix_to_z(ub, vb, Z_TABLE + R_BALL)
    else:
        p_ball0 = np.array([0.656, -0.088, Z_TABLE + R_BALL], dtype=float)

    # 2. Initial 3D racket center & yaw on table from blue rim & inner mesh ellipse
    hsv = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2HSV)
    cnt = None
    for row_crop, ksz in [((95, 375), 11), ((70, 410), 15), ((30, 450), 19)]:
        rim = (hsv[:, :, 0] >= 88) & (hsv[:, :, 0] <= 120) & (hsv[:, :, 1] >= 35) & (hsv[:, :, 2] >= 95)
        if row_crop == (95, 375):
            rim = (hsv[:, :, 0] >= 90) & (hsv[:, :, 0] <= 118) & (hsv[:, :, 1] >= 35) & (hsv[:, :, 2] >= 95)
        rim[:row_crop[0], :] = False
        rim[row_crop[1]:, :] = False
        rim_c = cv2.morphologyEx(
            rim.astype(np.uint8),
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz)),
        )
        inv = (1 - rim_c) * 255
        ff = inv.copy()
        mff = np.zeros((H_IMG + 2, W_IMG + 2), np.uint8)
        seeds = [(0, 0), (W_IMG - 1, 0), (0, H_IMG - 1), (W_IMG - 1, H_IMG - 1), (W_IMG // 2, 0), (W_IMG // 2, H_IMG - 1)]
        for sx, sy in seeds:
            if ff[sy, sx] == 255:
                cv2.floodFill(ff, mff, (sx, sy), 128)
        hole = (ff == 255)
        cnts, _ = cv2.findContours(hole.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        valid = [c for c in cnts if 2000.0 <= cv2.contourArea(c) <= 90000.0]
        if valid:
            cnt = max(valid, key=cv2.contourArea)[:, 0, :]
            if len(cnt) >= 12:
                break

    if cnt is None or len(cnt) < 12:
        # Fallback direct blue-rim centroid if hole flood-fill fails
        all_b = (hsv[:, :, 0] >= 88) & (hsv[:, :, 0] <= 120) & (hsv[:, :, 1] >= 40) & (hsv[:, :, 2] >= 50)
        all_b[:80, :] = False
        all_b[400:, :] = False
        rys, rxs = np.where(all_b)
        if len(rxs) > 50:
            pts_b = np.array([pix_to_z(u, v, Z_TABLE + 0.011)[:2] for u, v in zip(rxs[::4], rys[::4])])
            c_xy = np.median(pts_b, axis=0)
        else:
            c_xy = np.array([0.637, 0.115], dtype=float)
        return p_ball0, np.array([c_xy[0], c_xy[1], Z_TABLE + 0.0112], dtype=float), float(np.deg2rad(-83.0))

    pts3 = np.array([pix_to_z(u, v, Z_TABLE + 0.011) for u, v in cnt])
    c_xy = 0.5 * (pts3[:, :2].max(axis=0) + pts3[:, :2].min(axis=0))
    pcv = ((pts3[:, :2] - c_xy) * 1000.0).astype(np.float32)
    (mx, my), (d1, d2), ang = cv2.fitEllipse(pcv)
    c_xy = c_xy + np.array([mx, my], dtype=float) / 1000.0

    th = np.deg2rad(ang)
    ax1 = np.array([np.cos(th), np.sin(th)], dtype=float)
    ax2 = np.array([-np.sin(th), np.cos(th)], dtype=float)
    maj = ax2 if d2 >= d1 else ax1

    all_blue = (hsv[:, :, 0] >= 90) & (hsv[:, :, 0] <= 118) & (hsv[:, :, 1] >= 40) & (hsv[:, :, 2] >= 50)
    all_blue[:110, :] = False
    all_blue[370:, :] = False
    rys, rxs = np.where(all_blue)
    if len(rxs) > 30:
        b3 = np.array([pix_to_z(u, v, Z_TABLE + 0.011)[:2] for u, v in zip(rxs[::3], rys[::3])])
        vecs = b3 - c_xy
        dists = np.linalg.norm(vecs, axis=1)
        throat_pts = vecs[(dists > 0.105) & (dists < 0.145)]
        if len(throat_pts) < 10:
            throat_pts = vecs[(dists > 0.095) & (dists < 0.170)]
    else:
        throat_pts = np.empty((0, 2))

    if len(throat_pts) >= 5:
        t_dir = np.median(throat_pts, axis=0)
        t_dir /= (np.linalg.norm(t_dir) + 1e-12)
        if np.dot(maj, t_dir) < 0:
            maj = -maj
        h_vec = 0.75 * t_dir + 0.25 * maj
        h_vec /= (np.linalg.norm(h_vec) + 1e-12)
    else:
        h_vec = maj if maj[1] >= 0.0 else -maj

    tip_dir = -h_vec
    yaw = float(np.arctan2(tip_dir[1], tip_dir[0]))
    c_xy[0] = float(np.clip(c_xy[0], 0.42, 0.88))
    c_xy[1] = float(np.clip(c_xy[1], -0.22, 0.28))
    p_rack0 = np.array([c_xy[0], c_xy[1], Z_TABLE + 0.0112], dtype=float)
    return p_ball0, p_rack0, yaw


def make_Fc_45():
    u = np.array([0.450, 0.755, -0.465], dtype=float)
    u /= np.linalg.norm(u)
    xh = np.array([1.0, 0.0, 0.0]) - np.dot([1.0, 0.0, 0.0], u) * u
    xh /= np.linalg.norm(xh)
    zh = np.cross(xh, u)
    zh /= np.linalg.norm(zh)
    ph = np.deg2rad(45.0)
    xc = np.cos(ph) * xh + np.sin(ph) * zh
    zc = -np.sin(ph) * xh + np.cos(ph) * zh
    return np.column_stack([xc, u, zc])


def make_left_hand_xml(with_visuals=False):
    R_Fc = make_Fc_45()
    q_Fc = R.from_matrix(R_Fc).as_quat()
    p_mouth = np.array([0.068, -0.040, 0.016]) + R_Fc @ np.array([-0.032, 0.0, 0.0])
    s205 = p_mouth - R_Fc @ np.array([-0.032, 0.0, 0.0])

    f_defs = [
        ("idx", -0.030, 0.86, True,  True),
        ("mid", -0.010, 1.20, False, True),
        ("rng", +0.010, 1.46, False, True),
        ("pnk", +0.030, 1.44, False, False),
    ]
    fg = "5.2 0.55 0.35"
    fric_slide = "0.06 0.001 0.001"
    fingers_xml = ""
    act_xml = ""
    ok_x, ok_z = -0.0150, +0.0620
    op_x, op_z = +0.0250, +0.0220
    gap_z = 0.0140

    for fname, yc, mcp_ref, has_abd, full_lip in f_defs:
        abd_j = '<joint name="L_idx_abd" type="hinge" axis="-1 0 0" range="-0.5 0.5" damping="0.08" armature="0.003"/>' if has_abd else ""
        if has_abd:
            act_xml += '<position name="act_L_idx_abd" joint="L_idx_abd" kp="15" kv="0.8" forcerange="-8 8"/>\n'
        act_xml += f'<position name="act_L_{fname}_mcp" joint="L_{fname}_mcp" kp="130" kv="3.2" forcerange="-7 100"/>\n'
        act_xml += f'<position name="act_L_{fname}_pip" joint="L_{fname}_pip" kp="120" kv="3.0" forcerange="-6 90"/>\n'
        lb_end_x, lb_end_z = (-0.030, -0.038) if full_lip else (-0.020, -0.026)

        vis_prox = ""
        vis_dist = ""
        if with_visuals:
            vis_prox = f"""
          <geom type="capsule" fromto="0 0 0 {op_x - ok_x:.4f} 0 {op_z - ok_z:.4f}" size="0.0082" rgba="0.16 0.16 0.18 1" contype="0" conaffinity="0" group="2"/>
          <geom type="capsule" fromto="0.004 0 0.004 {op_x - ok_x + 0.003:.4f} 0 {op_z - ok_z + 0.003:.4f}" size="0.0072" rgba="0.92 0.93 0.95 1" contype="0" conaffinity="0" group="2"/>"""
            vis_dist = f"""
            <geom type="capsule" fromto="0 0 0 {-0.018 - op_x:.4f} 0 {-0.022 - op_z:.4f}" size="0.0078" rgba="0.90 0.92 0.94 1" contype="0" conaffinity="0" group="2"/>
            <geom type="sphere" pos="{-0.018 - op_x:.4f} 0 {-0.022 - op_z:.4f}" size="0.0082" rgba="0.20 0.85 0.35 1" contype="0" conaffinity="0" group="2"/>"""

        fingers_xml += f"""
        <body name="L_{fname}_prox" pos="{ok_x:.4f} {yc:.4f} {ok_z:.4f}">
          <inertial pos="0.02 0 -0.02" mass="0.025" diaginertia="2e-5 2e-5 1e-5"/>
          {abd_j}
          <joint name="L_{fname}_mcp" type="hinge" axis="0 1 0" ref="{mcp_ref:.3f}" range="-0.4 2.3" damping="0.20" armature="0.003"/>
          <geom name="L_{fname}_jtop" type="box" pos="{0.0020 - ok_x:.4f} 0 {gap_z - ok_z:.4f}" size="0.010 0.009 0.0040"
                group="1" contype="2" conaffinity="1" priority="2" friction="{fg}" condim="6"/>
          <geom name="L_{fname}_lipt" type="capsule" fromto="{-0.008 - ok_x:.4f} 0 {gap_z + 0.001 - ok_z:.4f} {-0.032 - ok_x:.4f} 0 {0.040 - ok_z:.4f}" size="0.0042"
                group="1" contype="2" conaffinity="1" priority="2" friction="{fric_slide}" condim="3"/>{vis_prox}
          <body name="L_{fname}_dist" pos="{op_x - ok_x:.4f} 0 {op_z - ok_z:.4f}">
            <inertial pos="-0.01 0 -0.02" mass="0.020" diaginertia="1.5e-5 1.5e-5 1e-5"/>
            <joint name="L_{fname}_pip" type="hinge" axis="0 1 0" ref="1.900" range="-0.3 2.3" damping="0.18" armature="0.003"/>
            <geom name="L_{fname}_bstop" type="box" pos="{0.0165 - op_x:.4f} 0 {0.0000 - op_z:.4f}" size="0.0042 0.009 0.011"
                  group="1" contype="2" conaffinity="1" priority="2" friction="{fric_slide}" condim="3"/>
            <geom name="L_{fname}_jbot" type="box" pos="{0.0020 - op_x:.4f} 0 {-gap_z - op_z:.4f}" size="0.010 0.009 0.0040"
                  group="1" contype="2" conaffinity="1" priority="2" friction="{fg}" condim="6"/>
            <geom name="L_{fname}_lipb" type="capsule" fromto="{-0.008 - op_x:.4f} 0 {-gap_z - 0.001 - op_z:.4f} {lb_end_x - op_x:.4f} 0 {lb_end_z - op_z:.4f}" size="0.0042"
                  group="1" contype="2" conaffinity="1" priority="2" friction="{fric_slide}" condim="3"/>{vis_dist}
          </body>
        </body>"""

    vis_th0 = '<geom type="capsule" fromto="-0.110 -0.028 -0.018 -0.100 -0.046 -0.036" size="0.0085" rgba="0.16 0.16 0.18 1" contype="0" conaffinity="0" group="2"/>' if with_visuals else ""
    vis_th1 = '<geom type="capsule" fromto="-0.100 -0.056 -0.036 -0.092 -0.070 -0.048" size="0.0082" rgba="0.90 0.92 0.94 1" contype="0" conaffinity="0" group="2"/>' if with_visuals else ""
    vis_th2 = '<geom type="sphere" pos="-0.102 -0.070 -0.058" size="0.0085" rgba="0.20 0.85 0.35 1" contype="0" conaffinity="0" group="2"/>' if with_visuals else ""

    fingers_xml += f"""
        <body name="L_th_prox" pos="0.08 0.0 0.05">
          <inertial pos="0 0 0" mass="0.02" diaginertia="2e-5 2e-5 2e-5"/>
          <joint name="L_th_j0" type="hinge" axis="0 1 0" damping="0.15" armature="0.003"/>{vis_th0}
          <body name="L_th_mid" pos="0 0.01 0">
            <inertial pos="0 0 0" mass="0.02" diaginertia="2e-5 2e-5 2e-5"/>
            <joint name="L_th_j1" type="hinge" axis="0 0 1" damping="0.15" armature="0.003"/>{vis_th1}
            <body name="L_th_dist" pos="0.01 0 0.01">
              <inertial pos="0 0 0" mass="0.02" diaginertia="2e-5 2e-5 2e-5"/>
              <joint name="L_th_j2" type="hinge" axis="-1 0 0" damping="0.12" armature="0.003"/>{vis_th2}
            </body>
          </body>
        </body>"""

    th_acts = """
    <position name="act_L_th_j0" joint="L_th_j0" kp="10" kv="1" forcerange="-5 5"/>
    <position name="act_L_th_j1" joint="L_th_j1" kp="10" kv="1" forcerange="-5 5"/>
    <position name="act_L_th_j2" joint="L_th_j2" kp="10" kv="1" forcerange="-5 5"/>
    """

    vis_palm = ""
    if with_visuals:
        x0, y0, z0 = 0.014, 0.013, 0.014
        vis_palm = f"""
      <geom type="capsule" fromto="{x0:.4f} {y0*0.3:.4f} -0.200 {x0:.4f} {y0*0.8:.4f} {z0 - 0.072:.4f}" size="0.032" rgba="0.92 0.93 0.95 1" contype="0" conaffinity="0" group="2"/>
      <geom type="cylinder" fromto="{x0:.4f} {y0*0.8:.4f} {z0 - 0.074:.4f} {x0:.4f} {y0:.4f} {z0 - 0.044:.4f}" size="0.028" rgba="0.14 0.14 0.16 1" contype="0" conaffinity="0" group="2"/>
      <geom type="box" pos="0.018 -0.010 -0.005" size="0.012 0.040 0.036" rgba="0.93 0.94 0.96 1" contype="0" conaffinity="0" group="2"/>
      <geom type="box" pos="0.032 -0.014 -0.005" size="0.006 0.038 0.034" rgba="0.16 0.16 0.18 1" contype="0" conaffinity="0" group="2"/>"""

    body_xml = f"""
    <body name="L_wrist" pos="0 0.30 1.2">
      <freejoint name="L_free"/>
      <inertial pos="0.01 -0.04 -0.02" mass="0.50" diaginertia="0.0025 0.0025 0.0015"/>{vis_palm}
      <body name="L_cage_frame" pos="{s205[0]:.5f} {s205[1]:.5f} {s205[2]:.5f}" quat="{q_Fc[3]:.6f} {q_Fc[0]:.6f} {q_Fc[1]:.6f} {q_Fc[2]:.6f}">
        {fingers_xml}
      </body>
    </body>"""
    return body_xml, th_acts + act_xml


def make_right_hand_xml():
    P = "R"
    s_y = 1.0
    x0, y0, z0 = +0.014, -0.013, +0.014
    f_specs = [
        ("idx", y0 + 0.027, z0 + 0.012, 0.048, 0.040, True),
        ("mid", y0 + 0.008, z0 + 0.015, 0.050, 0.041, False),
        ("rng", y0 - 0.011, z0 + 0.013, 0.047, 0.039, False),
        ("pnk", y0 - 0.029, z0 + 0.008, 0.042, 0.034, False),
    ]
    fric = "1.8 0.05 0.02"
    kp_m, kp_p = 35, 30
    fr_m, fr_p = 22, 18
    fingers_xml = ""
    act_xml = ""
    for fname, ym, zm, L1, L2, has_abd in f_specs:
        abd_j = ""
        if has_abd:
            abd_j = f'<joint name="{P}_idx_abd" type="hinge" axis="{s_y:.0f} 0 0" range="-0.5 0.5" damping="0.04" armature="0.0008"/>'
            act_xml += f'<position name="act_{P}_idx_abd" joint="{P}_idx_abd" kp="15" kv="0.5" forcerange="-8 8"/>\n'
        act_xml += f'<position name="act_{P}_{fname}_mcp" joint="{P}_{fname}_mcp" kp="{kp_m}" kv="1.0" forcerange="-{fr_m} {fr_m}"/>\n'
        act_xml += f'<position name="act_{P}_{fname}_pip" joint="{P}_{fname}_pip" kp="{kp_p}" kv="0.9" forcerange="-{fr_p} {fr_p}"/>\n'
        fingers_xml += f"""
        <body name="{P}_{fname}_prox" pos="{x0 + 0.014:.4f} {ym:.4f} {zm:.4f}">
          {abd_j}
          <joint name="{P}_{fname}_mcp" type="hinge" axis="0 1 0" range="-0.3 2.2" damping="0.05" armature="0.0008"/>
          <geom name="{P}_{fname}_g1" type="capsule" fromto="0 0 0 0 0 {L1:.4f}" size="0.0085" rgba="0.15 0.15 0.17 1"
                contype="2" conaffinity="1" friction="{fric}" condim="6"/>
          <geom type="box" pos="-0.004 0 {L1*0.5:.4f}" size="0.0045 0.0075 {L1*0.42:.4f}" rgba="0.92 0.93 0.95 1" contype="0" conaffinity="0"/>
          <body name="{P}_{fname}_dist" pos="0 0 {L1:.4f}">
            <joint name="{P}_{fname}_pip" type="hinge" axis="0 1 0" range="-0.3 2.2" damping="0.04" armature="0.0008"/>
            <geom name="{P}_{fname}_g2" type="capsule" fromto="0 0 0 0 0 {L2:.4f}" size="0.0082" rgba="0.90 0.92 0.94 1"
                  contype="2" conaffinity="1" friction="{fric}" condim="6"/>
            <geom name="{P}_{fname}_tip" type="sphere" pos="0 0 {L2:.4f}" size="0.0085" rgba="0.2 0.85 0.35 1"
                  contype="2" conaffinity="1" friction="{fric}" condim="6"/>
          </body>
        </body>"""

    fingers_xml += f"""
        <body name="{P}_th_base" pos="{x0 + 0.018:.4f} {y0 + 0.028:.4f} {z0 - 0.050:.4f}">
          <joint name="{P}_th_j1" type="hinge" axis="0 0 -1" range="-0.2 1.85" damping="0.05" armature="0.0008"/>
          <geom name="{P}_th_g0" type="capsule" fromto="0 0 0 0.036 0.042 0.005" size="0.0088" rgba="0.15 0.15 0.17 1"
                contype="2" conaffinity="1" friction="{fric}" condim="6"/>
          <body name="{P}_th_prox" pos="0.036 0.042 0.005">
            <joint name="{P}_th_j0" type="hinge" axis="1 0 0" range="-0.2 1.95" damping="0.05" armature="0.0008"/>
            <geom name="{P}_th_g1" type="capsule" fromto="0 0 0 0.005 0.032 0.011" size="0.0088" rgba="0.90 0.92 0.94 1"
                  contype="2" conaffinity="1" friction="{fric}" condim="6"/>
            <body name="{P}_th_dist" pos="0.005 0.032 0.011">
              <joint name="{P}_th_j2" type="hinge" axis="1 0 0" range="-0.3 1.6" damping="0.04" armature="0.0008"/>
              <geom name="{P}_th_g2" type="capsule" fromto="0 0 0 0.003 0.024 0.008" size="0.0085" rgba="0.90 0.92 0.94 1"
                    contype="2" conaffinity="1" friction="{fric}" condim="6"/>
              <geom name="{P}_th_tip" type="sphere" pos="0.003 0.024 0.008" size="0.0088" rgba="0.2 0.85 0.35 1"
                    contype="2" conaffinity="1" friction="{fric}" condim="6"/>
            </body>
          </body>
        </body>"""

    th_acts = f"""
    <position name="act_{P}_th_j0" joint="{P}_th_j0" kp="{kp_m}" kv="0.9" forcerange="-{fr_m} {fr_m}"/>
    <position name="act_{P}_th_j1" joint="{P}_th_j1" kp="{kp_m}" kv="0.9" forcerange="-{fr_m} {fr_m}"/>
    <position name="act_{P}_th_j2" joint="{P}_th_j2" kp="22" kv="0.6" forcerange="-14 14"/>
    """

    body_xml = f"""
    <body name="{P}_wrist" pos="0 -0.30 1.2">
      <freejoint name="{P}_free"/>
      <inertial pos="{x0:.4f} {y0:.4f} {z0 - 0.04:.4f}" mass="0.50" diaginertia="0.0025 0.0025 0.0015"/>
      <geom type="capsule" fromto="{x0:.4f} {y0*0.3:.4f} -0.240 {x0:.4f} {y0*0.8:.4f} {z0 - 0.072:.4f}" size="0.033" rgba="0.92 0.93 0.95 1" contype="0" conaffinity="0"/>
      <geom type="cylinder" fromto="{x0:.4f} {y0*0.8:.4f} {z0 - 0.074:.4f} {x0:.4f} {y0:.4f} {z0 - 0.046:.4f}" size="0.029" rgba="0.14 0.14 0.16 1" contype="0" conaffinity="0"/>
      <geom type="box" pos="{x0:.4f} {y0:.4f} {z0 - 0.015:.4f}" size="0.008 0.041 0.038" rgba="0.94 0.95 0.97 1" contype="0" conaffinity="0"/>
      <geom name="{P}_palm" type="box" pos="{x0 + 0.011:.4f} {y0:.4f} {z0 - 0.015:.4f}" size="0.006 0.039 0.038" rgba="0.16 0.16 0.18 1"
            contype="2" conaffinity="1" friction="{fric}" condim="6"/>
      {fingers_xml}
    </body>"""
    return body_xml, th_acts + act_xml


def make_racket_geoms_xml(with_visuals=False):
    mesh_mat = ' material="mat_mesh"' if with_visuals else ""
    geoms = [
        '<geom name="rk_grip_box" type="box" pos="-0.198 0 0" size="0.052 0.0120 0.0108" rgba="0.14 0.48 0.78 1" mass="0.010" contype="1" conaffinity="3" friction="2.8 0.15 0.08" condim="6"/>',
        '<geom name="rk_grip_cyl" type="capsule" fromto="-0.246 0 0 -0.148 0 0" size="0.0100" rgba="0.14 0.48 0.78 1" mass="0.004" contype="1" conaffinity="3" friction="2.8 0.15 0.08" condim="6"/>',
        '<geom name="rk_collar" type="box" pos="-0.150 0 0" size="0.004 0.0135 0.0108" rgba="0.14 0.48 0.78 1" mass="0.001" contype="1" conaffinity="3" friction="2.8 0.15 0.08" condim="6"/>',
        '<geom name="rk_butt" type="box" pos="-0.245 0 0" size="0.005 0.0135 0.0108" rgba="0.54 0.78 0.95 1" mass="0.002" contype="1" conaffinity="3" friction="2.8 0.15 0.08" condim="6"/>',
        '<geom name="rk_th1" type="capsule" fromto="-0.146 0 0 -0.090 0.043 0" size="0.0085" rgba="0.52 0.76 0.94 1" mass="0.004" contype="1" conaffinity="3" friction="0.6 0.01 0.005"/>',
        '<geom name="rk_th2" type="capsule" fromto="-0.146 0 0 -0.090 -0.043 0" size="0.0085" rgba="0.52 0.76 0.94 1" mass="0.004" contype="1" conaffinity="3" friction="0.6 0.01 0.005"/>',
    ]
    N_seg = 24
    a_mid, b_mid = 0.0955, 0.0895
    for k in range(N_seg):
        th0 = 2.0 * np.pi * k / N_seg
        th1 = 2.0 * np.pi * (k + 1) / N_seg
        p0 = np.array([a_mid * np.cos(th0), b_mid * np.sin(th0)])
        p1 = np.array([a_mid * np.cos(th1), b_mid * np.sin(th1)])
        pm = 0.5 * (p0 + p1)
        tang = p1 - p0
        seg_half_len = 0.52 * np.linalg.norm(tang)
        q = R.from_euler("z", np.arctan2(tang[1], tang[0])).as_quat()
        geoms.append(
            f'<geom name="rk_rim_{k}" type="box" pos="{pm[0]:.5f} {pm[1]:.5f} 0" '
            f'quat="{q[3]:.5f} {q[0]:.5f} {q[1]:.5f} {q[2]:.5f}" '
            f'size="{seg_half_len:.5f} 0.0075 {RIM_HALF_Z:.4f}" rgba="0.54 0.78 0.95 1" '
            f'mass="0.0008" contype="1" conaffinity="3" friction="0.95 0.030 {MU_ROLL:.4f}" solref="0.022 1.90" condim="6"/>'
        )
    geoms.append(
        f'<geom name="rk_mesh_c" type="cylinder"{mesh_mat} pos="0 0 0" size="0.083 0.0018" rgba="0.92 0.94 0.96 1" '
        f'mass="0.008" contype="1" conaffinity="3" friction="0.95 0.025 {MU_ROLL:.4f}" solref="0.026 2.00" condim="6"/>'
    )
    geoms.append(
        f'<geom name="rk_mesh_f" type="cylinder" pos="0.007 0 0" size="0.082 0.0015" rgba="0.92 0.94 0.96 1" '
        f'mass="0.002" contype="1" conaffinity="3" friction="0.95 0.025 {MU_ROLL:.4f}" solref="0.026 2.00" condim="6"/>'
    )
    geoms.append(
        f'<geom name="rk_mesh_b" type="cylinder" pos="-0.007 0 0" size="0.082 0.0015" rgba="0.92 0.94 0.96 1" '
        f'mass="0.002" contype="1" conaffinity="3" friction="0.95 0.025 {MU_ROLL:.4f}" solref="0.026 2.00" condim="6"/>'
    )
    return "\n      ".join(geoms)


def make_plaid_rgb(H=256, W=256):
    img = np.zeros((H, W, 3), dtype=np.uint8)
    base_blue = np.array([136, 152, 165], dtype=np.float32)
    cream = np.array([206, 208, 200], dtype=np.float32)
    dark_blue = np.array([104, 122, 138], dtype=np.float32)
    yellow = np.array([198, 178, 108], dtype=np.float32)

    u = (np.arange(W) % 64) / 64.0
    v = (np.arange(H) % 64) / 64.0

    col_x = np.tile(base_blue, (W, 1))
    col_x[(u >= 0.08) & (u < 0.28)] = cream
    col_x[(u >= 0.50) & (u < 0.62)] = dark_blue
    col_x[(u >= 0.78) & (u < 0.84)] = yellow

    col_y = np.tile(base_blue, (H, 1))
    col_y[(v >= 0.10) & (v < 0.30)] = cream
    col_y[(v >= 0.52) & (v < 0.64)] = dark_blue
    col_y[(v >= 0.80) & (v < 0.86)] = yellow

    mix = 0.5 * col_y[:, None, :] + 0.5 * col_x[None, :, :]
    img[:] = np.clip(mix, 0, 255).astype(np.uint8)
    return img


def make_mesh_rgb(H=128, W=128):
    img = np.full((H, W, 3), 165, dtype=np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]
    cell = 4
    on_wire = ((xx % cell) == 0) | ((yy % cell) == 0)
    img[on_wire] = [244, 246, 250]
    img[~on_wire] = [148, 158, 168]
    return img


def upload_procedural_textures(m):
    for tname, fn in [("tex_plaid", make_plaid_rgb), ("tex_mesh", make_mesh_rgb)]:
        tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TEXTURE, tname)
        if tid < 0:
            continue
        adr = m.tex_adr[tid]
        h_t, w_t, nc_t = m.tex_height[tid], m.tex_width[tid], m.tex_nchannel[tid]
        rgb = fn(h_t, w_t)
        if nc_t == 3:
            m.tex_data[adr:adr + h_t * w_t * 3] = rgb.ravel()
        elif nc_t == 4:
            rgba = np.dstack([rgb, np.full((h_t, w_t), 255, dtype=np.uint8)])
            m.tex_data[adr:adr + h_t * w_t * 4] = rgba.ravel()


def make_visual_decor_xml():
    z_t = Z_TABLE
    p_nov = np.array([1.05, -0.88, 1.54])
    fwd = np.array([0.36, 0.04, 1.12]) - p_nov
    fwd /= np.linalg.norm(fwd)
    x_nov = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    x_nov /= np.linalg.norm(x_nov)
    y_nov = np.cross(x_nov, fwd)

    def tri_block(name, x, y, yaw_deg, rgba):
        q = R.from_euler("z", np.deg2rad(yaw_deg)).as_quat()
        return f"""
    <body name="toy_{name}" pos="{x:.4f} {y:.4f} {z_t + 0.008:.4f}" quat="{q[3]:.4f} {q[0]:.4f} {q[1]:.4f} {q[2]:.4f}">
      <geom type="cylinder" pos="0 0 0" size="0.022 0.0080" rgba="{rgba}" contype="0" conaffinity="0" group="2"/>
      <geom type="box" pos="0.008 0 0" size="0.018 0.016 0.0078" rgba="{rgba}" contype="0" conaffinity="0" group="2"/>
      <geom type="cylinder" pos="0.011 0 0.0082" size="0.0052 0.0005" rgba="0.14 0.14 0.14 1" contype="0" conaffinity="0" group="2"/>
      <geom type="cylinder" pos="-0.007 0.010 0.0082" size="0.0052 0.0005" rgba="0.14 0.14 0.14 1" contype="0" conaffinity="0" group="2"/>
      <geom type="cylinder" pos="-0.007 -0.010 0.0082" size="0.0052 0.0005" rgba="0.14 0.14 0.14 1" contype="0" conaffinity="0" group="2"/>
    </body>"""

    q_rb = R.from_euler("z", np.deg2rad(-35.0)).as_quat()
    assets_xml = """
  <asset>
    <texture name="tex_plaid" type="2d" builtin="flat" rgb1="0.58 0.63 0.66" width="256" height="256"/>
    <material name="mat_plaid" texture="tex_plaid" texrepeat="2.4 2.4" specular="0.05" shininess="0.1"/>
    <texture name="tex_mesh" type="2d" builtin="flat" rgb1="0.92 0.94 0.96" width="128" height="128"/>
    <material name="mat_mesh" texture="tex_mesh" texrepeat="3 3" specular="0.12" shininess="0.2"/>
    <texture name="tex_floor" type="2d" builtin="checker" rgb1="0.16 0.17 0.19" rgb2="0.21 0.22 0.25" width="64" height="64"/>
    <material name="mat_floor" texture="tex_floor" texrepeat="8 8" specular="0.06"/>
  </asset>"""

    decor_bodies = f"""
    <camera name="novel_cam" pos="{p_nov[0]} {p_nov[1]} {p_nov[2]}"
            xyaxes="{x_nov[0]} {x_nov[1]} {x_nov[2]} {y_nov[0]} {y_nov[1]} {y_nov[2]}" fovy="54"/>
    <geom name="floor_vis" type="plane" pos="0.5 0 0.15" size="2.5 2.5 0.05" material="mat_floor" contype="0" conaffinity="0" group="2"/>
    <geom name="back_wall_vis" type="box" pos="1.35 0 1.10" size="0.02 1.20 0.95" rgba="0.28 0.25 0.24 1" contype="0" conaffinity="0" group="2"/>
    <geom name="table_legs" type="box" pos="0.660 -0.004 {0.5*(z_t - 0.060 + 0.15):.4f}" size="0.23 0.22 {0.5*(z_t - 0.060 - 0.15):.4f}" rgba="0.20 0.21 0.23 1" contype="0" conaffinity="0" group="2"/>

    <body name="toy_lemon_cupcake" pos="0.780 0.213 {z_t:.4f}">
      <geom type="cylinder" pos="0 0 0.018" size="0.025 0.018" rgba="0.70 0.50 0.28 1" contype="0" conaffinity="0" group="2"/>
      <geom type="sphere" pos="0 0 0.036" size="0.024" rgba="0.95 0.94 0.90 1" contype="0" conaffinity="0" group="2"/>
      <geom type="box" pos="-0.004 0.004 0.054" size="0.016 0.009 0.005" rgba="0.96 0.82 0.12 1" contype="0" conaffinity="0" group="2"/>
    </body>
    <geom name="toy_red_block" type="box" pos="0.780 0.147 {z_t + 0.016:.4f}" quat="{q_rb[3]:.4f} {q_rb[0]:.4f} {q_rb[1]:.4f} {q_rb[2]:.4f}"
          size="0.030 0.015 0.016" rgba="0.76 0.22 0.22 1" contype="0" conaffinity="0" group="2"/>
    <geom name="toy_small_cookie" type="cylinder" pos="0.762 0.087 {z_t + 0.005:.4f}" size="0.020 0.005" rgba="0.82 0.60 0.34 1" contype="0" conaffinity="0" group="2"/>
    <body name="toy_ring_stack" pos="0.780 0.027 {z_t:.4f}">
      <geom type="cylinder" pos="0 0 0.007" size="0.023 0.007" rgba="0.70 0.24 0.24 1" contype="0" conaffinity="0" group="2"/>
      <geom type="cylinder" pos="0 0 0.019" size="0.023 0.006" rgba="0.24 0.48 0.72 1" contype="0" conaffinity="0" group="2"/>
      <geom type="cylinder" pos="0 0 0.030" size="0.023 0.006" rgba="0.88 0.78 0.22 1" contype="0" conaffinity="0" group="2"/>
      <geom type="cylinder" pos="0 0 0.041" size="0.023 0.006" rgba="0.34 0.62 0.36 1" contype="0" conaffinity="0" group="2"/>
      <geom type="cylinder" pos="0 0 0.0472" size="0.008 0.0005" rgba="0.16 0.18 0.16 1" contype="0" conaffinity="0" group="2"/>
    </body>
    {tri_block("blue_tri", 0.773, -0.019, 20.0, "0.16 0.48 0.72 1")}
    <body name="toy_berry_cupcake" pos="0.784 -0.082 {z_t:.4f}">
      <geom type="cylinder" pos="0 0 0.020" size="0.027 0.020" rgba="0.72 0.48 0.24 1" contype="0" conaffinity="0" group="2"/>
      <geom type="sphere" pos="0 0 0.040" size="0.025" rgba="0.95 0.94 0.92 1" contype="0" conaffinity="0" group="2"/>
      <geom type="sphere" pos="0 0 0.058" size="0.016" rgba="0.80 0.16 0.18 1" contype="0" conaffinity="0" group="2"/>
    </body>

    {tri_block("yellow_tri", 0.479, 0.193, 90.0, "0.92 0.76 0.12 1")}
    {tri_block("red_tri", 0.452, 0.151, -90.0, "0.78 0.18 0.18 1")}
    <geom name="toy_choc_cookie" type="cylinder" pos="0.455 0.114 {z_t + 0.0064:.4f}" size="0.024 0.0064" rgba="0.34 0.24 0.18 1" contype="0" conaffinity="0" group="2"/>
    <geom name="toy_lemon_cookie" type="cylinder" pos="0.455 0.086 {z_t + 0.0058:.4f}" size="0.024 0.0058" rgba="0.78 0.82 0.36 1" contype="0" conaffinity="0" group="2"/>
    {tri_block("green_tri", 0.474, -0.056, 35.0, "0.22 0.48 0.24 1")}
    <body name="toy_red_Q" pos="0.503 -0.096 {z_t:.4f}">
      <geom type="cylinder" pos="0 0 0.020" size="0.021 0.020" rgba="0.80 0.18 0.20 1" contype="0" conaffinity="0" group="2"/>
      <geom type="cylinder" pos="0 0 0.0403" size="0.012 0.0004" rgba="0.94 0.94 0.96 1" contype="0" conaffinity="0" group="2"/>
      <geom type="cylinder" pos="0 0 0.0408" size="0.007 0.0004" rgba="0.80 0.18 0.20 1" contype="0" conaffinity="0" group="2"/>
    </body>

    <body name="mmk2_torso" pos="0.00 0.00 0.00">
      <geom type="cylinder" fromto="-0.08 0 0.15 -0.08 0 0.88" size="0.12" rgba="0.18 0.19 0.21 1" contype="0" conaffinity="0" group="2"/>
      <geom type="box" pos="-0.07 0 1.11" size="0.09 0.16 0.21" rgba="0.92 0.93 0.95 1" contype="0" conaffinity="0" group="2"/>
      <geom type="box" pos="0.01 0 1.14" size="0.02 0.12 0.15" rgba="0.16 0.17 0.19 1" contype="0" conaffinity="0" group="2"/>
      <geom type="capsule" fromto="-0.04 -0.21 1.29 -0.04 0.21 1.29" size="0.050" rgba="0.90 0.92 0.94 1" contype="0" conaffinity="0" group="2"/>
      <geom type="sphere" pos="-0.02 0.21 1.29" size="0.046" rgba="0.16 0.17 0.20 1" contype="0" conaffinity="0" group="2"/>
      <geom type="sphere" pos="-0.02 -0.21 1.29" size="0.046" rgba="0.16 0.17 0.20 1" contype="0" conaffinity="0" group="2"/>
      <geom type="cylinder" fromto="-0.04 0 1.32 0.00 0 1.42" size="0.038" rgba="0.18 0.19 0.21 1" contype="0" conaffinity="0" group="2"/>
      <geom type="box" pos="0.04 0 1.48" size="0.068 0.088 0.058" rgba="0.92 0.93 0.95 1" contype="0" conaffinity="0" group="2"/>
      <geom type="box" pos="0.10 0 1.47" size="0.014 0.072 0.038" rgba="0.08 0.10 0.12 1" contype="0" conaffinity="0" group="2"/>
    </body>
    <body name="vis_upper_L" mocap="true" pos="0 0.25 1.2"><geom name="g_upper_L" type="capsule" size="0.035 0.12" rgba="0.90 0.92 0.94 1" contype="0" conaffinity="0" group="2"/></body>
    <body name="vis_fore_L"  mocap="true" pos="0 0.25 1.1"><geom name="g_fore_L"  type="capsule" size="0.031 0.10" rgba="0.20 0.21 0.24 1" contype="0" conaffinity="0" group="2"/></body>
    <body name="vis_elbow_L" mocap="true" pos="0 0.25 1.15"><geom type="sphere" size="0.038" rgba="0.16 0.17 0.20 1" contype="0" conaffinity="0" group="2"/></body>
    <body name="vis_upper_R" mocap="true" pos="0 -0.25 1.2"><geom name="g_upper_R" type="capsule" size="0.035 0.12" rgba="0.90 0.92 0.94 1" contype="0" conaffinity="0" group="2"/></body>
    <body name="vis_fore_R"  mocap="true" pos="0 -0.25 1.1"><geom name="g_fore_R"  type="capsule" size="0.031 0.10" rgba="0.20 0.21 0.24 1" contype="0" conaffinity="0" group="2"/></body>
    <body name="vis_elbow_R" mocap="true" pos="0 -0.25 1.15"><geom type="sphere" size="0.038" rgba="0.16 0.17 0.20 1" contype="0" conaffinity="0" group="2"/></body>
    """
    return assets_xml, decor_bodies


def solve_elbow(p_sh, p_wr, is_left, L1=0.28, L2=0.24):
    d_vec = p_wr - p_sh
    dist = float(np.linalg.norm(d_vec))
    if dist < 1e-4:
        return 0.5 * (p_sh + p_wr)
    u = d_vec / dist
    dist_c = min(dist, L1 + L2 - 1e-3)
    cos_a = np.clip((L1 * L1 + dist_c * dist_c - L2 * L2) / (2.0 * L1 * dist_c), -1.0, 1.0)
    sin_a = float(np.sqrt(max(0.0, 1.0 - cos_a * cos_a)))
    hint = np.array([-0.35, 0.85 if is_left else -0.85, -0.40])
    perp = hint - np.dot(hint, u) * u
    n_p = float(np.linalg.norm(perp))
    if n_p < 1e-4:
        perp = np.array([0.0, 0.0, -1.0]) - u[2] * u
        n_p = float(np.linalg.norm(perp))
    perp /= (n_p + 1e-12)
    return p_sh + L1 * (cos_a * u + sin_a * perp)


def update_visual_arms(m, d, p_L, R_L, p_R, R_R):
    for tag, is_L, pw, Rw in [("L", True, p_L, R_L), ("R", False, p_R, R_R)]:
        p_sh = np.array([-0.02, 0.21 if is_L else -0.21, 1.29])
        p_cuff = pw + Rw.apply(np.array([0.014, 0.0, -0.180]))
        p_el = solve_elbow(p_sh, p_cuff, is_L)
        for bname, gname, p0, p1 in [
            (f"vis_upper_{tag}", f"g_upper_{tag}", p_sh, p_el),
            (f"vis_fore_{tag}", f"g_fore_{tag}", p_el, p_cuff),
        ]:
            vec = p1 - p0
            L_seg = float(np.linalg.norm(vec))
            mid_id = m.body(bname).mocapid[0]
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gname)
            d.mocap_pos[mid_id] = 0.5 * (p0 + p1)
            if L_seg > 1e-4:
                z_ax = vec / L_seg
                ref = np.array([1.0, 0.0, 0.0]) if abs(z_ax[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
                x_ax = np.cross(ref, z_ax)
                x_ax /= np.linalg.norm(x_ax)
                y_ax = np.cross(z_ax, x_ax)
                q_seg = R.from_matrix(np.column_stack([x_ax, y_ax, z_ax])).as_quat()
                d.mocap_quat[mid_id] = np.array([q_seg[3], q_seg[0], q_seg[1], q_seg[2]])
                m.geom_size[gid, 1] = 0.5 * L_seg
        d.mocap_pos[m.body(f"vis_elbow_{tag}").mocapid[0]] = p_el


def build_scene_xml(p_ball0, p_rack0, yaw_rack0, with_visuals=False):
    x_gl, y_gl = R_WC[0], -R_WC[1]
    px_off, py_off = -(CX_CAM - W_IMG / 2.0), -(CY_CAM - H_IMG / 2.0)
    L_body, L_act = make_left_hand_xml(with_visuals=with_visuals)
    R_body, R_act = make_right_hand_xml()
    qr = R.from_euler("z", yaw_rack0).as_quat()

    assets_xml = ""
    decor_bodies = ""
    table_attr = 'rgba="0.62 0.66 0.68 1"'
    if with_visuals:
        assets_xml, decor_bodies = make_visual_decor_xml()
        table_attr = 'material="mat_plaid" rgba="1 1 1 1"'

    return f"""
<mujoco model="mmk2_racket_ball">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="20" noslip_iterations="2"/>
  <visual>
    <global offwidth="{W_IMG}" offheight="{H_IMG}"/>
  </visual>
  <default>
    <geom solref="0.006 1.15" solimp="0.94 0.98 0.001"/>
  </default>{assets_xml}
  <worldbody>
    <light pos="0.45 0.0 1.85" dir="0.1 0 -1" diffuse="0.85 0.85 0.85" specular="0.2 0.2 0.2"/>
    <light pos="0.80 0.3 1.50" dir="-0.3 -0.2 -1" diffuse="0.35 0.35 0.35" castshadow="false"/>
    <camera name="main_cam" pos="{P_CAM[0]} {P_CAM[1]} {P_CAM[2]}"
            xyaxes="{x_gl[0]} {x_gl[1]} {x_gl[2]} {y_gl[0]} {y_gl[1]} {y_gl[2]}"
            sensorsize="6.4 4.8" resolution="{W_IMG} {H_IMG}"
            focalpixel="{F_CAM} {F_CAM}" principalpixel="{px_off} {py_off}"/>
    {decor_bodies}

    <geom name="table" type="box" pos="0.660 -0.004 {Z_TABLE - 0.030:.5f}" size="0.260 0.246 0.030" {table_attr}
          contype="1" conaffinity="3" friction="0.85 0.01 0.005" condim="4"/>

    <body name="L_mocap" mocap="true" pos="0 0.3 1.2"/>
    <body name="R_mocap" mocap="true" pos="0 -0.3 1.2"/>
    {L_body}
    {R_body}

    <body name="racket" pos="{p_rack0[0]} {p_rack0[1]} {p_rack0[2]}" quat="{qr[3]} {qr[0]} {qr[1]} {qr[2]}">
      <freejoint name="racket_free"/>
      {make_racket_geoms_xml(with_visuals=with_visuals)}
    </body>

    <body name="ball" pos="{p_ball0[0]} {p_ball0[1]} {p_ball0[2]}">
      <freejoint name="ball_free"/>
      <geom name="ball_geom" type="sphere" size="{R_BALL}" rgba="0.96 0.86 0.12 1" mass="0.010"
            contype="1" conaffinity="3" friction="0.80 0.010 {MU_ROLL:.4f}" solref="0.014 1.40" condim="4"/>
    </body>
  </worldbody>
  <equality>
    <weld body1="L_mocap" body2="L_wrist" solref="0.003 1.0" solimp="0.99 0.998 0.0003"/>
    <weld body1="R_mocap" body2="R_wrist" solref="0.003 1.0" solimp="0.99 0.998 0.0003"/>
  </equality>
  <actuator>
    {L_act}
    {R_act}
  </actuator>
</mujoco>
"""


def run_episode(in_dir, out_dir, render_videos=False):
    os.makedirs(out_dir, exist_ok=True)
    first_bgr = cv2.imread(os.path.join(in_dir, "first.png"))
    mask_u8 = cv2.imread(os.path.join(in_dir, "mask_ball.png"), cv2.IMREAD_GRAYSCALE)
    if first_bgr is None or mask_u8 is None:
        raise FileNotFoundError(f"Missing first.png or mask_ball.png in {in_dir}")
    rob = np.load(os.path.join(in_dir, "robot.npz"))

    p_ball0, p_rack0, yaw0 = detect_initial_poses(first_bgr, mask_u8)
    xml = build_scene_xml(p_ball0, p_rack0, yaw0, with_visuals=render_videos)
    m = mujoco.MjModel.from_xml_string(xml)
    if render_videos:
        upload_procedural_textures(m)
    d = mujoco.MjData(m)

    ts = rob["t"]
    N = len(ts)
    L_mid = m.body("L_mocap").mocapid[0]
    R_mid = m.body("R_mocap").mocapid[0]
    ball_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")

    L_aids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_L_{jn}") for jn in JOINT_NAMES]
    R_aids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_R_{jn}") for jn in JOINT_NAMES]
    L_qadrs = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"L_{jn}")] for jn in JOINT_NAMES]
    R_qadrs = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"R_{jn}")] for jn in JOINT_NAMES]

    RL_all = R.from_euler("xyz", rob["hand_rot_left"])
    RR_all = R.from_euler("xyz", rob["hand_rot_right"])
    to_wxyz = lambda rot_obj: np.roll(rot_obj.as_quat(), 1)

    Lw_q = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "L_free")]
    Rw_q = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "R_free")]
    d.qpos[Lw_q:Lw_q + 3] = rob["hand_left"][0]
    d.qpos[Lw_q + 3:Lw_q + 7] = to_wxyz(RL_all[0])
    d.qpos[Rw_q:Rw_q + 3] = rob["hand_right"][0]
    d.qpos[Rw_q + 3:Rw_q + 7] = to_wxyz(RR_all[0])
    d.mocap_pos[L_mid] = rob["hand_left"][0]
    d.mocap_quat[L_mid] = to_wxyz(RL_all[0])
    d.mocap_pos[R_mid] = rob["hand_right"][0]
    d.mocap_quat[R_mid] = to_wxyz(RR_all[0])

    for k in range(12):
        d.qpos[L_qadrs[k]] = rob["fingers_left"][0, k]
        d.ctrl[L_aids[k]] = rob["fingers_left"][0, k]
        d.qpos[R_qadrs[k]] = rob["fingers_right"][0, k]
        d.ctrl[R_aids[k]] = rob["fingers_right"][0, k]
    mujoco.mj_forward(m, d)

    seg_opt = mujoco.MjvOption()
    seg_opt.geomgroup[:] = 0
    seg_opt.geomgroup[0] = 1
    seg_opt.geomgroup[1] = 1

    rgb_opt = mujoco.MjvOption()
    rgb_opt.geomgroup[:] = 0
    rgb_opt.geomgroup[0] = 1
    rgb_opt.geomgroup[2] = 1

    cam_writer = None
    nov_writer = None
    if render_videos:
        cam_writer = imageio_ffmpeg.write_frames(
            os.path.join(out_dir, "camera.mp4"),
            (W_IMG, H_IMG),
            fps=10.0,
            codec="libx264",
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            macro_block_size=1,
        )
        cam_writer.send(None)
        nov_writer = imageio_ffmpeg.write_frames(
            os.path.join(out_dir, "novel.mp4"),
            (W_IMG, H_IMG),
            fps=10.0,
            codec="libx264",
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            macro_block_size=1,
        )
        nov_writer.send(None)

    rend = mujoco.Renderer(m, height=H_IMG, width=W_IMG)
    pred_masks = np.zeros((N, H_IMG, W_IMG), dtype=bool)
    dt_mj = m.opt.timestep

    try:
        for i in range(N):
            rend.enable_segmentation_rendering()
            rend.update_scene(d, camera="main_cam", scene_option=seg_opt)
            seg = rend.render()
            pred_masks[i] = (seg[:, :, 0] == ball_gid) & (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))

            if render_videos:
                update_visual_arms(m, d, rob["hand_left"][i], RL_all[i], rob["hand_right"][i], RR_all[i])
                mujoco.mj_forward(m, d)
                rend.disable_segmentation_rendering()
                rend.update_scene(d, camera="main_cam", scene_option=rgb_opt)
                cam_writer.send(np.ascontiguousarray(rend.render()))
                rend.update_scene(d, camera="novel_cam", scene_option=rgb_opt)
                nov_writer.send(np.ascontiguousarray(rend.render()))

            if i == N - 1:
                break

            dt_frame = float(ts[i + 1] - ts[i])
            n_sub = max(1, int(round(dt_frame / dt_mj)))
            rot_rel_L = (RL_all[i].inv() * RL_all[i + 1]).as_rotvec()
            rot_rel_R = (RR_all[i].inv() * RR_all[i + 1]).as_rotvec()

            for s in range(1, n_sub + 1):
                alpha = s / n_sub
                d.mocap_pos[L_mid] = (1.0 - alpha) * rob["hand_left"][i] + alpha * rob["hand_left"][i + 1]
                d.mocap_quat[L_mid] = to_wxyz(RL_all[i] * R.from_rotvec(alpha * rot_rel_L))
                d.mocap_pos[R_mid] = (1.0 - alpha) * rob["hand_right"][i] + alpha * rob["hand_right"][i + 1]
                d.mocap_quat[R_mid] = to_wxyz(RR_all[i] * R.from_rotvec(alpha * rot_rel_R))
                d.ctrl[L_aids] = (1.0 - alpha) * rob["fingers_left"][i] + alpha * rob["fingers_left"][i + 1]
                d.ctrl[R_aids] = (1.0 - alpha) * rob["fingers_right"][i] + alpha * rob["fingers_right"][i + 1]
                mujoco.mj_step(m, d)
    finally:
        rend.close()
        if cam_writer is not None:
            cam_writer.close()
        if nov_writer is not None:
            nov_writer.close()

    np.savez_compressed(os.path.join(out_dir, "masks.npz"), ball=pred_masks)


def main():
    parser = argparse.ArgumentParser(description="Airbot MMK2 racket-and-ball MuJoCo simulator.")
    parser.add_argument("in_dir", help="Input directory containing first.png, mask_ball.png, robot.npz")
    parser.add_argument("out_dir", help="Output directory for masks.npz (and camera.mp4, novel.mp4 with --render)")
    parser.add_argument("--render", action="store_true", help="Also render camera.mp4 and novel.mp4 at 10 fps")
    args = parser.parse_args()
    run_episode(args.in_dir, args.out_dir, render_videos=args.render)


if __name__ == "__main__":
    main()
