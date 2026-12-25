#!/usr/bin/env python3
"""Pure-physics 3D MuJoCo simulator of the Moss 5-DOF robot arm opening a wooden tea box.

Usage:
    python sim.py IN OUT [--render]

Reads IN/{first.png, mask_door.png, robot.npz}, fits the resting start pose of the
tea box on the table plane from the first frame, simulates a single continuous
MuJoCo rigid-body rollout driven solely by recorded robot joint/gripper targets and
physical contact/friction/gravity forces, and writes OUT/masks.npz (key 'door',
bool array of shape (len(t), 480, 640)). With --render, also writes OUT/camera.mp4
and OUT/novel.mp4 at 10 fps.
"""

import argparse
import os
import subprocess
import sys

import cv2
import imageio_ffmpeg
import mujoco
import numpy as np
from scipy.optimize import least_squares, minimize

# =============================================================================
# 1. Calibrated Camera Intrinsics/Extrinsics, Robot Kinematics, and Box Geometry
# =============================================================================
# Camera + Moss arm kinematic chain calibrated against dev/{1,2,3}
S0 = -1.0  # Base yaw (j0) sign
S4 = 1.0   # Wrist roll (j4) sign
P = np.array([
    499.7780661,   # [0]  camera focal length fx (px)
    -0.0947606,    # [1]  camera world x (m)
    -0.4505057,    # [2]  camera world y (m)
    0.0858464,     # [3]  camera world z (m)
    0.0571573,     # [4]  camera yaw (rad)
    -0.0139491,    # [5]  camera pitch (rad)
    0.0164478,     # [6]  camera roll (rad)
    52.1065761,    # [7]  j0 zero offset (deg)
    -0.0183329,    # [8]  shoulder a1x (m)
    -0.0317481,    # [9]  shoulder a1y (m)
    0.0907832,     # [10] shoulder z1 (m)
    1.0060083,     # [11] j1 zero offset (deg)
    0.0031452,     # [12] link1 y-offset d1y (m)
    13.4726597,    # [13] j2 zero offset (deg)
    -0.0197368,    # [14] link2 y-offset d2y (m)
    0.1148970,     # [15] link2 length L2z (m)
    -3.7089227,    # [16] j3 zero offset (deg)
    0.0561126,     # [17] wrist L3x (m)
    -0.0178003,    # [18] wrist L3y (m)
    0.0104032,     # [19] wrist L3z (m)
    3.5570327,     # [20] j4 zero offset (deg)
    0.0280296,     # [21] gripper palm length (m)
    0.0119402,     # [22] gripper palm half-x (m)
    0.0157548,     # [23] gripper palm half-y (m)
    0.0716174,     # [24] fixed jaw length (m)
    -0.0230601,    # [25] fixed jaw base x (m)
    -0.0042910,    # [26] fixed jaw tip x (m)
    0.0077604,     # [27] jaw nominal radius (m)
    0.0166497,     # [28] moving jaw hinge x (m)
    0.0340634,     # [29] moving jaw hinge z (m)
    0.0590645,     # [30] moving jaw length (m)
    1.0486661,     # [31] gripper opening gain (deg / unit)
    -13.8635343,   # [32] gripper closed offset (deg)
], dtype=np.float64)

# Tea box front face geometry (meters, table surface at Z = 0)
W_DOOR = 0.1721157
Z_LB, Z_LT = 0.0115597, 0.1003815
Z_UB, Z_UT = 0.1151105, 0.2070591
H_UP = Z_UT - Z_UB
H_LO = Z_LT - Z_LB
T_WALL = 0.009
T_TOP = 0.012
H_BOX = Z_UT + T_TOP

# Fitted physical parameters (shared across all videos)
PHYS = dict(
    M_box=0.687068,
    m_door=0.233162,
    D_box=0.139851,
    box_com_x=-0.139851 * 0.380011,
    box_com_z=0.105,
    theta_tip=np.radians(45.618102),
    r_com_d=0.035814,
    theta_max=np.radians(58.067023),
    door_fric=0.044897,
    door_damp=0.010717,
    mu_table=0.150,
    mu_table_spin=0.0040,
    hx_h=0.026126,
    hy_h=-0.0095,
    hz_h=0.084244,
    jaw_t=0.0051,
    jaw_w=0.0110,
    mu_grip=2.8,
    jaw_kp=22.0,
    jaw_force=3.5,
    h_rad=0.0050,
    h_stiff=0.006,
    h_span_z=0.006,
    h_slide_max=0.018126,
)

# =============================================================================
# 2. Camera Projection & Start-Pose Fitting
# =============================================================================
def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

def _ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])

def _rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


FX = float(P[0])
CAM_POS = P[1:4]
CAM_YPR = P[4:7]
R_WC = _rz(CAM_YPR[2]) @ _rx(CAM_YPR[1]) @ _ry(CAM_YPR[0]) @ np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
)
CAM_X_MJ = R_WC[0]
CAM_Y_MJ = -R_WC[1]
CAM_FOVY = float(2.0 * np.degrees(np.arctan(240.0 / FX)))


def proj(pts):
    pc = (pts - CAM_POS) @ R_WC.T
    z = np.maximum(pc[..., 2], 0.05)
    return np.stack([FX * pc[..., 0] / z + 319.5, FX * pc[..., 1] / z + 239.5], axis=-1)


def _extract_quad(mask_u8):
    cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 500:
        return None
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    pts = None
    for eps in np.linspace(0.002, 0.12, 120):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            pts = ap.reshape(-1, 2).astype(float)
            break
    if pts is None:
        pts = cv2.boxPoints(cv2.minAreaRect(hull)).astype(float)
    s = pts[np.argsort(pts[:, 0])]
    left = s[:2][np.argsort(s[:2, 1])]
    right = s[2:][np.argsort(s[2:, 1])]
    return np.array([left[0], right[0], right[1], left[1]])


def fit_start_pose(first_bgr, mask_door):
    """Estimate initial resting box pose (bx0, by0, yaw0) on Z=0 from frame 0."""
    m_up = (mask_door > 0).astype(np.uint8)
    qu = _extract_quad(m_up)
    if qu is None:
        return np.array([-0.25, -0.075, 0.05])

    clipped = bool(
        np.any(qu[:, 0] <= 2) or np.any(qu[:, 0] >= 637)
        or np.any(qu[:, 1] <= 2) or np.any(qu[:, 1] >= 477)
    )

    # Optionally incorporate the cyan lower door when clearly visible below qu
    ql = None
    if first_bgr is not None:
        b = first_bgr[:, :, 0].astype(int)
        g = first_bgr[:, :, 1].astype(int)
        r = first_bgr[:, :, 2].astype(int)
        m_lo = ((b - r > 42) & (g - r > 32) & (b > 105)).astype(np.uint8)
        m_lo = cv2.morphologyEx(m_lo, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        m_lo = cv2.morphologyEx(m_lo, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        cnts_l, _ = cv2.findContours(m_lo, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts_l:
            cl = max(cnts_l, key=cv2.contourArea)
            if cv2.contourArea(cl) > 2500:
                comp = cv2.drawContours(np.zeros_like(m_lo), [cl], -1, 1, -1)
                ql_cand = _extract_quad(comp)
                if ql_cand is not None:
                    up_cx, up_cy = qu[:, 0].mean(), qu[:, 1].mean()
                    lo_cx, lo_cy = ql_cand[:, 0].mean(), ql_cand[:, 1].mean()
                    up_w = max(10.0, qu[:, 0].max() - qu[:, 0].min())
                    lo_w = ql_cand[:, 0].max() - ql_cand[:, 0].min()
                    if (lo_cy > up_cy + 40) and (abs(lo_cx - up_cx) < up_w * 0.45) and (0.65 * up_w < lo_w < 1.45 * up_w):
                        ql = ql_cand

    up_loc = np.array([
        [0.0, -W_DOOR / 2, Z_UT],
        [0.0, +W_DOOR / 2, Z_UT],
        [0.0, +W_DOOR / 2, Z_UB],
        [0.0, -W_DOOR / 2, Z_UB],
    ])
    lo_loc = np.array([
        [0.0, -W_DOOR / 2, Z_LT],
        [0.0, +W_DOOR / 2, Z_LT],
        [0.0, +W_DOOR / 2, Z_LB],
        [0.0, -W_DOOR / 2, Z_LB],
    ])

    def res(s):
        bx, by, yaw = s
        rm = _rz(yaw)
        base = np.array([bx, by, 0.0])
        errs = list(((proj(base + up_loc @ rm.T) - qu) * 2.0).ravel())
        if ql is not None:
            errs.extend(((proj(base + lo_loc @ rm.T) - ql) * 1.5).ravel())
        return np.array(errs)

    best_sol = None
    for init in ([-0.25, -0.075, 0.05], [-0.25, 0.0, -0.15], [-0.30, -0.10, 0.25]):
        sol = least_squares(res, init, bounds=([-0.55, -0.35, -1.0], [-0.05, 0.25, 1.0]))
        if best_sol is None or sol.cost < best_sol.cost:
            best_sol = sol
    pose = best_sol.x

    def poly_iou(s):
        bx, by, yaw = np.clip(s, [-0.55, -0.35, -1.0], [-0.05, 0.25, 1.0])
        uv = proj(np.array([bx, by, 0.0]) + up_loc @ _rz(yaw).T).round().astype(np.int32)
        pm = np.zeros((480, 640), dtype=np.uint8)
        cv2.fillConvexPoly(pm, uv, 1)
        inter = int(((pm > 0) & (m_up > 0)).sum())
        union = int(((pm > 0) | (m_up > 0)).sum())
        return inter / max(1, union)

    # If the door clips the image border or has imperfect corner extraction, refine directly on mask IoU
    iou0 = poly_iou(pose)
    if clipped or iou0 < 0.90:
        opt = minimize(lambda s: -poly_iou(s), pose, method="Nelder-Mead", options={"maxfev": 160, "xatol": 1e-4})
        cand = np.clip(opt.x, [-0.55, -0.35, -1.0], [-0.05, 0.25, 1.0])
        if poly_iou(cand) > iou0:
            pose = cand
    return pose


def joints_to_qctrl(j_deg, g_val):
    """Map recorded robot joint angles (deg) and gripper opening to MuJoCo joint targets (rad)."""
    return np.array([
        np.radians(S0 * j_deg[0] + P[7]),
        np.radians(j_deg[1] - 90.0 + P[11]),
        -np.radians(j_deg[2] + P[13]),
        -np.radians(j_deg[3] + P[16]),
        np.radians(S4 * j_deg[4] + P[20]),
        np.radians(P[32] + P[31] * g_val),
    ], dtype=np.float64)


# =============================================================================
# 3. MuJoCo Scene Construction
# =============================================================================
def _lookat_xyaxes(eye, target, up=(0.0, 0.0, 1.0)):
    eye = np.asarray(eye, dtype=float)
    target = np.asarray(target, dtype=float)
    up = np.asarray(up, dtype=float)
    z = eye - target
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return x, y


def _make_bin_sector_vertices(r_bin, half_t=0.0022, x_back=-0.0085):
    pts = [(x_back, 0.002)]
    for ang in np.linspace(0.0, np.pi * 0.5, 10):
        px = min(x_back, -r_bin * np.cos(ang))
        pz = max(0.002, r_bin * np.sin(ang))
        pts.append((px, pz))
    verts = []
    for y in (-half_t, +half_t):
        for px, pz in pts:
            verts.append(f"{px:.5f} {y:.5f} {pz:.5f}")
    return " ".join(verts)


def build_mjcf(phys):
    a1x, a1y, z1 = P[8], P[9], P[10]
    d1y = P[12]
    d2y, L2z = P[14], P[15]
    L3x, L3y, L3z = P[17], P[18], P[19]
    palm_len, palm_hx, palm_hy, jaw_len = P[21], P[22], P[23], P[24]
    fix_xb, fix_xt = P[25], P[26]
    mov_hx, mov_hz, mov_len = P[28], P[29], P[30]

    D_box = phys["D_box"]
    M_box = phys["M_box"]
    m_door = phys["m_door"]
    theta_max = phys["theta_max"]
    theta_tip = phys["theta_tip"]
    r_com_d = phys["r_com_d"]
    x_com_d = -r_com_d * np.sin(theta_tip)
    z_com_d = r_com_d * np.cos(theta_tip)
    door_fric = phys["door_fric"]
    door_damp = phys["door_damp"]
    mu_table = phys["mu_table"]
    mu_table_spin = phys["mu_table_spin"]
    mu_grip = phys["mu_grip"]
    jaw_kp = phys["jaw_kp"]
    jaw_force = phys["jaw_force"]

    fix_dx = fix_xt - fix_xb
    fix_dz = jaw_len
    fix_L = np.hypot(fix_dx, fix_dz)
    fix_ang = np.arctan2(fix_dx, fix_dz)
    fix_mid_x = 0.5 * (fix_xb + fix_xt)
    fix_mid_z = palm_len + 0.5 * jaw_len

    jaw_w_tip = phys["jaw_w"]
    jaw_t_tip = phys["jaw_t"]
    hx_h = phys["hx_h"]
    hy_h = phys["hy_h"]
    hz_h = phys["hz_h"]
    h_rad = phys["h_rad"]
    h_stiff = phys["h_stiff"]
    h_span_z = phys["h_span_z"]
    h_slide_max = phys["h_slide_max"]
    box_com_x = phys["box_com_x"]
    box_com_z = phys["box_com_z"]
    W_out = W_DOOR + 2 * T_WALL

    # Elevated 3/4 front-right overview camera showing full robot, tea box, and grasp contact
    nov_eye = [0.22, -0.44, 0.36]
    nov_tgt = [-0.14, -0.04, 0.11]
    nx, ny = _lookat_xyaxes(nov_eye, nov_tgt)

    r_bin = H_UP * 0.94
    bin_verts = _make_bin_sector_vertices(r_bin, half_t=0.0022, x_back=-0.0085)
    bin_walls = ""
    for y_w, tag in ((-W_DOOR * 0.486, "l"), (+W_DOOR * 0.486, "r"), (-W_DOOR * 0.16, "d1"), (+W_DOOR * 0.16, "d2")):
        bin_walls += (
            f'\n        <geom name="bin_{tag}" type="mesh" mesh="bin_sector" '
            f'pos="0 {y_w:.6f} 0" material="mat_wood_dark" contype="0" conaffinity="0"/>'
        )
    bin_walls += (
        f'\n        <geom name="bin_back" type="box" pos="{-r_bin*0.49:.6f} 0 0.003" '
        f'size="{r_bin*0.43:.6f} {W_DOOR*0.486:.6f} 0.003" material="mat_wood_dark" contype="0" conaffinity="0"/>'
    )

    z_side_mid = 0.5 * (Z_LB + Z_UT)
    z_side_half = 0.5 * (Z_UT - Z_LB)

    return f'''<mujoco model="moss_teabox">
  <compiler angle="radian" coordinate="local" inertiafromgeom="false"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" iterations="80" ls_iterations="25" cone="elliptic" impratio="8"/>
  <visual>
    <headlight diffuse="0.34 0.35 0.37" ambient="0.26 0.27 0.29" specular="0.10 0.10 0.10"/>
    <global offwidth="640" offheight="480"/>
  </visual>
  <default><geom condim="4" solref="0.006 1" solimp="0.92 0.96 0.001"/></default>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.72 0.76 0.82" rgb2="0.54 0.58 0.64" width="128" height="128"/>
    <mesh name="bin_sector" vertex="{bin_verts}"/>
    <material name="mat_table" rgba="0.13 0.15 0.18 1" specular="0.40" shininess="0.32" reflectance="0.04"/>
    <material name="mat_wall_light" rgba="0.73 0.77 0.82 1" specular="0.02" shininess="0.05"/>
    <material name="mat_wall_shade" rgba="0.56 0.59 0.64 1" specular="0.02" shininess="0.05"/>
    <material name="mat_wood" rgba="0.62 0.53 0.41 1" specular="0.05" shininess="0.08"/>
    <material name="mat_wood_inner" rgba="0.22 0.16 0.11 1" specular="0.03" shininess="0.05"/>
    <material name="mat_wood_dark" rgba="0.38 0.25 0.16 1" specular="0.06" shininess="0.08"/>
    <material name="mat_door" rgba="0.64 0.61 0.57 1" specular="0.05" shininess="0.08"/>
    <material name="mat_cyan" rgba="0.35 0.69 0.80 1" specular="0.08" shininess="0.12"/>
    <material name="mat_handle" rgba="0.90 0.89 0.86 1" specular="0.04"/>
    <material name="mat_black" rgba="0.09 0.09 0.10 1" specular="0.25" shininess="0.22"/>
    <material name="mat_silver" rgba="0.80 0.82 0.85 1" specular="0.50" shininess="0.40"/>
    <material name="mat_orange" rgba="0.78 0.30 0.12 1" specular="0.18" shininess="0.18"/>
  </asset>
  <worldbody>
    <light pos="0.20 -0.75 1.10" dir="-0.15 0.55 -0.82" diffuse="0.58 0.59 0.61" specular="0.20 0.20 0.20" castshadow="true"/>
    <light pos="0.60 -0.45 0.55" dir="-0.75 0.45 -0.48" diffuse="0.55 0.56 0.58" specular="0.12 0.12 0.12" castshadow="false"/>
    <light pos="-0.55 -0.35 0.85" dir="0.35 0.25 -0.65" diffuse="0.28 0.29 0.32" specular="0.08 0.08 0.08" castshadow="false"/>
    <camera name="cam" pos="{CAM_POS[0]:.6f} {CAM_POS[1]:.6f} {CAM_POS[2]:.6f}"
            xyaxes="{CAM_X_MJ[0]:.6f} {CAM_X_MJ[1]:.6f} {CAM_X_MJ[2]:.6f} {CAM_Y_MJ[0]:.6f} {CAM_Y_MJ[1]:.6f} {CAM_Y_MJ[2]:.6f}"
            fovy="{CAM_FOVY:.6f}"/>
    <camera name="novel" pos="{nov_eye[0]:.6f} {nov_eye[1]:.6f} {nov_eye[2]:.6f}"
            xyaxes="{nx[0]:.6f} {nx[1]:.6f} {nx[2]:.6f} {ny[0]:.6f} {ny[1]:.6f} {ny[2]:.6f}" fovy="46"/>

    <geom name="table" type="plane" pos="0 0 0" size="1.5 1.5 0.01" rgba="0 0 0 0"
          contype="1" conaffinity="1" friction="{mu_table:.4f} {mu_table_spin:.5f} 0.0001"/>
    <geom name="table_vis" type="box" pos="-0.08 -0.06 -0.012" size="0.52 0.36 0.012" material="mat_table" contype="0" conaffinity="0"/>
    <geom name="wall_back" type="box" pos="-0.10 0.62 0.38" size="1.20 0.01 0.68" material="mat_wall_light" contype="0" conaffinity="0"/>
    <geom name="wall_right" type="box" pos="0.62 0.15 0.38" size="0.01 0.95 0.68" material="mat_wall_shade" contype="0" conaffinity="0"/>

    <body name="arm_base" pos="0 0 0">
      <geom type="box" pos="0 0 0.022" size="0.036 0.030 0.022" material="mat_black" contype="0" conaffinity="0"/>
      <body name="link0" pos="0 0 0">
        <inertial pos="0 0 0.05" mass="0.3" diaginertia="0.001 0.001 0.001"/>
        <joint name="j0" type="hinge" axis="0 0 1" damping="1.0"/>
        <geom type="box" pos="0 0 0.058" size="0.022 0.020 0.032" material="mat_black" contype="0" conaffinity="0"/>
        <body name="link1" pos="{a1x:.6f} {a1y:.6f} {z1:.6f}">
          <inertial pos="0 0 0.06" mass="0.2" diaginertia="0.0005 0.0005 0.0005"/>
          <joint name="j1" type="hinge" axis="0 1 0" damping="1.0"/>
          <geom type="box" pos="0 {d1y*0.5:.6f} 0.060" size="0.015 0.015 0.062" material="mat_black" contype="0" conaffinity="0"/>
          <geom type="cylinder" pos="0 -0.0165 0" euler="1.5708 0 0" size="0.009 0.0015" material="mat_silver" contype="0" conaffinity="0"/>
          <geom type="cylinder" pos="0 +0.0165 0" euler="1.5708 0 0" size="0.009 0.0015" material="mat_silver" contype="0" conaffinity="0"/>
          <body name="link2" pos="0 {d1y:.6f} 0.120">
            <inertial pos="0 0 {L2z*0.5:.6f}" mass="0.18" diaginertia="0.0004 0.0004 0.0004"/>
            <joint name="j2" type="hinge" axis="0 1 0" damping="1.0"/>
            <geom type="box" pos="0 {d2y*0.5:.6f} {L2z*0.5:.6f}" size="0.014 0.014 {L2z*0.5:.6f}" material="mat_black" contype="0" conaffinity="0"/>
            <geom type="cylinder" pos="0 -0.0155 0" euler="1.5708 0 0" size="0.0085 0.0015" material="mat_silver" contype="0" conaffinity="0"/>
            <geom type="cylinder" pos="0 +0.0155 0" euler="1.5708 0 0" size="0.0085 0.0015" material="mat_silver" contype="0" conaffinity="0"/>
            <body name="link3" pos="0 {d2y:.6f} {L2z:.6f}">
              <inertial pos="{L3x*0.5:.6f} {L3y*0.5:.6f} {L3z*0.5:.6f}" mass="0.12" diaginertia="0.0002 0.0002 0.0002"/>
              <joint name="j3" type="hinge" axis="0 1 0" damping="0.8"/>
              <geom type="box" pos="{L3x*0.5:.6f} {L3y*0.5:.6f} {L3z*0.5:.6f}" size="0.024 0.014 0.015" material="mat_black" contype="0" conaffinity="0"/>
              <geom type="cylinder" pos="0 -0.0155 0" euler="1.5708 0 0" size="0.008 0.0015" material="mat_silver" contype="0" conaffinity="0"/>
              <geom type="cylinder" pos="0 +0.0155 0" euler="1.5708 0 0" size="0.008 0.0015" material="mat_silver" contype="0" conaffinity="0"/>
              <body name="wrist_roll" pos="{L3x:.6f} {L3y:.6f} {L3z:.6f}">
                <inertial pos="0 0 0.03" mass="0.12" diaginertia="0.0002 0.0002 0.0002"/>
                <joint name="j4" type="hinge" axis="0 0 1" damping="0.5"/>
                <geom name="palm" type="box" pos="0 0 {palm_len*0.5:.6f}" size="{palm_hx*1.4:.6f} {palm_hy*1.15:.6f} {palm_len*0.52:.6f}" material="mat_orange" contype="0" conaffinity="0"/>
                <geom name="palm_servo" type="box" pos="0.004 0 {palm_len*0.95:.6f}" size="0.011 0.011 0.012" material="mat_black" contype="0" conaffinity="0"/>
                <body name="fixed_jaw_frame" pos="{fix_mid_x:.6f} 0 {fix_mid_z:.6f}" euler="0 {fix_ang:.6f} 0">
                  <geom name="fixed_jaw_base" type="box" pos="0 0 {-fix_L*0.25:.6f}" size="{jaw_t_tip*1.4:.6f} {jaw_w_tip*1.5:.6f} {fix_L*0.25:.6f}"
                        material="mat_orange" contype="0" conaffinity="0"/>
                  <geom name="fixed_jaw_pad" type="box" pos="0 0 {+fix_L*0.12:.6f}" size="{jaw_t_tip:.6f} {jaw_w_tip:.6f} {fix_L*0.36:.6f}"
                        material="mat_orange" contype="2" conaffinity="4" friction="{mu_grip:.3f} 0.05 0.003" solref="0.006 1"/>
                  <geom name="fixed_jaw_boxcol" type="capsule" fromto="0 0 {-fix_L*0.35:.6f} 0 0 {+fix_L*0.42:.6f}" size="0.0032"
                        rgba="0 0 0 0" contype="8" conaffinity="1" friction="0.4 0.01 0.001"/>
                </body>
                <body name="moving_jaw" pos="{mov_hx:.6f} 0 {mov_hz:.6f}">
                  <inertial pos="0 0 {mov_len*0.5:.6f}" mass="0.03" diaginertia="0.00003 0.00003 0.00001"/>
                  <joint name="jaw" type="hinge" axis="0 1 0" damping="0.03"/>
                  <geom name="mov_jaw_base" type="box" pos="0 0 {mov_len*0.25:.6f}" size="{jaw_t_tip*1.4:.6f} {jaw_w_tip*1.5:.6f} {mov_len*0.25:.6f}"
                        material="mat_orange" contype="0" conaffinity="0"/>
                  <geom name="mov_jaw_pad" type="box" pos="0 0 {mov_len*0.62:.6f}" size="{jaw_t_tip:.6f} {jaw_w_tip:.6f} {mov_len*0.36:.6f}"
                        material="mat_orange" contype="2" conaffinity="4" friction="{mu_grip:.3f} 0.05 0.003" solref="0.006 1"/>
                  <geom name="mov_jaw_boxcol" type="capsule" fromto="0 0 {mov_len*0.15:.6f} 0 0 {mov_len*0.92:.6f}" size="0.0032"
                        rgba="0 0 0 0" contype="8" conaffinity="1" friction="0.4 0.01 0.001"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <body name="tea_box" pos="-0.25 -0.08 0.0">
      <freejoint name="box_free"/>
      <inertial pos="{box_com_x:.6f} 0 {box_com_z:.6f}" mass="{M_box:.6f}"
                diaginertia="{M_box*(W_out**2+H_BOX**2)/12:.6f} {M_box*(D_box**2+H_BOX**2)/12:.6f} {M_box*(D_box**2+W_out**2)/12:.6f}"/>
      <geom name="box_bot" type="box" pos="{-D_box*0.5:.6f} 0 {Z_LB*0.5:.6f}" size="{D_box*0.5:.6f} {W_out*0.5:.6f} {Z_LB*0.5:.6f}"
            material="mat_wood" contype="1" conaffinity="9" friction="{mu_table:.4f} {mu_table_spin:.5f} 0.0001"/>
      <geom name="box_top" type="box" pos="{-D_box*0.5:.6f} 0 {Z_UT+T_TOP*0.5:.6f}" size="{D_box*0.5:.6f} {W_out*0.5:.6f} {T_TOP*0.5:.6f}"
            material="mat_wood" contype="1" conaffinity="8"/>
      <geom name="box_back" type="box" pos="{-D_box+0.005:.6f} 0 {z_side_mid:.6f}" size="0.005 {W_DOOR*0.5:.6f} {z_side_half:.6f}" material="mat_wood" contype="0" conaffinity="0"/>
      <geom name="box_left" type="box" pos="{-D_box*0.5:.6f} {-(W_DOOR+T_WALL)*0.5:.6f} {z_side_mid:.6f}" size="{D_box*0.5:.6f} {T_WALL*0.5:.6f} {z_side_half:.6f}" material="mat_wood" contype="0" conaffinity="0"/>
      <geom name="box_right" type="box" pos="{-D_box*0.5:.6f} {+(W_DOOR+T_WALL)*0.5:.6f} {z_side_mid:.6f}" size="{D_box*0.5:.6f} {T_WALL*0.5:.6f} {z_side_half:.6f}" material="mat_wood" contype="0" conaffinity="0"/>
      <geom name="box_mid" type="box" pos="{-D_box*0.5+0.005:.6f} 0 {(Z_LT+Z_UB)*0.5:.6f}" size="{D_box*0.5-0.005:.6f} {W_DOOR*0.5:.6f} {(Z_UB-Z_LT)*0.5:.6f}" material="mat_wood" contype="0" conaffinity="0"/>
      <geom name="box_cavity_bg" type="box" pos="{-D_box+0.011:.6f} 0 {(Z_UB+Z_UT)*0.5:.6f}" size="0.0015 {W_DOOR*0.49:.6f} {H_UP*0.49:.6f}" material="mat_wood_inner" contype="0" conaffinity="0"/>
      <geom name="lower_door" type="box" pos="-0.004 0 {(Z_LB+Z_LT)*0.5:.6f}" size="0.004 {W_DOOR*0.5:.6f} {H_LO*0.5:.6f}" material="mat_cyan" contype="0" conaffinity="0"/>
      <geom name="lower_handle_1" type="capsule" fromto="0 -0.011 {Z_LT-0.007:.6f} 0.024 -0.003 {Z_LT-0.007:.6f}" size="0.0022" material="mat_handle" contype="0" conaffinity="0"/>
      <geom name="lower_handle_2" type="capsule" fromto="0 +0.011 {Z_LT-0.007:.6f} 0.024 +0.003 {Z_LT-0.007:.6f}" size="0.0022" material="mat_handle" contype="0" conaffinity="0"/>
      <geom name="lower_handle_tip" type="capsule" fromto="0.024 -0.003 {Z_LT-0.007:.6f} 0.024 +0.003 {Z_LT-0.007:.6f}" size="0.0022" material="mat_handle" contype="0" conaffinity="0"/>

      <body name="upper_door" pos="0 0 {Z_UB:.6f}">
        <inertial pos="{x_com_d:.6f} 0 {z_com_d:.6f}" mass="{m_door:.6f}"
                  diaginertia="{m_door*(W_DOOR**2+H_UP**2)/12:.6f} {m_door*(H_UP**2*0.6)/4:.6f} {m_door*(W_DOOR**2+H_UP**2*0.5)/12:.6f}"/>
        <joint name="door_hinge" type="hinge" axis="0 1 0" limited="true" range="0 {theta_max:.6f}"
               damping="{door_damp:.6f}" frictionloss="{door_fric:.6f}" solreflimit="0.01 1"/>
        <geom name="door_front" type="box" pos="-0.004 0 {H_UP*0.5:.6f}" size="0.004 {W_DOOR*0.5:.6f} {H_UP*0.5:.6f}"
              material="mat_door" contype="1" conaffinity="8"/>
        {bin_walls}

        <body name="handle" pos="0 {hy_h:.6f} {hz_h:.6f}">
          <inertial pos="{hx_h*0.5:.6f} 0 0" mass="0.004" diaginertia="0.000002 0.000002 0.000002"/>
          <joint name="h_ball" type="ball" stiffness="{h_stiff:.4f}" damping="0.002"/>
          <joint name="h_slide" type="slide" axis="1 0 0" limited="true" range="{-h_slide_max:.6f} 0.0" stiffness="2.0" damping="0.05" solreflimit="0.004 1"/>
          <geom name="h_top" type="capsule" fromto="0 0 {h_span_z:.6f} {hx_h:.6f} 0 {h_span_z*0.4:.6f}" size="0.0022" material="mat_handle" contype="0" conaffinity="0"/>
          <geom name="h_bot" type="capsule" fromto="0 0 {-h_span_z:.6f} {hx_h:.6f} 0 {-h_span_z*0.4:.6f}" size="0.0022" material="mat_handle" contype="0" conaffinity="0"/>
          <geom name="h_bar" type="capsule" fromto="{hx_h:.6f} 0 {-h_span_z*0.5:.6f} {hx_h:.6f} 0 {+h_span_z*0.5:.6f}" size="{h_rad:.6f}"
                material="mat_handle" contype="4" conaffinity="2" friction="{mu_grip:.3f} 0.05 0.003" solref="0.006 1"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="a_j0" joint="j0" kp="150" kv="10" forcerange="-20 20"/>
    <position name="a_j1" joint="j1" kp="150" kv="10" forcerange="-20 20"/>
    <position name="a_j2" joint="j2" kp="150" kv="10" forcerange="-20 20"/>
    <position name="a_j3" joint="j3" kp="120" kv="8"  forcerange="-15 15"/>
    <position name="a_j4" joint="j4" kp="100" kv="6"  forcerange="-12 12"/>
    <position name="a_jaw" joint="jaw" kp="{jaw_kp:.3f}" kv="{jaw_kp*0.08:.4f}" forcerange="{-jaw_force:.3f} {jaw_force:.3f}"/>
  </actuator>
</mujoco>'''


# =============================================================================
# 4. Simulation & Video Encoding
# =============================================================================
def _open_mp4_writer(path, fps=10, width=640, height=480):
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{width}x{height}",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "-",
        "-an",
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "20",
        "-preset", "fast",
        path,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def _close_mp4_writer(proc):
    if proc.stdin is not None:
        proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        raise RuntimeError(f"ffmpeg exited with code {rc}: {err}")


def simulate(in_dir, out_dir, render=False):
    os.makedirs(out_dir, exist_ok=True)
    first_bgr = cv2.imread(os.path.join(in_dir, "first.png"), cv2.IMREAD_COLOR)
    mask_door = cv2.imread(os.path.join(in_dir, "mask_door.png"), cv2.IMREAD_GRAYSCALE)
    rob = np.load(os.path.join(in_dir, "robot.npz"))
    t_arr = np.asarray(rob["t"], dtype=np.float64)
    joints = np.asarray(rob["joints"], dtype=np.float64)
    gripper = np.asarray(rob["gripper"], dtype=np.float64)
    n_frames = len(t_arr)

    bx0, by0, yaw0 = fit_start_pose(first_bgr, mask_door)

    model = mujoco.MjModel.from_xml_string(build_mjcf(PHYS))
    data = mujoco.MjData(model)
    door_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "door_front"))
    geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)
    dt_sim = float(model.opt.timestep)

    door_masks = np.zeros((n_frames, 480, 640), dtype=bool)
    if n_frames == 0:
        np.savez_compressed(os.path.join(out_dir, "masks.npz"), door=door_masks)
        return

    ctrls = np.array([joints_to_qctrl(joints[i], gripper[i]) for i in range(n_frames)], dtype=np.float64)

    # Initialize robot to frame-0 configuration and tea box to fitted resting start pose
    mujoco.mj_resetData(model, data)
    data.qpos[:6] = ctrls[0]
    data.ctrl[:6] = ctrls[0]
    data.qpos[6:9] = [bx0, by0, 0.0]
    data.qpos[9:13] = [np.cos(yaw0 * 0.5), 0.0, 0.0, np.sin(yaw0 * 0.5)]
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, height=480, width=640)
    cam_proc = _open_mp4_writer(os.path.join(out_dir, "camera.mp4")) if render else None
    nov_proc = _open_mp4_writer(os.path.join(out_dir, "novel.mp4")) if render else None

    try:
        for fi in range(n_frames):
            if fi > 0:
                dt_frame = max(0.0, float(t_arr[fi] - t_arr[fi - 1]))
                n_sub = int(round(dt_frame / dt_sim))
                if n_sub > 0:
                    c0, c1 = ctrls[fi - 1], ctrls[fi]
                    for s in range(1, n_sub + 1):
                        alpha = s / n_sub
                        data.ctrl[:6] = (1.0 - alpha) * c0 + alpha * c1
                        mujoco.mj_step(model, data)

            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera="cam")
            seg = renderer.render()
            door_masks[fi] = (seg[:, :, 0] == door_gid) & (seg[:, :, 1] == geom_type)

            if render:
                renderer.disable_segmentation_rendering()
                renderer.update_scene(data, camera="cam")
                cam_proc.stdin.write(renderer.render().tobytes())
                renderer.update_scene(data, camera="novel")
                nov_proc.stdin.write(renderer.render().tobytes())
    finally:
        renderer.close()
        if cam_proc is not None:
            _close_mp4_writer(cam_proc)
        if nov_proc is not None:
            _close_mp4_writer(nov_proc)

    np.savez_compressed(os.path.join(out_dir, "masks.npz"), door=door_masks)


def main():
    parser = argparse.ArgumentParser(description="Pure-physics MuJoCo simulator for the Moss tea-box scene.")
    parser.add_argument("in_dir", help="Input directory containing first.png, mask_door.png, robot.npz")
    parser.add_argument("out_dir", help="Output directory for masks.npz (and optional camera.mp4, novel.mp4)")
    parser.add_argument("--render", action="store_true", help="Also render camera.mp4 and novel.mp4 at 10 fps")
    args = parser.parse_args()
    simulate(args.in_dir, args.out_dir, render=args.render)


if __name__ == "__main__":
    main()
