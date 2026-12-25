#!/usr/bin/env python3
"""Physics simulator for UR5 + WSG-50 Fin Ray gripper hanging a green mug on a wooden mug tree.

Usage:
    python sim.py IN OUT [--render]
"""
import argparse
import os
import sys
import math
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import imageio_ffmpeg
import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R

# ---------------------------------------------------------------------------
# Calibrated scene constants (UR5 base frame, z up, metres)
# ---------------------------------------------------------------------------
IMG_W = 640
IMG_H = 360
FPS = 10

# Camera calibration (OpenCV convention: +x right, +y down, +z forward)
# Load exact values from bundle adjustment on dev/1..3 (see init_camera_constants below)
CAM_PARAMS = dict(
    rvec=None,
    tvec=None,
    fx=377.74,
    cx=320.0,
    cy=180.0,
    t_delay=0.2237,  # seconds: video lags recorded robot state by ~0.224 s
)

# Table surface height in UR5 base frame (grey foam mat on optical breadboard)
Z_TABLE = 0.024

# Mug geometry (tapered thin-walled hollow cup + open rectangular strap handle, flush with rim)
MUG = dict(
    r_bot=0.0397,
    r_top=0.0434,
    h=0.0850,
    wall_t=0.0036,
    bot_t=0.0040,
    n_wall=18,
    han_out=0.0260,
    han_h=0.0660,
    han_w=0.0260,
    han_z0=0.0180,
    han_t=0.0040,
    mass=0.048,
)

# Wooden mug tree geometry (relative to table top z = Z_TABLE)
TREE = dict(
    base_w=0.154,
    base_h=0.015,
    post_w=0.025,
    post_h=0.35,
    branch_r=0.0045,
    # (z_above_base_top, az_deg, el_deg, length)
    branches=[
        (0.1203, 180.0, 25.4, 0.1026),
        (0.1137, 0.0, 24.8, 0.1017),
        (0.1930, 270.0, 17.0, 0.0980),  # front-right hanging branch
        (0.2866, 180.0, 22.0, 0.0988),
    ],
)

# Physics & gripper parameters (tuned on dev/1..3)
PHYS = dict(
    timestep=0.002,
    grip_force=28.0,
    grip_kp=4000.0,
    jaw_armature=0.05,
    jaw_damping=12.0,
    fin_stiff=250.0,
    fin_damp=5.0,
    fin_len=0.096,
    fin_z_hinge=0.124,
    fin_thick=0.006,
    fin_width=0.026,
    jaw_x_bias=0.0,
    jaw_y_bias=-0.006,
    jaw_z_offset=0.0,
    mu_grip=1.2,
    mu_grip_torsion=0.03,
    mu_wood=0.65,
    mu_table=0.65,
    solref_soft_t=0.004,
    solref_soft_d=1.2,
    impratio=10.0,
)

# Standard UR5 DH parameters (verified 0.000000 m error against robot.npz)
UR5_DH = [
    (0.0, 0.089159, math.pi / 2),
    (-0.42500, 0.0, 0.0),
    (-0.39225, 0.0, 0.0),
    (0.0, 0.10915, math.pi / 2),
    (0.0, 0.09465, -math.pi / 2),
    (0.0, 0.0823, 0.0),
]


def init_camera_constants(rvec, tvec, fx, cx, cy, t_delay):
    CAM_PARAMS["rvec"] = np.asarray(rvec, dtype=float)
    CAM_PARAMS["tvec"] = np.asarray(tvec, dtype=float)
    CAM_PARAMS["fx"] = float(fx)
    CAM_PARAMS["cx"] = float(cx)
    CAM_PARAMS["cy"] = float(cy)
    CAM_PARAMS["t_delay"] = float(t_delay)


# ---------------------------------------------------------------------------
# Projection helpers
# ---------------------------------------------------------------------------
def cam_matrices():
    R_cw = R.from_rotvec(CAM_PARAMS["rvec"]).as_matrix()
    t_cw = CAM_PARAMS["tvec"]
    cam_pos = -R_cw.T @ t_cw
    R_mj = R_cw.T @ np.diag([1.0, -1.0, -1.0])
    fovy = math.degrees(2.0 * math.atan((IMG_H / 2.0) / CAM_PARAMS["fx"]))
    return R_cw, t_cw, cam_pos, R_mj, fovy


def project_pts(pts):
    R_cw = R.from_rotvec(CAM_PARAMS["rvec"]).as_matrix()
    t_cw = CAM_PARAMS["tvec"]
    fx, cx, cy = CAM_PARAMS["fx"], CAM_PARAMS["cx"], CAM_PARAMS["cy"]
    pts = np.atleast_2d(pts)
    p = pts @ R_cw.T + t_cw
    z = np.maximum(p[:, 2], 0.05)
    return np.stack([fx * p[:, 0] / z + cx, fx * p[:, 1] / z + cy], axis=1)


def ray_intersect_z(uv, z_val):
    R_cw = R.from_rotvec(CAM_PARAMS["rvec"]).as_matrix()
    t_cw = CAM_PARAMS["tvec"]
    cam_pos = -R_cw.T @ t_cw
    fx, cx, cy = CAM_PARAMS["fx"], CAM_PARAMS["cx"], CAM_PARAMS["cy"]
    d_cam = np.array([(uv[0] - cx) / fx, (uv[1] - cy) / fx, 1.0])
    d_w = R_cw.T @ d_cam
    t = (z_val - cam_pos[2]) / d_w[2]
    return cam_pos + t * d_w


def mat_to_quat_wxyz(mat):
    q = R.from_matrix(mat).as_quat()  # xyzw
    return np.array([q[3], q[0], q[1], q[2]])


def ur5_link_transforms(q):
    Ts = [np.eye(4)]
    T = np.eye(4)
    for qi, (a, d, al) in zip(q, UR5_DH):
        c, s = math.cos(qi), math.sin(qi)
        ca, sa = math.cos(al), math.sin(al)
        A = np.array([
            [c, -s * ca, s * sa, a * c],
            [s, c * ca, -c * sa, a * s],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0],
        ])
        T = T @ A
        Ts.append(T.copy())
    return Ts


# ---------------------------------------------------------------------------
# Initial-frame pose fitting (mug + mug tree from first.png & mask_mug.png)
# ---------------------------------------------------------------------------
def render_mug_silhouette(pos, yaw, y0, y1, x0, x1):
    cs, sn = math.cos(yaw), math.sin(yaw)
    rot = np.array([[cs, -sn, 0.0], [sn, cs, 0.0], [0.0, 0.0, 1.0]])
    rb, rt, h = MUG["r_bot"], MUG["r_top"], MUG["h"]
    ho, hh, hw, hz0, ht = MUG["han_out"], MUG["han_h"], MUG["han_w"] / 2.0, MUG["han_z0"], MUG["han_t"]
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    ang = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    pb = np.stack([rb * np.cos(ang), rb * np.sin(ang), np.zeros_like(ang)], axis=1)
    pt = np.stack([rt * np.cos(ang), rt * np.sin(ang), np.full_like(ang, h)], axis=1)
    all_uv = np.round(project_pts(np.vstack([pb, pt]) @ rot.T + pos)).astype(np.int32) - [x0, y0]
    cv2.fillConvexPoly(mask, cv2.convexHull(all_uv), 255)
    rb_h = rb + (rt - rb) * (hz0 / h)
    rt_h = rb + (rt - rb) * ((hz0 + hh) / h)

    def add_box(xa, xb, ya, yb, za, zb):
        vs = np.array([[x, y, z] for x in (xa, xb) for y in (ya, yb) for z in (za, zb)])
        uv = np.round(project_pts(vs @ rot.T + pos)).astype(np.int32) - [x0, y0]
        cv2.fillConvexPoly(mask, cv2.convexHull(uv), 255)

    add_box(-(rt_h + ho), -rt_h + 0.004, -hw, hw, hz0 + hh - ht, hz0 + hh)
    add_box(-(rb_h + ho * 0.9), -rb_h + 0.004, -hw, hw, hz0, hz0 + ht)
    vs = np.array([
        [-(rb_h + ho * 0.9), -hw, hz0], [-(rb_h + ho * 0.9), hw, hz0],
        [-(rb_h + ho * 0.9 - ht), -hw, hz0], [-(rb_h + ho * 0.9 - ht), hw, hz0],
        [-(rt_h + ho), -hw, hz0 + hh], [-(rt_h + ho), hw, hz0 + hh],
        [-(rt_h + ho - ht), -hw, hz0 + hh], [-(rt_h + ho - ht), hw, hz0 + hh],
    ])
    uv = np.round(project_pts(vs @ rot.T + pos)).astype(np.int32) - [x0, y0]
    cv2.fillConvexPoly(mask, cv2.convexHull(uv), 255)
    return mask > 0


def fit_mug_pose(mask_mug):
    ys, xs = np.where(mask_mug)
    y0 = max(0, int(ys.min()) - 14)
    y1 = min(IMG_H, int(ys.max()) + 14)
    x0 = max(0, int(xs.min()) - 14)
    x1 = min(IMG_W, int(xs.max()) + 14)
    tgt = mask_mug[y0:y1, x0:x1]

    p_est = ray_intersect_z([xs.mean(), ys.mean()], Z_TABLE + MUG["h"] * 0.5)
    mx0, my0 = float(p_est[0]), float(p_est[1])

    # Global yaw sweep (360 deg)
    best = (-1.0, 0.0)
    for yaw_deg in range(-180, 180, 15):
        yw = math.radians(yaw_deg)
        pr = render_mug_silhouette(np.array([mx0, my0, Z_TABLE]), yw, y0, y1, x0, x1)
        iou = (pr & tgt).sum() / max((pr | tgt).sum(), 1)
        if iou > best[0]:
            best = (iou, yw)

    x_init = np.array([mx0, my0, best[1]])
    simplex = np.array([
        x_init,
        x_init + [0.015, 0.0, 0.0],
        x_init + [0.0, 0.015, 0.0],
        x_init + [0.0, 0.0, 0.25],
    ])

    def loss(p):
        pr = render_mug_silhouette(np.array([p[0], p[1], Z_TABLE]), p[2], y0, y1, x0, x1)
        return 1.0 - (pr & tgt).sum() / max((pr | tgt).sum(), 1)

    res = minimize(loss, x_init, method="Nelder-Mead", options={"initial_simplex": simplex, "maxiter": 250})
    return float(res.x[0]), float(res.x[1]), float(res.x[2]), float(1.0 - res.fun)


def fit_tree_pose(first_bgr, mask_mug):
    b = first_bgr[:, :, 0].astype(np.int16)
    g = first_bgr[:, :, 1].astype(np.int16)
    r = first_bgr[:, :, 2].astype(np.int16)
    # Bright wood top-of-base mask (excludes grey mat reflections)
    top = (r > 185) & (g > 165) & (b > 110) & ((r - b) > 10)
    glare = (r > 215) & (g > 210) & (b > 190)
    m = (top | glare) & (~mask_mug)
    # Keep region where wooden mug tree base can sit on table (exclude white wall left/top corner and robot top-right)
    m_u8 = m.astype(np.uint8)
    m_u8[:80, :] = 0
    m_u8[:, :100] = 0
    m_u8[:, 520:] = 0
    m_u8[260:, :] = 0
    k = np.ones((3, 3), np.uint8)
    m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, k)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m_u8)
    if n <= 1:
        return -0.629, -0.068, 0.0, 0.0
    # Largest bright wooden blob on table = square base top face
    best_k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    base_mask = lab == best_k
    ys, xs = np.where(base_mask)
    y0 = max(0, int(ys.min()) - 15)
    y1 = min(IMG_H, int(ys.max()) + 15)
    x0 = max(0, int(xs.min()) - 15)
    x1 = min(IMG_W, int(xs.max()) + 15)
    tgt = base_mask[y0:y1, x0:x1]

    z_top = Z_TABLE + TREE["base_h"]
    p_est = ray_intersect_z([xs.mean(), ys.mean()], z_top)
    tx0, ty0 = float(p_est[0]), float(p_est[1])
    hw = TREE["base_w"] / 2.0

    def render_top(tx, ty, yaw):
        cs, sn = math.cos(yaw), math.sin(yaw)
        Rz = np.array([[cs, -sn, 0.0], [sn, cs, 0.0], [0.0, 0.0, 1.0]])
        corners = np.array([[-hw, -hw, 0.0], [hw, -hw, 0.0], [hw, hw, 0.0], [-hw, hw, 0.0]])
        uv = np.round(project_pts(corners @ Rz.T + np.array([tx, ty, z_top]))).astype(np.int32) - [x0, y0]
        out = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillConvexPoly(out, uv, 255)
        return out > 0

    best = (-1.0, 0.0)
    for yaw_deg in range(-45, 46, 5):
        yw = math.radians(yaw_deg)
        pr = render_top(tx0, ty0, yw)
        iou = (pr & tgt).sum() / max((pr | tgt).sum(), 1)
        if iou > best[0]:
            best = (iou, yw)

    x_init = np.array([tx0, ty0, best[1]])
    simplex = np.array([
        x_init,
        x_init + [0.015, 0.0, 0.0],
        x_init + [0.0, 0.015, 0.0],
        x_init + [0.0, 0.0, 0.12],
    ])

    def loss(p):
        pr = render_top(p[0], p[1], p[2])
        return 1.0 - (pr & tgt).sum() / max((pr | tgt).sum(), 1)

    res = minimize(loss, x_init, method="Nelder-Mead", options={"initial_simplex": simplex, "maxiter": 250})
    tx, ty, yaw0 = float(res.x[0]), float(res.x[1]), float(res.x[2])

    # Disambiguate 90-degree square symmetry using branch wood pixels above the base
    hsv = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2HSV)
    wood_br = (hsv[:, :, 0] >= 10) & (hsv[:, :, 0] <= 32) & (hsv[:, :, 1] >= 40) & (hsv[:, :, 2] >= 120) & (~mask_mug)
    best_yaw = yaw0
    best_hits = -1
    for k90 in range(4):
        yw = yaw0 + k90 * (math.pi / 2.0)
        cs, sn = math.cos(yw), math.sin(yw)
        Rz = np.array([[cs, -sn, 0.0], [sn, cs, 0.0], [0.0, 0.0, 1.0]])
        hits = 0
        for zb, az_d, el_d, ln in TREE["branches"]:
            az, el = math.radians(az_d), math.radians(el_d)
            d = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
            for frac in (0.45, 0.65, 0.85):
                pw = (np.array([0.0, 0.0, zb]) + frac * ln * d) @ Rz.T + np.array([tx, ty, z_top])
                u, v = np.round(project_pts(pw)[0]).astype(int)
                if 0 <= u < IMG_W and 0 <= v < IMG_H and wood_br[v, u]:
                    hits += 1
        if hits > best_hits:
            best_hits = hits
            best_yaw = yw
    return tx, ty, best_yaw, float(1.0 - res.fun)


# ---------------------------------------------------------------------------
# MuJoCo XML builder
# ---------------------------------------------------------------------------
def build_xml(mug_pose, tree_pose, include_arm=True):
    mx, my, myaw = mug_pose
    tx, ty, tyaw = tree_pose
    _, _, cam_pos, R_mj, fovy = cam_matrices()
    cam_quat = mat_to_quat_wxyz(R_mj)

    # Novel viewpoint (front-right, slightly lower, unobstructed view of grasp, hang, and UR5 arm)
    novel_eye = np.array([-0.22, -0.78, 0.38])
    novel_tgt = np.array([-0.55, -0.24, 0.16])
    z_b = novel_eye - novel_tgt
    z_b /= np.linalg.norm(z_b)
    x_b = np.cross(np.array([0.0, 0.0, 1.0]), z_b)
    x_b /= np.linalg.norm(x_b)
    y_b = np.cross(z_b, x_b)
    novel_quat = mat_to_quat_wxyz(np.column_stack([x_b, y_b, z_b]))

    rb, rt, h = MUG["r_bot"], MUG["r_top"], MUG["h"]
    wt, bt = MUG["wall_t"], MUG["bot_t"]
    nw = MUG["n_wall"]
    ho, hh, hw, hz0, ht = MUG["han_out"], MUG["han_h"], MUG["han_w"] / 2.0, MUG["han_z0"], MUG["han_t"]
    slope = math.atan2(rt - rb, h)
    r_mid = 0.5 * (rb + rt)
    wall_len = math.hypot(h - 0.002, rt - rb)
    seg_w = 2.0 * math.pi * r_mid / nw * 1.06

    mug_geoms = []
    # Bottom disk
    mug_geoms.append(
        f'<geom name="mug_bot" type="cylinder" pos="0 0 {bt/2:.5f}" size="{rb:.5f} {bt/2:.5f}" '
        f'class="mug" rgba="0.56 0.85 0.34 1"/>'
    )
    # Tapered hollow wall segments
    for i in range(nw):
        ang = 2.0 * math.pi * i / nw
        cx_ = r_mid * math.cos(ang)
        cy_ = r_mid * math.sin(ang)
        cz_ = 0.5 * (h + 0.002)
        # Rotate segment around z by ang, then tilt around local y by slope
        R_seg = R.from_euler("z", ang).as_matrix() @ R.from_euler("y", slope).as_matrix()
        qs = mat_to_quat_wxyz(R_seg)
        mug_geoms.append(
            f'<geom name="mug_w{i}" type="box" pos="{cx_:.5f} {cy_:.5f} {cz_:.5f}" '
            f'quat="{qs[0]:.6f} {qs[1]:.6f} {qs[2]:.6f} {qs[3]:.6f}" '
            f'size="{wt/2:.5f} {seg_w/2:.5f} {wall_len/2:.5f}" class="mug" rgba="0.56 0.85 0.34 1"/>'
        )
    # Open rectangular C-handle on local -x
    rb_h = rb + (rt - rb) * (hz0 / h)
    rt_h = rb + (rt - rb) * ((hz0 + hh) / h)
    x_top_in = -rt_h + 0.002
    x_top_out = -(rt_h + ho)
    x_bot_in = -rb_h + 0.002
    x_bot_out = -(rb_h + ho * 0.9)
    # Top bar
    mug_geoms.append(
        f'<geom name="mug_ht" type="box" pos="{0.5*(x_top_in+x_top_out):.5f} 0 {hz0+hh-ht/2:.5f}" '
        f'size="{0.5*abs(x_top_in-x_top_out):.5f} {hw:.5f} {ht/2:.5f}" class="mug" rgba="0.56 0.85 0.34 1"/>'
    )
    # Bottom bar
    mug_geoms.append(
        f'<geom name="mug_hb" type="box" pos="{0.5*(x_bot_in+x_bot_out):.5f} 0 {hz0+ht/2:.5f}" '
        f'size="{0.5*abs(x_bot_in-x_bot_out):.5f} {hw:.5f} {ht/2:.5f}" class="mug" rgba="0.56 0.85 0.34 1"/>'
    )
    # Outer slanted bar
    p_bot = np.array([x_bot_out + ht / 2.0, 0.0, hz0 + ht / 2.0])
    p_top = np.array([x_top_out + ht / 2.0, 0.0, hz0 + hh - ht / 2.0])
    dv = p_top - p_bot
    h_out_len = float(np.linalg.norm(dv))
    tilt_h = math.atan2(dv[0], dv[2])
    qh = mat_to_quat_wxyz(R.from_euler("y", tilt_h).as_matrix())
    mp_h = 0.5 * (p_bot + p_top)
    mug_geoms.append(
        f'<geom name="mug_ho" type="box" pos="{mp_h[0]:.5f} 0 {mp_h[2]:.5f}" '
        f'quat="{qh[0]:.6f} {qh[1]:.6f} {qh[2]:.6f} {qh[3]:.6f}" '
        f'size="{ht/2:.5f} {hw:.5f} {h_out_len/2:.5f}" class="mug" rgba="0.56 0.85 0.34 1"/>'
    )

    # Mug mass normalization via explicit density computed from volume? Easier: uniform per-geom density
    # scaled so total mass matches MUG["mass"]! We'll simply set mass on geom XML after rough volume or use density.
    # Total surface area approx: bot + wall + handle ~ 0.005 + 0.022 + 0.004 = 0.031 m^2; vol ~ 0.00010 m^3.
    mug_density = MUG["mass"] / 0.00011

    # Wooden mug tree geoms
    bh = TREE["base_h"]
    bw = TREE["base_w"]
    pw = TREE["post_w"]
    ph = TREE["post_h"]
    br = TREE["branch_r"]
    tree_geoms = [
        f'<geom name="tree_base" type="box" pos="0 0 {bh/2:.5f}" size="{bw/2:.5f} {bw/2:.5f} {bh/2:.5f}" class="wood"/>',
        f'<geom name="tree_post" type="box" pos="0 0 {bh+ph/2:.5f}" size="{pw/2:.5f} {pw/2:.5f} {ph/2:.5f}" class="wood"/>',
    ]
    for i, (zb, az_deg, el_deg, ln) in enumerate(TREE["branches"]):
        az, el = math.radians(az_deg), math.radians(el_deg)
        d = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        p0 = np.array([0.0, 0.0, bh + zb])
        p1 = p0 + d * ln
        tree_geoms.append(
            f'<geom name="tree_b{i}" type="capsule" fromto="{p0[0]:.5f} {p0[1]:.5f} {p0[2]:.5f} '
            f'{p1[0]:.5f} {p1[1]:.5f} {p1[2]:.5f}" size="{br:.5f}" class="wood"/>'
        )

    # Visual-only UR5 arm bodies (mocap, updated per render frame)
    arm_xml = ""
    if include_arm:
        arm_xml = """
        <body name="ur5_base" pos="0 0 0">
          <geom type="cylinder" pos="0 0 0.015" size="0.075 0.015" rgba="0.55 0.57 0.60 1" contype="0" conaffinity="0"/>
          <geom type="cylinder" pos="0 0 0.060" size="0.060 0.045" rgba="0.32 0.34 0.37 1" contype="0" conaffinity="0"/>
        </body>
        <body name="ur5_l1" mocap="true"><geom name="ur5_g1" type="capsule" size="0.050 0.1" rgba="0.34 0.36 0.39 1" contype="0" conaffinity="0"/></body>
        <body name="ur5_l2" mocap="true"><geom name="ur5_g2" type="capsule" size="0.043 0.1" rgba="0.60 0.62 0.65 1" contype="0" conaffinity="0"/></body>
        <body name="ur5_l3" mocap="true"><geom name="ur5_g3" type="capsule" size="0.036 0.1" rgba="0.60 0.62 0.65 1" contype="0" conaffinity="0"/></body>
        <body name="ur5_l4" mocap="true"><geom name="ur5_g4" type="capsule" size="0.032 0.05" rgba="0.45 0.47 0.50 1" contype="0" conaffinity="0"/></body>
        <body name="ur5_l5" mocap="true"><geom name="ur5_g5" type="capsule" size="0.032 0.05" rgba="0.45 0.47 0.50 1" contype="0" conaffinity="0"/></body>
        <body name="ur5_l6" mocap="true"><geom name="ur5_g6" type="capsule" size="0.034 0.04" rgba="0.36 0.38 0.41 1" contype="0" conaffinity="0"/></body>
        <body name="ur5_j2" mocap="true"><geom type="cylinder" size="0.054 0.045" rgba="0.58 0.79 0.87 1" contype="0" conaffinity="0"/></body>
        <body name="ur5_j3" mocap="true"><geom type="cylinder" size="0.047 0.042" rgba="0.58 0.79 0.87 1" contype="0" conaffinity="0"/></body>
        <body name="ur5_j4" mocap="true"><geom type="cylinder" size="0.041 0.038" rgba="0.58 0.79 0.87 1" contype="0" conaffinity="0"/></body>
        <body name="ur5_j5" mocap="true"><geom type="cylinder" size="0.041 0.038" rgba="0.58 0.79 0.87 1" contype="0" conaffinity="0"/></body>
        <body name="ur5_j6" mocap="true"><geom type="cylinder" size="0.038 0.024" rgba="0.36 0.38 0.41 1" contype="0" conaffinity="0"/></body>
        """

    fl = PHYS["fin_len"]
    fzh = PHYS["fin_z_hinge"]
    ft = PHYS["fin_thick"]
    fw = PHYS["fin_width"]
    yb = PHYS["jaw_y_bias"]
    xb = PHYS["jaw_x_bias"]
    zb = PHYS["jaw_z_offset"]
    fg = PHYS["grip_force"]
    kp = PHYS["grip_kp"]
    ks = PHYS["fin_stiff"]
    kd = PHYS["fin_damp"]
    mug_q = mat_to_quat_wxyz(R.from_euler("z", myaw).as_matrix())
    tree_q = mat_to_quat_wxyz(R.from_euler("z", tyaw).as_matrix())

    xml = f"""<mujoco model="ur5_mug_hang">
  <option timestep="{PHYS['timestep']}" gravity="0 0 -9.81" integrator="implicitfast"
          impratio="{PHYS['impratio']}" cone="elliptic" noslip_iterations="3" iterations="60"/>
  <visual>
    <global offwidth="{IMG_W}" offheight="{IMG_H}"/>
    <headlight ambient="0.46 0.46 0.45" diffuse="0.52 0.52 0.50" specular="0.14 0.14 0.14"/>
    <map znear="0.15" zfar="4.5" shadowclip="1.4"/>
    <quality shadowsize="4096"/>
  </visual>
  <default>
    <geom friction="0.7 0.005 0.0001" condim="4" solref="{PHYS['solref_soft_t']} {PHYS['solref_soft_d']}" solimp="0.95 0.99 0.0005"/>
    <default class="mug">
      <geom density="{mug_density:.1f}" condim="4" friction="{PHYS['mu_grip']} {PHYS['mu_grip_torsion']} 0.0002"
            solref="{PHYS['solref_soft_t']} {PHYS['solref_soft_d']}" solimp="0.95 0.99 0.0005"/>
    </default>
    <default class="wood">
      <geom rgba="0.86 0.72 0.46 1" condim="4" friction="{PHYS['mu_wood']} 0.005 0.0001"
            solref="0.004 1.0" solimp="0.95 0.99 0.0005"/>
    </default>
    <default class="finger">
      <geom rgba="0.95 0.43 0.10 1" condim="4" friction="{PHYS['mu_grip']} {PHYS['mu_grip_torsion']} 0.0002"
            solref="{PHYS['solref_soft_t']} {PHYS['solref_soft_d']}" solimp="0.95 0.99 0.0005" mass="0.015"/>
    </default>
  </default>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" width="256" height="256"
             rgb1="0.88 0.89 0.90" rgb2="0.72 0.74 0.76"/>
    <texture name="mat_tex" type="2d" builtin="flat" width="64" height="64"
             rgb1="0.37 0.37 0.36" rgb2="0.37 0.37 0.36"/>
    <material name="mat_mtl" texture="mat_tex" reflectance="0.01" shininess="0.08" specular="0.06"/>
    <material name="blue_tbl" rgba="0.22 0.37 0.49 1" reflectance="0.04" shininess="0.2"/>
  </asset>
  <worldbody>
    <light pos="-0.35 -0.45 2.1" dir="0.15 0.18 -1" diffuse="0.68 0.68 0.66" specular="0.20 0.20 0.20" castshadow="true"/>
    <light pos="0.35 -0.95 1.3" dir="-0.3 0.5 -0.8" diffuse="0.28 0.28 0.30" castshadow="false"/>

    <camera name="main" pos="{cam_pos[0]:.5f} {cam_pos[1]:.5f} {cam_pos[2]:.5f}"
            quat="{cam_quat[0]:.6f} {cam_quat[1]:.6f} {cam_quat[2]:.6f} {cam_quat[3]:.6f}" fovy="{fovy:.4f}"/>
    <camera name="novel" pos="{novel_eye[0]:.5f} {novel_eye[1]:.5f} {novel_eye[2]:.5f}"
            quat="{novel_quat[0]:.6f} {novel_quat[1]:.6f} {novel_quat[2]:.6f} {novel_quat[3]:.6f}" fovy="48"/>

    <!-- Optical breadboard table (under UR5 base at z=0) + grey foam mat surface at z=Z_TABLE -->
    <geom name="blue_table" type="box" pos="-0.35 -0.25 -0.02" size="0.90 0.85 0.02"
          material="blue_tbl" contype="0" conaffinity="0"/>
    <geom name="table_mat" type="box" pos="-0.60 -0.35 {Z_TABLE - 0.006:.5f}" size="0.65 0.65 0.006"
          material="mat_mtl" friction="{PHYS['mu_table']} 0.005 0.0001"/>

    <!-- Wooden mug tree (taped to mat) -->
    <body name="mug_tree" pos="{tx:.5f} {ty:.5f} {Z_TABLE:.5f}"
          quat="{tree_q[0]:.6f} {tree_q[1]:.6f} {tree_q[2]:.6f} {tree_q[3]:.6f}">
      {''.join(tree_geoms)}
    </body>

    <!-- Green plastic mug (free body) -->
    <body name="mug" pos="{mx:.5f} {my:.5f} {Z_TABLE + 0.0005:.5f}"
          quat="{mug_q[0]:.6f} {mug_q[1]:.6f} {mug_q[2]:.6f} {mug_q[3]:.6f}">
      <freejoint name="mug_free"/>
      {''.join(mug_geoms)}
    </body>

    {arm_xml}

    <!-- Dynamic robot flange welded to mocap target (preserves real contact velocities) -->
    <body name="flange_target" mocap="true" pos="-0.3 -0.1 0.7"/>
    <body name="flange" pos="-0.3 -0.1 0.7">
      <freejoint name="flange_free"/>
      <inertial pos="0 0 0.05" mass="2.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="flange_ring" type="cylinder" pos="0 0 0.008" size="0.038 0.008" rgba="0.72 0.74 0.76 1" contype="0" conaffinity="0"/>
      <geom name="wsg_body" type="box" pos="{xb:.5f} {yb:.5f} {0.044+zb:.5f}" size="0.072 0.026 0.032" rgba="0.22 0.22 0.23 1" contype="0" conaffinity="0"/>

      <!-- Left jaw (+x local) -->
      <body name="jaw_L" pos="{xb:.5f} {yb:.5f} {zb:.5f}">
        <joint name="slide_L" type="slide" axis="1 0 0" range="0.0 0.062" damping="{PHYS['jaw_damping']}" armature="{PHYS['jaw_armature']}"/>
        <geom name="mount_L" type="box" pos="0.011 0 0.100" size="0.011 0.016 0.026" rgba="0.93 0.93 0.92 1" mass="0.05" contype="0" conaffinity="0"/>
        <body name="fin_L" pos="0.0 0 {fzh:.5f}">
          <joint name="hinge_L" type="hinge" axis="0 1 0" range="-0.05 0.45" stiffness="{ks}" damping="{kd}"/>
          <!-- Inner contact pad flush at x=0 when hinge=0, slide_L=0 -->
          <geom name="fin_L_pad" type="box" pos="{ft/2:.5f} 0 {fl/2:.5f}" size="{ft/2:.5f} {fw/2:.5f} {fl/2:.5f}" class="finger"/>
          <geom name="fin_L_tip" type="capsule" fromto="{ft/2:.5f} {-fw/2+0.003:.5f} {fl:.5f} {ft/2:.5f} {fw/2-0.003:.5f} {fl:.5f}" size="{ft/2:.5f}" class="finger"/>
          <!-- Visual tapered Fin Ray backing wedge -->
          <geom name="fin_L_vis" type="box" pos="{ft+0.0035:.5f} 0 {fl*0.30:.5f}" quat="0.994 0 -0.110 0" size="0.0045 {fw*0.48:.5f} {fl*0.32:.5f}" rgba="0.93 0.41 0.09 1" contype="0" conaffinity="0"/>
        </body>
      </body>

      <!-- Right jaw (-x local) -->
      <body name="jaw_R" pos="{xb:.5f} {yb:.5f} {zb:.5f}">
        <joint name="slide_R" type="slide" axis="-1 0 0" range="0.0 0.062" damping="{PHYS['jaw_damping']}" armature="{PHYS['jaw_armature']}"/>
        <geom name="mount_R" type="box" pos="-0.011 0 0.100" size="0.011 0.016 0.026" rgba="0.93 0.93 0.92 1" mass="0.05" contype="0" conaffinity="0"/>
        <body name="fin_R" pos="0.0 0 {fzh:.5f}">
          <joint name="hinge_R" type="hinge" axis="0 -1 0" range="-0.05 0.45" stiffness="{ks}" damping="{kd}"/>
          <geom name="fin_R_pad" type="box" pos="{-ft/2:.5f} 0 {fl/2:.5f}" size="{ft/2:.5f} {fw/2:.5f} {fl/2:.5f}" class="finger"/>
          <geom name="fin_R_tip" type="capsule" fromto="{-ft/2:.5f} {-fw/2+0.003:.5f} {fl:.5f} {-ft/2:.5f} {fw/2-0.003:.5f} {fl:.5f}" size="{ft/2:.5f}" class="finger"/>
          <geom name="fin_R_vis" type="box" pos="{-ft-0.0035:.5f} 0 {fl*0.30:.5f}" quat="0.994 0 0.110 0" size="0.0045 {fw*0.48:.5f} {fl*0.32:.5f}" rgba="0.93 0.41 0.09 1" contype="0" conaffinity="0"/>
        </body>
      </body>
    </body>
  </worldbody>

  <contact>
    <exclude body1="fin_L" body2="fin_R"/>
  </contact>

  <equality>
    <weld body1="flange_target" body2="flange" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>
  </equality>

  <actuator>
    <position name="act_L" joint="slide_L" kp="{kp}" forcerange="-{fg} {fg}" ctrlrange="0 0.062"/>
    <position name="act_R" joint="slide_R" kp="{kp}" forcerange="-{fg} {fg}" ctrlrange="0 0.062"/>
  </actuator>
</mujoco>"""
    return xml


def _place_capsule_mocap(data, mid, p0, p1):
    d = p1 - p0
    L = float(np.linalg.norm(d))
    data.mocap_pos[mid] = 0.5 * (p0 + p1)
    if L < 1e-6:
        data.mocap_quat[mid] = [1, 0, 0, 0]
        return L
    z = d / L
    ref = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = np.cross(ref, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    data.mocap_quat[mid] = mat_to_quat_wxyz(np.column_stack([x, y, z]))
    return L


def update_ur5_visual(model, data, q):
    Ts = ur5_link_transforms(q)
    ps = [T[:3, 3] for T in Ts]
    # Links
    for name, gname, p0, p1 in [
        ("ur5_l1", "ur5_g1", ps[0], ps[1]),
        ("ur5_l2", "ur5_g2", ps[1], ps[2]),
        ("ur5_l3", "ur5_g3", ps[2], ps[3]),
        ("ur5_l4", "ur5_g4", ps[3], ps[4]),
        ("ur5_l5", "ur5_g5", ps[4], ps[5]),
        ("ur5_l6", "ur5_g6", ps[5], ps[6]),
    ]:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            return
        mid = model.body_mocapid[bid]
        L = _place_capsule_mocap(data, mid, p0, p1)
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
        model.geom_size[gid, 1] = max(L * 0.5, 0.005)
    # Joint cylinders
    for name, Ti in [
        ("ur5_j2", Ts[1]),
        ("ur5_j3", Ts[2]),
        ("ur5_j4", Ts[3]),
        ("ur5_j5", Ts[4]),
        ("ur5_j6", Ts[5]),
    ]:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        mid = model.body_mocapid[bid]
        data.mocap_pos[mid] = Ti[:3, 3]
        data.mocap_quat[mid] = mat_to_quat_wxyz(Ti[:3, :3])


# ---------------------------------------------------------------------------
# Trajectory interpolation (continuous with camera delay)
# ---------------------------------------------------------------------------
class RobotTraj:
    def __init__(self, robot_npz):
        self.t = np.asarray(robot_npz["t"], dtype=float)
        self.hand = np.asarray(robot_npz["hand"], dtype=float)
        self.hand_rot = np.asarray(robot_npz["hand_rot"], dtype=float)
        self.joints = np.asarray(robot_npz["joints"], dtype=float)
        self.gripper = np.asarray(robot_npz["gripper"], dtype=float)
        # Consistent quaternion signs for fast slerp/lerp
        qs = R.from_matrix(self.hand_rot).as_quat()
        for k in range(1, len(qs)):
            if np.dot(qs[k], qs[k - 1]) < 0:
                qs[k] = -qs[k]
        self.quats = qs

    def sample(self, t_sec):
        tc = float(np.clip(t_sec, self.t[0], self.t[-1]))
        idx = int(np.searchsorted(self.t, tc, side="right")) - 1
        idx = max(0, min(idx, len(self.t) - 2))
        dt = self.t[idx + 1] - self.t[idx]
        a = (tc - self.t[idx]) / dt if dt > 1e-9 else 0.0
        h = (1.0 - a) * self.hand[idx] + a * self.hand[idx + 1]
        q = (1.0 - a) * self.quats[idx] + a * self.quats[idx + 1]
        q /= np.linalg.norm(q)
        g = (1.0 - a) * self.gripper[idx] + a * self.gripper[idx + 1]
        j = (1.0 - a) * self.joints[idx] + a * self.joints[idx + 1]
        return h, np.array([q[3], q[0], q[1], q[2]]), float(g), j


# ---------------------------------------------------------------------------
# Main simulation runner
# ---------------------------------------------------------------------------
def simulate(in_dir, out_dir, render=False, verbose=False):
    os.makedirs(out_dir, exist_ok=True)
    first_bgr = cv2.imread(os.path.join(in_dir, "first.png"))
    mask_mug0 = cv2.imread(os.path.join(in_dir, "mask_mug.png"), cv2.IMREAD_GRAYSCALE) > 127
    robot_npz = np.load(os.path.join(in_dir, "robot.npz"))
    traj = RobotTraj(robot_npz)
    n_frames = len(traj.t)

    # Fit start poses from first frame
    mx, my, myaw, mug_iou = fit_mug_pose(mask_mug0)
    tx, ty, tyaw, tree_iou = fit_tree_pose(first_bgr, mask_mug0)
    if verbose:
        print(f"  fit mug:  xy=({mx:.4f},{my:.4f}) yaw={math.degrees(myaw):+.1f}deg IoU={mug_iou:.4f}")
        print(f"  fit tree: xy=({tx:.4f},{ty:.4f}) yaw={math.degrees(tyaw):+.1f}deg IoU={tree_iou:.4f}")

    xml = build_xml((mx, my, myaw), (tx, ty, tyaw), include_arm=True)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    flange_mid = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "flange_target")]
    flange_qpos = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "flange_free")]
    mug_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "mug")
    slide_L_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "slide_L")
    slide_R_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "slide_R")
    qpos_L = model.jnt_qposadr[slide_L_id]
    qpos_R = model.jnt_qposadr[slide_R_id]

    # Initialize flange & gripper at t = 0
    h0, q0, g0, j0 = traj.sample(traj.t[0] - CAM_PARAMS["t_delay"])
    data.mocap_pos[flange_mid] = h0
    data.mocap_quat[flange_mid] = q0
    data.qpos[flange_qpos : flange_qpos + 3] = h0
    data.qpos[flange_qpos + 3 : flange_qpos + 7] = q0
    half_g0 = max(0.0, 0.5 * g0)
    data.qpos[qpos_L] = half_g0
    data.qpos[qpos_R] = half_g0
    data.ctrl[0] = half_g0
    data.ctrl[1] = half_g0
    update_ur5_visual(model, data, j0)
    mujoco.mj_forward(model, data)

    # Settle mug on table briefly with gripper far away
    for _ in range(30):
        mujoco.mj_step(model, data)

    renderer = mujoco.Renderer(model, height=IMG_H, width=IMG_W)
    # Build body-id mask lookup for mug visibility
    is_mug_lut = np.array([model.geom_bodyid[i] == mug_body_id for i in range(model.ngeom)], dtype=bool)

    masks = np.zeros((n_frames, IMG_H, IMG_W), dtype=bool)
    cam_writer = None
    novel_writer = None
    if render:
        cam_writer = imageio_ffmpeg.write_frames(
            os.path.join(out_dir, "camera.mp4"), (IMG_W, IMG_H), fps=FPS, codec="libx264", pix_fmt_out="yuv420p", macro_block_size=1
        )
        cam_writer.send(None)
        novel_writer = imageio_ffmpeg.write_frames(
            os.path.join(out_dir, "novel.mp4"), (IMG_W, IMG_H), fps=FPS, codec="libx264", pix_fmt_out="yuv420p", macro_block_size=1
        )
        novel_writer.send(None)

    # Segmentation renderer setup
    seg_opt = mujoco.MjvOption()
    dt = float(model.opt.timestep)
    t_sim = float(traj.t[0])

    for fi in range(n_frames):
        t_target = float(traj.t[fi])
        while t_sim < t_target - 1e-9:
            t_next = min(t_sim + dt, t_target)
            t_cmd = t_next - CAM_PARAMS["t_delay"]
            h, q, g, j = traj.sample(t_cmd)
            data.mocap_pos[flange_mid] = h
            data.mocap_quat[flange_mid] = q
            half_g = max(0.0, min(0.062, 0.5 * g))
            data.ctrl[0] = half_g
            data.ctrl[1] = half_g
            mujoco.mj_step(model, data)
            t_sim = t_next

        # Update visual UR5 links at frame time
        _, _, _, j_f = traj.sample(t_target - CAM_PARAMS["t_delay"])
        update_ur5_visual(model, data, j_f)
        mujoco.mj_forward(model, data)

        # Render exact occlusion-aware mug segmentation mask
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera="main")
        seg = renderer.render()
        # seg[:, :, 0] is objid, seg[:, :, 1] is objtype (mjOBJ_GEOM = 5)
        obj_id = seg[:, :, 0]
        obj_type = seg[:, :, 1]
        is_geom = obj_type == int(mujoco.mjtObj.mjOBJ_GEOM)
        safe_id = np.clip(obj_id, 0, model.ngeom - 1)
        masks[fi] = is_geom & is_mug_lut[safe_id]
        renderer.disable_segmentation_rendering()

        if render:
            renderer.update_scene(data, camera="main")
            cam_writer.send(np.ascontiguousarray(renderer.render()))
            renderer.update_scene(data, camera="novel")
            novel_writer.send(np.ascontiguousarray(renderer.render()))

    renderer.close()
    if render:
        cam_writer.close()
        novel_writer.close()

    np.savez_compressed(os.path.join(out_dir, "masks.npz"), mug=masks)
    return masks


# Load calibrated camera parameters directly
init_camera_constants(
    rvec=np.array([2.404607975568676, -0.8727443947554322, 0.1921349613669097]),
    tvec=np.array([0.3136347857303188, -0.5452308727048968, 1.2227377054946915]),
    fx=377.744578434309,
    cx=320.0,
    cy=180.0,
    t_delay=0.2237,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("in_dir")
    parser.add_argument("out_dir")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    simulate(args.in_dir, args.out_dir, render=args.render, verbose=args.verbose)


if __name__ == "__main__":
    main()
