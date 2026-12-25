"""Physics-based Real2Sim simulator for the UR5 mug-hanging scene.

Usage:
    python sim.py IN OUT [--render]

All mug motion is computed strictly by MuJoCo rigid-body physics (contact,
friction, gravity, and compliant finger position actuation). `robot.npz`
drives only the robot arm and gripper bodies.
"""

import argparse
import os
import sys
import numpy as np
import cv2
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

# Prefer headless GL backends cleanly before importing mujoco
if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import mujoco

# ---------------------------------------------------------------------------
# Calibrated scene, camera, robot, mug, and mug-tree parameters (UR5 base frame)
# ---------------------------------------------------------------------------
IMG_W, IMG_H = 640, 360

# Pinhole camera intrinsics and extrinsics (calibrated from Vention 22.5mm table
# hole grid, UR5 base, white mounts, and Fin-Ray fingers across dev/1..3)
CAM_F = 370.3932357686684
CAM_CX = 307.7446667787812
CAM_CY = 170.43015123898695
CAM_RVEC = np.array([2.384646608788914, -0.8499805097253668, 0.16979421462016034], dtype=np.float64)
CAM_TVEC = np.array([0.3566234353586967, -0.5191308359840083, 1.2098904634465246], dtype=np.float64)
R_CAM = Rotation.from_rotvec(CAM_RVEC).as_matrix()
CAM_POS = -R_CAM.T @ CAM_TVEC

# Gripper mount yaw on UR5 flange and camera-to-robot sync latency (frames at 10Hz)
GRIPPER_ROT_Z = 0.07757487026825825  # +4.44 deg around flange +Z
DF_LAG = -1.05            # ~0.105 s recording/actuation sync lag

# Standard UR5 DH parameters (verified 0.000000 m error against robot.npz)
UR5_D = [0.089159, 0.0, 0.0, 0.10915, 0.09465, 0.0823]
UR5_A = [0.0, -0.42500, -0.39225, 0.0, 0.0, 0.0]
UR5_ALPHA = [np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0]

# Workspace surface heights in UR5 base frame
Z_TABLE = -0.0074   # blue Vention optical table top
Z_MAT = 0.00549     # gray EVA foam mat top surface

# Green plastic mug geometry (local frame: bottom at z=0, handle along +X)
MUG_R_BOT = 0.04147
MUG_R_TOP = 0.04286
MUG_H = 0.08400
MUG_H_OUT_FIT = 0.06477   # outer reach used in 1st-frame silhouette fit
MUG_H_Z0_FIT = 0.03191
MUG_H_Z1_FIT = 0.07502
MUG_H_THICK_FIT = 0.01457
MUG_H_WIDTH_FIT = 0.02136

# Physical mug collision/visual geometry (thin hollow cup + flat-strap D-handle)
MUG_T_WALL = 0.0040
MUG_T_BOT = 0.0050
MUG_HANDLE_R = 0.0035     # 7.0 mm bar thickness
MUG_HANDLE_HY = 0.0035    # dual parallel capsules -> 14.0 mm flat strap width
MUG_HANDLE_OUT = 0.0702   # outer handle reach (measured from side-view zoom)
MUG_HANDLE_TAPER = 0.0060
MUG_HANDLE_Z0 = 0.0220
MUG_HANDLE_Z1 = 0.0820
MUG_MASS = 0.080
MUG_COM = (0.006, 0.0, 0.036)

# Wooden mug tree geometry (local frame: base bottom at z=0, hanging branch B0 along -Y)
TREE_WB = 0.07255         # 145.1 mm square base half-width
TREE_HB = 0.02770         # base height for silhouette fit (visual/collision ~0.020)
TREE_HB_PHYS = 0.0200
TREE_WP_FIT = 0.01385     # post half-width for Lab silhouette fit
TREE_WP_PHYS = 0.0125     # true 25 mm square post half-width
TREE_R_BR_FIT = 0.00832
TREE_R_BR_PHYS = 0.0054   # 10.8 mm dowel diameter
TREE_L_BR_FIT = 0.1022
TREE_EL_BR_FIT = 0.4835   # 27.7 deg
TREE_Z_FIT = [0.2051, 0.1371, 0.1414, 0.3027]
TREE_AZ_DEGS = [-90.0, 0.0, 180.0, 180.0]

# Triangulated physical hanging branch B0 (-Y face)
B0_Z_LOC = 0.2165
B0_EL_DEG = 12.0
B0_LEN = 0.092


# ---------------------------------------------------------------------------
# Camera projection & first-frame pose estimation
# ---------------------------------------------------------------------------
def project_pts(pts):
    pc = pts @ R_CAM.T + CAM_TVEC
    uv = np.stack([CAM_F * pc[:, 0] / pc[:, 2] + CAM_CX,
                   CAM_F * pc[:, 1] / pc[:, 2] + CAM_CY], axis=-1)
    return uv, pc[:, 2]


def unproject_to_z(u, v, z_val):
    d_w = R_CAM.T @ np.array([(u - CAM_CX) / CAM_F, (v - CAM_CY) / CAM_F, 1.0])
    return CAM_POS + ((z_val - CAM_POS[2]) / d_w[2]) * d_w


def _box8(x0, x1, y0, y1, z0, z1):
    return np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], dtype=np.float64)


def _cyl_verts(p0, p1, r, n=8):
    v = p1 - p0
    L = np.linalg.norm(v)
    vz = v / max(L, 1e-6)
    ref = np.array([1.0, 0.0, 0.0]) if abs(vz[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    vx = np.cross(vz, ref)
    vx /= np.linalg.norm(vx)
    vy = np.cross(vz, vx)
    th = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    ring = r * (np.cos(th)[:, None] * vx[None, :] + np.sin(th)[:, None] * vy[None, :])
    return np.vstack([p0[None, :] + ring, p1[None, :] + ring])


def _render_parts_mask(parts, x, y, z, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    Rm = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    pos = np.array([x, y, z])
    mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    for pts in parts:
        uv, zs = project_pts(pos[None, :] + pts @ Rm.T)
        if np.any(zs < 0.05):
            continue
        hull = cv2.convexHull(uv.astype(np.float32)).astype(np.int32)
        cv2.fillConvexPoly(mask, hull, 1)
    return mask > 0


def _mask_iou(a, b):
    return float((a & b).sum()) / max(1, int((a | b).sum()))


def fit_mug_first_frame(mask_mug):
    """Estimate initial mug (x, y, yaw) on z = Z_MAT from first-frame mask."""
    th = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    ct, st = np.cos(th), np.sin(th)
    body = np.vstack([
        np.stack([MUG_R_BOT * ct, MUG_R_BOT * st, np.zeros_like(th)], axis=-1),
        np.stack([MUG_R_TOP * ct, MUG_R_TOP * st, np.full_like(th, MUG_H)], axis=-1),
    ])
    hw = 0.5 * MUG_H_WIDTH_FIT
    r_mid = 0.5 * (MUG_R_BOT + MUG_R_TOP)
    mug_parts = [
        body,
        _box8(r_mid * 0.85, MUG_H_OUT_FIT, -hw, hw, MUG_H_Z1_FIT - MUG_H_THICK_FIT, MUG_H_Z1_FIT),
        _box8(r_mid * 0.85, MUG_H_OUT_FIT, -hw, hw, MUG_H_Z0_FIT, MUG_H_Z0_FIT + MUG_H_THICK_FIT),
        _box8(MUG_H_OUT_FIT - MUG_H_THICK_FIT, MUG_H_OUT_FIT, -hw, hw, MUG_H_Z0_FIT, MUG_H_Z1_FIT),
    ]
    ys, xs = np.where(mask_mug)
    p0 = unproject_to_z(xs.mean(), ys.mean(), Z_MAT + 0.5 * MUG_H)

    yaws = np.linspace(-np.pi, np.pi, 72, endpoint=False)
    scores = [_mask_iou(_render_parts_mask(mug_parts, p0[0], p0[1], Z_MAT, yw), mask_mug) for yw in yaws]
    order = np.argsort(scores)[::-1]
    seeds = []
    for idx in order:
        yw = yaws[idx]
        if all(abs((yw - s + np.pi) % (2 * np.pi) - np.pi) > 0.5 for s in seeds):
            seeds.append(yw)
            if len(seeds) == 3:
                break

    best_q, best_iou = None, -1.0
    for yw in seeds:
        res = minimize(
            lambda q: 1.0 - _mask_iou(_render_parts_mask(mug_parts, q[0], q[1], Z_MAT, q[2]), mask_mug),
            [p0[0], p0[1], yw],
            method="Powell",
            options={"maxiter": 220, "xtol": 1e-4, "ftol": 1e-4},
        )
        if 1.0 - res.fun > best_iou:
            best_iou, best_q = 1.0 - res.fun, res.x.copy()
    best_q[2] = (best_q[2] + np.pi) % (2.0 * np.pi) - np.pi
    return best_q, best_iou


def segment_tree_lab(bgr, mug_mask):
    """Segment the light-wood mug tree from first.png using Lab color."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.int32)
    A = lab[:, :, 1].astype(np.int32)
    B = lab[:, :, 2].astype(np.int32)
    mask = (((L >= 125) & (B >= 140) & (A >= 118)) |
            ((L >= 185) & (B >= 132) & (A >= 120))).astype(np.uint8)
    mask[mug_mask] = 0
    mask[:, :60] = 0
    mask[:, 540:] = 0
    mask[300:, :] = 0
    mask_dil = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask_dil)
    if num <= 1:
        return mask > 0
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == best) & (mask > 0)


def fit_tree_first_frame(bgr, mask_mug):
    """Two-stage symmetry-proof (x, y, yaw) pose estimator for the wooden mug tree."""
    bp_parts = [
        _box8(-TREE_WB, TREE_WB, -TREE_WB, TREE_WB, 0.0, TREE_HB),
        _box8(-TREE_WP_FIT, TREE_WP_FIT, -TREE_WP_FIT, TREE_WP_FIT, TREE_HB, 0.40),
    ]
    br_parts = []
    for z_r, az_d in zip(TREE_Z_FIT, TREE_AZ_DEGS):
        az = np.radians(az_d)
        d = np.array([np.cos(TREE_EL_BR_FIT) * np.cos(az),
                      np.cos(TREE_EL_BR_FIT) * np.sin(az),
                      np.sin(TREE_EL_BR_FIT)])
        br_parts.append(_cyl_verts(np.array([0.0, 0.0, z_r]),
                                   np.array([0.0, 0.0, z_r]) + TREE_L_BR_FIT * d,
                                   TREE_R_BR_FIT, 8))
    tree_parts = bp_parts + br_parts

    tmask = segment_tree_lab(bgr, mask_mug)
    ys, xs = np.where(tmask)
    if len(ys) < 100:
        return np.array([-0.638, -0.072, 0.02]), 0.0

    y_thresh = np.percentile(ys, 65)
    base_sel = ys >= y_thresh
    p0 = unproject_to_z(xs[base_sel].mean(), ys[base_sel].mean(), Z_MAT + 0.5 * TREE_HB)

    # Stage 1: center base + post modulo 90 deg
    yaws90 = np.linspace(-np.pi / 4, np.pi / 4, 18, endpoint=False)
    best_y0 = max(yaws90, key=lambda yw: _mask_iou(_render_parts_mask(bp_parts, p0[0], p0[1], Z_MAT, yw), tmask))
    res1 = minimize(
        lambda q: 1.0 - _mask_iou(_render_parts_mask(bp_parts, q[0], q[1], Z_MAT, q[2]), tmask),
        [p0[0], p0[1], best_y0],
        method="Powell",
        options={"maxiter": 160, "xtol": 1e-4},
    )
    x1, y1, yw1 = res1.x

    # Stage 2: disambiguate all four 90-deg rotations using full branch silhouette
    cands = []
    for k in range(4):
        yw = yw1 + k * (np.pi / 2.0)
        cands.append((_mask_iou(_render_parts_mask(tree_parts, x1, y1, Z_MAT, yw), tmask), yw))
    cands.sort(reverse=True)

    best_q, best_iou = None, -1.0
    for _, yw in cands[:2]:
        res2 = minimize(
            lambda q: 1.0 - _mask_iou(_render_parts_mask(tree_parts, q[0], q[1], Z_MAT, q[2]), tmask),
            [x1, y1, yw],
            method="Powell",
            options={"maxiter": 250, "xtol": 1e-4},
        )
        if 1.0 - res2.fun > best_iou:
            best_iou, best_q = 1.0 - res2.fun, res2.x.copy()
    best_q[2] = (best_q[2] + np.pi) % (2.0 * np.pi) - np.pi
    return best_q, best_iou


# ---------------------------------------------------------------------------
# UR5 Forward Kinematics & Robot Trajectory Interpolation
# ---------------------------------------------------------------------------
def ur5_link_frames(q):
    """Return 7 homogeneous transforms T0..T6 of the UR5 arm in the base frame."""
    T = np.eye(4, dtype=np.float64)
    Ts = [T.copy()]
    for i in range(6):
        ct, st = np.cos(q[i]), np.sin(q[i])
        ca, sa = np.cos(UR5_ALPHA[i]), np.sin(UR5_ALPHA[i])
        Ti = np.array([
            [ct, -st * ca,  st * sa, UR5_A[i] * ct],
            [st,  ct * ca, -ct * sa, UR5_A[i] * st],
            [0.0, sa,       ca,      UR5_D[i]],
            [0.0, 0.0,      0.0,     1.0],
        ], dtype=np.float64)
        T = T @ Ti
        Ts.append(T.copy())
    return Ts


def interp_robot(rob, f_float):
    """Smoothly interpolate hand pose, gripper opening, and joints from robot.npz."""
    N = len(rob["t"])
    ff = float(np.clip(f_float, 0.0, N - 1.00001))
    i0 = int(np.floor(ff))
    a = ff - i0
    h = (1.0 - a) * rob["hand"][i0] + a * rob["hand"][i0 + 1]
    g = float((1.0 - a) * rob["gripper"][i0] + a * rob["gripper"][i0 + 1])
    q = (1.0 - a) * rob["joints"][i0] + a * rob["joints"][i0 + 1]
    R0, R1 = rob["hand_rot"][i0], rob["hand_rot"][i0 + 1]
    rv = Rotation.from_matrix(R0.T @ R1).as_rotvec()
    R = R0 @ Rotation.from_rotvec(a * rv).as_matrix()
    return h, R, g, q


def _mat_to_mjquat(R):
    q = Rotation.from_matrix(R).as_quat()
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


# ---------------------------------------------------------------------------
# MuJoCo XML Scene Construction
# ---------------------------------------------------------------------------
def _fin_wedge_vertices(sign, x_in=0.0012, z_top=0.148, z_tip=0.228,
                        thick_top=0.0115, thick_tip=0.0040, hy_top=0.0125, hy_tip=0.0085):
    """8 vertices of the smooth slim tapered Fin-Ray finger body (convex hull)."""
    v = [
        (sign * x_in,                 -hy_top, z_top),
        (sign * x_in,                 +hy_top, z_top),
        (sign * (x_in + thick_top),   +hy_top, z_top),
        (sign * (x_in + thick_top),   -hy_top, z_top),
        (sign * x_in,                 -hy_tip, z_tip),
        (sign * x_in,                 +hy_tip, z_tip),
        (sign * (x_in + thick_tip),   +hy_tip, z_tip),
        (sign * (x_in + thick_tip),   -hy_tip, z_tip),
    ]
    return " ".join(f"{x:.5f} {y:.5f} {z:.5f}" for x, y, z in v)


def _fin_pad_vertices(sign, x_in=-0.0005, pad_t=0.0020, z_top=0.148, z_tip=0.228,
                      hy_top=0.0125, hy_tip=0.0085):
    """Thin high-friction inner gripping pad lining the Fin-Ray contact face."""
    v = [
        (sign * x_in,             -hy_top, z_top),
        (sign * x_in,             +hy_top, z_top),
        (sign * (x_in + pad_t),   +hy_top, z_top),
        (sign * (x_in + pad_t),   -hy_top, z_top),
        (sign * x_in,             -hy_tip, z_tip),
        (sign * x_in,             +hy_tip, z_tip),
        (sign * (x_in + pad_t),   +hy_tip, z_tip),
        (sign * (x_in + pad_t),   -hy_tip, z_tip),
    ]
    return " ".join(f"{x:.5f} {y:.5f} {z:.5f}" for x, y, z in v)


def build_mujoco_xml(mug_pose, tree_pose, hand0, rot0, q0, include_visual_arm=True):
    """Construct complete MuJoCo XML for the UR5 mug-hanging physical scene."""
    R_mj = R_CAM.T @ np.diag([1.0, -1.0, -1.0])
    cq = _mat_to_mjquat(R_mj)
    cam_quat = f"{cq[0]:.6f} {cq[1]:.6f} {cq[2]:.6f} {cq[3]:.6f}"
    ppx = 320.0 - 0.5 - CAM_CX
    ppy = 180.0 - 0.5 - CAM_CY

    # Novel viewpoint: elevated front-right/side 3/4 view clearly distinct from recorded cam
    nov_pos = np.array([-0.15, -0.78, 0.56])
    nov_target = np.array([-0.57, -0.25, 0.16])
    nz = nov_pos - nov_target
    nz /= np.linalg.norm(nz)
    nx = np.cross(np.array([0.0, 0.0, 1.0]), nz)
    nx /= np.linalg.norm(nx)
    ny = np.cross(nz, nx)
    nq = _mat_to_mjquat(np.column_stack([nx, ny, nz]))
    novel_quat = f"{nq[0]:.6f} {nq[1]:.6f} {nq[2]:.6f} {nq[3]:.6f}"

    # 1. Hollow green mug geoms (bottom disk + 24-segment tapered thin wall + flat-strap D-handle)
    n_seg = 24
    r_mid = 0.5 * (MUG_R_BOT + MUG_R_TOP) - 0.5 * MUG_T_WALL
    tilt = np.arctan2(MUG_R_TOP - MUG_R_BOT, MUG_H)
    seg_w = MUG_R_TOP * np.tan(np.pi / n_seg) * 1.08
    wall_geoms = []
    for k in range(n_seg):
        ang = 2.0 * np.pi * k / n_seg
        Rw = Rotation.from_euler("z", ang).as_matrix() @ Rotation.from_euler("y", -tilt).as_matrix()
        qw = _mat_to_mjquat(Rw)
        wall_geoms.append(
            f'<geom name="mug_w{k}" type="box" '
            f'pos="{r_mid * np.cos(ang):.5f} {r_mid * np.sin(ang):.5f} {0.5 * MUG_H:.5f}" '
            f'quat="{qw[0]:.5f} {qw[1]:.5f} {qw[2]:.5f} {qw[3]:.5f}" '
            f'size="{0.5 * MUG_T_WALL:.5f} {seg_w:.5f} {0.5 * MUG_H:.5f}" '
            f'material="mat_mug" friction="0.8 0.008 0.001" condim="4" solref="0.002 1.0"/>'
        )
    bot_geom = (
        f'<geom name="mug_bot" type="cylinder" pos="0 0 {0.5 * MUG_T_BOT:.5f}" '
        f'size="{MUG_R_BOT:.5f} {0.5 * MUG_T_BOT:.5f}" '
        f'material="mat_mug" friction="0.8 0.008 0.001" condim="4" solref="0.002 1.0"/>'
    )
    r_h = MUG_HANDLE_R
    hy_h = MUG_HANDLE_HY
    hx_top = MUG_HANDLE_OUT - r_h
    hx_bot = hx_top - MUG_HANDLE_TAPER
    hz_top = MUG_HANDLE_Z1 - r_h
    hz_bot = MUG_HANDLE_Z0 + r_h
    mu_tree = 0.25
    h_geoms = []
    for si, ys in enumerate([-hy_h, +hy_h]):
        h_geoms.append(
            f'<geom name="mug_ht{si}" type="capsule" '
            f'fromto="{MUG_R_TOP * 0.92:.5f} {ys:.5f} {hz_top:.5f} {hx_top:.5f} {ys:.5f} {hz_top:.5f}" '
            f'size="{r_h:.5f}" material="mat_mug" friction="{mu_tree} 0.003 0.001" condim="4"/>'
        )
        h_geoms.append(
            f'<geom name="mug_hb{si}" type="capsule" '
            f'fromto="{MUG_R_BOT * 0.92:.5f} {ys:.5f} {hz_bot:.5f} {hx_bot:.5f} {ys:.5f} {hz_bot:.5f}" '
            f'size="{r_h:.5f}" material="mat_mug" friction="{mu_tree} 0.003 0.001" condim="4"/>'
        )
        h_geoms.append(
            f'<geom name="mug_ho{si}" type="capsule" '
            f'fromto="{hx_bot:.5f} {ys:.5f} {hz_bot:.5f} {hx_top:.5f} {ys:.5f} {hz_top:.5f}" '
            f'size="{r_h:.5f}" material="mat_mug" friction="{mu_tree} 0.003 0.001" condim="4"/>'
        )
    mug_geoms_str = "\n        ".join([bot_geom] + wall_geoms + h_geoms)

    # 2. Wooden mug tree (static on foam mat)
    tx, ty, tyaw = tree_pose
    tq = _mat_to_mjquat(Rotation.from_euler("z", tyaw).as_matrix())
    el0 = np.radians(B0_EL_DEG)
    p0_b0 = np.array([0.0, 0.0, B0_Z_LOC])
    p1_b0 = p0_b0 + (B0_LEN - TREE_R_BR_PHYS) * np.array([0.0, -np.cos(el0), np.sin(el0)])
    tree_geoms = [
        f'<geom name="tree_base" type="box" pos="0 0 {0.5 * TREE_HB_PHYS:.5f}" '
        f'size="{TREE_WB:.5f} {TREE_WB:.5f} {0.5 * TREE_HB_PHYS:.5f}" '
        f'material="mat_wood_light" friction="{mu_tree} 0.003 0.001"/>',
        f'<geom name="tree_post" type="box" pos="0 0 {TREE_HB_PHYS + 0.175:.5f}" '
        f'size="{TREE_WP_PHYS:.5f} {TREE_WP_PHYS:.5f} 0.175" '
        f'material="mat_wood" friction="{mu_tree} 0.003 0.001"/>',
        f'<geom name="tree_b0" type="capsule" '
        f'fromto="{p0_b0[0]:.5f} {p0_b0[1]:.5f} {p0_b0[2]:.5f} {p1_b0[0]:.5f} {p1_b0[1]:.5f} {p1_b0[2]:.5f}" '
        f'size="{TREE_R_BR_PHYS:.5f}" material="mat_wood" friction="{mu_tree} 0.003 0.001" condim="4"/>',
    ]
    # Other branches (B1 +X, B2 -X lower, B3 -X upper, plus B4 +Y upper for realistic novel view)
    extra_branches = [
        (TREE_Z_FIT[1], 0.0, 0.45, 0.095),
        (TREE_Z_FIT[2], 180.0, 0.35, 0.095),
        (TREE_Z_FIT[3], 180.0, 0.35, 0.095),
        (0.260, 90.0, 0.35, 0.090),
    ]
    for bi, (z_r, az_d, el_r, L_r) in enumerate(extra_branches, start=1):
        az = np.radians(az_d)
        d = np.array([np.cos(el_r) * np.cos(az), np.cos(el_r) * np.sin(az), np.sin(el_r)])
        p1 = np.array([0.0, 0.0, z_r]) + (L_r - TREE_R_BR_PHYS) * d
        tree_geoms.append(
            f'<geom name="tree_b{bi}" type="capsule" '
            f'fromto="0 0 {z_r:.5f} {p1[0]:.5f} {p1[1]:.5f} {p1[2]:.5f}" '
            f'size="{TREE_R_BR_PHYS:.5f}" material="mat_wood" friction="{mu_tree} 0.003 0.001" condim="4"/>'
        )
    tree_geoms_str = "\n      ".join(tree_geoms)

    # 3. Initial flange and mug poses
    mx, my, myaw = mug_pose
    mq = _mat_to_mjquat(Rotation.from_euler("z", myaw).as_matrix())
    Rz_g = Rotation.from_euler("z", GRIPPER_ROT_Z).as_matrix()
    fq = _mat_to_mjquat(rot0 @ Rz_g)

    # 4. Visual/occluding UR5 arm links (driven kinematically by robot.npz joints, non-colliding)
    ur5_xml = ""
    if include_visual_arm:
        Ts0 = ur5_link_frames(q0)
        # Link visual mocap bodies: base (static), shoulder (T1), upper_arm (T2), forearm (T3), wrist1 (T4), wrist2 (T5), wrist3 (T6)
        def _b_pose(T):
            p = T[:3, 3]
            q = _mat_to_mjquat(T[:3, :3])
            return f'pos="{p[0]:.5f} {p[1]:.5f} {p[2]:.5f}" quat="{q[0]:.5f} {q[1]:.5f} {q[2]:.5f} {q[3]:.5f}"'

        ur5_xml = f"""
    <!-- Static UR5 base mounted on optical table -->
    <body name="ur5_base" pos="0 0 0">
      <geom type="cylinder" pos="0 0 0.012" size="0.0745 0.012" material="mat_silver" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="0 0 0.056" size="0.060 0.036" material="mat_ur_gray" contype="0" conaffinity="0"/>
    </body>
    <body name="ur5_l1" mocap="true" {_b_pose(Ts0[1])}>
      <geom type="cylinder" pos="0 0 0" size="0.058 0.062" material="mat_ur_gray" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="0 0 -0.064" size="0.056 0.008" material="mat_ur_blue" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="0 0 0.064" size="0.056 0.008" material="mat_ur_blue" contype="0" conaffinity="0"/>
    </body>
    <body name="ur5_l2" mocap="true" {_b_pose(Ts0[2])}>
      <!-- Upper arm tube from shoulder (T1) to elbow (T2) along -X of T2 -->
      <geom type="capsule" fromto="0 0 0.135 0.425 0 0.135" size="0.043" material="mat_silver" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="0.425 0 0.135" size="0.058 0.052" material="mat_ur_gray" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="0.425 0 0.190" size="0.055 0.008" material="mat_ur_blue" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="0 0 0.105" size="0.049 0.058" material="mat_ur_gray" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="0 0 0.165" size="0.047 0.008" material="mat_ur_blue" contype="0" conaffinity="0"/>
    </body>
    <body name="ur5_l3" mocap="true" {_b_pose(Ts0[3])}>
      <!-- Forearm tube from elbow (T2) to wrist1 (T3) along +X of T3 -->
      <geom type="capsule" fromto="0 0 0.016 0.39225 0 0.016" size="0.038" material="mat_silver" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="0 0 0.055" size="0.045 0.055" material="mat_ur_gray" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="0 0 0.112" size="0.044 0.007" material="mat_ur_blue" contype="0" conaffinity="0"/>
    </body>
    <body name="ur5_l4" mocap="true" {_b_pose(Ts0[4])}>
      <geom type="cylinder" pos="0 0 0.0" size="0.044 0.048" material="mat_ur_gray" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="0 0 -0.050" size="0.043 0.008" material="mat_ur_blue" contype="0" conaffinity="0"/>
    </body>
    <body name="ur5_l5" mocap="true" {_b_pose(Ts0[5])}>
      <geom type="cylinder" pos="0 0 0.0" size="0.044 0.048" material="mat_ur_gray" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="0 0 -0.050" size="0.043 0.008" material="mat_ur_blue" contype="0" conaffinity="0"/>
    </body>
    <body name="ur5_l6" mocap="true" {_b_pose(Ts0[6])}>
      <geom type="cylinder" pos="0 0 -0.042" size="0.039 0.040" material="mat_ur_gray" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="0 0 -0.004" size="0.0385 0.005" material="mat_silver" contype="0" conaffinity="0"/>
    </body>
        """

    xml = f"""<mujoco model="ur5_mug_hang">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"
          iterations="60" ls_iterations="20" noslip_iterations="15"/>
  <visual>
    <global offwidth="{IMG_W}" offheight="{IMG_H}"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.55 0.55 0.55" specular="0.25 0.25 0.25"/>
    <quality shadowsize="2048"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.88 0.90 0.92" rgb2="0.76 0.78 0.80" width="256" height="256"/>
    <texture name="tex_mat" type="2d" builtin="checker" rgb1="0.33 0.33 0.34" rgb2="0.31 0.31 0.32" width="128" height="128"/>
    <texture name="tex_blue" type="2d" builtin="checker" rgb1="0.16 0.33 0.48" rgb2="0.14 0.29 0.43" width="128" height="128"/>
    <material name="mat_foam" texture="tex_mat" texrepeat="36 36" specular="0.10" shininess="0.12"/>
    <material name="mat_vention" texture="tex_blue" texrepeat="44 44" specular="0.22" shininess="0.28"/>
    <material name="mat_floor" rgba="0.72 0.74 0.75 1" specular="0.1"/>
    <material name="mat_mug" rgba="0.46 0.84 0.24 1" specular="0.35" shininess="0.4"/>
    <material name="mat_wood" rgba="0.80 0.65 0.42 1" specular="0.15" shininess="0.2"/>
    <material name="mat_wood_light" rgba="0.88 0.77 0.55 1" specular="0.2" shininess="0.25"/>
    <material name="mat_ur_gray" rgba="0.36 0.38 0.40 1" specular="0.3" shininess="0.3"/>
    <material name="mat_ur_blue" rgba="0.60 0.78 0.86 1" specular="0.35" shininess="0.4"/>
    <material name="mat_silver" rgba="0.74 0.76 0.78 1" specular="0.55" shininess="0.6"/>
    <material name="mat_wsg_black" rgba="0.14 0.14 0.15 1" specular="0.25" shininess="0.3"/>
    <material name="mat_white" rgba="0.94 0.94 0.94 1" specular="0.2" shininess="0.2"/>
    <material name="mat_orange" rgba="0.93 0.40 0.07 1" specular="0.25" shininess="0.3"/>
    <mesh name="fin_l_body" vertex="{_fin_wedge_vertices(+1)}"/>
    <mesh name="fin_r_body" vertex="{_fin_wedge_vertices(-1)}"/>
    <mesh name="fin_l_pad" vertex="{_fin_pad_vertices(+1)}"/>
    <mesh name="fin_r_pad" vertex="{_fin_pad_vertices(-1)}"/>
  </asset>

  <worldbody>
    <light pos="-0.6 -0.7 1.7" dir="0.2 0.25 -1" diffuse="0.75 0.75 0.75" castshadow="true"/>
    <light pos="0.4 -0.9 1.3" dir="-0.4 0.3 -1" diffuse="0.35 0.35 0.35" castshadow="false"/>

    <camera name="cam" pos="{CAM_POS[0]:.6f} {CAM_POS[1]:.6f} {CAM_POS[2]:.6f}" quat="{cam_quat}"
            resolution="{IMG_W} {IMG_H}" sensorsize="{IMG_W} {IMG_H}"
            focalpixel="{CAM_F:.4f} {CAM_F:.4f}" principalpixel="{ppx:.4f} {ppy:.4f}"/>
    <camera name="novel" pos="{nov_pos[0]:.5f} {nov_pos[1]:.5f} {nov_pos[2]:.5f}" quat="{novel_quat}" fovy="52"/>

    <!-- Physical foam mat surface plane -->
    <geom name="table_phys" type="plane" pos="0 0 {Z_MAT:.5f}" size="2 2 0.1"
          rgba="0 0 0 0" friction="0.55 0.005 0.001" condim="4"/>

    <!-- Visual table environment (non-colliding) -->
    <geom name="floor_vis" type="plane" pos="0 0 -0.75" size="4 4 0.1" material="mat_floor" contype="0" conaffinity="0"/>
    <geom name="vention_vis" type="box" pos="-0.45 -0.35 {Z_TABLE - 0.025:.5f}" size="0.80 0.55 0.025"
          material="mat_vention" contype="0" conaffinity="0"/>
    <geom name="mat_vis" type="box" pos="-0.62 -0.37 {0.5 * (Z_TABLE + Z_MAT):.5f}" size="0.48 0.44 {0.5 * (Z_MAT - Z_TABLE):.5f}"
          material="mat_foam" contype="0" conaffinity="0"/>

    <!-- Static wooden mug tree -->
    <body name="tree" pos="{tx:.5f} {ty:.5f} {Z_MAT:.5f}" quat="{tq[0]:.6f} {tq[1]:.6f} {tq[2]:.6f} {tq[3]:.6f}">
      {tree_geoms_str}
    </body>

    {ur5_xml}

    <!-- Gripper carrier driven via stiff weld to robot.npz flange pose -->
    <body name="mocap_flange" mocap="true" pos="{hand0[0]:.5f} {hand0[1]:.5f} {hand0[2]:.5f}"
          quat="{fq[0]:.6f} {fq[1]:.6f} {fq[2]:.6f} {fq[3]:.6f}"/>

    <body name="gripper_base" pos="{hand0[0]:.5f} {hand0[1]:.5f} {hand0[2]:.5f}"
          quat="{fq[0]:.6f} {fq[1]:.6f} {fq[2]:.6f} {fq[3]:.6f}">
      <freejoint name="gripper_free"/>
      <inertial pos="0 0 0.06" mass="1.0" diaginertia="0.002 0.002 0.002"/>
      <!-- WSG-50 housing (visual & camera occluder) -->
      <geom name="wsg_body" type="box" pos="0 0 0.058" size="0.073 0.028 0.048"
            material="mat_wsg_black" contype="0" conaffinity="0"/>
      <geom name="wsg_adapter" type="cylinder" pos="0 0 0.006" size="0.036 0.007"
            material="mat_silver" contype="0" conaffinity="0"/>

      <!-- Compliant position-actuated parallel Fin-Ray fingers -->
      <body name="finger_left" pos="0 0 0">
        <joint name="j_left" type="slide" axis="1 0 0" range="-0.01 0.07" damping="1.0"/>
        <inertial pos="0.01 0 0.188" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
        <geom name="w_mount_l" type="box" pos="0.014 0 0.128" size="0.014 0.015 0.022"
              material="mat_white" contype="0" conaffinity="0"/>
        <geom name="f_left_pad" type="mesh" mesh="fin_l_pad" material="mat_orange"
              friction="1.5 0.05 0.001" condim="4" solref="0.002 1.0" solimp="0.9 0.95 0.001"/>
        <geom name="f_left_body" type="mesh" mesh="fin_l_body" material="mat_orange"
              friction="0.02 0.001 0.001" condim="3" solref="0.002 1.0" solimp="0.9 0.95 0.001"/>
      </body>

      <body name="finger_right" pos="0 0 0">
        <joint name="j_right" type="slide" axis="-1 0 0" range="-0.01 0.07" damping="1.0"/>
        <inertial pos="-0.01 0 0.188" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
        <geom name="w_mount_r" type="box" pos="-0.014 0 0.128" size="0.014 0.015 0.022"
              material="mat_white" contype="0" conaffinity="0"/>
        <geom name="f_right_pad" type="mesh" mesh="fin_r_pad" material="mat_orange"
              friction="1.5 0.05 0.001" condim="4" solref="0.002 1.0" solimp="0.9 0.95 0.001"/>
        <geom name="f_right_body" type="mesh" mesh="fin_r_body" material="mat_orange"
              friction="0.02 0.001 0.001" condim="3" solref="0.002 1.0" solimp="0.9 0.95 0.001"/>
      </body>
    </body>

    <!-- Dynamic green mug (free rigid body) -->
    <body name="mug" pos="{mx:.5f} {my:.5f} {Z_MAT + 0.0005:.5f}"
          quat="{mq[0]:.6f} {mq[1]:.6f} {mq[2]:.6f} {mq[3]:.6f}">
      <freejoint name="mug_free"/>
      <inertial pos="{MUG_COM[0]:.5f} {MUG_COM[1]:.5f} {MUG_COM[2]:.5f}"
                mass="{MUG_MASS:.5f}" diaginertia="0.00012 0.00012 0.00010"/>
      {mug_geoms_str}
    </body>
  </worldbody>

  <equality>
    <weld body1="mocap_flange" body2="gripper_base" solref="0.002 1.0" solimp="0.99 0.999 0.0001"/>
  </equality>

  <actuator>
    <position name="act_left" joint="j_left" kp="15000" kv="150" forcerange="-40 40"/>
    <position name="act_right" joint="j_right" kp="15000" kv="150" forcerange="-40 40"/>
  </actuator>
</mujoco>
"""
    return xml


def _make_renderer(model):
    try:
        return mujoco.Renderer(model, height=IMG_H, width=IMG_W)
    except Exception:
        os.environ["MUJOCO_GL"] = "osmesa"
        return mujoco.Renderer(model, height=IMG_H, width=IMG_W)


def _write_mp4(path, frames, fps=10):
    import imageio_ffmpeg
    writer = imageio_ffmpeg.write_frames(
        path, (IMG_W, IMG_H), fps=fps, codec="libx264", pix_fmt_out="yuv420p", macro_block_size=1
    )
    writer.send(None)
    for fr in frames:
        writer.send(np.ascontiguousarray(fr, dtype=np.uint8))
    writer.close()


def run_simulation(in_dir, out_dir, render=False):
    bgr0 = cv2.imread(os.path.join(in_dir, "first.png"))
    if bgr0 is None:
        raise FileNotFoundError(f"Could not read {in_dir}/first.png")
    mask_mug0 = cv2.imread(os.path.join(in_dir, "mask_mug.png"), cv2.IMREAD_GRAYSCALE)
    if mask_mug0 is None:
        raise FileNotFoundError(f"Could not read {in_dir}/mask_mug.png")
    mask_mug0 = mask_mug0 > 127
    rob = np.load(os.path.join(in_dir, "robot.npz"))
    N = len(rob["t"])

    # 1. Fit initial mug & mug-tree poses purely from first frame
    mug_pose, _ = fit_mug_first_frame(mask_mug0)
    tree_pose, _ = fit_tree_first_frame(bgr0, mask_mug0)

    # 2. Build MuJoCo physical world
    h0, R0, g0, q0 = interp_robot(rob, DF_LAG)
    xml = build_mujoco_xml(mug_pose, tree_pose, h0, R0, q0, include_visual_arm=True)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    jl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "j_left")
    jr = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "j_right")
    data.qpos[model.jnt_qposadr[jl]] = 0.5 * g0
    data.qpos[model.jnt_qposadr[jr]] = 0.5 * g0
    data.ctrl[0] = 0.5 * g0
    data.ctrl[1] = 0.5 * g0
    mujoco.mj_forward(model, data)

    # Mocap indices for flange and visual UR5 arm links
    flange_mid = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "mocap_flange")]
    arm_mids = [
        model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"ur5_l{k}")]
        for k in range(1, 7)
    ]

    mug_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "mug")
    mug_gids = np.array([g for g in range(model.ngeom) if model.geom_bodyid[g] == mug_bid], dtype=np.int32)
    geom_type_id = int(mujoco.mjtObj.mjOBJ_GEOM)
    Rz_g = Rotation.from_euler("z", GRIPPER_ROT_Z).as_matrix()

    def update_arm_visuals(q_joints):
        Ts = ur5_link_frames(q_joints)
        for idx, mid in enumerate(arm_mids):
            T = Ts[idx + 1]
            data.mocap_pos[mid] = T[:3, 3]
            data.mocap_quat[mid] = _mat_to_mjquat(T[:3, :3])

    # Settle mug on foam mat before frame 0
    for _ in range(20):
        mujoco.mj_step(model, data)

    ren_seg = _make_renderer(model)
    ren_seg.enable_segmentation_rendering()
    ren_rgb = _make_renderer(model) if render else None

    masks = np.zeros((N, IMG_H, IMG_W), dtype=bool)
    cam_frames = [] if render else None
    nov_frames = [] if render else None

    # 3. Single forward physics rollout from frame 0 to N-1
    for k in range(N):
        if k > 0:
            dt_frame = float(rob["t"][k] - rob["t"][k - 1])
            n_sub = max(1, int(round(dt_frame / model.opt.timestep)))
            for s in range(1, n_sub + 1):
                f_cur = (k - 1) + (s / n_sub) + DF_LAG
                h, Rh, g, _ = interp_robot(rob, f_cur)
                data.mocap_pos[flange_mid] = h
                data.mocap_quat[flange_mid] = _mat_to_mjquat(Rh @ Rz_g)
                data.ctrl[0] = 0.5 * g
                data.ctrl[1] = 0.5 * g
                mujoco.mj_step(model, data)

        # Update visual UR5 links for exact occlusion and rendering
        _, _, _, q_cur = interp_robot(rob, k + DF_LAG)
        update_arm_visuals(q_cur)
        mujoco.mj_forward(model, data)

        # Render visible mug segmentation mask
        ren_seg.update_scene(data, camera="cam")
        seg = ren_seg.render()
        masks[k] = (seg[:, :, 1] == geom_type_id) & np.isin(seg[:, :, 0], mug_gids)

        if render:
            ren_rgb.update_scene(data, camera="cam")
            cam_frames.append(ren_rgb.render().copy())
            ren_rgb.update_scene(data, camera="novel")
            nov_frames.append(ren_rgb.render().copy())

    ren_seg.close()
    if ren_rgb is not None:
        ren_rgb.close()

    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, "masks.npz"), mug=masks)
    if render:
        _write_mp4(os.path.join(out_dir, "camera.mp4"), cam_frames, fps=10)
        _write_mp4(os.path.join(out_dir, "novel.mp4"), nov_frames, fps=10)


def main():
    parser = argparse.ArgumentParser(description="UR5 mug-hanging physical simulator")
    parser.add_argument("in_dir", help="Input directory containing first.png, mask_mug.png, robot.npz")
    parser.add_argument("out_dir", help="Output directory for masks.npz (and videos with --render)")
    parser.add_argument("--render", action="store_true", help="Also render camera.mp4 and novel.mp4")
    args = parser.parse_args()
    run_simulation(args.in_dir, args.out_dir, render=args.render)


if __name__ == "__main__":
    main()
