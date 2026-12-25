#!/usr/bin/env python3
"""Physics-based MuJoCo simulator for the AgileX Piper cup-stacking scene.

Usage:
    python sim.py IN OUT [--render]
"""

import argparse
import os
import sys
import time
import numpy as np
import cv2
import mujoco
import imageio_ffmpeg
from scipy.spatial.transform import Rotation as R
from scipy.optimize import minimize
from scipy.interpolate import PchipInterpolator


# ---------------------------------------------------------------------------
# Calibrated camera (pinhole in AgileX Piper base frame, z up)
# Fitted via multi-video bundle adjustment on wrist RealSense mounting screws.
# ---------------------------------------------------------------------------
CAM_FX = 616.1483487017654
CAM_FY = 609.1572925883742
CAM_CX = 312.00514991097924
CAM_CY = 249.81499181674556
CAM_R_CB = np.array([
    [-0.00919497,  0.99980076, -0.01771715],
    [ 0.92042129,  0.00153748, -0.39092491],
    [-0.39081978, -0.01990178, -0.92025204],
], dtype=np.float64)
CAM_TVEC = np.array([0.01637789, -0.31159503, 0.76375186], dtype=np.float64)

# RealSense mounting screw centers in link6 (hand) frame
RS_SCREW1 = np.array([-0.08217896, -0.05513758, 0.00779766], dtype=np.float64)
RS_SCREW2 = np.array([-0.08201675, -0.01053109, 0.00886006], dtype=np.float64)

# ---------------------------------------------------------------------------
# AgileX Piper 6-DOF kinematic parameters (fitted to 0.014 mm median FK error)
# ---------------------------------------------------------------------------
PIPER_Z0  = 0.12295505
PIPER_X2  = -0.28235328
PIPER_Z2  = 0.03857486
PIPER_TH3 = -0.08823745
PIPER_X3  = 0.25085330
PIPER_Z3  = 0.02174344
PIPER_TH5 = 1.57178187
PIPER_D6  = 0.09086053

# ---------------------------------------------------------------------------
# Scene & cup physical geometry (fitted from silhouettes and grasps)
# ---------------------------------------------------------------------------
Z_TABLE = 0.0
CUP_RB  = 0.0425   # bottom (open mouth) outer radius on table (m)
CUP_RT  = 0.0283   # top (closed base) outer radius (m)
CUP_H   = 0.1080   # cup height (m)
CUP_MASS = 0.015   # mass of one plastic/paper cup (kg)


def make_procedural_textures():
    """Generate procedural tablecloth and floor-tile PNG bytes for MuJoCo."""
    assets = {}

    # 1. Grey woven linen tablecloth texture (512x512)
    rng = np.random.default_rng(12345)
    h, w = 512, 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.full((h, w, 3), [158.0, 159.0, 157.0], dtype=np.float32)
    # Fine woven fabric warp & weft threads + subtle mottled fabric shading
    weave = (
        4.5 * np.sin(2.0 * np.pi * xx / 3.0)
        + 4.5 * np.sin(2.0 * np.pi * yy / 3.0)
        + 2.5 * np.sin(2.0 * np.pi * xx / 11.0 + 0.5)
        + 2.5 * np.sin(2.0 * np.pi * yy / 13.0)
    )
    low_freq = cv2.GaussianBlur(rng.normal(0, 18.0, (h, w)).astype(np.float32), (31, 31), 9.0)
    fine_noise = rng.normal(0, 5.5, (h, w)).astype(np.float32)
    cloth = base + (weave + low_freq + fine_noise)[:, :, None]
    cloth = np.clip(cloth, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode('.png', cloth)
    if ok:
        assets['cloth.png'] = buf.tobytes()

    # 2. Beige ceramic floor tiles with crisp grout lines (256x256)
    tile = np.full((256, 256, 3), [172.0, 180.0, 186.0], dtype=np.float32)
    tile += cv2.GaussianBlur(rng.normal(0, 5.0, (256, 256)).astype(np.float32), (15, 15), 4.0)[:, :, None]
    tile[:3, :, :] = [62, 66, 70]
    tile[-3:, :, :] = [62, 66, 70]
    tile[:, :3, :] = [62, 66, 70]
    tile[:, -3:, :] = [62, 66, 70]
    tile = np.clip(tile, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode('.png', tile)
    if ok:
        assets['tiles.png'] = buf.tobytes()

    return assets


def estimate_3_cups(mask_full):
    """Estimate initial 3D (x, y) positions of the 3 upside-down cups on z = Z_TABLE
    directly from the first-frame silhouette mask_cups.png (no position priors)."""
    ang = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    uc = np.stack([np.cos(ang), np.sin(ang)], axis=-1)

    def proj_pts(pts):
        pc = (pts @ CAM_R_CB.T) + CAM_TVEC
        return np.stack([CAM_FX * pc[:, 0] / pc[:, 2] + CAM_CX,
                         CAM_FY * pc[:, 1] / pc[:, 2] + CAM_CY], axis=-1)

    def unproj_to_z(u, v, z_val):
        cam_pos = -CAM_R_CB.T @ CAM_TVEC
        dc = np.array([(u - CAM_CX) / CAM_FX, (v - CAM_CY) / CAM_FY, 1.0])
        db = CAM_R_CB.T @ dc
        s = (z_val - cam_pos[2]) / db[2]
        return cam_pos + s * db

    def cup_mask(px, py, scale=1):
        p_bot = np.column_stack([px + CUP_RB * uc[:, 0], py + CUP_RB * uc[:, 1], np.full(36, Z_TABLE)])
        p_top = np.column_stack([px + CUP_RT * uc[:, 0], py + CUP_RT * uc[:, 1], np.full(36, Z_TABLE + CUP_H)])
        uv = proj_pts(np.vstack([p_bot, p_top])) / scale
        mask = np.zeros((480 // scale, 640 // scale), dtype=np.uint8)
        hull = cv2.convexHull(uv.astype(np.float32))
        cv2.fillConvexPoly(mask, np.round(hull).astype(np.int32), 1)
        return mask.astype(bool)

    scale = 4
    m_ds = cv2.resize(mask_full.astype(np.uint8), (640 // scale, 480 // scale),
                      interpolation=cv2.INTER_NEAREST).astype(bool)
    m_dil = cv2.dilate(m_ds.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)

    # Global grid over the entire visible table surface
    xs_g = np.arange(-0.02, 0.62, 0.015)
    ys_g = np.arange(-0.35, 0.35, 0.015)
    grid_pts = np.array([(gx, gy, Z_TABLE + CUP_H * 0.5) for gx in xs_g for gy in ys_g])
    uv_g = proj_pts(grid_pts) / scale

    cands = []
    for idx, (gx, gy, _) in enumerate(grid_pts):
        u, v = int(round(uv_g[idx, 0])), int(round(uv_g[idx, 1]))
        if 0 <= u < 640 // scale and 0 <= v < 480 // scale and m_dil[v, u]:
            cm = cup_mask(gx, gy, scale=scale)
            area = cm.sum()
            if area < 8:
                continue
            cont = (cm & m_ds).sum() / area
            if cont > 0.65:
                cands.append((cont, gx, gy, cm))

    # Also seed centroids of connected components in case cups are separated or near edges
    num_cc, _, stats, cents = cv2.connectedComponentsWithStats(mask_full.astype(np.uint8))
    for i in range(1, num_cc):
        if stats[i, cv2.CC_STAT_AREA] < 200:
            continue
        p3 = unproj_to_z(cents[i, 0], cents[i, 1], Z_TABLE + CUP_H * 0.5)
        cm = cup_mask(p3[0], p3[1], scale=scale)
        area = cm.sum()
        if area >= 8:
            cont = (cm & m_ds).sum() / area
            cands.append((cont + 0.05, float(p3[0]), float(p3[1]), cm))

    cands.sort(key=lambda c: -c[0])
    kept = []
    for c in cands:
        if all(np.hypot(c[1] - k[1], c[2] - k[2]) > 0.015 for k in kept):
            kept.append(c)
        if len(kept) >= 65:
            break

    min_d = 2.0 * CUP_RB - 0.008
    n = len(kept)
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            if np.hypot(kept[i][1] - kept[j][1], kept[i][2] - kept[j][2]) < min_d:
                continue
            u2 = kept[i][3] | kept[j][3]
            sc = (u2 & m_ds).sum() - 2.0 * (u2 & ~m_ds).sum()
            pairs.append((sc, i, j, u2))
    pairs.sort(key=lambda x: -x[0])

    best_iou = -1.0
    best_triple = None
    for _, i, j, u2 in pairs[:200]:
        for k in range(n):
            if k == i or k == j:
                continue
            if (np.hypot(kept[i][1] - kept[k][1], kept[i][2] - kept[k][2]) < min_d or
                np.hypot(kept[j][1] - kept[k][1], kept[j][2] - kept[k][2]) < min_d):
                continue
            u3 = u2 | kept[k][3]
            iou = (u3 & m_ds).sum() / max(1, (u3 | m_ds).sum())
            if iou > best_iou:
                best_iou = iou
                best_triple = (kept[i][1], kept[i][2], kept[j][1], kept[j][2], kept[k][1], kept[k][2])

    if best_triple is None:
        # Fallback if fewer than 3 separated candidates found
        pts = [(kept[k][1], kept[k][2]) for k in range(min(3, len(kept)))]
        while len(pts) < 3:
            pts.append((0.32 + 0.09 * len(pts), 0.12))
        best_triple = (pts[0][0], pts[0][1], pts[1][0], pts[1][1], pts[2][0], pts[2][1])

    # Fine continuous sub-millimeter optimization on full 640x480 SDF
    d_out = cv2.distanceTransform((~mask_full).astype(np.uint8), cv2.DIST_L2, 5)
    d_in = cv2.distanceTransform(mask_full.astype(np.uint8), cv2.DIST_L2, 5)
    gt_area = float(max(1, mask_full.sum()))

    def loss_fine(xy):
        pen = 0.0
        for a, b in ((0, 1), (0, 2), (1, 2)):
            d = np.hypot(xy[2 * a] - xy[2 * b], xy[2 * a + 1] - xy[2 * b + 1])
            if d < 2.0 * CUP_RB - 0.001:
                pen += 80.0 * (2.0 * CUP_RB - 0.001 - d) ** 2
        pred = np.zeros((480, 640), dtype=np.uint8)
        for k in range(3):
            p_bot = np.column_stack([xy[2 * k] + CUP_RB * uc[:, 0],
                                     xy[2 * k + 1] + CUP_RB * uc[:, 1],
                                     np.full(36, Z_TABLE)])
            p_top = np.column_stack([xy[2 * k] + CUP_RT * uc[:, 0],
                                     xy[2 * k + 1] + CUP_RT * uc[:, 1],
                                     np.full(36, Z_TABLE + CUP_H)])
            uv = proj_pts(np.vstack([p_bot, p_top]))
            hull = cv2.convexHull(uv.astype(np.float32))
            cv2.fillConvexPoly(pred, np.round(hull).astype(np.int32), 1)
        pb = pred.astype(bool)
        return (d_out[pb & ~mask_full].sum() + d_in[mask_full & ~pb].sum()) / gt_area + pen

    xy0 = np.array(best_triple, dtype=np.float64)
    simplex = np.vstack([xy0] + [xy0 + 0.012 * np.eye(6)[k] for k in range(6)])
    res = minimize(
        loss_fine, xy0, method='Nelder-Mead',
        options={'initial_simplex': simplex, 'xatol': 2e-4, 'fatol': 1e-4, 'maxiter': 500}
    )
    return res.x.reshape(3, 2)


def make_cup_mesh_verts(rb=CUP_RB, rt=CUP_RT, H=CUP_H, n=36):
    """Convex truncated-cone vertex string for MuJoCo <mesh>."""
    ang = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    verts = []
    for a in ang:
        verts.append(f"{rb * np.cos(a):.5f} {rb * np.sin(a):.5f} 0.00000")
    for a in ang:
        verts.append(f"{rt * np.cos(a):.5f} {rt * np.sin(a):.5f} {H:.5f}")
    return " ".join(verts)


def make_camera_xyaxes(pos, target, up=(0.0, 0.0, 1.0)):
    """Compute MuJoCo camera xyaxes string looking from pos toward target."""
    pos = np.asarray(pos, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    z_gl = pos - target
    z_gl /= np.linalg.norm(z_gl)
    x_gl = np.cross(up, z_gl)
    x_gl /= np.linalg.norm(x_gl)
    y_gl = np.cross(z_gl, x_gl)
    return (f"{x_gl[0]:.6f} {x_gl[1]:.6f} {x_gl[2]:.6f} "
            f"{y_gl[0]:.6f} {y_gl[1]:.6f} {y_gl[2]:.6f}")


def build_xml(cup_xy, use_textures=True):
    """Build the MuJoCo XML model for the AgileX Piper + 3 upside-down cups."""
    # Fitted physical parameters (pure rigid-body contact & friction)
    mu_table  = 0.40
    mu_cup    = 0.55
    mu_fing   = 1.30
    tor_fing  = 0.005
    roll_fing = 0.001
    kp_grip   = 500.0
    kv_grip   = 30.0
    fmax_grip = 8.0
    pad_z0    = 0.106
    pad_z1    = 0.147
    pad_thy   = 0.0040
    v_ang     = 0.22
    v_flen    = 0.0075
    pad_xoff  = -0.004
    solref_f  = "0.012 1.0"
    solimp_f  = "0.90 0.95 0.003"

    # Calibrated main camera (OpenCV -> OpenGL/MuJoCo)
    cam_pos = -CAM_R_CB.T @ CAM_TVEC
    x_gl = CAM_R_CB[0]
    y_gl = -CAM_R_CB[1]
    ppx = 319.5 - CAM_CX
    ppy = 239.5 - CAM_CY

    # Novel viewpoint: clearly different front-left 3/4 view separating both bottom cups & showing full arm
    novel_pos = np.array([0.82, -0.46, 0.36])
    novel_xyaxes = make_camera_xyaxes(novel_pos, [0.34, 0.03, 0.13])

    cup_verts = make_cup_mesh_verts(CUP_RB, CUP_RT, CUP_H, n=36)
    pad_zc = 0.5 * (pad_z0 + pad_z1)
    pad_hz = 0.5 * (pad_z1 - pad_z0)
    pad_hy = 0.5 * pad_thy
    ca, sa = np.cos(v_ang), np.sin(v_ang)
    y_mid_r = pad_hy * ca + 0.0002
    dx_f = v_flen * ca
    rs_mid = 0.5 * (RS_SCREW1 + RS_SCREW2)

    if use_textures:
        tex_assets = """
    <texture type="skybox" builtin="gradient" rgb1="0.86 0.87 0.89" rgb2="0.72 0.74 0.77" width="256" height="256"/>
    <texture name="tex_cloth" type="2d" file="cloth.png"/>
    <texture name="tex_tiles" type="2d" file="tiles.png"/>
    <material name="mat_table" texture="tex_cloth" texrepeat="6 6" specular="0.04" shininess="0.08" reflectance="0.0"/>
    <material name="mat_floor" texture="tex_tiles" texrepeat="16 16" specular="0.16" shininess="0.30" reflectance="0.03"/>"""
    else:
        tex_assets = """
    <material name="mat_table" rgba="0.58 0.58 0.57 1" specular="0.04" shininess="0.08"/>
    <material name="mat_floor" rgba="0.68 0.65 0.61 1" specular="0.15" shininess="0.3"/>"""

    # Helper for one cup body (exact collision mesh + subtle visual rim/recess detail)
    def cup_body_xml(idx, cx, cy):
        return f"""
    <body name="cup{idx}" pos="{cx:.5f} {cy:.5f} {Z_TABLE:.5f}">
      <freejoint name="fj_cup{idx}"/>
      <inertial pos="0 0 {0.48 * CUP_H:.5f}" mass="{CUP_MASS}" diaginertia="0.00003 0.00003 0.000025"/>
      <geom name="g_cup{idx}" type="mesh" mesh="cup_mesh" material="mat_cup"
            condim="4" friction="{mu_cup} 0.01 0.001" solref="0.008 1" solimp="0.92 0.97 0.002"/>
      <!-- Visual-only rolled bottom lip and recessed upside-down cup base (group 1: RGB only, excluded from mask) -->
      <geom name="v_cup{idx}_lip" type="cylinder" group="1" pos="0 0 0.0016" size="{CUP_RB + 0.0008:.5f} 0.0016"
            material="mat_cup_lip" contype="0" conaffinity="0"/>
      <geom name="v_cup{idx}_top_in" type="cylinder" group="1" pos="0 0 {CUP_H + 0.0002:.5f}" size="{CUP_RT - 0.0028:.5f} 0.0002"
            material="mat_cup_recess" contype="0" conaffinity="0"/>
    </body>"""

    finger_cup_pairs = "\n    ".join(
        f'<pair geom1="{fg}" geom2="g_cup{c}" condim="6" '
        f'friction="{mu_fing} {mu_fing} {tor_fing} {roll_fing} {roll_fing}" '
        f'solref="{solref_f}" solimp="{solimp_f}"/>'
        for fg in ('fl_pad1', 'fl_pad2', 'fr_pad1', 'fr_pad2')
        for c in (1, 2, 3)
    )

    xml = f"""
<mujoco model="piper_cups">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="5" iterations="80" noslip_iterations="8"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight ambient="0.46 0.46 0.46" diffuse="0.32 0.32 0.32" specular="0.05 0.05 0.05"/>
    <quality shadowsize="2048"/>
  </visual>
  <asset>
    <mesh name="cup_mesh" vertex="{cup_verts}"/>
    {tex_assets}
    <material name="mat_table_side" rgba="0.50 0.50 0.49 1" specular="0.04" shininess="0.08"/>
    <material name="mat_tape" rgba="0.07 0.07 0.08 1" specular="0.35" shininess="0.55"/>
    <material name="mat_robot" rgba="0.11 0.11 0.12 1" specular="0.28" shininess="0.45"/>
    <material name="mat_robot_dark" rgba="0.07 0.07 0.08 1" specular="0.18" shininess="0.30"/>
    <material name="mat_white_band" rgba="0.88 0.88 0.87 1" specular="0.10" shininess="0.20"/>
    <material name="mat_silver" rgba="0.76 0.78 0.80 1" specular="0.65" shininess="0.80"/>
    <material name="mat_led" rgba="0.25 0.95 0.35 1" emission="0.8"/>
    <material name="mat_cup" rgba="0.93 0.94 0.93 1" specular="0.16" shininess="0.25"/>
    <material name="mat_cup_lip" rgba="0.95 0.96 0.95 1" specular="0.20" shininess="0.30"/>
    <material name="mat_cup_recess" rgba="0.86 0.88 0.88 1" specular="0.08" shininess="0.15"/>
  </asset>
  <worldbody>
    <light pos="0.35 -0.15 1.55" dir="0.04 0.06 -1" diffuse="0.42 0.42 0.41" specular="0.15 0.15 0.15" castshadow="true"/>
    <light pos="0.80 0.55 1.25" dir="-0.40 -0.35 -0.85" diffuse="0.28 0.28 0.29" specular="0.08 0.08 0.08" castshadow="false"/>
    <light pos="-0.25 -0.60 1.20" dir="0.35 0.45 -0.80" diffuse="0.18 0.18 0.19" specular="0.05 0.05 0.05" castshadow="false"/>

    <camera name="cam" pos="{cam_pos[0]:.6f} {cam_pos[1]:.6f} {cam_pos[2]:.6f}"
            xyaxes="{x_gl[0]:.6f} {x_gl[1]:.6f} {x_gl[2]:.6f} {y_gl[0]:.6f} {y_gl[1]:.6f} {y_gl[2]:.6f}"
            resolution="640 480" sensorsize="0.0064 0.0048"
            focalpixel="{CAM_FX:.4f} {CAM_FY:.4f}" principalpixel="{ppx:.4f} {ppy:.4f}"/>
    <camera name="novel" pos="{novel_pos[0]:.4f} {novel_pos[1]:.4f} {novel_pos[2]:.4f}"
            xyaxes="{novel_xyaxes}" fovy="46"/>

    <!-- Collision plane for table surface (invisible; textured table box provides visual) -->
    <geom name="table" type="plane" pos="0 0 {Z_TABLE:.5f}" size="1.5 1.5 0.05" rgba="0 0 0 0"
          condim="4" friction="{mu_table} 0.005 0.0005" solref="0.006 1"/>

    <!-- Visual table top ending at y = +0.262 m (matching real table edge on right) -->
    <geom name="table_vis" type="box" pos="0.24 -0.18 {Z_TABLE - 0.020:.5f}" size="0.52 0.442 0.020"
          material="mat_table" contype="0" conaffinity="0"/>
    <geom name="table_skirt" type="box" pos="0.24 -0.18 {Z_TABLE - 0.220:.5f}" size="0.51 0.436 0.180"
          material="mat_table_side" contype="0" conaffinity="0"/>
    <!-- Tiled lab floor below table (visible on right side of camera view and in novel view) -->
    <geom name="floor_vis" type="plane" pos="0.3 0.3 -0.40" size="2.5 2.5 0.05"
          material="mat_floor" contype="0" conaffinity="0"/>

    <!-- Black tape target frame on table (visual only) -->
    <geom name="tape_top"   type="box" pos="0.405 0.000 {Z_TABLE + 0.0003:.5f}" size="0.008 0.124 0.0003" material="mat_tape" contype="0" conaffinity="0"/>
    <geom name="tape_bot"   type="box" pos="0.550 0.000 {Z_TABLE + 0.0003:.5f}" size="0.008 0.124 0.0003" material="mat_tape" contype="0" conaffinity="0"/>
    <geom name="tape_left"  type="box" pos="0.478 -0.116 {Z_TABLE + 0.0003:.5f}" size="0.080 0.008 0.0003" material="mat_tape" contype="0" conaffinity="0"/>
    <geom name="tape_right" type="box" pos="0.478  0.116 {Z_TABLE + 0.0003:.5f}" size="0.080 0.008 0.0003" material="mat_tape" contype="0" conaffinity="0"/>

    <!-- Robot mounting base plate & pedestal -->
    <geom name="base_plate" type="box" pos="-0.025 0.004 {Z_TABLE + 0.006:.5f}" size="0.065 0.128 0.006" material="mat_robot_dark" contype="0" conaffinity="0"/>
    <geom name="base_pedestal" type="cylinder" pos="0 0 0.062" size="0.044 0.058" material="mat_robot" contype="0" conaffinity="0"/>

    <!-- AgileX Piper 6-DOF robot arm -->
    <body name="link1" pos="0 0 {PIPER_Z0:.8f}" gravcomp="1">
      <joint name="j1" type="hinge" axis="0 0 1" damping="0.0"/>
      <inertial pos="0 0 0" mass="0.5" diaginertia="0.002 0.002 0.002"/>
      <geom type="cylinder" pos="0 0 0" size="0.038 0.040" material="mat_robot" contype="0" conaffinity="0"/>

      <body name="link2" pos="0 0 0" gravcomp="1">
        <joint name="j2" type="hinge" axis="0 1 0" damping="0.0"/>
        <inertial pos="{PIPER_X2 / 2:.5f} 0 {PIPER_Z2 / 2:.5f}" mass="0.8" diaginertia="0.005 0.005 0.002"/>
        <geom type="cylinder" pos="0 0 0" euler="1.5708 0 0" size="0.040 0.044" material="mat_robot_dark" contype="0" conaffinity="0"/>
        <geom type="capsule" fromto="0 0 0 {PIPER_X2:.6f} 0 {PIPER_Z2:.6f}" size="0.032" material="mat_robot" contype="0" conaffinity="0"/>

        <body name="link3" pos="{PIPER_X2:.8f} 0 {PIPER_Z2:.8f}" euler="0 {PIPER_TH3:.8f} 0" gravcomp="1">
          <joint name="j3" type="hinge" axis="0 1 0" damping="0.0"/>
          <inertial pos="{PIPER_X3 / 2:.5f} 0 {PIPER_Z3 / 2:.5f}" mass="0.6" diaginertia="0.004 0.004 0.002"/>
          <geom type="cylinder" pos="0 0 0" euler="1.5708 0 0" size="0.036 0.038" material="mat_robot_dark" contype="0" conaffinity="0"/>
          <geom type="capsule" fromto="0 0 0 {PIPER_X3:.6f} 0 {PIPER_Z3:.6f}" size="0.030" material="mat_robot" contype="0" conaffinity="0"/>

          <body name="link4" pos="{PIPER_X3:.8f} 0 {PIPER_Z3:.8f}" gravcomp="1">
            <joint name="j4" type="hinge" axis="1 0 0" damping="0.0"/>
            <inertial pos="0 0 0" mass="0.3" diaginertia="0.001 0.001 0.001"/>
            <geom type="cylinder" pos="0 0 0" euler="1.5708 0 0" size="0.033 0.036" material="mat_robot_dark" contype="0" conaffinity="0"/>
            <geom type="sphere" pos="0.028 0.015 0.018" size="0.0025" material="mat_led" contype="0" conaffinity="0"/>

            <body name="link5" pos="0 0 0" euler="0 {PIPER_TH5:.8f} 0" gravcomp="1">
              <joint name="j5" type="hinge" axis="0 1 0" damping="0.0"/>
              <inertial pos="0 0 {PIPER_D6 / 2:.5f}" mass="0.3" diaginertia="0.001 0.001 0.001"/>
              <geom type="cylinder" pos="0 0 {PIPER_D6 / 2:.5f}" size="0.031 {PIPER_D6 / 2:.5f}" material="mat_robot" contype="0" conaffinity="0"/>
              <geom type="cylinder" pos="0 0 0.062" size="0.0315 0.011" material="mat_white_band" contype="0" conaffinity="0"/>

              <body name="link6" pos="0 0 {PIPER_D6:.8f}" gravcomp="1">
                <joint name="j6" type="hinge" axis="0 0 1" damping="0.0"/>
                <inertial pos="0 0 0.04" mass="0.3" diaginertia="0.001 0.001 0.001"/>

                <!-- Gripper base and horizontal linear rail -->
                <geom name="grip_body" type="box" pos="0 0 0.030" size="0.020 0.030 0.030" material="mat_robot_dark" contype="0" conaffinity="0"/>
                <geom name="grip_rail" type="box" pos="0 0 0.056" size="0.015 0.072 0.011" material="mat_robot" contype="0" conaffinity="0"/>

                <!-- Wrist-mounted Intel RealSense D435 camera and bracket -->
                <geom name="rs_neck"    type="box" pos="-0.045 -0.008 0.009" size="0.030 0.024 0.003" material="mat_robot_dark" contype="0" conaffinity="0"/>
                <geom name="rs_bracket" type="box" pos="-0.080 {rs_mid[1]:.5f} 0.009" size="0.015 0.042 0.003" material="mat_robot_dark" contype="0" conaffinity="0"/>
                <geom name="rs_body"    type="box" pos="-0.085 {rs_mid[1] - 0.003:.5f} 0.020" size="0.011 0.045 0.010" material="mat_silver" contype="0" conaffinity="0"/>
                <geom name="rs_s1"      type="cylinder" pos="{RS_SCREW1[0]:.5f} {RS_SCREW1[1]:.5f} 0.0055" size="0.006 0.0015" material="mat_silver" contype="0" conaffinity="0"/>
                <geom name="rs_s2"      type="cylinder" pos="{RS_SCREW2[0]:.5f} {RS_SCREW2[1]:.5f} 0.0055" size="0.006 0.0015" material="mat_silver" contype="0" conaffinity="0"/>
                <geom name="rs_s1_in"   type="cylinder" pos="{RS_SCREW1[0]:.5f} {RS_SCREW1[1]:.5f} 0.0052" size="0.0024 0.0016" material="mat_robot_dark" contype="0" conaffinity="0"/>
                <geom name="rs_s2_in"   type="cylinder" pos="{RS_SCREW2[0]:.5f} {RS_SCREW2[1]:.5f} 0.0052" size="0.0024 0.0016" material="mat_robot_dark" contype="0" conaffinity="0"/>

                <!-- Left parallel finger (moves along -y) -->
                <body name="finger_l" pos="0 0 0" gravcomp="1">
                  <joint name="slide_l" type="slide" axis="0 -1 0" range="-0.002 0.058" damping="2.0"/>
                  <inertial pos="0 -0.005 0.11" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
                  <geom name="fl_shank" type="box" pos="0 -0.008 0.086" size="0.014 0.006 0.020" material="mat_robot_dark" contype="0" conaffinity="0"/>
                  <geom name="fl_pad1" type="box" pos="{pad_xoff + dx_f:.5f} {-y_mid_r:.5f} {pad_zc:.5f}" euler="0 0 {v_ang:.5f}"
                        size="{v_flen:.5f} {pad_hy:.5f} {pad_hz:.5f}" material="mat_robot_dark"
                        condim="6" friction="{mu_fing} {tor_fing} {roll_fing}" solref="{solref_f}" solimp="{solimp_f}"/>
                  <geom name="fl_pad2" type="box" pos="{pad_xoff - dx_f:.5f} {-y_mid_r:.5f} {pad_zc:.5f}" euler="0 0 {-v_ang:.5f}"
                        size="{v_flen:.5f} {pad_hy:.5f} {pad_hz:.5f}" material="mat_robot_dark"
                        condim="6" friction="{mu_fing} {tor_fing} {roll_fing}" solref="{solref_f}" solimp="{solimp_f}"/>
                </body>

                <!-- Right parallel finger (moves along +y) -->
                <body name="finger_r" pos="0 0 0" gravcomp="1">
                  <joint name="slide_r" type="slide" axis="0 1 0" range="-0.002 0.058" damping="2.0"/>
                  <inertial pos="0 0.005 0.11" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
                  <geom name="fr_shank" type="box" pos="0 0.008 0.086" size="0.014 0.006 0.020" material="mat_robot_dark" contype="0" conaffinity="0"/>
                  <geom name="fr_pad1" type="box" pos="{pad_xoff + dx_f:.5f} {y_mid_r:.5f} {pad_zc:.5f}" euler="0 0 {-v_ang:.5f}"
                        size="{v_flen:.5f} {pad_hy:.5f} {pad_hz:.5f}" material="mat_robot_dark"
                        condim="6" friction="{mu_fing} {tor_fing} {roll_fing}" solref="{solref_f}" solimp="{solimp_f}"/>
                  <geom name="fr_pad2" type="box" pos="{pad_xoff - dx_f:.5f} {y_mid_r:.5f} {pad_zc:.5f}" euler="0 0 {v_ang:.5f}"
                        size="{v_flen:.5f} {pad_hy:.5f} {pad_hz:.5f}" material="mat_robot_dark"
                        condim="6" friction="{mu_fing} {tor_fing} {roll_fing}" solref="{solref_f}" solimp="{solimp_f}"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- Three upside-down plastic/paper cups -->
    {cup_body_xml(1, cup_xy[0, 0], cup_xy[0, 1])}
    {cup_body_xml(2, cup_xy[1, 0], cup_xy[1, 1])}
    {cup_body_xml(3, cup_xy[2, 0], cup_xy[2, 1])}
  </worldbody>

  <contact>
    <exclude body1="finger_l" body2="finger_r"/>
    <pair geom1="table" geom2="g_cup1" condim="4" friction="{mu_table} {mu_table} 0.005 0.0005 0.0005" solref="0.006 1"/>
    <pair geom1="table" geom2="g_cup2" condim="4" friction="{mu_table} {mu_table} 0.005 0.0005 0.0005" solref="0.006 1"/>
    <pair geom1="table" geom2="g_cup3" condim="4" friction="{mu_table} {mu_table} 0.005 0.0005 0.0005" solref="0.006 1"/>
    {finger_cup_pairs}
  </contact>

  <actuator>
    <position name="a_j1" joint="j1" kp="4000"/>
    <position name="a_j2" joint="j2" kp="4000"/>
    <position name="a_j3" joint="j3" kp="4000"/>
    <position name="a_j4" joint="j4" kp="2500"/>
    <position name="a_j5" joint="j5" kp="2500"/>
    <position name="a_j6" joint="j6" kp="2000"/>
    <velocity name="v_j1" joint="j1" kv="120"/>
    <velocity name="v_j2" joint="j2" kv="120"/>
    <velocity name="v_j3" joint="j3" kv="120"/>
    <velocity name="v_j4" joint="j4" kv="80"/>
    <velocity name="v_j5" joint="j5" kv="80"/>
    <velocity name="v_j6" joint="j6" kv="60"/>
    <position name="a_sl" joint="slide_l" kp="{kp_grip}" kv="{kv_grip}" forcerange="{-fmax_grip} {fmax_grip}"/>
    <position name="a_sr" joint="slide_r" kp="{kp_grip}" kv="{kv_grip}" forcerange="{-fmax_grip} {fmax_grip}"/>
  </actuator>
</mujoco>
"""
    return xml


def simulate(in_dir, out_dir, render=False):
    t_start = time.time()
    os.makedirs(out_dir, exist_ok=True)

    mask0_img = cv2.imread(os.path.join(in_dir, 'mask_cups.png'), cv2.IMREAD_GRAYSCALE)
    if mask0_img is None:
        raise FileNotFoundError(f"Could not read {os.path.join(in_dir, 'mask_cups.png')}")
    mask0 = mask0_img > 127

    rob = np.load(os.path.join(in_dir, 'robot.npz'))
    times = rob['t'].astype(np.float64)
    joints = rob['joints'].astype(np.float64)
    gripper = np.clip(rob['gripper'].astype(np.float64), 0.0, 0.115)
    T = len(times)

    # Fit initial 3D positions of the three cups on the table from mask_cups.png
    cup_xy = estimate_3_cups(mask0)

    # Build MuJoCo model
    assets = make_procedural_textures() if render else {}
    xml = build_xml(cup_xy, use_textures=render)
    model = mujoco.MjModel.from_xml_string(xml, assets=assets)
    data = mujoco.MjData(model)

    # Initialize robot to frame 0
    data.qpos[:6] = joints[0]
    data.qpos[6] = gripper[0] * 0.5
    data.qpos[7] = gripper[0] * 0.5
    data.ctrl[:6] = joints[0]
    data.ctrl[6:12] = 0.0
    data.ctrl[12] = gripper[0] * 0.5
    data.ctrl[13] = gripper[0] * 0.5
    mujoco.mj_forward(model, data)

    # Smooth C1 PCHIP spline interpolation of recorded robot motion (no overshoot)
    if T >= 2:
        # Guard against non-strictly-increasing timestamps
        t_mono = times.copy()
        for i in range(1, T):
            if t_mono[i] <= t_mono[i - 1]:
                t_mono[i] = t_mono[i - 1] + 1e-3
        j_spl = PchipInterpolator(t_mono, joints, axis=0)
        jd_spl = j_spl.derivative()
        g_spl = PchipInterpolator(t_mono, gripper)
    else:
        t_mono = times
        j_spl = jd_spl = g_spl = None

    # Identify exact cup collision geom IDs for visible-silhouette segmentation
    cup_gids = np.array(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f'g_cup{k}') for k in (1, 2, 3)],
        dtype=np.int32,
    )

    seg_opt = mujoco.MjvOption()
    seg_opt.geomgroup[1] = 0  # hide visual-only lip detail during mask segmentation
    rgb_opt = mujoco.MjvOption()
    rgb_opt.geomgroup[1] = 1  # show full visual detail during RGB video rendering

    renderer = mujoco.Renderer(model, height=480, width=640)
    masks = np.zeros((T, 480, 640), dtype=bool)

    cam_writer = None
    nov_writer = None
    if render:
        cam_path = os.path.join(out_dir, 'camera.mp4')
        nov_path = os.path.join(out_dir, 'novel.mp4')
        cam_writer = imageio_ffmpeg.write_frames(
            cam_path, (640, 480), fps=10, codec='libx264',
            pix_fmt_out='yuv420p', macro_block_size=16, output_params=['-crf', '20']
        )
        nov_writer = imageio_ffmpeg.write_frames(
            nov_path, (640, 480), fps=10, codec='libx264',
            pix_fmt_out='yuv420p', macro_block_size=16, output_params=['-crf', '20']
        )
        cam_writer.send(None)
        nov_writer.send(None)

    def capture(fi):
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera='cam', scene_option=seg_opt)
        seg = renderer.render()[:, :, 0]
        masks[fi] = np.isin(seg, cup_gids)

        if render:
            renderer.disable_segmentation_rendering()
            renderer.update_scene(data, camera='cam', scene_option=rgb_opt)
            cam_writer.send(renderer.render())
            renderer.update_scene(data, camera='novel', scene_option=rgb_opt)
            nov_writer.send(renderer.render())

    capture(0)
    dt_sim = model.opt.timestep
    for f in range(T - 1):
        t_a, t_b = float(t_mono[f]), float(t_mono[f + 1])
        dt_frame = max(dt_sim, t_b - t_a)
        n_sub = max(1, int(round(dt_frame / dt_sim)))
        ts = np.linspace(t_a, t_b, n_sub + 1)[1:]
        js = j_spl(ts)
        jds = jd_spl(ts)
        gs = g_spl(ts) * 0.5
        for s in range(n_sub):
            data.ctrl[:6] = js[s]
            data.ctrl[6:12] = jds[s]
            data.ctrl[12] = gs[s]
            data.ctrl[13] = gs[s]
            mujoco.mj_step(model, data)
        capture(f + 1)

    renderer.close()
    if cam_writer is not None:
        cam_writer.close()
    if nov_writer is not None:
        nov_writer.close()

    np.savez_compressed(os.path.join(out_dir, 'masks.npz'), cups=masks)
    elapsed = time.time() - t_start
    print(f"[sim.py] {in_dir} -> {out_dir} ({T} frames, render={render}) in {elapsed:.2f}s")


def main():
    parser = argparse.ArgumentParser(description="AgileX Piper cup-stacking simulator")
    parser.add_argument("in_dir", help="Input directory containing first.png, mask_cups.png, robot.npz")
    parser.add_argument("out_dir", help="Output directory for masks.npz (and camera.mp4, novel.mp4 with --render)")
    parser.add_argument("--render", action="store_true", help="Render camera.mp4 and novel.mp4")
    args = parser.parse_args()
    simulate(args.in_dir, args.out_dir, render=args.render)


if __name__ == "__main__":
    main()
