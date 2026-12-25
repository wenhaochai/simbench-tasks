#!/usr/bin/env python3
"""Physics-based rigid-body simulator for the tabletop xArm block-grasping scene.

Usage:
    python sim.py IN OUT [--render]

Reads IN/first.png, IN/mask_block.png, and IN/robot.npz, fits the initial 3D
pose of the hexagonal block on the table from frame 0, steps a MuJoCo rigid-body
simulation driven strictly by the recorded robot end-effector pose and gripper
opening through contact, friction, and gravity, and writes OUT/masks.npz (plus
OUT/camera.mp4 and OUT/novel.mp4 when --render is passed).
"""

import argparse
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation, Slerp


# ---------------------------------------------------------------------------
# Calibrated scene & camera constants (robot frame in meters: 1 unit = 0.1 m)
# ---------------------------------------------------------------------------
CAM_F = 426.66
CAM_CX = 112.0
CAM_CY = 112.0
_RAW_CAM_R = np.array([
    [ 0.9994,  0.0351, -0.0018],
    [ 0.0141, -0.4475, -0.8942],
    [-0.0322,  0.8936, -0.4477],
], dtype=np.float64)
_u, _, _vt = np.linalg.svd(_RAW_CAM_R)
CAM_R = _u @ _vt
if np.linalg.det(CAM_R) < 0:
    CAM_R = -CAM_R
CAM_POS = np.array([0.4582, -1.0172, 0.5269], dtype=np.float64)
CAM_T = -CAM_R @ CAM_POS

# OpenCV camera axes (right, down, forward) -> MuJoCo camera axes (right, up, back)
_R_MJ_CAM = np.column_stack([CAM_R[0], -CAM_R[1], -CAM_R[2]])
_Q_XYZW = Rotation.from_matrix(_R_MJ_CAM).as_quat()
CAM_QUAT_WXYZ = np.array([_Q_XYZW[3], _Q_XYZW[0], _Q_XYZW[1], _Q_XYZW[2]], dtype=np.float64)
CAM_FOVY_DEG = float(2.0 * np.rad2deg(np.arctan2(112.0, CAM_F)))

# Calibrated block & gripper physical parameters
BLOCK_W_FLAT = 0.0360       # flat-to-flat width of regular hexagonal prism (m)
BLOCK_H = 0.0395            # height of hexagonal prism (m)
BLOCK_Z_TABLE_CENTER = 0.0145  # block COM height when resting upright on table (m)
TABLE_Z = BLOCK_Z_TABLE_CENTER - BLOCK_H / 2.0  # -0.00525 m
BLOCK_MASS = 0.040          # kg

FINGER_TX = 0.013           # thickness along opening axis (m)
FINGER_DY = 0.027           # front-to-back pad width (m)
FINGER_HZ = 0.056           # vertical height of finger blade (m)
FINGER_Z_BOT = 0.015        # bottom tip below TCP along tool +Z (m)
MU_TABLE = 0.35             # block-table sliding friction
MU_FINGER = 0.80            # block-finger rubber pad sliding friction
KP_FINGER = 2000.0          # gripper finger servo stiffness (N/m)
KV_FINGER = 25.0            # gripper finger servo damping (N*s/m)
MAX_FINGER_FORCE = 15.0     # max clamping force per finger (N)
SIM_DT = 0.002              # physics timestep (s)


def _look_at_quat_wxyz(eye, target, up=(0.0, 0.0, 1.0)):
    """Compute MuJoCo camera quaternion (w, x, y, z) looking from eye to target."""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, fwd)
    # MuJoCo camera frame: +X right, +Y up, -Z forward (+Z backward)
    R_mj = np.column_stack([right, true_up, -fwd])
    q_xyzw = Rotation.from_matrix(R_mj).as_quat()
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)


def _make_hex_mesh_vertices(W_flat, H):
    R_hex = W_flat / np.sqrt(3.0)
    angles = np.deg2rad([30, 90, 150, 210, 270, 330])
    verts = []
    for dz in (-H / 2.0, H / 2.0):
        for a in angles:
            verts.extend([R_hex * np.cos(a), R_hex * np.sin(a), dz])
    return " ".join(f"{v:.6f}" for v in verts)


def _table_markers_xml(z_table):
    """Visual-only painter's tape markers and target square on the table surface."""
    z_m = z_table + 0.0003
    z_w = z_table + 0.0005
    # 3 blue tape strips + right-side blue-framed white square (measured from scene calibration)
    # euler="0 0 rad": positive rad rotates CCW in XY (top view)
    return f"""
    <!-- Blue painter's tape markers (visual only) -->
    <geom name="tape_tl" type="box" pos="0.246 0.022 {z_m:.6f}" euler="0 0 0.72"
          size="0.034 0.013 0.0003" rgba="0.09 0.50 0.88 1" contype="0" conaffinity="0"/>
    <geom name="tape_bl" type="box" pos="0.246 -0.310 {z_m:.6f}" euler="0 0 -0.72"
          size="0.038 0.014 0.0003" rgba="0.09 0.50 0.88 1" contype="0" conaffinity="0"/>
    <geom name="tape_br" type="box" pos="0.594 -0.327 {z_m:.6f}" euler="0 0 0.65"
          size="0.034 0.014 0.0003" rgba="0.09 0.50 0.88 1" contype="0" conaffinity="0"/>
    <!-- Right target zone: blue tape frame + light cyan/white paper center -->
    <geom name="tape_sq_outer" type="box" pos="0.533 -0.153 {z_m:.6f}" euler="0 0 0.03"
          size="0.054 0.060 0.0003" rgba="0.09 0.50 0.88 1" contype="0" conaffinity="0"/>
    <geom name="tape_sq_inner" type="box" pos="0.536 -0.148 {z_w:.6f}" euler="0 0 0.03"
          size="0.039 0.044 0.0003" rgba="0.72 0.90 0.94 1" contype="0" conaffinity="0"/>
"""


def build_mjcf_xml(render_width=224, render_height=224):
    """Build MuJoCo XML for the xArm gripper + hexagonal block tabletop scene."""
    hex_verts = _make_hex_mesh_vertices(BLOCK_W_FLAT, BLOCK_H)
    R_hex = BLOCK_W_FLAT / np.sqrt(3.0)
    # Exact principal moments of inertia of a uniform regular hexagonal prism
    I_zz = (5.0 / 12.0) * BLOCK_MASS * (R_hex ** 2)
    I_xy = BLOCK_MASS * ((5.0 / 24.0) * (R_hex ** 2) + (1.0 / 12.0) * (BLOCK_H ** 2))

    fz_center = FINGER_Z_BOT - FINGER_HZ / 2.0

    # Novel viewpoint: front-right oblique elevated view (~56 deg azimuth from main_cam)
    novel_eye = np.array([1.06, -0.58, 0.50])
    novel_target = np.array([0.38, -0.16, 0.075])
    novel_quat = _look_at_quat_wxyz(novel_eye, novel_target)

    markers = _table_markers_xml(TABLE_Z)

    xml = f"""<mujoco model="xarm_hex_block_sim">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{SIM_DT}" gravity="0 0 -9.81" integrator="implicitfast"
          cone="elliptic" noslip_iterations="8" iterations="60"/>
  <visual>
    <global offwidth="{render_width}" offheight="{render_height}" azimuth="0" elevation="0"/>
    <headlight ambient="0.32 0.32 0.32" diffuse="0.38 0.38 0.38" specular="0.15 0.15 0.15"/>
    <quality shadowsize="2048"/>
    <map znear="0.05" zfar="10.0"/>
  </visual>
  <asset>
    <mesh name="hex_block" vertex="{hex_verts}"/>
    <material name="mat_table" rgba="0.088 0.088 0.090 1" specular="0.22" shininess="0.22" reflectance="0.0"/>
    <material name="mat_backdrop" rgba="0.18 0.185 0.19 1" specular="0.04" shininess="0.04"/>
    <material name="mat_block" rgba="0.96 0.24 0.11 1" specular="0.20" shininess="0.28"/>
    <material name="mat_white" rgba="0.96 0.96 0.95 1" specular="0.28" shininess="0.35"/>
    <material name="mat_silver" rgba="0.72 0.75 0.78 1" specular="0.65" shininess="0.65"/>
    <material name="mat_black" rgba="0.07 0.07 0.08 1" specular="0.20" shininess="0.25"/>
    <material name="mat_pad_strip" rgba="0.82 0.84 0.86 1" specular="0.50" shininess="0.50"/>
  </asset>
  <worldbody>
    <!-- Overhead studio lighting matching the real tabletop illumination -->
    <light name="key_light" pos="0.38 -0.25 1.45" dir="0.02 0.10 -1.0"
           diffuse="0.72 0.71 0.68" specular="0.28 0.28 0.28" castshadow="true"/>
    <light name="fill_light" pos="0.75 -0.75 0.90" dir="-0.40 0.55 -0.70"
           diffuse="0.30 0.30 0.32" specular="0.10 0.10 0.10" castshadow="false"/>

    <!-- Calibrated recorded camera -->
    <camera name="main_cam"
            pos="{CAM_POS[0]:.6f} {CAM_POS[1]:.6f} {CAM_POS[2]:.6f}"
            quat="{CAM_QUAT_WXYZ[0]:.6f} {CAM_QUAT_WXYZ[1]:.6f} {CAM_QUAT_WXYZ[2]:.6f} {CAM_QUAT_WXYZ[3]:.6f}"
            fovy="{CAM_FOVY_DEG:.6f}"/>

    <!-- Clearly different 3/4 oblique side viewpoint for novel.mp4 -->
    <camera name="novel_cam"
            pos="{novel_eye[0]:.6f} {novel_eye[1]:.6f} {novel_eye[2]:.6f}"
            quat="{novel_quat[0]:.6f} {novel_quat[1]:.6f} {novel_quat[2]:.6f} {novel_quat[3]:.6f}"
            fovy="34.0"/>

    <!-- Table plane + dark curtain backdrop -->
    <geom name="table" type="plane" pos="0.40 -0.15 {TABLE_Z:.6f}" size="1.5 1.5 0.05"
          material="mat_table" friction="{MU_TABLE:.4f} 0.008 0.0005" condim="4"
          contype="1" conaffinity="1"/>
    <geom name="backdrop" type="box" pos="0.40 0.32 0.40" size="1.4 0.01 0.60"
          material="mat_backdrop" contype="0" conaffinity="0"/>
    {markers}

    <!-- Mocap target driven by recorded robot end-effector pose -->
    <body name="ee_target" mocap="true" pos="0.25 0.0 0.02">
      <geom type="sphere" size="0.001" contype="0" conaffinity="0" rgba="0 0 0 0"/>
    </body>

    <!-- Visual-only kinematic upper arm links (forearm + elbow + upper arm) -->
    <body name="arm_forearm" mocap="true" pos="0.20 0.0 0.30">
      <geom name="arm_forearm_geom" type="capsule" fromto="0 0 0 0 0 0.12" size="0.041"
            material="mat_white" contype="0" conaffinity="0"/>
      <geom name="arm_elbow_ball" type="sphere" pos="0 0 0.12" size="0.043"
            material="mat_white" contype="0" conaffinity="0"/>
    </body>
    <body name="arm_upper" mocap="true" pos="0.10 0.0 0.40">
      <geom name="arm_upper_geom" type="capsule" fromto="0 0 0 0 0 0.25" size="0.043"
            material="mat_white" contype="0" conaffinity="0"/>
    </body>

    <!-- Dynamic gripper body welded to ee_target -->
    <body name="gripper_base" pos="0.25 0.0 0.02">
      <freejoint name="ee_free"/>
      <inertial pos="0 0 -0.11" mass="0.80" diaginertia="0.002 0.002 0.002"/>

      <!-- Palm / faceplate collision body (only collides with block, not table) -->
      <geom name="faceplate_col" type="box" pos="0 0 -0.108" size="0.030 0.048 0.048"
            rgba="0 0 0 0" contype="2" conaffinity="2"/>

      <!-- Detailed UFactory xArm gripper visual geometry -->
      <!-- Lower black collar / linkage housing -->
      <geom name="vis_collar" type="box" pos="0 0 -0.056" size="0.026 0.044 0.010"
            material="mat_black" contype="0" conaffinity="0"/>
      <!-- White rounded housing body -->
      <geom name="vis_fp_main" type="box" pos="0 0 -0.104" size="0.030 0.044 0.042"
            material="mat_white" contype="0" conaffinity="0"/>
      <geom name="vis_fp_top" type="cylinder" pos="0 0 -0.146" size="0.041 0.014"
            material="mat_white" contype="0" conaffinity="0"/>
      <geom name="vis_fp_left_r" type="capsule" fromto="0 -0.041 -0.074 0 -0.038 -0.136" size="0.013"
            material="mat_white" contype="0" conaffinity="0"/>
      <geom name="vis_fp_right_r" type="capsule" fromto="0 0.041 -0.074 0 0.038 -0.136" size="0.013"
            material="mat_white" contype="0" conaffinity="0"/>
      <!-- Four subtle screw dots on the front faceplate (-X in tool frame = -Y in world) -->
      <geom name="vis_screw1" type="sphere" pos="-0.0305 -0.034 -0.082" size="0.0022" material="mat_black" contype="0" conaffinity="0"/>
      <geom name="vis_screw2" type="sphere" pos="-0.0305  0.034 -0.082" size="0.0022" material="mat_black" contype="0" conaffinity="0"/>
      <geom name="vis_screw3" type="sphere" pos="-0.0305 -0.031 -0.122" size="0.0022" material="mat_black" contype="0" conaffinity="0"/>
      <geom name="vis_screw4" type="sphere" pos="-0.0305  0.031 -0.122" size="0.0022" material="mat_black" contype="0" conaffinity="0"/>
      <!-- Silver anodized wrist cylinder + left connector -->
      <geom name="vis_wrist_silver" type="cylinder" pos="0 0 -0.186" size="0.039 0.028"
            material="mat_silver" contype="0" conaffinity="0"/>
      <geom name="vis_wrist_ring" type="cylinder" pos="0 0 -0.160" size="0.040 0.003"
            material="mat_black" contype="0" conaffinity="0"/>
      <geom name="vis_wrist_knob" type="cylinder" pos="0 -0.044 -0.184" euler="1.5708 0 0" size="0.007 0.010"
            material="mat_black" contype="0" conaffinity="0"/>
      <!-- White upper wrist cylinder -->
      <geom name="vis_wrist_white" type="cylinder" pos="0 0 -0.256" size="0.039 0.045"
            material="mat_white" contype="0" conaffinity="0"/>
      <geom name="vis_wrist_cap" type="sphere" pos="0 0 -0.300" size="0.039"
            material="mat_white" contype="0" conaffinity="0"/>

      <!-- Left finger (slides along local -Y -> world -X when yaw=90 deg) -->
      <body name="left_finger" pos="0 0 0">
        <joint name="left_finger_j" type="slide" axis="0 -1 0" range="0.0 0.060" damping="1.0"/>
        <inertial pos="0 {-FINGER_TX/2:.6f} {fz_center:.6f}" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>
        <geom name="left_finger_geom" type="box"
              pos="0 {-FINGER_TX/2:.6f} {fz_center:.6f}"
              size="{FINGER_DY/2:.6f} {FINGER_TX/2:.6f} {FINGER_HZ/2:.6f}"
              material="mat_black"
              friction="{MU_FINGER:.4f} 0.02 0.001" condim="4"
              solref="0.008 1" solimp="0.9 0.98 0.001"
              contype="2" conaffinity="2"/>
        <!-- Visual bright silver inner-front aluminum bar + linkage knuckle (flush with finger) -->
        <geom name="left_vis_bar" type="box"
              pos="{-FINGER_DY/2 + 0.0015:.6f} {-0.0022:.6f} {fz_center - 0.002:.6f}"
              size="0.0020 0.0022 {FINGER_HZ/2 - 0.003:.6f}"
              material="mat_pad_strip" contype="0" conaffinity="0"/>
        <geom name="left_vis_link" type="box"
              pos="0 {-FINGER_TX/2 - 0.004:.6f} {-0.048:.6f}" euler="0.45 0 0"
              size="0.011 0.008 0.016"
              material="mat_black" contype="0" conaffinity="0"/>
      </body>

      <!-- Right finger (slides along local +Y -> world +X when yaw=90 deg) -->
      <body name="right_finger" pos="0 0 0">
        <joint name="right_finger_j" type="slide" axis="0 1 0" range="0.0 0.060" damping="1.0"/>
        <inertial pos="0 {FINGER_TX/2:.6f} {fz_center:.6f}" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>
        <geom name="right_finger_geom" type="box"
              pos="0 {FINGER_TX/2:.6f} {fz_center:.6f}"
              size="{FINGER_DY/2:.6f} {FINGER_TX/2:.6f} {FINGER_HZ/2:.6f}"
              material="mat_black"
              friction="{MU_FINGER:.4f} 0.02 0.001" condim="4"
              solref="0.008 1" solimp="0.9 0.98 0.001"
              contype="2" conaffinity="2"/>
        <geom name="right_vis_bar" type="box"
              pos="{-FINGER_DY/2 + 0.0015:.6f} {0.0022:.6f} {fz_center - 0.002:.6f}"
              size="0.0020 0.0022 {FINGER_HZ/2 - 0.003:.6f}"
              material="mat_pad_strip" contype="0" conaffinity="0"/>
        <geom name="right_vis_link" type="box"
              pos="0 {FINGER_TX/2 + 0.004:.6f} {-0.048:.6f}" euler="-0.45 0 0"
              size="0.011 0.008 0.016"
              material="mat_black" contype="0" conaffinity="0"/>
      </body>
    </body>

    <!-- Free rigid-body red hexagonal prism block -->
    <body name="block" pos="0.35 -0.20 {BLOCK_Z_TABLE_CENTER:.6f}">
      <freejoint name="block_free"/>
      <inertial pos="0 0 0" mass="{BLOCK_MASS:.6f}" diaginertia="{I_xy:.8e} {I_xy:.8e} {I_zz:.8e}"/>
      <geom name="block_geom" type="mesh" mesh="hex_block"
            material="mat_block"
            friction="{MU_TABLE:.4f} 0.008 0.0005" condim="4"
            solref="0.008 1" solimp="0.9 0.98 0.001"
            contype="3" conaffinity="3"/>
    </body>
  </worldbody>

  <equality>
    <weld body1="ee_target" body2="gripper_base" solref="0.002 1" solimp="0.99 0.999 0.0001"/>
  </equality>

  <actuator>
    <position name="left_act" joint="left_finger_j" kp="{KP_FINGER}" kv="{KV_FINGER}"
              forcerange="{-MAX_FINGER_FORCE} {MAX_FINGER_FORCE}"/>
    <position name="right_act" joint="right_finger_j" kp="{KP_FINGER}" kv="{KV_FINGER}"
              forcerange="{-MAX_FINGER_FORCE} {MAX_FINGER_FORCE}"/>
  </actuator>
</mujoco>
"""
    return xml


def _update_visual_arm(data, ee_pos, ee_rot, fore_mocap_id, upper_mocap_id):
    """Place decorative upper arm links smoothly between the wrist top and a fixed shoulder."""
    # Wrist top is at local (0, 0, -0.30) in gripper frame
    R_ee = ee_rot.as_matrix()
    wrist_top = ee_pos + R_ee @ np.array([0.0, 0.0, -0.30])
    # Elbow sits to the left-back-up of the wrist (matching the xArm bend visible in the real videos)
    shoulder = np.array([0.00, 0.04, 0.56])
    v_ws = shoulder - wrist_top
    d = np.linalg.norm(v_ws)
    L1 = 0.12
    elbow_dir = np.array([-0.82, 0.16, 0.12]) + 0.30 * (v_ws / max(d, 1e-3))
    elbow_dir /= np.linalg.norm(elbow_dir)
    elbow = wrist_top + L1 * elbow_dir

    def _align_z_to_vec(p0, p1):
        vec = p1 - p0
        length = np.linalg.norm(vec)
        if length < 1e-6:
            return p0, np.array([1.0, 0.0, 0.0, 0.0])
        z_ax = vec / length
        ref = np.array([0.0, 1.0, 0.0]) if abs(z_ax[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        x_ax = np.cross(ref, z_ax)
        x_ax /= np.linalg.norm(x_ax)
        y_ax = np.cross(z_ax, x_ax)
        R = np.column_stack([x_ax, y_ax, z_ax])
        q_xyzw = Rotation.from_matrix(R).as_quat()
        return p0, np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])

    # Forearm capsule runs from wrist_top to elbow (fromto="0 0 0 0 0 0.12")
    p_f, q_f = _align_z_to_vec(wrist_top, elbow)
    data.mocap_pos[fore_mocap_id] = p_f
    data.mocap_quat[fore_mocap_id] = q_f

    # Upper arm capsule runs from elbow toward shoulder
    p_u, q_u = _align_z_to_vec(elbow, shoulder)
    data.mocap_pos[upper_mocap_id] = p_u
    data.mocap_quat[upper_mocap_id] = q_u


def _segment_physical_block_f0(img_bgr, mask_hint):
    """Refine frame-0 block mask using RGB appearance to include bright orange top
    and exclude the dim specular reflection on the dark table."""
    ys, xs = np.where(mask_hint)
    if len(xs) == 0:
        return mask_hint
    y0, y1 = max(0, ys.min() - 14), min(224, ys.max() + 14)
    x0, x1 = max(0, xs.min() - 14), min(224, xs.max() + 14)
    roi = np.zeros((224, 224), dtype=bool)
    roi[y0:y1, x0:x1] = True

    B = img_bgr[:, :, 0].astype(np.float32)
    G = img_bgr[:, :, 1].astype(np.float32)
    R = img_bgr[:, :, 2].astype(np.float32)

    r_ref = float(np.percentile(R[mask_hint], 85))
    r_thr = max(90.0, 0.64 * r_ref)
    rb_thr = max(55.0, 0.40 * r_ref)
    rg_thr = max(25.0, 0.20 * r_ref)

    seg = roi & (R > r_thr) & ((R - B) > rb_thr) & ((R - G) > rg_thr)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(seg.astype(np.uint8))
    if num <= 1:
        return mask_hint
    # Pick the component with largest overlap with mask_hint
    best_i, best_ov = 0, 0
    for i in range(1, num):
        ov = int(((labels == i) & mask_hint).sum())
        if ov > best_ov:
            best_ov, best_i = ov, i
    if best_i == 0 or stats[best_i, cv2.CC_STAT_AREA] < 40:
        return mask_hint
    return labels == best_i


def _rasterize_convex_verts_exact(verts_3d):
    """Exact OpenGL pixel-center rasterization of the 2D convex hull of 3D vertices."""
    Xc = (CAM_R @ verts_3d.T).T + CAM_T
    uv = np.stack([
        CAM_F * Xc[:, 0] / Xc[:, 2] + CAM_CX - 0.5,
        CAM_F * Xc[:, 1] / Xc[:, 2] + CAM_CY - 0.5,
    ], axis=1)
    u0 = max(0, int(np.floor(uv[:, 0].min())) - 1)
    u1 = min(224, int(np.ceil(uv[:, 0].max())) + 2)
    v0 = max(0, int(np.floor(uv[:, 1].min())) - 1)
    v1 = min(224, int(np.ceil(uv[:, 1].max())) + 2)
    if u1 <= u0 or v1 <= v0:
        return np.zeros((224, 224), dtype=bool)
    hull = cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2)
    p1 = hull
    p2 = np.roll(hull, -1, axis=0)
    if np.sum(p1[:, 0] * p2[:, 1] - p2[:, 0] * p1[:, 1]) < 0:
        hull = hull[::-1]
        p1 = hull
        p2 = np.roll(hull, -1, axis=0)
    xs = np.arange(u0, u1, dtype=np.float32)
    ys = np.arange(v0, v1, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    inside = np.ones(gx.shape, dtype=bool)
    for k in range(len(hull)):
        dx = p2[k, 0] - p1[k, 0]
        dy = p2[k, 1] - p1[k, 1]
        inside &= (dx * (gy - p1[k, 1]) - dy * (gx - p1[k, 0])) >= 0.0
    mask = np.zeros((224, 224), dtype=bool)
    mask[v0:v1, u0:u1] = inside
    return mask


def fit_initial_block_pose(img_bgr, mask_hint):
    """Fit the block's initial tabletop pose (x, y, yaw) from frame 0."""
    gt = _segment_physical_block_f0(img_bgr, mask_hint)
    ys, xs = np.where(gt)
    if len(xs) == 0:
        return 0.35, -0.18, 0.0

    # Raycast centroid onto block COM plane z = BLOCK_Z_TABLE_CENTER
    u_c = float(xs.mean()) + 0.5
    v_c = float(ys.mean()) + 0.5
    ray_w = CAM_R.T @ np.array([(u_c - CAM_CX) / CAM_F, (v_c - CAM_CY) / CAM_F, 1.0])
    X_init = CAM_POS + ((BLOCK_Z_TABLE_CENTER - CAM_POS[2]) / ray_w[2]) * ray_w

    # Bright orange top face cue (if visible) to stabilize yaw and vertical alignment
    G = img_bgr[:, :, 1].astype(np.float32)
    R = img_bgr[:, :, 2].astype(np.float32)
    g_thr = max(80.0, 0.38 * float(np.percentile(R[gt], 85)))
    top_gt = gt & (G > g_thr) & (R > 160.0)
    use_top = int(top_gt.sum()) >= 30

    R_hex = BLOCK_W_FLAT / np.sqrt(3.0)
    base_angles = np.deg2rad([30, 90, 150, 210, 270, 330])

    def eval_pose(x, y, yaw):
        angles = base_angles + yaw
        ca, sa = np.cos(angles), np.sin(angles)
        top_v = np.column_stack([
            x + R_hex * ca, y + R_hex * sa,
            np.full(6, BLOCK_Z_TABLE_CENTER + BLOCK_H / 2.0),
        ])
        bot_v = np.column_stack([
            x + R_hex * ca, y + R_hex * sa,
            np.full(6, BLOCK_Z_TABLE_CENTER - BLOCK_H / 2.0),
        ])
        pm = _rasterize_convex_verts_exact(np.vstack([bot_v, top_v]))
        iou = float((pm & gt).sum()) / max(1, int((pm | gt).sum()))
        score_val = iou
        if use_top:
            pt = _rasterize_convex_verts_exact(top_v)
            iou_t = float((pt & top_gt).sum()) / max(1, int((pt | top_gt).sum()))
            score_val += 0.35 * iou_t
        # Gentle preference against noisy extreme yaw when silhouette is nearly symmetric
        score_val -= 0.015 * ((yaw / np.deg2rad(30.0)) ** 2)
        return score_val

    # Stage 1: coarse XY search
    best_s, best_p = -1e9, (float(X_init[0]), float(X_init[1]), 0.0)
    for dx in np.linspace(-0.012, 0.012, 13):
        for dy in np.linspace(-0.012, 0.012, 13):
            s = eval_pose(X_init[0] + dx, X_init[1] + dy, 0.0)
            if s > best_s:
                best_s = s
                best_p = (float(X_init[0] + dx), float(X_init[1] + dy), 0.0)

    # Stage 2: fine XY + yaw search
    bx, by, _ = best_p
    for dx in np.linspace(-0.003, 0.003, 7):
        for dy in np.linspace(-0.003, 0.003, 7):
            for yaw in np.deg2rad(np.linspace(-25.0, 25.0, 11)):
                s = eval_pose(bx + dx, by + dy, float(yaw))
                if s > best_s:
                    best_s = s
                    best_p = (float(bx + dx), float(by + dy), float(yaw))

    return best_p


def _rpy100_to_rotation(rpy_100):
    """Convert xArm state[3:6] (roll, pitch, yaw in deg/100) to scipy Rotation."""
    rad = np.asarray(rpy_100, dtype=np.float64) * (100.0 * np.pi / 180.0)
    return Rotation.from_euler("xyz", rad, degrees=False)


def simulate(in_dir, out_dir, render=False):
    img0 = cv2.imread(os.path.join(in_dir, "first.png"), cv2.IMREAD_COLOR)
    if img0 is None:
        raise FileNotFoundError(f"Could not read {os.path.join(in_dir, 'first.png')}")
    mask0_img = cv2.imread(os.path.join(in_dir, "mask_block.png"), cv2.IMREAD_GRAYSCALE)
    if mask0_img is None:
        raise FileNotFoundError(f"Could not read {os.path.join(in_dir, 'mask_block.png')}")
    mask0 = mask0_img > 127

    robot_data = np.load(os.path.join(in_dir, "robot.npz"))
    ts = np.asarray(robot_data["t"], dtype=np.float64)
    states = np.asarray(robot_data["state"], dtype=np.float64)
    n_frames = len(ts)
    if n_frames == 0:
        raise ValueError("robot.npz has zero frames")

    # Fit initial tabletop pose of the hexagonal block from frame 0
    bx0, by0, byaw0 = fit_initial_block_pose(img0, mask0)

    # Build MuJoCo model & data
    xml = build_mjcf_xml(224, 224)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    # Look up joint / body / geom IDs
    ee_mocap_id = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ee_target")]
    fore_mocap_id = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "arm_forearm")]
    upper_mocap_id = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "arm_upper")]

    ee_j_adr = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ee_free")]
    lf_j_adr = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "left_finger_j")]
    rf_j_adr = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "right_finger_j")]
    blk_j_adr = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "block_free")]
    blk_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "block_geom")

    # Convert recorded robot states to SI units (m, Rotation, full opening m)
    ee_pos = states[:, :3] * 0.1
    ee_rots = [_rpy100_to_rotation(states[i, 3:6]) for i in range(n_frames)]
    ee_g = states[:, 6] * 0.01

    # Initialize simulation state at frame 0
    q0_xyzw = ee_rots[0].as_quat()
    q0_wxyz = np.array([q0_xyzw[3], q0_xyzw[0], q0_xyzw[1], q0_xyzw[2]])
    data.mocap_pos[ee_mocap_id] = ee_pos[0]
    data.mocap_quat[ee_mocap_id] = q0_wxyz
    data.qpos[ee_j_adr:ee_j_adr + 3] = ee_pos[0]
    data.qpos[ee_j_adr + 3:ee_j_adr + 7] = q0_wxyz

    g0_half = float(np.clip(ee_g[0] / 2.0, 0.0, 0.058))
    data.qpos[lf_j_adr] = g0_half
    data.qpos[rf_j_adr] = g0_half
    data.ctrl[0] = g0_half
    data.ctrl[1] = g0_half

    data.qpos[blk_j_adr:blk_j_adr + 3] = [bx0, by0, BLOCK_Z_TABLE_CENTER]
    bq0_xyzw = Rotation.from_euler("z", byaw0).as_quat()
    data.qpos[blk_j_adr + 3:blk_j_adr + 7] = [bq0_xyzw[3], bq0_xyzw[0], bq0_xyzw[1], bq0_xyzw[2]]
    _update_visual_arm(data, ee_pos[0], ee_rots[0], fore_mocap_id, upper_mocap_id)
    mujoco.mj_forward(model, data)

    # Set up offscreen MuJoCo renderers
    seg_renderer = mujoco.Renderer(model, 224, 224)
    seg_renderer.enable_segmentation_rendering()
    rgb_renderer = mujoco.Renderer(model, 224, 224) if render else None

    masks = np.zeros((n_frames, 224, 224), dtype=bool)
    cam_frames = [] if render else None
    novel_frames = [] if render else None

    def record_frame(fi):
        _update_visual_arm(data, ee_pos[fi], ee_rots[fi], fore_mocap_id, upper_mocap_id)
        mujoco.mj_kinematics(model, data)
        seg_renderer.update_scene(data, camera="main_cam")
        seg = seg_renderer.render()
        masks[fi] = (seg[:, :, 0] == blk_geom_id) & (seg[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM)
        if render:
            rgb_renderer.update_scene(data, camera="main_cam")
            cam_frames.append(rgb_renderer.render().copy())
            rgb_renderer.update_scene(data, camera="novel_cam")
            novel_frames.append(rgb_renderer.render().copy())

    record_frame(0)
    dt = model.opt.timestep

    for fi in range(n_frames - 1):
        frame_dt = float(ts[fi + 1] - ts[fi])
        if frame_dt > 1e-6:
            n_sub = max(1, int(round(frame_dt / dt)))
            slerp = Slerp([0.0, 1.0], Rotation.concatenate([ee_rots[fi], ee_rots[fi + 1]]))
            for s in range(1, n_sub + 1):
                alpha = s / n_sub
                p_cur = (1.0 - alpha) * ee_pos[fi] + alpha * ee_pos[fi + 1]
                q_xyzw = slerp([alpha])[0].as_quat()
                q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
                g_half = float(np.clip(((1.0 - alpha) * ee_g[fi] + alpha * ee_g[fi + 1]) / 2.0, 0.0, 0.058))

                data.mocap_pos[ee_mocap_id] = p_cur
                data.mocap_quat[ee_mocap_id] = q_wxyz
                data.ctrl[0] = g_half
                data.ctrl[1] = g_half
                mujoco.mj_step(model, data)
        record_frame(fi + 1)

    seg_renderer.close()
    if rgb_renderer is not None:
        rgb_renderer.close()

    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, "masks.npz"), block=masks)

    if render:
        import imageio.v2 as imageio
        imageio.mimwrite(
            os.path.join(out_dir, "camera.mp4"),
            cam_frames,
            fps=5,
            codec="libx264",
            quality=8,
            macro_block_size=1,
        )
        imageio.mimwrite(
            os.path.join(out_dir, "novel.mp4"),
            novel_frames,
            fps=5,
            codec="libx264",
            quality=8,
            macro_block_size=1,
        )


def main():
    parser = argparse.ArgumentParser(description="Simulate tabletop robot block grasping.")
    parser.add_argument("in_dir", help="Input directory containing first.png, mask_block.png, robot.npz")
    parser.add_argument("out_dir", help="Output directory for masks.npz (and camera.mp4, novel.mp4 with --render)")
    parser.add_argument("--render", action="store_true", help="Also render camera.mp4 and novel.mp4")
    args = parser.parse_args()
    simulate(args.in_dir, args.out_dir, render=args.render)


if __name__ == "__main__":
    main()
