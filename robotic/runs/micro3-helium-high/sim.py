#!/usr/bin/env python3
"""Physically simulated AlphaBot 2 microwave-door-opening/closing simulator.

Usage:
    python sim.py IN OUT [--render]

IN contains:
    first.png      (480, 640, 3) first RGB frame
    mask_door.png  (480, 640) binary door mask in frame 0 (0 or 255)
    robot.npz      t, joints_left/right (N,7), gripper_left/right (N,), ...

OUT receives:
    masks.npz      door: bool (N, 480, 640) visible door silhouette per frame
    camera.mp4     (with --render) recorded-camera view at 10 fps
    novel.mp4      (with --render) side-3/4 elevated view at 10 fps
"""
import argparse
import os
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import imageio_ffmpeg
import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Rot

# ---------------------------------------------------------------------------
# Calibrated scene, camera, robot-arm, and microwave constants
# (fitted from /task/dev; no video frames or trajectories are stored)
# ---------------------------------------------------------------------------
IMG_W, IMG_H = 640, 480

# Camera intrinsics & extrinsics in robot torso frame (+X fwd, +Y left, +Z up)
CAM_FX = 601.9
CAM_FOVY = float(np.degrees(2.0 * np.arctan((IMG_H * 0.5) / CAM_FX)))
CAM_POS = np.array([0.1083, 0.0609, 0.1895], dtype=np.float64)
CAM_R_WC = np.array(
    [
        [-0.0327, -0.6580, 0.7523],
        [-0.9992, 0.0039, -0.0400],
        [0.0234, -0.7530, -0.6576],
    ],
    dtype=np.float64,
)
# Re-orthonormalize CAM_R_WC cleanly
_u, _, _vt = np.linalg.svd(CAM_R_WC)
CAM_R_WC = _u @ _vt
if np.linalg.det(CAM_R_WC) < 0:
    CAM_R_WC[:, 0] *= -1

# Exact 7-DOF AlphaBot 2 arm kinematics (recovered from joints -> hand/hand_rot, <1 mm RMS)
ARM_AXES_LEFT = np.array(
    [[0, 0, 1], [0, 1, 0], [-1, 0, 0], [0, 0, 1], [-1, 0, 0], [0, 0, 1], [0, 1, 0]],
    dtype=np.float64,
)
ARM_AXES_RIGHT = np.array(
    [[0, 0, 1], [0, 1, 0], [-1, 0, 0], [0, 0, -1], [-1, 0, 0], [0, 0, -1], [0, -1, 0]],
    dtype=np.float64,
)
R_MOUNT_LEFT = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=np.float64)
R_MOUNT_RIGHT = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], dtype=np.float64)
SHOULDER_HALF_Y = 0.0663
L0, L1, L2, L3 = 0.17884, 0.28978, 0.31298, 0.12037
ELBOW_DY1, ELBOW_DY2 = 0.01008, -0.01044
DT_FLANGE = 0.0148  # from j7 (hand) along tool forward (-X in j7 frame) to wrist flange
DT_TIP = 0.1407     # from j7 (hand) along tool forward (-X in j7 frame) to fingertip
GRIP_LEN = DT_TIP - DT_FLANGE  # ~0.126 m

# Table plane & microwave geometry (fitted from dev/1,2,3 silhouettes)
Z_TABLE = -0.3585
TABLE_PITCH = np.radians(-5.94)
TABLE_ROLL = np.radians(0.02)

DOOR_W = 0.3207
DOOR_H = 0.2496
DOOR_T = 0.0213
HINGE_X_OFF = 0.0000
HINGE_Y_OFF = 0.0105

PANEL_W = 0.112   # right-hand control panel width (m)
MW_DEPTH = 0.340  # microwave body depth behind front plane (m)
MW_TOP_T = 0.020
MW_BOT_T = 0.020
MW_LEFT_T = 0.020
MW_BACK_T = 0.020

# Button location in microwave local frame (relative to hinge pivot)
# Recovered from dev/1,2,3 right-fingertip unlatching poses: y = -0.390, z = +0.014
BTN_Y = -0.390
BTN_Z = 0.018
BTN_X_REST = 0.025  # collision pad center (front face at +0.015, triggers near front_x=+0.030)

# Door torsion-spring & latch physics parameters
# (fitted to dev/1,2,3 opening curves; mass=0.55 kg hollow plastic door)
DOOR_MASS = 0.55
DOOR_SPRING_EQ = np.radians(66.5)   # equilibrium open angle before gravity (~71 deg settled)
DOOR_STIFFNESS = 0.90               # N*m/rad
DOOR_DAMPING = 0.44                 # N*m*s/rad (smooth overdamped ~1.2s opening)
BTN_STIFFNESS = 14.0
BTN_DAMPING = 1.2
PAWL_STIFFNESS = 120.0
PAWL_DAMPING = 0.8


# ---------------------------------------------------------------------------
# Procedural panel texture (no stored video pixels)
# ---------------------------------------------------------------------------
def make_panel_texture(path: str) -> None:
    """Generate a clean procedural microwave control-panel PNG texture."""
    w, h = 256, 512
    img = np.full((h, w, 3), (208, 200, 192), dtype=np.uint8)  # RGB cream
    # Subtle side border
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (175, 168, 160), 4)
    # LED display window near top
    cv2.rectangle(img, (34, 48), (222, 118), (18, 20, 24), -1)
    cv2.rectangle(img, (34, 48), (222, 118), (50, 52, 58), 3)
    cv2.putText(img, "0", (166, 102), cv2.FONT_HERSHEY_SIMPLEX, 1.85, (235, 242, 255), 5, cv2.LINE_AA)
    # Quick time row: 10  1  5
    for txt, x in [("10m", 38), ("1m", 110), ("5s", 174)]:
        cv2.putText(img, txt, (x, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (48, 46, 44), 2, cv2.LINE_AA)
    # Keypad grid
    for r in range(3):
        for c in range(2):
            x0, y0 = 32 + c * 98, 188 + r * 62
            x1, y1 = x0 + 86, y0 + 48
            cv2.rectangle(img, (x0, y0), (x1, y1), (182, 174, 166), -1)
            cv2.rectangle(img, (x0, y0), (x1, y1), (150, 142, 134), 2)
    # Orange start button
    cv2.rectangle(img, (32, 376), (216, 424), (196, 134, 96), -1)
    cv2.rectangle(img, (32, 376), (216, 424), (165, 110, 76), 2)
    # Door release button outline area (actual button is a moving 3D body)
    cv2.rectangle(img, (32, 442), (216, 488), (150, 144, 136), 2)
    cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


# ---------------------------------------------------------------------------
# Start-state microwave pose estimation (frame 0 mask_door.png ONLY)
# ---------------------------------------------------------------------------
def _door_corners_3d(xh: float, yh: float, yaw: float, theta: float = 0.0) -> np.ndarray:
    local = np.array(
        [
            [HINGE_X_OFF, HINGE_Y_OFF, 0.0],
            [HINGE_X_OFF, HINGE_Y_OFF - DOOR_W, 0.0],
            [HINGE_X_OFF, HINGE_Y_OFF - DOOR_W, DOOR_H],
            [HINGE_X_OFF, HINGE_Y_OFF, DOOR_H],
            [HINGE_X_OFF + DOOR_T, HINGE_Y_OFF, 0.0],
            [HINGE_X_OFF + DOOR_T, HINGE_Y_OFF - DOOR_W, 0.0],
            [HINGE_X_OFF + DOOR_T, HINGE_Y_OFF - DOOR_W, DOOR_H],
            [HINGE_X_OFF + DOOR_T, HINGE_Y_OFF, DOOR_H],
        ],
        dtype=np.float64,
    )
    c, s = np.cos(-theta), np.sin(-theta)
    rz_t = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    r_mw = Rot.from_euler("zyx", [yaw, TABLE_PITCH, TABLE_ROLL]).as_matrix()
    return (r_mw @ (rz_t @ local.T)).T + np.array([xh, yh, Z_TABLE])


def fit_microwave_pose(mask_door_u8: np.ndarray) -> tuple[float, float, float]:
    """Fit microwave (xh, yh, yaw) on the table plane from frame-0 mask_door.png."""
    m0 = mask_door_u8 > 127
    mh = cv2.resize(m0.astype(np.uint8), (320, 240), interpolation=cv2.INTER_NEAREST).astype(bool)

    def iou_loss(x: np.ndarray, gt: np.ndarray, scale: float) -> float:
        xh, yh, yaw = float(x[0]), float(x[1]), float(x[2])
        if not (0.50 < xh < 0.90 and 0.02 < yh < 0.38 and abs(yaw) < 0.30):
            return 10.0
        pts3 = _door_corners_3d(xh, yh, yaw, 0.0)
        pc = (CAM_R_WC.T @ (pts3 - CAM_POS).T).T
        if (pc[:, 2] <= 0.05).any():
            return 10.0
        uv = np.column_stack(
            [scale * (CAM_FX * pc[:, 0] / pc[:, 2] + IMG_W * 0.5),
             scale * (CAM_FX * pc[:, 1] / pc[:, 2] + IMG_H * 0.5)]
        )
        hull = cv2.convexHull(np.round(uv).astype(np.int32))
        out = np.zeros(gt.shape, dtype=np.uint8)
        cv2.fillConvexPoly(out, hull, 1)
        mp = out.astype(bool)
        inter = int((mp & gt).sum())
        union = int((mp | gt).sum())
        return 1.0 - inter / max(1, union)

    # Multi-start coarse search at half-res (avoids local (xh, yaw) minima)
    best = None
    for y0 in (-0.08, -0.04, 0.0, 0.04):
        x0 = np.array([0.675, 0.200, y0], dtype=np.float64)
        simplex = np.vstack([x0, x0 + [0.025, 0.0, 0.0], x0 + [0.0, 0.025, 0.0], x0 + [0.0, 0.0, 0.035]])
        sol = minimize(
            lambda x: iou_loss(x, mh, 0.5),
            x0,
            method="Nelder-Mead",
            options={"initial_simplex": simplex, "maxiter": 200},
        )
        if best is None or sol.fun < best.fun:
            best = sol

    # Full-resolution polish
    x1 = best.x
    simplex = np.vstack([x1, x1 + [0.010, 0.0, 0.0], x1 + [0.0, 0.010, 0.0], x1 + [0.0, 0.0, 0.018]])
    sol = minimize(
        lambda x: iou_loss(x, m0, 1.0),
        x1,
        method="Nelder-Mead",
        options={"initial_simplex": simplex, "maxiter": 180},
    )
    return float(sol.x[0]), float(sol.x[1]), float(sol.x[2])


# ---------------------------------------------------------------------------
# MuJoCo XML model builder
# ---------------------------------------------------------------------------
def _fmt(v) -> str:
    return " ".join(f"{float(x):.6f}" for x in v)


def _arm_xml(side: str) -> str:
    is_left = side == "left"
    sgn = 1.0 if is_left else -1.0
    axes = ARM_AXES_LEFT if is_left else ARM_AXES_RIGHT
    r_m = R_MOUNT_LEFT if is_left else R_MOUNT_RIGHT
    xyaxes = np.concatenate([r_m[:, 0], r_m[:, 1]])
    pos = np.array([0.0, sgn * SHOULDER_HALF_Y, 0.0])
    led_rgba = "0.18 0.95 0.62 1" if is_left else "0.20 0.68 1.00 1"
    cam_y_sgn = 1.0 if is_left else -1.0  # wrist camera bracket sits on outer side of wrist

    # Link translations after j0..j6 (exact fit to robot.npz)
    l_vecs = [
        [0.0, 0.0, L0],
        [-L1, 0.0, 0.0],
        [0.0, sgn * ELBOW_DY1, 0.0],
        [-L2, sgn * ELBOW_DY2, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [-L3, 0.0, 0.0],
    ]
    # In j7 frame, tool forward is -X, jaw-opening axis is +-Z, camera-mount axis is +-Y
    # Gripper geometry runs from flange (x = -DT_FLANGE) to fingertips (x = -DT_TIP).
    # Note: arm body poses use group 0; arm-door contacts use contype=1 conaffinity=1.
    return f"""
    <body name="{side}_base" pos="{_fmt(pos)}" xyaxes="{_fmt(xyaxes)}">
      <body name="{side}_l0" pos="0 0 0">
        <joint name="{side}_j0" type="hinge" axis="{_fmt(axes[0])}" damping="2.0" armature="0.05"/>
        <geom name="{side}_g0" type="cylinder" fromto="0 0 0 0 0 {L0:.5f}" size="0.044" material="arm_brown" mass="0.8" contype="0" conaffinity="0"/>
        <body name="{side}_l1" pos="{_fmt(l_vecs[0])}">
          <joint name="{side}_j1" type="hinge" axis="{_fmt(axes[1])}" damping="2.0" armature="0.05"/>
          <geom name="{side}_g1_cap" type="cylinder" fromto="0 -0.048 0 0 0.048 0" size="0.042" material="arm_brown" mass="0.4" contype="0" conaffinity="0"/>
          <geom name="{side}_g1_rod" type="capsule" fromto="0 0 0 {-L1:.5f} 0 0" size="0.036" material="arm_brown" mass="1.0" contype="0" conaffinity="0"/>
          <body name="{side}_l2" pos="{_fmt(l_vecs[1])}">
            <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
            <joint name="{side}_j2" type="hinge" axis="{_fmt(axes[2])}" damping="1.5" armature="0.04"/>
            <body name="{side}_l3" pos="{_fmt(l_vecs[2])}">
              <joint name="{side}_j3" type="hinge" axis="{_fmt(axes[3])}" damping="1.5" armature="0.04"/>
              <geom name="{side}_g3_cap" type="cylinder" fromto="0 0 -0.044 0 0 0.044" size="0.038" material="arm_brown" mass="0.5" contype="0" conaffinity="0"/>
              <geom name="{side}_g3_gold" type="cylinder" fromto="0 0 0.042 0 0 0.047" size="0.034" material="arm_gold" mass="0.05" contype="0" conaffinity="0"/>
              <geom name="{side}_g3_rod" type="capsule" fromto="0 0 0 {-L2:.5f} 0 0" size="0.034" material="arm_brown" mass="0.8" contype="0" conaffinity="0"/>
              <body name="{side}_l4" pos="{_fmt(l_vecs[3])}">
                <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
                <joint name="{side}_j4" type="hinge" axis="{_fmt(axes[4])}" damping="1.0" armature="0.02"/>
                <geom name="{side}_g4_hub" type="sphere" pos="0 0 0" size="0.036" material="arm_brown" mass="0.05" contype="0" conaffinity="0"/>
                <body name="{side}_l5" pos="{_fmt(l_vecs[4])}">
                  <joint name="{side}_j5" type="hinge" axis="{_fmt(axes[5])}" damping="1.0" armature="0.02"/>
                  <!-- Forearm wrist housing with gold end-cap (clearly visible in video!) -->
                  <geom name="{side}_wrist_brown" type="cylinder" fromto="0.024 0 -0.038 0.024 0 0.038" size="0.034" material="arm_brown" mass="0.3" contype="1" conaffinity="1"/>
                  <geom name="{side}_wrist_gold" type="cylinder" fromto="0.024 0 {0.037*sgn:.5f} 0.024 0 {0.042*sgn:.5f}" size="0.030" material="arm_gold" mass="0.02" contype="0" conaffinity="0"/>
                  <body name="{side}_l6" pos="{_fmt(l_vecs[5])}">
                    <joint name="{side}_j6" type="hinge" axis="{_fmt(axes[6])}" damping="0.8" armature="0.01"/>
                    <!-- Silver wrist cylinder -->
                    <geom name="{side}_silver_cyl" type="cylinder" fromto="{-L3+0.072:.5f} 0 0 {-L3-DT_FLANGE:.5f} 0 0" size="0.033" material="arm_silver" mass="0.25" contype="1" conaffinity="1"/>
                    <!-- Glowing status LED ring on wrist -->
                    <geom name="{side}_led" type="cylinder" fromto="{-L3+0.030:.5f} 0 0 {-L3+0.022:.5f} 0 0" size="0.0342" rgba="{led_rgba}" mass="0.001" contype="0" conaffinity="0"/>
                    <!-- Tall silver wrist camera mount + D405 camera box (occludes door during close!) -->
                    <geom name="{side}_cam_base" type="box" pos="{-L3+0.020:.5f} {cam_y_sgn*0.040:.5f} 0" size="0.020 0.014 0.017" material="arm_silver" mass="0.04" contype="0" conaffinity="0"/>
                    <geom name="{side}_cam_arm" type="box" pos="{-L3+0.012:.5f} {cam_y_sgn*0.088:.5f} 0" size="0.012 0.042 0.016" material="arm_silver" mass="0.05" contype="0" conaffinity="0"/>
                    <geom name="{side}_cam_head" type="box" pos="{-L3+0.016:.5f} {cam_y_sgn*0.132:.5f} 0" size="0.016 0.022 0.020" material="arm_silver_lt" mass="0.06" contype="0" conaffinity="0"/>
                    <!-- Gripper palm base (black) -->
                    <geom name="{side}_palm" type="box" pos="{-L3-DT_FLANGE-0.026:.5f} 0 0" size="0.026 0.021 0.030" material="arm_black" mass="0.15" contype="1" conaffinity="1"/>
                    <geom name="{side}_palm_wide" type="box" pos="{-L3-DT_FLANGE-0.056:.5f} 0 0" size="0.014 0.021 0.042" material="arm_black" mass="0.08" contype="1" conaffinity="1"/>
                    <!-- Moving parallel-jaw fingers (slide along local Z: 0 = closed, 0.042 = open) -->
                    <!-- Front surface of finger tips sits right at -L3 - DT_TIP (~0.135 m from j7) -->
                    <body name="{side}_finger_p" pos="{-L3-DT_FLANGE-0.062:.5f} 0 0.008">
                      <joint name="{side}_fp" type="slide" axis="0 0 1" range="0 0.042" damping="0.8" limited="true" solreflimit="0.002 1" solimplimit="0.99 0.999 0.0005"/>
                      <geom name="{side}_fp_bar" type="box" pos="-0.024 0 0.006" size="0.024 0.011 0.006" material="arm_black" mass="0.04" contype="1" conaffinity="1"/>
                      <geom name="{side}_fp_tip" type="capsule" fromto="-0.042 0 0.003 -0.050 0 0.000" size="0.008" material="arm_black" mass="0.02" contype="1" conaffinity="1"/>
                    </body>
                    <body name="{side}_finger_n" pos="{-L3-DT_FLANGE-0.062:.5f} 0 -0.008">
                      <joint name="{side}_fn" type="slide" axis="0 0 -1" range="0 0.042" damping="0.8" limited="true" solreflimit="0.002 1" solimplimit="0.99 0.999 0.0005"/>
                      <geom name="{side}_fn_bar" type="box" pos="-0.024 0 -0.006" size="0.024 0.011 0.006" material="arm_black" mass="0.04" contype="1" conaffinity="1"/>
                      <geom name="{side}_fn_tip" type="capsule" fromto="-0.042 0 -0.003 -0.050 0 0.000" size="0.008" material="arm_black" mass="0.02" contype="1" conaffinity="1"/>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
"""


def build_mjcf(mw_xh: float, mw_yh: float, mw_yaw: float, panel_tex_path: str) -> str:
    r_mw = Rot.from_euler("zyx", [mw_yaw, TABLE_PITCH, TABLE_ROLL]).as_matrix()
    mw_xyaxes = np.concatenate([r_mw[:, 0], r_mw[:, 1]])
    cam_xyaxes = np.concatenate([CAM_R_WC[:, 0], -CAM_R_WC[:, 1]])

    # Novel side-3/4 elevated viewpoint looking at microwave + both arms
    novel_pos = np.array([0.08, -0.78, 0.24])
    novel_tgt = np.array([0.62, -0.02, -0.22])
    fwd = novel_tgt - novel_pos
    fwd /= np.linalg.norm(fwd)
    up_w = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, up_w)
    right /= np.linalg.norm(right)
    up_c = np.cross(right, fwd)
    novel_xyaxes = np.concatenate([right, up_c])

    # Door local coords (hinge at 0,0,0)
    dx0 = HINGE_X_OFF
    dy_r = HINGE_Y_OFF - DOOR_W
    dy_l = HINGE_Y_OFF
    dy_c = 0.5 * (dy_r + dy_l)
    hw_d = 0.5 * DOOR_W
    hh_d = 0.5 * DOOR_H
    ht_d = 0.5 * DOOR_T

    # Microwave cavity spans y in [dy_r, dy_l], z in [0, DOOR_H], x in [dx0+DOOR_T, dx0+DOOR_T+MW_DEPTH]
    x_cav0 = dx0 + DOOR_T
    x_cav_c = x_cav0 + 0.5 * MW_DEPTH
    h_depth = 0.5 * MW_DEPTH
    y_panel_c = dy_r - 0.5 * PANEL_W
    h_panel = 0.5 * PANEL_W

    # Window bezel on door front face (dark glass inset)
    win_y0 = dy_r + 0.068
    win_y1 = dy_l - 0.068
    win_yc = 0.5 * (win_y0 + win_y1)
    win_hy = 0.5 * (win_y1 - win_y0)
    win_zc = 0.50 * DOOR_H
    win_hz = 0.30 * DOOR_H

    # Latch hook at right edge of door (y = dy_r - 0.03 = -0.34, z = 0.040)
    hook_y = BTN_Y + 0.050  # -0.340
    hook_z = 0.040
    # Hook catch sphere at x = 0.068, y = hook_y, z = hook_z
    # Pawl wall at x = 0.060 (blocks hook from opening toward -X)
    # Button face rests at BTN_X_REST (-0.008) with half-depth 0.012 (front at -0.020)
    # When right finger pushes button +X past ~0.018 m stroke, wedge drops pawl >= 0.011 m -> releases door!
    actuators = []
    for side in ["left", "right"]:
        for j in range(7):
            actuators.append(
                f'    <position name="{side}_a{j}" joint="{side}_j{j}" kp="14000" kv="380" forcerange="-900 900"/>'
            )
        actuators.append(
            f'    <position name="{side}_afp" joint="{side}_fp" kp="4000" kv="120" forcerange="-350 350"/>'
        )
        actuators.append(
            f'    <position name="{side}_afn" joint="{side}_fn" kp="4000" kv="120" forcerange="-350 350"/>'
        )

    return f"""<mujoco model="alphabot2_microwave">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" iterations="60"/>
  <visual>
    <global offwidth="{IMG_W}" offheight="{IMG_H}"/>
    <headlight ambient="0.30 0.30 0.30" diffuse="0.26 0.26 0.26" specular="0.12 0.12 0.12"/>
    <rgba haze="0.72 0.72 0.74 1"/>
  </visual>
  <default>
    <geom condim="3" friction="0.25 0.005 0.001" solref="0.004 1" solimp="0.95 0.99 0.001"/>
  </default>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.78 0.78 0.80" rgb2="0.62 0.62 0.64" width="64" height="64"/>
    <texture name="panel_tex" type="2d" file="{panel_tex_path}"/>
    <material name="panel_mat" texture="panel_tex" specular="0.12" shininess="0.18"/>
    <material name="mw_cream" rgba="0.77 0.73 0.69 1" specular="0.14" shininess="0.22"/>
    <material name="mw_cream_dark" rgba="0.65 0.61 0.57 1" specular="0.08" shininess="0.12"/>
    <material name="mw_glass" rgba="0.09 0.11 0.12 1" specular="0.55" shininess="0.75" reflectance="0.10"/>
    <material name="mw_cavity" rgba="0.58 0.48 0.41 1" specular="0.08" shininess="0.1"/>
    <material name="mw_hook" rgba="0.10 0.10 0.11 1" specular="0.2" shininess="0.3"/>
    <material name="table_mat" rgba="0.67 0.69 0.68 1" specular="0.08" shininess="0.12"/>
    <material name="wall_mat" rgba="0.74 0.74 0.75 1" specular="0.02" shininess="0.04"/>
    <material name="arm_brown" rgba="0.26 0.11 0.07 1" specular="0.50" shininess="0.60"/>
    <material name="arm_gold" rgba="0.74 0.62 0.34 1" specular="0.72" shininess="0.82"/>
    <material name="arm_silver" rgba="0.66 0.68 0.70 1" specular="0.52" shininess="0.58"/>
    <material name="arm_silver_lt" rgba="0.74 0.76 0.78 1" specular="0.42" shininess="0.48"/>
    <material name="arm_black" rgba="0.09 0.10 0.11 1" specular="0.22" shininess="0.3"/>
  </asset>
  <worldbody>
    <!-- Overhead studio light + soft front fill -->
    <light name="overhead" pos="0.45 0.0 0.95" dir="0.25 0.0 -1.0" diffuse="0.52 0.51 0.49" specular="0.28 0.28 0.28" castshadow="true"/>
    <light name="fill_right" pos="0.15 -0.45 0.65" dir="0.45 0.35 -0.75" diffuse="0.22 0.22 0.24" specular="0.08 0.08 0.08" castshadow="false"/>

    <!-- Fixed recorded camera & novel viewpoint camera -->
    <camera name="main" pos="{_fmt(CAM_POS)}" xyaxes="{_fmt(cam_xyaxes)}" fovy="{CAM_FOVY:.4f}"/>
    <camera name="novel" pos="{_fmt(novel_pos)}" xyaxes="{_fmt(novel_xyaxes)}" fovy="46"/>

    <!-- Table & backdrop aligned with microwave frame -->
    <body name="scene_frame" pos="{_fmt([mw_xh, mw_yh, Z_TABLE])}" xyaxes="{_fmt(mw_xyaxes)}">
      <geom name="table_top" type="box" pos="-0.05 -0.10 -0.020" size="1.40 1.60 0.020" material="table_mat" contype="0" conaffinity="0"/>
      <geom name="back_wall" type="box" pos="{x_cav0 + MW_DEPTH + 0.08:.5f} -0.10 0.45" size="0.015 2.00 0.85" material="wall_mat" contype="0" conaffinity="0"/>

      <!-- Hollow microwave shell -->
      <body name="microwave_body" pos="0 0 0">
        <!-- Warm interior cavity light (naturally occluded by door when closed!) -->
        <light name="cavity_light" pos="{x_cav0 + 0.10:.5f} {dy_r + 0.03:.5f} {DOOR_H * 0.72:.5f}" dir="0 1 -0.2" diffuse="0.95 0.68 0.42" attenuation="1.0 0.8 1.5" cutoff="95" castshadow="true"/>
        <geom name="mw_top" type="box" pos="{x_cav_c:.5f} {0.5*(dy_l + dy_r - PANEL_W):.5f} {DOOR_H + 0.5*MW_TOP_T:.5f}" size="{h_depth:.5f} {0.5*(DOOR_W + PANEL_W) + 0.01:.5f} {0.5*MW_TOP_T:.5f}" material="mw_cream" contype="0" conaffinity="0"/>
        <geom name="mw_bot" type="box" pos="{x_cav_c:.5f} {0.5*(dy_l + dy_r - PANEL_W):.5f} {-0.5*MW_BOT_T:.5f}" size="{h_depth:.5f} {0.5*(DOOR_W + PANEL_W) + 0.01:.5f} {0.5*MW_BOT_T:.5f}" material="mw_cream_dark" contype="0" conaffinity="0"/>
        <geom name="mw_left" type="box" pos="{x_cav_c:.5f} {dy_l + 0.5*MW_LEFT_T:.5f} {hh_d:.5f}" size="{h_depth:.5f} {0.5*MW_LEFT_T:.5f} {hh_d:.5f}" material="mw_cream" contype="0" conaffinity="0"/>
        <geom name="mw_back" type="box" pos="{x_cav0 + MW_DEPTH - 0.5*MW_BACK_T:.5f} {0.5*(dy_l + dy_r - PANEL_W):.5f} {hh_d:.5f}" size="{0.5*MW_BACK_T:.5f} {0.5*(DOOR_W + PANEL_W) + 0.01:.5f} {hh_d:.5f}" material="mw_cavity" contype="0" conaffinity="0"/>
        <geom name="mw_cav_floor" type="box" pos="{x_cav_c:.5f} {dy_c:.5f} 0.008" size="{h_depth - 0.01:.5f} {hw_d - 0.01:.5f} 0.008" material="mw_cavity" contype="0" conaffinity="0"/>
        <geom name="mw_cav_ceil" type="box" pos="{x_cav_c:.5f} {dy_c:.5f} {DOOR_H - 0.006:.5f}" size="{h_depth - 0.01:.5f} {hw_d - 0.01:.5f} 0.006" material="mw_cavity" contype="0" conaffinity="0"/>
        <geom name="mw_cav_left" type="box" pos="{x_cav_c:.5f} {dy_l - 0.005:.5f} {hh_d:.5f}" size="{h_depth - 0.01:.5f} 0.005 {hh_d:.5f}" material="mw_cavity" contype="0" conaffinity="0"/>
        <!-- Turntable glass plate inside cavity -->
        <geom name="mw_turntable" type="cylinder" pos="{x_cav0 + 0.16:.5f} {dy_c:.5f} 0.022" size="0.105 0.005" rgba="0.85 0.80 0.72 0.75" contype="0" conaffinity="0"/>
        <geom name="mw_turntable_hub" type="cylinder" pos="{x_cav0 + 0.16:.5f} {dy_c:.5f} 0.028" size="0.016 0.008" rgba="0.90 0.85 0.78 0.9" contype="0" conaffinity="0"/>

        <!-- Right-side control panel column -->
        <geom name="mw_panel_box" type="box" pos="{x_cav_c:.5f} {y_panel_c:.5f} {hh_d:.5f}" size="{h_depth:.5f} {h_panel:.5f} {hh_d:.5f}" material="mw_cream" contype="0" conaffinity="0"/>
        <geom name="mw_panel_face" type="box" pos="{dx0 + 0.002:.5f} {y_panel_c:.5f} {hh_d:.5f}" size="0.002 {h_panel - 0.002:.5f} {hh_d - 0.002:.5f}" material="panel_mat" contype="0" conaffinity="0"/>
        <!-- Two dark latch slots on front divider -->
        <geom name="mw_slot_hi" type="box" pos="{dx0 + 0.010:.5f} {dy_r - 0.016:.5f} {DOOR_H * 0.72:.5f}" size="0.006 0.006 0.014" material="mw_hook" contype="0" conaffinity="0"/>
        <geom name="mw_slot_lo" type="box" pos="{dx0 + 0.010:.5f} {dy_r - 0.016:.5f} {DOOR_H * 0.25:.5f}" size="0.006 0.006 0.014" material="mw_hook" contype="0" conaffinity="0"/>

        <!-- Physical spring-loaded microwave door (body ID tracked for visibility mask!) -->
        <body name="door" pos="0 0 0">
          <joint name="door_hinge" type="hinge" axis="0 0 -1" range="0 1.75" stiffness="{DOOR_STIFFNESS:.4f}" damping="{DOOR_DAMPING:.4f}" springref="{DOOR_SPRING_EQ:.5f}" limited="true"/>
          <geom name="door_slab" type="box" pos="{dx0 + ht_d:.5f} {dy_c:.5f} {hh_d:.5f}" size="{ht_d:.5f} {hw_d:.5f} {hh_d:.5f}" material="mw_cream" mass="{DOOR_MASS:.3f}" contype="1" conaffinity="1"/>
          <!-- Visual window glass & inner recessed bezel on door front face -->
          <geom name="door_bezel" type="box" pos="{dx0 - 0.001:.5f} {win_yc:.5f} {win_zc:.5f}" size="0.002 {win_hy + 0.010:.5f} {win_hz + 0.010:.5f}" material="mw_cream_dark" mass="0.01" contype="0" conaffinity="0"/>
          <geom name="door_glass" type="box" pos="{dx0 - 0.002:.5f} {win_yc:.5f} {win_zc:.5f}" size="0.002 {win_hy:.5f} {win_hz:.5f}" material="mw_glass" mass="0.01" contype="0" conaffinity="0"/>
          <!-- Two physical-style black latch hooks on inner right edge (visible when open!) -->
          <geom name="door_hook_hi" type="box" pos="{dx0 + DOOR_T + 0.018:.5f} {dy_r + 0.004:.5f} {DOOR_H * 0.68:.5f}" size="0.018 0.004 0.006" material="mw_hook" mass="0.01" contype="0" conaffinity="0"/>
          <geom name="door_hook_hi_tip" type="box" pos="{dx0 + DOOR_T + 0.032:.5f} {dy_r + 0.004:.5f} {DOOR_H * 0.68 - 0.010:.5f}" size="0.005 0.004 0.010" material="mw_hook" mass="0.005" contype="0" conaffinity="0"/>
          <geom name="door_hook_lo" type="box" pos="{dx0 + DOOR_T + 0.018:.5f} {dy_r + 0.004:.5f} {DOOR_H * 0.28:.5f}" size="0.018 0.004 0.006" material="mw_hook" mass="0.01" contype="0" conaffinity="0"/>
          <geom name="door_hook_lo_tip" type="box" pos="{dx0 + DOOR_T + 0.032:.5f} {dy_r + 0.004:.5f} {DOOR_H * 0.28 - 0.010:.5f}" size="0.005 0.004 0.010" material="mw_hook" mass="0.005" contype="0" conaffinity="0"/>
          <!-- Physical latch catch pin interacting with spring-loaded pawl (contype=2) -->
          <geom name="hook_catch" type="sphere" pos="0.068 {hook_y:.5f} {hook_z:.5f}" size="0.004" mass="0.01" rgba="0.15 0.15 0.15 0" contype="2" conaffinity="2" friction="0.01 0.001 0.001"/>
        </body>

        <!-- Physical sliding door-release button + internal cam wedge -->
        <body name="mw_button" pos="0 {BTN_Y:.5f} {BTN_Z:.5f}">
          <joint name="btn_slide" type="slide" axis="1 0 0" range="0 0.026" stiffness="{BTN_STIFFNESS:.2f}" damping="{BTN_DAMPING:.2f}" limited="true" solreflimit="0.002 1" solimplimit="0.99 0.999 0.0005"/>
          <!-- Visual button cap sits flush with front control panel; collision pad triggers at true press depth -->
          <geom name="btn_vis" type="box" pos="0.002 0 0" size="0.006 0.030 0.014" material="mw_cream" mass="0.01" contype="0" conaffinity="0"/>
          <geom name="btn_face" type="box" pos="{BTN_X_REST:.5f} 0 0" size="0.010 0.032 0.016" rgba="0.77 0.73 0.69 0" mass="0.02" contype="1" conaffinity="1"/>
          <!-- Long angled wedge cam (triggers right on button press with ~3mm safety margin, cannot jam!) -->
          <geom name="btn_cam" type="box" pos="0.026 {hook_y - BTN_Y:.5f} 0.0304" euler="0 -0.7854 0" size="0.055 0.008 0.008" mass="0.01" rgba="0.3 0.3 0.3 0" contype="4" conaffinity="4" friction="0.01 0.001 0.001"/>
        </body>

        <!-- Physical vertical sliding latch pawl with closing bevel ramp -->
        <body name="mw_pawl" pos="0.060 {hook_y:.5f} {hook_z:.5f}">
          <joint name="pawl_slide" type="slide" axis="0 0 1" range="-0.028 0.0" stiffness="{PAWL_STIFFNESS:.2f}" damping="{PAWL_DAMPING:.2f}" springref="0.002" limited="true" solreflimit="0.002 1"/>
          <geom name="pawl_wall" type="box" pos="0.000 0 0.000" size="0.003 0.008 0.005" mass="0.01" rgba="0.3 0.3 0.3 0" contype="2" conaffinity="2" friction="0.01 0.001 0.001"/>
          <geom name="pawl_ramp" type="box" pos="-0.007 0 -0.002" euler="0 -0.61 0" size="0.008 0.008 0.0025" mass="0.005" rgba="0.3 0.3 0.3 0" contype="2" conaffinity="2" friction="0.01 0.001 0.001"/>
          <geom name="pawl_pin" type="sphere" pos="0 0 0.022" size="0.004" mass="0.005" rgba="0.3 0.3 0.3 0" contype="4" conaffinity="4" friction="0.01 0.001 0.001"/>
        </body>
      </body>
    </body>

    <!-- Dual 7-DOF AlphaBot 2 robot arms -->
{_arm_xml("left")}
{_arm_xml("right")}
  </worldbody>

  <actuator>
{chr(10).join(actuators)}
  </actuator>
</mujoco>
"""


# ---------------------------------------------------------------------------
# Simulation & rendering
# ---------------------------------------------------------------------------
def run_episode(in_dir: str, out_dir: str, do_render: bool) -> None:
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)

    mask0 = cv2.imread(os.path.join(in_dir, "mask_door.png"), cv2.IMREAD_GRAYSCALE)
    if mask0 is None:
        raise FileNotFoundError(f"Missing {in_dir}/mask_door.png")
    robot = np.load(os.path.join(in_dir, "robot.npz"))
    t_arr = robot["t"].astype(np.float64)
    jl = robot["joints_left"].astype(np.float64)
    jr = robot["joints_right"].astype(np.float64)
    gl = robot["gripper_left"].astype(np.float64)
    gr = robot["gripper_right"].astype(np.float64)
    n_frames = len(t_arr)

    # 1. Fit microwave pose (xh, yh, yaw) from frame-0 mask_door.png ONLY
    mw_xh, mw_yh, mw_yaw = fit_microwave_pose(mask0)

    # 2. Build MuJoCo model with procedural panel texture
    tex_path = os.path.join(out_dir, "_panel_tex.png")
    make_panel_texture(tex_path)
    xml = build_mjcf(mw_xh, mw_yh, mw_yaw, tex_path)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    # Remove temporary texture file after model loaded it into memory
    try:
        os.remove(tex_path)
    except OSError:
        pass

    # Look up joint / actuator indices cleanly
    def j_qadr(name: str) -> int:
        return int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)])

    def act_id(name: str) -> int:
        return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name))

    l_jadr = [j_qadr(f"left_j{j}") for j in range(7)]
    r_jadr = [j_qadr(f"right_j{j}") for j in range(7)]
    l_fadr = [j_qadr("left_fp"), j_qadr("left_fn")]
    r_fadr = [j_qadr("right_fp"), j_qadr("right_fn")]

    l_act = [act_id(f"left_a{j}") for j in range(7)]
    r_act = [act_id(f"right_a{j}") for j in range(7)]
    l_fact = [act_id("left_afp"), act_id("left_afn")]
    r_fact = [act_id("right_afp"), act_id("right_afn")]

    door_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "door")
    mask_names = {"door_slab", "door_bezel", "door_glass"}
    door_geoms = {
        gid for gid in range(model.ngeom)
        if model.geom_bodyid[gid] == door_body_id and mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) in mask_names
    }
    door_geom_arr = np.array(sorted(door_geoms), dtype=np.int32)

    def grip_to_slide(g: float) -> float:
        return float(np.clip(g / 1000.0, 0.0, 1.0) * 0.036)

    # Initialize robot pose at frame 0 (door starts closed at q=0, latched)
    for j in range(7):
        data.qpos[l_jadr[j]] = jl[0, j]
        data.qpos[r_jadr[j]] = jr[0, j]
        data.ctrl[l_act[j]] = jl[0, j]
        data.ctrl[r_act[j]] = jr[0, j]
    gl0, gr0 = grip_to_slide(gl[0]), grip_to_slide(gr[0])
    for k in range(2):
        data.qpos[l_fadr[k]] = gl0
        data.qpos[r_fadr[k]] = gr0
        data.ctrl[l_fact[k]] = gl0
        data.ctrl[r_fact[k]] = gr0
    mujoco.mj_forward(model, data)

    # 3. Renderer(s)
    renderer = mujoco.Renderer(model, IMG_H, IMG_W)
    cam_writer = None
    nov_writer = None
    if do_render:
        cam_writer = imageio_ffmpeg.write_frames(
            os.path.join(out_dir, "camera.mp4"), (IMG_W, IMG_H), fps=10, macro_block_size=1
        )
        cam_writer.send(None)
        nov_writer = imageio_ffmpeg.write_frames(
            os.path.join(out_dir, "novel.mp4"), (IMG_W, IMG_H), fps=10, macro_block_size=1
        )
        nov_writer.send(None)

    masks = np.zeros((n_frames, IMG_H, IMG_W), dtype=bool)
    dt_sim = float(model.opt.timestep)

    # Helper to capture mask + optional renders at current state
    def capture(fi: int) -> None:
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera="main")
        seg = renderer.render()
        # seg[..., 0] = objid, seg[..., 1] = objtype (mjOBJ_GEOM == 5)
        is_geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        masks[fi] = is_geom & np.isin(seg[..., 0], door_geom_arr)
        renderer.disable_segmentation_rendering()
        if do_render:
            renderer.update_scene(data, camera="main")
            cam_writer.send(np.ascontiguousarray(renderer.render()))
            renderer.update_scene(data, camera="novel")
            nov_writer.send(np.ascontiguousarray(renderer.render()))

    capture(0)
    for fi in range(1, n_frames):
        dt_frame = max(dt_sim, float(t_arr[fi] - t_arr[fi - 1]))
        n_sub = max(1, int(round(dt_frame / dt_sim)))
        jl0, jl1 = jl[fi - 1], jl[fi]
        jr0, jr1 = jr[fi - 1], jr[fi]
        gs_l0, gs_l1 = grip_to_slide(gl[fi - 1]), grip_to_slide(gl[fi])
        gs_r0, gs_r1 = grip_to_slide(gr[fi - 1]), grip_to_slide(gr[fi])
        for s in range(n_sub):
            a = (s + 1) / n_sub
            for j in range(7):
                data.ctrl[l_act[j]] = (1.0 - a) * jl0[j] + a * jl1[j]
                data.ctrl[r_act[j]] = (1.0 - a) * jr0[j] + a * jr1[j]
            lv = (1.0 - a) * gs_l0 + a * gs_l1
            rv = (1.0 - a) * gs_r0 + a * gs_r1
            data.ctrl[l_fact[0]] = lv
            data.ctrl[l_fact[1]] = lv
            data.ctrl[r_fact[0]] = rv
            data.ctrl[r_fact[1]] = rv
            mujoco.mj_step(model, data)
        capture(fi)

    renderer.close()
    if cam_writer is not None:
        cam_writer.close()
        nov_writer.close()

    np.savez_compressed(os.path.join(out_dir, "masks.npz"), door=masks)
    dt_tot = time.time() - t0
    print(f"Done: {n_frames} frames in {dt_tot:.2f}s (mw=({mw_xh:.4f}, {mw_yh:.4f}, {np.degrees(mw_yaw):+.2f} deg), render={do_render})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("in_dir")
    parser.add_argument("out_dir")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    run_episode(args.in_dir, args.out_dir, args.render)


if __name__ == "__main__":
    main()
