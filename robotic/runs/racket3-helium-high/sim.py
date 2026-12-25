#!/usr/bin/env python3
"""Physics simulator for the Airbot MMK2 racket-and-ball scene.

Usage:
    python sim.py IN OUT [--render]

Reads IN/first.png, IN/mask_ball.png, IN/robot.npz.
Writes OUT/masks.npz (bool array 'ball' of shape (len(t), 480, 640)).
With --render, also writes OUT/camera.mp4 and OUT/novel.mp4 at 10 fps.

All object motion is computed purely by MuJoCo rigid-body physics
(contact, friction, gravity). Both hands are dynamic freejoint bodies
driven to follow robot.npz via mocap weld constraints (so tangential
friction sees the true hand velocity), and recorded finger angles drive
position actuators on each articulated finger joint. No object is ever
attached, teleported, or corrected.
"""

import argparse
import os
import numpy as np
import cv2
import mujoco
import imageio_ffmpeg
from scipy.spatial.transform import Rotation as R, Slerp


# ---------------------------------------------------------------------------
# Calibrated scene & robot geometry (fitted from /task/dev/1,2,3)
# ---------------------------------------------------------------------------
IMG_W = 640
IMG_H = 480
FPS = 10

CAM_F = 640.0
CAM_CX = 320.0
CAM_CY = 240.0
CAM_FOVY_DEG = float(np.degrees(2.0 * np.arctan((IMG_H / 2.0) / CAM_F)))

CAM_POS = np.array([0.3689, 0.0973, 1.4584], dtype=np.float64)
# World -> OpenCV camera rotation (X right, Y down, Z forward)
R_CW = np.array([
    [ 0.0557, -0.9967,  0.0593],
    [-0.8253, -0.0794, -0.5590],
    [ 0.5619, -0.0178, -0.8270],
], dtype=np.float64)
_u, _, _vt = np.linalg.svd(R_CW)
R_CW = _u @ _vt

Z_TABLE = 0.9781

# Object physical dimensions (meters)
R_BALL = 0.0300
R_RACKET_IN = 0.1074
RIM_TUBE_R = 0.0115          # rounded rim tube radius (bottom sits at z_local = -0.0115)
RIM_CTR_R = R_RACKET_IN + RIM_TUBE_R
RIM_HALF_H = 0.0115
MESH_Z = -0.0020             # mesh top slightly below rim top -> 13.5mm pocket wall
MESH_HALF_H = 0.0025

# Racket grip & pose relative to LEFT wrist frame (measured from dev/1,2,3)
T_GRIP_L = np.array([0.044, 0.020, 0.068], dtype=np.float64)
R_HR = np.array([
    [-0.3695, -0.0382, -0.9285],
    [-0.8687,  0.3690,  0.3305],
    [ 0.3300,  0.9286, -0.1696],
], dtype=np.float64)
_u, _, _vt = np.linalg.svd(R_HR)
R_HR = _u @ _vt

# Left palm mount rotation (small CAD calibration delta relative to wrist frame)
R_LP_DELTA = R.from_euler('xyz', [-7.6, -12.6, -11.4], degrees=True).as_matrix()
R_LP = R_HR @ R_LP_DELTA
_u, _, _vt = np.linalg.svd(R_LP)
R_LP = _u @ _vt

# Right-hand pinch center & palm mount relative to RIGHT wrist frame
T_PINCH_R = np.array([0.061, -0.051, 0.108], dtype=np.float64)
R_MR = np.array([
    [ 0.800,  0.504,  0.323],
    [-0.575,  0.499,  0.648],
    [ 0.166, -0.705,  0.690],
], dtype=np.float64)
_u, _, _vt = np.linalg.svd(R_MR)
R_MR = _u @ _vt

# Shared physics & hand CAD parameters (fitted against dev/1,2,3)
DEFAULT_PARAMS = dict(
    ball_mass=0.015,
    ball_friction_slide=2.00,
    ball_friction_spin=0.080,
    ball_friction_roll=0.040,
    ball_solref_t=0.021,
    ball_solref_d=1.85,
    racket_head_mass=0.060,
    racket_handle_mass=0.050,
    racket_friction_slide=1.20,
    racket_friction_spin=0.020,
    racket_friction_roll=0.016,
    grip_friction_slide=0.78,
    grip_friction_spin=0.075,
    grip_friction_roll=0.005,
    hand_friction_slide=2.50,
    hand_friction_spin=0.120,
    hand_friction_roll=0.040,
    table_friction_slide=1.59,
    table_friction_roll=0.010,
    rim_height_offset=0.003,
    handle_grip_start=-0.1874,
    handle_grip_end=-0.271,
    # Left palm CAD params (in left_palm local frame)
    l_off_x=-0.023,
    l_off_y=-0.016,
    l_off_z=-0.007,
    l_palm_pad_z=0.032,
    l_f_y=0.021,
    l_t_y=-0.017,
    l_f_z=0.019,
    l_f_l1=0.033,
    l_f_l2=0.038,
    l_f_d0z=0.39,
    l_t_d0z=0.28,
    l_th_ip_scale=1.93,
    l_kp=11.9,
    l_kv=0.8,
    l_forcerange=6.0,
    # Right palm CAD params (in right_palm local frame)
    r_off_x=0.001,
    r_off_y=-0.003,
    r_off_z=-0.003,
    r_f_y=-0.048,
    r_t_y=0.052,
    r_f_d0y=-0.74,
    r_t_d0y=0.88,
    r_th_ip_scale=0.0,
)


# ---------------------------------------------------------------------------
# Camera helpers
# ---------------------------------------------------------------------------
def cv_to_mj_cam_axes(R_cw_mat):
    """Convert OpenCV world->cam (X right, Y down, Z fwd) to MuJoCo cam xyaxes."""
    R_wc = R_cw_mat.T
    return np.concatenate([R_wc[:, 0], -R_wc[:, 1]])


def raycast_plane(u, v, z_plane):
    """Backproject pixel (u, v) onto horizontal plane z = z_plane."""
    ray_c = np.array([(u - CAM_CX) / CAM_F, (v - CAM_CY) / CAM_F, 1.0], dtype=np.float64)
    ray_w = R_CW.T @ ray_c
    t = (z_plane - CAM_POS[2]) / ray_w[2]
    return CAM_POS + t * ray_w


def fit_start_state(first_bgr, mask_ball):
    """Fit initial 3D ball position and racket pose from first frame."""
    bm = mask_ball > 127
    if bm.any():
        ys, xs = np.where(bm)
        bu, bv = float(xs.mean()), float(ys.mean())
    else:
        bu, bv = 505.0, 196.0
    ball_pos = raycast_plane(bu, bv, Z_TABLE + R_BALL)

    b = first_bgr[:, :, 0].astype(int)
    r = first_bgr[:, :, 2].astype(int)
    hsv = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    rmask = ((b - r >= 26) & (h >= 93) & (h <= 116) & (v >= 105) & (s >= 35) & (s <= 140)).astype(np.uint8) * 255
    rmask = cv2.morphologyEx(rmask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    rmask = cv2.morphologyEx(rmask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(rmask)
    racket_pos = np.array([0.70, 0.19, Z_TABLE + RIM_HALF_H], dtype=np.float64)
    racket_yaw = -np.pi / 2.0
    if num > 1:
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[best, cv2.CC_STAT_AREA] > 3000:
            rm = (labels == best).astype(np.uint8) * 255
            contours, hier = cv2.findContours(rm, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
            if hier is not None:
                best_c = None
                best_area = 0.0
                for i, cnt in enumerate(contours):
                    if hier[0, i, 3] >= 0:
                        area = cv2.contourArea(cnt)
                        if area > best_area and area > 8000:
                            best_area = area
                            best_c = cnt
                if best_c is not None:
                    pts = best_c[:, 0, :].astype(np.float64)
                    p_in_w = np.array([raycast_plane(u, v, Z_TABLE + RIM_HALF_H)[:2] for u, v in pts[::4]])
                    ctr = p_in_w.mean(axis=0)
                    racket_pos = np.array([ctr[0], ctr[1], Z_TABLE + RIM_HALF_H], dtype=np.float64)
                    rys, rxs = np.where(rm > 0)
                    p_all_w = np.array([
                        raycast_plane(u, v, Z_TABLE + RIM_HALF_H)[:2]
                        for u, v in zip(rxs[::8], rys[::8])
                    ])
                    d = p_all_w - ctr[None, :]
                    dist = np.linalg.norm(d, axis=1)
                    hmask = (dist > R_RACKET_IN * 1.45) & (d[:, 1] > 0.0)
                    if hmask.sum() >= 10:
                        h_dir = -d[hmask].mean(axis=0)
                        racket_yaw = float(np.arctan2(h_dir[1], h_dir[0]))
    return ball_pos, racket_pos, racket_yaw


# ---------------------------------------------------------------------------
# Procedural plaid tablecloth texture (matches scene without copying videos)
# ---------------------------------------------------------------------------
def make_plaid_texture(size=512):
    """Generate a muted cool grey-blue / off-white / ochre plaid tablecloth texture (BGR)."""
    img = np.full((size, size, 3), [132, 128, 122], dtype=np.float32)
    tile = 128
    for base in range(0, size, tile):
        # Slate blue broad bands (BGR: higher B, lower R)
        img[:, base:base+34] += np.array([16, -2, -20])
        img[base:base+34, :] += np.array([16, -2, -20])
        # Off-white bands
        img[:, base+44:base+58] += np.array([30, 31, 32])
        img[base+44:base+58, :] += np.array([30, 31, 32])
        # Narrower cool blue bands
        img[:, base+70:base+88] += np.array([12, -1, -15])
        img[base+70:base+88, :] += np.array([12, -1, -15])
        # Subtle muted ochre pinstripes
        img[:, base+98:base+103] += np.array([-30, 8, 22])
        img[base+98:base+103, :] += np.array([-30, 8, 22])
        img[:, base+112:base+116] += np.array([-22, 6, 16])
        img[base+112:base+116, :] += np.array([-22, 6, 16])
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# MuJoCo XML builder
# ---------------------------------------------------------------------------
def _fmt(arr):
    return " ".join(f"{float(x):.5f}" for x in arr)


def _quat_from_mat(M):
    q = R.from_matrix(M).as_quat()  # x, y, z, w
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def build_xml(params, ball_pos, racket_pos, racket_yaw, tex_path=None):
    xyaxes = cv_to_mj_cam_axes(R_CW)
    novel_pos = np.array([1.15, 0.10, 1.48])
    novel_target = np.array([0.64, 0.06, 1.04])
    nfwd = novel_target - novel_pos; nfwd /= np.linalg.norm(nfwd)
    nright = np.cross(nfwd, np.array([0.0, 0.0, 1.0])); nright /= np.linalg.norm(nright)
    nup = np.cross(nright, nfwd)
    novel_xyaxes = np.concatenate([nright, nup])

    hf = f'{params["hand_friction_slide"]:.3f} {params["hand_friction_spin"]:.4f} {params["hand_friction_roll"]:.4f}'
    lhf = f'{params["grip_friction_slide"]:.3f} {params["grip_friction_spin"]:.4f} {params["grip_friction_roll"]:.4f}'
    bf = f'{params["ball_friction_slide"]:.3f} {params["ball_friction_spin"]:.4f} {params["ball_friction_roll"]:.4f}'
    rf = f'{params["racket_friction_slide"]:.3f} {params["racket_friction_spin"]:.4f} {params["racket_friction_roll"]:.4f}'
    tf = f'{params["table_friction_slide"]:.3f} 0.015 {params["table_friction_roll"]:.4f}'
    gf = f'{params["grip_friction_slide"]:.3f} {params["grip_friction_spin"]:.4f} {params["grip_friction_roll"]:.4f}'
    rim_h_off = params["rim_height_offset"]
    g_start = params["handle_grip_start"]
    g_end = params["handle_grip_end"]

    # Raised circular rim (36 overlapping smooth capsules)
    rim_geoms = []
    n_seg = 36
    rim_mass_each = params["racket_head_mass"] * 0.65 / n_seg
    for i in range(n_seg):
        a0 = 2.0 * np.pi * i / n_seg
        a1 = 2.0 * np.pi * (i + 1) / n_seg
        x0, y0 = RIM_CTR_R * np.cos(a0), RIM_CTR_R * np.sin(a0)
        x1, y1 = RIM_CTR_R * np.cos(a1), RIM_CTR_R * np.sin(a1)
        zr = rim_h_off * 0.5
        rim_geoms.append(
            f'      <geom name="rim_{i}" type="capsule" fromto="{x0:.5f} {y0:.5f} {zr:.5f} {x1:.5f} {y1:.5f} {zr:.5f}" '
            f'size="{RIM_TUBE_R + rim_h_off*0.5:.5f}" rgba="0.48 0.68 0.85 1" friction="{rf}" mass="{rim_mass_each:.5f}"/>'
        )
    # Visual mesh crosshatch
    mesh_vis = []
    for off in np.linspace(-R_RACKET_IN + 0.014, R_RACKET_IN - 0.014, 15):
        half = float(np.sqrt(max(R_RACKET_IN**2 - off**2, 0.0)))
        mesh_vis.append(f'      <geom type="capsule" fromto="{off:.4f} {-half:.4f} {MESH_Z+0.0026:.4f} {off:.4f} {half:.4f} {MESH_Z+0.0026:.4f}" size="0.0012" rgba="0.94 0.95 0.97 0.9" contype="0" conaffinity="0"/>')
        mesh_vis.append(f'      <geom type="capsule" fromto="{-half:.4f} {off:.4f} {MESH_Z+0.0026:.4f} {half:.4f} {off:.4f} {MESH_Z+0.0026:.4f}" size="0.0012" rgba="0.94 0.95 0.97 0.9" contype="0" conaffinity="0"/>')

    rq = _quat_from_mat(R.from_euler('z', racket_yaw).as_matrix())

    # Left hand palm & articulated fingers
    pos_lp = T_GRIP_L + R_HR @ np.array([params["l_off_x"], params["l_off_y"], params["l_off_z"]])
    q_lp = _quat_from_mat(R_LP)
    lfd0z = params["l_f_d0z"]
    ltd0z = params["l_t_d0z"]
    lf_z = params["l_f_z"]
    lf_l1 = params["l_f_l1"]
    lf_l2 = params["l_f_l2"]
    lp1 = np.array([0.0, np.sqrt(max(1.0 - lfd0z**2, 0.05)), lfd0z]); lp1 /= np.linalg.norm(lp1)
    ltp = np.array([0.0, -np.sqrt(max(1.0 - ltd0z**2, 0.05)), ltd0z]); ltp /= np.linalg.norm(ltp)
    l_f_xml = []
    for nm, fx in [('index', 0.032), ('middle', 0.011), ('ring', -0.011), ('pinky', -0.032)]:
        e1, e2 = lp1 * lf_l1, lp1 * lf_l2
        l_f_xml.append(f'''          <body name="l_{nm}_prox" pos="{fx:.4f} {params['l_f_y']:.4f} {lf_z:.4f}">
            <joint name="l_{nm}_mcp" type="hinge" axis="-1 0 0" range="-0.1 1.8" damping="0.25" armature="0.002"/>
            <geom name="l_{nm}_p" type="capsule" fromto="0 0 0 {_fmt(e1)}" size="0.0065" rgba="0.91 0.93 0.95 1" condim="4" friction="{lhf}" solref="0.010 1" solimp="0.93 0.99 0.001"/>
            <body name="l_{nm}_dist" pos="{_fmt(e1)}">
              <joint name="l_{nm}_pip" type="hinge" axis="-1 0 0" range="-0.1 2.2" damping="0.25" armature="0.002"/>
              <geom name="l_{nm}_d" type="capsule" fromto="0 0 0 {_fmt(e2)}" size="0.0068" rgba="0.15 0.16 0.19 1" condim="4" friction="{lhf}" solref="0.010 1" solimp="0.93 0.99 0.001"/>
            </body>
          </body>''')
    lte1, lte2 = ltp * lf_l1, ltp * lf_l2

    # Right hand palm & articulated fingers
    pos_rp = T_PINCH_R + R_MR @ np.array([params["r_off_x"], params["r_off_y"], params["r_off_z"]])
    q_rp = _quat_from_mat(R_MR)
    rfd0y = params["r_f_d0y"]
    rtd0y = params["r_t_d0y"]
    rp1 = np.array([0.0, rfd0y, np.sqrt(max(1.0 - rfd0y**2, 0.05))]); rp1 /= np.linalg.norm(rp1)
    rtp = np.array([0.0, rtd0y, np.sqrt(max(1.0 - rtd0y**2, 0.05))]); rtp /= np.linalg.norm(rtp)
    r_f_xml = []
    for nm, dx, l1, l2 in [('index', 0.012, 0.042, 0.038), ('middle', 0.002, 0.043, 0.038), ('ring', -0.008, 0.042, 0.036), ('pinky', -0.018, 0.040, 0.034)]:
        e1, e2 = rp1 * l1, rp1 * l2
        r_f_xml.append(f'''          <body name="r_{nm}_prox" pos="{dx:.4f} {params['r_f_y']:.4f} -0.052">
            <joint name="r_{nm}_mcp" type="hinge" axis="-1 0 0" range="-0.1 1.8" damping="0.30" armature="0.002"/>
            <geom name="r_{nm}_p" type="capsule" fromto="0 0 0 {_fmt(e1)}" size="0.0075" rgba="0.91 0.93 0.95 1" condim="4" friction="{hf}" solref="0.010 1" solimp="0.93 0.99 0.001"/>
            <body name="r_{nm}_dist" pos="{_fmt(e1)}">
              <joint name="r_{nm}_pip" type="hinge" axis="-1 0 0" range="-0.1 2.1" damping="0.30" armature="0.002"/>
              <geom name="r_{nm}_d" type="capsule" fromto="0 0 0 {_fmt(e2)}" size="0.0090" rgba="0.15 0.16 0.19 1" condim="4" friction="{hf}" solref="0.010 1" solimp="0.93 0.99 0.001"/>
            </body>
          </body>''')
    rte1, rte2 = rtp * 0.038, rtp * 0.036

    tex_asset = ''
    table_mat = 'rgba="0.62 0.68 0.72 1"'
    if tex_path is not None:
        tex_asset = (
            f'    <texture name="plaid_tex" type="2d" file="{tex_path}"/>\n'
            f'    <material name="plaid_mat" texture="plaid_tex" texrepeat="1.8 1.8" texuniform="true" specular="0.06" shininess="0.1"/>'
        )
        table_mat = 'material="plaid_mat"'

    xml = f'''<mujoco model="mmk2_racket_ball">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.0025" gravity="0 0 -9.81" integrator="implicitfast" solver="Newton" iterations="35" impratio="15" noslip_iterations="4"/>
  <visual>
    <global offwidth="{IMG_W}" offheight="{IMG_H}"/>
    <quality shadowsize="1024"/>
    <rgba haze="0.12 0.13 0.16 1"/>
  </visual>
  <asset>
{tex_asset}
  </asset>
  <worldbody>
    <light pos="0.55 0.0 2.0" dir="0.15 0.0 -1.0" diffuse="0.72 0.71 0.68" specular="0.18 0.18 0.18" castshadow="true"/>
    <light pos="0.95 -0.4 1.6" dir="-0.3 0.3 -0.9" diffuse="0.26 0.27 0.30" specular="0.08 0.08 0.08" castshadow="false"/>

    <camera name="main" pos="{_fmt(CAM_POS)}" xyaxes="{_fmt(xyaxes)}" fovy="{CAM_FOVY_DEG:.4f}"/>
    <camera name="novel" pos="{_fmt(novel_pos)}" xyaxes="{_fmt(novel_xyaxes)}" fovy="46"/>

    <geom name="table" type="plane" pos="0.69 0.03 {Z_TABLE:.5f}" size="1.5 1.5 0.01" {table_mat} friction="{tf}"/>

    <!-- Blue toy tennis racket -->
    <body name="racket" pos="{_fmt(racket_pos)}" quat="{_fmt(rq)}">
      <freejoint name="racket_free"/>
      <geom name="racket_mesh" type="cylinder" pos="0 0 {MESH_Z:.5f}" size="{R_RACKET_IN+0.006:.5f} {MESH_HALF_H:.5f}"
            rgba="0.88 0.90 0.93 0.45" friction="{rf}" mass="{params['racket_head_mass']*0.35:.5f}"/>
{chr(10).join(rim_geoms)}
{chr(10).join(mesh_vis)}
      <geom name="throat_l" type="capsule" fromto="{-R_RACKET_IN-0.01:.5f} 0.036 0 {-R_RACKET_IN-0.082:.5f} 0.008 0" size="0.009"
            rgba="0.48 0.68 0.85 1" friction="{rf}" mass="0.010"/>
      <geom name="throat_r" type="capsule" fromto="{-R_RACKET_IN-0.01:.5f} -0.036 0 {-R_RACKET_IN-0.082:.5f} -0.008 0" size="0.009"
            rgba="0.48 0.68 0.85 1" friction="{rf}" mass="0.010"/>
      <geom name="handle_grip" type="capsule" fromto="{g_start:.5f} 0 0.004 {g_end:.5f} 0 0.004" size="0.015"
            rgba="0.12 0.45 0.68 1" condim="4" friction="{gf}" mass="{params['racket_handle_mass']*0.80:.5f}"/>
      <geom name="handle_cap" type="capsule" fromto="{g_end:.5f} 0 0.004 {g_end-0.020:.5f} 0 0.004" size="0.014"
            rgba="0.48 0.68 0.85 1" friction="{rf}" mass="{params['racket_handle_mass']*0.20:.5f}"/>
    </body>

    <!-- Yellow foam ball -->
    <body name="ball" pos="{_fmt(ball_pos)}">
      <freejoint name="ball_free"/>
      <geom name="ball_geom" type="sphere" size="{R_BALL:.5f}" rgba="0.94 0.83 0.14 1"
            mass="{params['ball_mass']:.5f}" friction="{bf}" condim="4"
            solref="{params['ball_solref_t']:.4f} {params['ball_solref_d']:.3f}" solimp="0.93 0.99 0.001"/>
    </body>

    <!-- Mocap targets driven exclusively by robot.npz wrist poses -->
    <body name="l_mocap" mocap="true" pos="0.6 0.35 1.13" quat="1 0 0 0"/>
    <body name="r_mocap" mocap="true" pos="0.61 -0.23 1.13" quat="1 0 0 0"/>

    <!-- Left dynamic robot hand -->
    <body name="left_hand" pos="0.6 0.35 1.13" quat="1 0 0 0">
      <freejoint name="left_hand_free"/>
      <inertial pos="0 0 0" mass="0.6" diaginertia="0.003 0.003 0.003"/>
      <body name="left_palm" pos="{_fmt(pos_lp)}" quat="{_fmt(q_lp)}">
        <geom name="l_palm_vis" type="box" pos="-0.010 0.0 0.044" size="0.042 0.044 0.014" rgba="0.93 0.94 0.96 1" contype="0" conaffinity="0"/>
        <geom name="l_palm_pad" type="box" pos="0.0 0.0 {params['l_palm_pad_z']:.4f}" size="0.044 0.024 0.005" rgba="0.16 0.17 0.20 1" condim="4" friction="{lhf}" solref="0.010 1" solimp="0.93 0.99 0.001"/>
        <geom name="l_wrist_stub" type="capsule" fromto="-0.050 0.0 0.044 -0.185 0.03 0.078" size="0.024" rgba="0.22 0.23 0.26 1" contype="0" conaffinity="0"/>
{chr(10).join(l_f_xml)}
        <body name="l_thumb_prox" pos="0.000 {params['l_t_y']:.4f} {lf_z:.4f}">
          <joint name="l_thumb_flex" type="hinge" axis="1 0 0" range="0.0 2.0" damping="0.25" armature="0.002"/>
          <geom name="l_thumb_p" type="capsule" fromto="0 0 0 {_fmt(lte1)}" size="0.0072" rgba="0.91 0.93 0.95 1" condim="4" friction="{lhf}" solref="0.010 1" solimp="0.93 0.99 0.001"/>
          <body name="l_thumb_dist" pos="{_fmt(lte1)}">
            <joint name="l_thumb_ip" type="hinge" axis="1 0 0" range="0.0 2.4" damping="0.25" armature="0.002"/>
            <geom name="l_thumb_d" type="capsule" fromto="0 0 0 {_fmt(lte2)}" size="0.0075" rgba="0.15 0.16 0.19 1" condim="4" friction="{lhf}" solref="0.010 1" solimp="0.93 0.99 0.001"/>
          </body>
        </body>
      </body>
    </body>

    <!-- Right dynamic robot hand -->
    <body name="right_hand" pos="0.61 -0.23 1.13" quat="1 0 0 0">
      <freejoint name="right_hand_free"/>
      <inertial pos="0 0 0" mass="0.5" diaginertia="0.002 0.002 0.002"/>
      <body name="right_palm" pos="{_fmt(pos_rp)}" quat="{_fmt(q_rp)}">
        <geom name="r_palm_vis" type="box" pos="-0.016 0.0 -0.072" size="0.018 0.044 0.038" rgba="0.93 0.94 0.96 1" contype="0" conaffinity="0"/>
        <geom name="r_wrist_stub" type="capsule" fromto="-0.016 0.0 -0.110 -0.045 0.025 -0.240" size="0.024" rgba="0.22 0.23 0.26 1" contype="0" conaffinity="0"/>
{chr(10).join(r_f_xml)}
        <body name="r_thumb_prox" pos="0.000 {params['r_t_y']:.4f} -0.052">
          <joint name="r_thumb_flex" type="hinge" axis="1 0 0" range="0.0 2.0" damping="0.30" armature="0.002"/>
          <geom name="r_thumb_p" type="capsule" fromto="0 0 0 {_fmt(rte1)}" size="0.0095" rgba="0.91 0.93 0.95 1" condim="4" friction="{hf}" solref="0.010 1" solimp="0.93 0.99 0.001"/>
          <body name="r_thumb_dist" pos="{_fmt(rte1)}">
            <joint name="r_thumb_ip" type="hinge" axis="1 0 0" range="0.0 2.0" damping="0.30" armature="0.002"/>
            <geom name="r_thumb_d" type="capsule" fromto="0 0 0 {_fmt(rte2)}" size="0.0105" rgba="0.15 0.16 0.19 1" condim="4" friction="{hf}" solref="0.010 1" solimp="0.93 0.99 0.001"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <equality>
    <weld body1="l_mocap" body2="left_hand" solref="0.006 1" solimp="0.95 0.99 0.001"/>
    <weld body1="r_mocap" body2="right_hand" solref="0.006 1" solimp="0.95 0.99 0.001"/>
  </equality>
  <actuator>
    <position joint="l_index_mcp" kp="{params['l_kp']:.1f}" kv="{params['l_kv']:.2f}" forcerange="-{params['l_forcerange']:.2f} {params['l_forcerange']:.2f}"/>
    <position joint="l_index_pip" kp="{params['l_kp']:.1f}" kv="{params['l_kv']:.2f}" forcerange="-{params['l_forcerange']:.2f} {params['l_forcerange']:.2f}"/>
    <position joint="l_middle_mcp" kp="{params['l_kp']:.1f}" kv="{params['l_kv']:.2f}" forcerange="-{params['l_forcerange']:.2f} {params['l_forcerange']:.2f}"/>
    <position joint="l_middle_pip" kp="{params['l_kp']:.1f}" kv="{params['l_kv']:.2f}" forcerange="-{params['l_forcerange']:.2f} {params['l_forcerange']:.2f}"/>
    <position joint="l_ring_mcp" kp="{params['l_kp']:.1f}" kv="{params['l_kv']:.2f}" forcerange="-{params['l_forcerange']:.2f} {params['l_forcerange']:.2f}"/>
    <position joint="l_ring_pip" kp="{params['l_kp']:.1f}" kv="{params['l_kv']:.2f}" forcerange="-{params['l_forcerange']:.2f} {params['l_forcerange']:.2f}"/>
    <position joint="l_pinky_mcp" kp="{params['l_kp']:.1f}" kv="{params['l_kv']:.2f}" forcerange="-{params['l_forcerange']:.2f} {params['l_forcerange']:.2f}"/>
    <position joint="l_pinky_pip" kp="{params['l_kp']:.1f}" kv="{params['l_kv']:.2f}" forcerange="-{params['l_forcerange']:.2f} {params['l_forcerange']:.2f}"/>
    <position joint="l_thumb_flex" kp="{params['l_kp']:.1f}" kv="{params['l_kv']:.2f}" forcerange="-{params['l_forcerange']:.2f} {params['l_forcerange']:.2f}"/>
    <position joint="l_thumb_ip" kp="{params['l_kp']:.1f}" kv="{params['l_kv']:.2f}" forcerange="-{params['l_forcerange']:.2f} {params['l_forcerange']:.2f}"/>
    <position joint="r_index_mcp" kp="60" kv="2" forcerange="-8 8"/>
    <position joint="r_index_pip" kp="60" kv="2" forcerange="-8 8"/>
    <position joint="r_middle_mcp" kp="60" kv="2" forcerange="-8 8"/>
    <position joint="r_middle_pip" kp="60" kv="2" forcerange="-8 8"/>
    <position joint="r_ring_mcp" kp="60" kv="2" forcerange="-8 8"/>
    <position joint="r_ring_pip" kp="60" kv="2" forcerange="-8 8"/>
    <position joint="r_pinky_mcp" kp="60" kv="2" forcerange="-8 8"/>
    <position joint="r_pinky_pip" kp="60" kv="2" forcerange="-8 8"/>
    <position joint="r_thumb_flex" kp="60" kv="2" forcerange="-8 8"/>
    <position joint="r_thumb_ip" kp="60" kv="2" forcerange="-8 8"/>
  </actuator>
</mujoco>
'''
    return xml


# ---------------------------------------------------------------------------
# Simulation runner
# ---------------------------------------------------------------------------
def finger_targets_left(fl, params):
    th_ip = max(0.0, (fl[0] - 0.80) * params["l_th_ip_scale"])
    return np.array([fl[4], fl[5], fl[6], fl[7], fl[8], fl[9], fl[10], fl[11], fl[0], th_ip], dtype=np.float64)


def finger_targets_right(fr, params):
    th_ip = max(0.0, (fr[0] - 0.75) * params["r_th_ip_scale"])
    return np.array([fr[4], fr[5], fr[6], fr[7], fr[8], fr[9], fr[10], fr[11], fr[0], th_ip], dtype=np.float64)


def run_sim(in_dir, params=None, return_traj=False, render_out=None, skip_masks=False):
    if params is None:
        params = DEFAULT_PARAMS
    first_bgr = cv2.imread(os.path.join(in_dir, "first.png"))
    mask_ball = cv2.imread(os.path.join(in_dir, "mask_ball.png"), cv2.IMREAD_GRAYSCALE)
    rob = np.load(os.path.join(in_dir, "robot.npz"))

    t_arr = rob["t"]
    T = len(t_arr)
    hl = rob["hand_left"]
    hr = rob["hand_right"]
    fl = rob["fingers_left"]
    fr = rob["fingers_right"]
    Rl_all = R.from_euler('xyz', rob["hand_rot_left"])
    Rr_all = R.from_euler('xyz', rob["hand_rot_right"])

    ball_pos0, racket_pos0, racket_yaw0 = fit_start_state(first_bgr, mask_ball)

    tex_path = None
    if render_out is not None:
        os.makedirs(render_out, exist_ok=True)
        tex_path = os.path.join(render_out, "_plaid_tex.png")
        cv2.imwrite(tex_path, make_plaid_texture())

    try:
        xml = build_xml(params, ball_pos0, racket_pos0, racket_yaw0, tex_path=tex_path)
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
    finally:
        if tex_path is not None and os.path.exists(tex_path):
            os.remove(tex_path)

    l_mocap = model.body("l_mocap").mocapid[0]
    r_mocap = model.body("r_mocap").mocapid[0]
    ball_bid = model.body("ball").id
    ball_gid = model.geom("ball_geom").id
    racket_bid = model.body("racket").id

    def set_targets(pl, ql_xyzw, fl_row, pr, qr_xyzw, fr_row):
        data.mocap_pos[l_mocap] = pl
        data.mocap_quat[l_mocap] = [ql_xyzw[3], ql_xyzw[0], ql_xyzw[1], ql_xyzw[2]]
        data.mocap_pos[r_mocap] = pr
        data.mocap_quat[r_mocap] = [qr_xyzw[3], qr_xyzw[0], qr_xyzw[1], qr_xyzw[2]]
        data.ctrl[:10] = finger_targets_left(fl_row, params)
        data.ctrl[10:] = finger_targets_right(fr_row, params)

    # Initialize both mocap targets AND dynamic hand freejoints at frame 0
    ql0 = Rl_all[0].as_quat()
    qr0 = Rr_all[0].as_quat()
    set_targets(hl[0], ql0, fl[0], hr[0], qr0, fr[0])
    # qpos layout: racket(7), ball(7), left_hand(7), l_fingers(10), right_hand(7), r_fingers(10)
    data.qpos[14:17] = hl[0]
    data.qpos[17:21] = [ql0[3], ql0[0], ql0[1], ql0[2]]
    data.qpos[21:31] = finger_targets_left(fl[0], params)
    data.qpos[31:34] = hr[0]
    data.qpos[34:38] = [qr0[3], qr0[0], qr0[1], qr0[2]]
    data.qpos[38:48] = finger_targets_right(fr[0], params)
    mujoco.mj_forward(model, data)

    renderer = None
    seg_renderer = None
    if not skip_masks:
        seg_renderer = mujoco.Renderer(model, height=IMG_H, width=IMG_W)
        seg_renderer.enable_segmentation_rendering()
    if render_out is not None:
        renderer = mujoco.Renderer(model, height=IMG_H, width=IMG_W)

    ball_masks = np.zeros((T, IMG_H, IMG_W), dtype=bool)
    ball_traj = np.zeros((T, 3), dtype=np.float64)
    racket_traj = np.zeros((T, 3), dtype=np.float64)
    racket_mats = np.zeros((T, 3, 3), dtype=np.float64)

    cam_writer = None
    novel_writer = None
    if render_out is not None:
        cam_writer = imageio_ffmpeg.write_frames(
            os.path.join(render_out, "camera.mp4"), (IMG_W, IMG_H), fps=FPS, codec="libx264", pix_fmt_out="yuv420p"
        )
        cam_writer.send(None)
        novel_writer = imageio_ffmpeg.write_frames(
            os.path.join(render_out, "novel.mp4"), (IMG_W, IMG_H), fps=FPS, codec="libx264", pix_fmt_out="yuv420p"
        )
        novel_writer.send(None)

    def record_frame(i):
        if seg_renderer is not None:
            seg_renderer.update_scene(data, camera="main")
            seg = seg_renderer.render()
            obj_id = seg[:, :, 0]
            obj_type = seg[:, :, 1]
            geom_mask = (obj_type == mujoco.mjtObj.mjOBJ_GEOM) & (obj_id >= 0)
            m = np.zeros((IMG_H, IMG_W), dtype=bool)
            m[geom_mask] = (obj_id[geom_mask] == ball_gid)
            ball_masks[i] = m
        ball_traj[i] = data.xpos[ball_bid].copy()
        racket_traj[i] = data.xpos[racket_bid].copy()
        racket_mats[i] = data.xmat[racket_bid].reshape(3, 3).copy()
        if render_out is not None:
            renderer.update_scene(data, camera="main")
            cam_writer.send(np.ascontiguousarray(renderer.render()))
            renderer.update_scene(data, camera="novel")
            novel_writer.send(np.ascontiguousarray(renderer.render()))

    record_frame(0)

    dt_sim = model.opt.timestep
    for i in range(T - 1):
        dt_frame = float(t_arr[i + 1] - t_arr[i])
        n_sub = max(1, int(round(dt_frame / dt_sim)))
        slerp_l = Slerp([0.0, 1.0], R.concatenate([Rl_all[i], Rl_all[i + 1]]))
        slerp_r = Slerp([0.0, 1.0], R.concatenate([Rr_all[i], Rr_all[i + 1]]))
        for s in range(1, n_sub + 1):
            alpha = s / float(n_sub)
            pl = (1.0 - alpha) * hl[i] + alpha * hl[i + 1]
            pr = (1.0 - alpha) * hr[i] + alpha * hr[i + 1]
            fl_s = (1.0 - alpha) * fl[i] + alpha * fl[i + 1]
            fr_s = (1.0 - alpha) * fr[i] + alpha * fr[i + 1]
            ql = slerp_l(alpha).as_quat()
            qr = slerp_r(alpha).as_quat()
            set_targets(pl, ql, fl_s, pr, qr, fr_s)
            mujoco.mj_step(model, data)
        record_frame(i + 1)

    if cam_writer is not None:
        cam_writer.close()
        novel_writer.close()
    if renderer is not None:
        renderer.close()
    if seg_renderer is not None:
        seg_renderer.close()

    if return_traj:
        return ball_masks, ball_traj, racket_traj, racket_mats
    return ball_masks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("in_dir", help="Input directory containing first.png, mask_ball.png, robot.npz")
    parser.add_argument("out_dir", help="Output directory")
    parser.add_argument("--render", action="store_true", help="Also write camera.mp4 and novel.mp4")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    render_out = args.out_dir if args.render else None
    masks = run_sim(args.in_dir, params=DEFAULT_PARAMS, render_out=render_out)
    np.savez_compressed(os.path.join(args.out_dir, "masks.npz"), ball=masks)


if __name__ == "__main__":
    main()
