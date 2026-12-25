#!/usr/bin/env python3
"""
Rigid-body MuJoCo simulator of the robot arm, toy pot, and toy kitchen scene.

Usage:
    python sim.py IN OUT [--render]

Physics:
    The toy pot is a free rigid body (hollow multi-segment cylindrical wall with
    rounded rim, flat bottom, and two handles) interacting through contact,
    friction, and gravity with the kitchen geometry (countertop, raised stove,
    recessed tapered sink, backsplash, upright, faucet) and the robot gripper.
    robot.npz drives only the robot palm and parallel-jaw 4-bar fingers via
    MuJoCo position/force-limited actuators. No attachment constraints, grasp
    heuristics, or post-hoc trajectory corrections are used.
"""

import argparse
import os
import sys

# Choose offscreen OpenGL backend before importing mujoco if not already set.
if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import cv2
import imageio_ffmpeg
import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation, Slerp


# ---------------------------------------------------------------------------
# Calibrated camera & physical scene parameters (SI meters; 1 robot unit = 0.1 m)
# ---------------------------------------------------------------------------
UNIT_SCALE = 0.1  # 1 robot position unit = 0.10 m
IMG_W = 224
IMG_H = 224

# Pinhole camera calibrated from low-velocity gripper tracks & kitchen vanishing points
CAM_F = 350.18180336557424
CAM_CX = 112.0
CAM_CY = 112.0
CAM_R_CV = np.array(
    [
        [0.953455103973732, 0.2996144804233977, 0.03397834350079336],
        [0.14197892699895442, -0.3466670577959934, -0.9271806379165256],
        [-0.2660175727177926, 0.8888493202785764, -0.37307041807900987],
    ],
    dtype=np.float64,
)
CAM_POS_M = np.array([6.377341187396473, -6.951418870967994, 3.317281591142526], dtype=np.float64) * UNIT_SCALE

PARAMS = {
    # Kitchen surface heights (m)
    "z_counter": -0.0151,
    "z_stove": -0.0097,
    "z_sink": -0.088,
    # Stove & sink XY bounds (m)
    "stove_x": (0.074, 0.273),
    "stove_y": (0.182, 0.467),
    "sink_x": (0.415, 0.618),
    "sink_y": (0.206, 0.395),
    "sink_taper": 0.014,
    # Hollow toy pot dimensions (m)
    "pot_r": 0.058,
    "pot_h": 0.058,
    "pot_wall": 0.0048,
    "pot_bot": 0.005,
    "h_ext": 0.013,
    "h_w": 0.024,
    "h_h": 0.012,
    "h_drop": 0.014,
    # Gripper geometry & 4-bar kinematics (m, deg)
    "palm_x": 0.018,
    "palm_y": 0.000,
    "ee_x": 0.010,
    "ee_y": 0.003,
    "pad_x": 0.012,
    "pad_y": 0.0045,
    "pad_z": 0.026,
    "knuckle_out": 0.008,
    "W_max": 0.050,
    "gap_bias": -0.0002,
    "L_bar": 0.057,
    "th0_deg": 12.0,
    "z_closed": 0.120,
    # Actuation & contact physics
    "grip_kp": 10000.0,
    "grip_kv": 120.0,
    "grip_fmax": 40.0,
    "mu_pad": 1.8,
    "mu_spin": 0.08,
    "mu_roll": 0.02,
    "mu_tip": 0.12,
    "mu_stove": 0.12,
    "mu_cnt": 0.35,
    "solref_pad": "0.002 1.2",
    "solref_env": "0.005 1.5",
}


def _lookat_xyaxes(cam_pos, target, up=(0.0, 0.0, 1.0)):
    """Compute MuJoCo camera xyaxes (right, up) looking from cam_pos to target."""
    fwd = np.asarray(target, dtype=np.float64) - np.asarray(cam_pos, dtype=np.float64)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.asarray(up, dtype=np.float64))
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, fwd)
    cam_up /= np.linalg.norm(cam_up)
    return right, cam_up


def make_scene_xml(p):
    """Build complete MuJoCo XML with exact collision geometry and rich visual geometry."""
    # Main calibrated camera (OpenCV -> MuJoCo camera convention)
    R_mj = np.diag([1.0, -1.0, -1.0]) @ CAM_R_CV
    xa, ya = R_mj.T[:, 0], R_mj.T[:, 1]
    cp = CAM_POS_M
    fovy = 2.0 * np.degrees(np.arctan((IMG_H / 2.0) / CAM_F))

    # Novel viewpoint: elevated front-left 3/4 view showing stove, counter, sink interior, and grasp clearly
    nov_pos = np.array([-0.14, -0.36, 0.38])
    nov_target = np.array([0.34, 0.29, 0.00])
    n_xa, n_ya = _lookat_xyaxes(nov_pos, nov_target)

    z_c, z_s, z_sink = p["z_counter"], p["z_stove"], p["z_sink"]
    stove_x0, stove_x1 = p["stove_x"]
    stove_y0, stove_y1 = p["stove_y"]
    sink_x0, sink_x1 = p["sink_x"]
    sink_y0, sink_y1 = p["sink_y"]

    pot_r, pot_h, pot_wall, pot_bot = p["pot_r"], p["pot_h"], p["pot_wall"], p["pot_bot"]
    h_ext, h_w, h_h = p["h_ext"], p["h_w"], p["h_h"]
    h_z = pot_h / 2.0 - p["h_drop"]
    mu_stove, mu_cnt = p["mu_stove"], p["mu_cnt"]
    mu_pad, mu_tip = p["mu_pad"], p["mu_tip"]
    sr_pad, sr_env = p["solref_pad"], p["solref_env"]

    # Hollow pot wall: N=24 box segments + rounded top rim capsules
    # Visually: teal-blue body + light birch wooden band around upper third + teal top rim
    N_seg = 24
    r_mid = pot_r - pot_wall / 2.0
    seg_w = r_mid * np.tan(np.pi / N_seg) * 1.06
    h_box = pot_h - pot_wall
    wall_geoms = []
    band_z = h_z
    band_h = h_h * 0.92
    for i in range(N_seg):
        ang = 2.0 * np.pi * i / N_seg
        px, py, deg = r_mid * np.cos(ang), r_mid * np.sin(ang), np.degrees(ang)
        wall_geoms.append(
            f'<geom name="pot_w{i}" type="box" pos="{px:.5f} {py:.5f} {-pot_wall/2:.5f}" '
            f'euler="0 0 {deg:.3f}" size="{pot_wall/2:.5f} {seg_w:.5f} {h_box/2:.5f}" '
            f'material="mat_pot_teal" '
            f'condim="4" friction="{mu_cnt:.3f} 0.005 0.0001" '
            f'solref="{sr_env}" solimp="0.95 0.99 0.001" mass="{0.06/N_seg:.6f}"/>'
        )
        # Visual-only birch wooden band flush on outer wall (group=1, massless)
        wall_geoms.append(
            f'<geom name="vis_pot_b{i}" type="box" group="1" pos="{(r_mid + 0.00015)*np.cos(ang):.5f} {(r_mid + 0.00015)*np.sin(ang):.5f} {band_z:.5f}" '
            f'euler="0 0 {deg:.3f}" size="{pot_wall/2:.5f} {r_mid * np.tan(np.pi / N_seg) * 1.02:.5f} {band_h/2:.5f}" '
            f'material="mat_pot_wood" mass="0" contype="0" conaffinity="0"/>'
        )
        # Rounded top rim capsule (teal lip)
        a1 = 2.0 * np.pi * (i - 0.5) / N_seg
        a2 = 2.0 * np.pi * (i + 0.5) / N_seg
        z_rim = pot_h / 2.0 - pot_wall / 2.0
        wall_geoms.append(
            f'<geom name="pot_r{i}" type="capsule" '
            f'fromto="{r_mid*np.cos(a1):.5f} {r_mid*np.sin(a1):.5f} {z_rim:.5f} '
            f'{r_mid*np.cos(a2):.5f} {r_mid*np.sin(a2):.5f} {z_rim:.5f}" '
            f'size="{pot_wall/2:.5f}" material="mat_pot_teal" '
            f'condim="4" friction="{mu_cnt:.3f} 0.005 0.0001" '
            f'solref="{sr_env}" solimp="0.95 0.99 0.001" mass="{0.02/N_seg:.6f}"/>'
        )
    wall_xml = "\n          ".join(wall_geoms)

    # Countertop collision slabs around sink cutout (exact physics)
    cnt_thick = 0.022
    y_cnt_front = 0.145
    y_cnt_back = 0.520
    x_cnt_left = 0.005
    x_cnt_right = 0.720
    x_cnt_mid = 0.5 * (x_cnt_left + x_cnt_right)
    x_cnt_half = 0.5 * (x_cnt_right - x_cnt_left)

    fy_mid, fy_half = 0.5 * (y_cnt_front + sink_y0), 0.5 * (sink_y0 - y_cnt_front)
    by_mid, by_half = 0.5 * (sink_y1 + y_cnt_back), 0.5 * (y_cnt_back - sink_y1)
    lx_mid, lx_half = 0.5 * (x_cnt_left + sink_x0), 0.5 * (sink_x0 - x_cnt_left)
    sy_mid, sy_half = 0.5 * (sink_y0 + sink_y1), 0.5 * (sink_y1 - sink_y0)
    rx_mid, rx_half = 0.5 * (sink_x1 + x_cnt_right), 0.5 * (x_cnt_right - sink_x1)

    sx_mid, sx_half = 0.5 * (sink_x0 + sink_x1), 0.5 * (sink_x1 - sink_x0)
    sink_depth = z_c - z_sink
    sz_mid = 0.5 * (z_c + z_sink) - 0.003
    wall_t = 0.010
    taper = p["sink_taper"]
    tilt_deg = np.degrees(np.arctan2(taper, sink_depth))

    st_xm, st_xh = 0.5 * (stove_x0 + stove_x1), 0.5 * (stove_x1 - stove_x0)
    st_ym, st_yh = 0.5 * (stove_y0 + stove_y1), 0.5 * (stove_y1 - stove_y0)
    st_h = max(0.001, z_s - z_c)

    # Finger geometry
    pad_x, pad_y, pad_z = p["pad_x"], p["pad_y"], p["pad_z"]
    tip_r = pad_y
    kn = p["knuckle_out"]

    def finger_geoms(ss, nm):
        z_bm, z_bh, z_tip = -tip_r / 2.0, pad_z - tip_r / 2.0, pad_z - tip_r
        return f'''
            <geom name="{nm}_pad" type="box" pos="0 {ss*0.0015:.5f} {z_bm:.5f}"
                  size="{pad_x-0.002:.5f} 0.0015 {z_bh-0.002:.5f}"
                  rgba="0.22 0.23 0.25 1" mass="0.01" condim="6"
                  friction="{mu_pad:.3f} {p['mu_spin']:.4f} {p['mu_roll']:.4f}"
                  solref="{sr_pad}" solimp="0.95 0.99 0.0005" priority="1"/>
            <geom name="{nm}_body" type="box" pos="0 {ss*(pad_y+0.001):.5f} {z_bm:.5f}"
                  size="{pad_x:.5f} {pad_y-0.001:.5f} {z_bh:.5f}"
                  rgba="0.14 0.15 0.17 1" mass="0.02" condim="3"
                  friction="{mu_tip:.3f} 0.002 0.0001"
                  solref="0.004 1.0" solimp="0.92 0.98 0.001" priority="1"/>
            <geom name="{nm}_tip" type="capsule"
                  fromto="{-pad_x+tip_r:.5f} {ss*pad_y:.5f} {z_tip:.5f} {pad_x-tip_r:.5f} {ss*pad_y:.5f} {z_tip:.5f}"
                  size="{tip_r:.5f}" rgba="0.14 0.15 0.17 1" mass="0.01" condim="3"
                  friction="{mu_tip:.3f} 0.002 0.0001"
                  solref="0.004 1.0" solimp="0.92 0.98 0.001" priority="1"/>
            <geom name="{nm}_knuckle" type="capsule"
                  fromto="0 {ss*pad_y:.5f} {-pad_z+0.016:.5f} 0 {ss*(pad_y+kn):.5f} {-pad_z-0.006:.5f}"
                  size="{pad_y+0.002:.5f}" rgba="0.18 0.19 0.21 1" mass="0.01" condim="3"
                  friction="{mu_tip:.3f} 0.002 0.0001"
                  solref="0.004 1.0" solimp="0.92 0.98 0.001" priority="1"/>
        '''

    # Decorative visual-only kitchen elements (stove burners, metallic sink lip, faucet, cabinets, backsplash, upright)
    # Note: backsplash, left upright post, and faucet stem also have realistic collision geoms!
    z_b_vis = z_s + 0.0003
    y_cab = 0.160
    # Curved gooseneck faucet segments (base at x=0.522, y=0.468, z=z_c)
    fx, fy = 0.522, 0.468
    faucet_pts = [
        (fx, fy, z_c + 0.095),
        (fx, fy, z_c + 0.145),
        (fx, fy - 0.006, z_c + 0.165),
        (fx, fy - 0.020, z_c + 0.175),
        (fx, fy - 0.036, z_c + 0.168),
        (fx, fy - 0.044, z_c + 0.148),
        (fx, fy - 0.046, z_c + 0.118),
    ]
    faucet_segs = []
    for i in range(len(faucet_pts) - 1):
        a, b = faucet_pts[i], faucet_pts[i + 1]
        faucet_segs.append(
            f'<geom name="vis_faucet_{i}" type="capsule" group="1" '
            f'fromto="{a[0]:.4f} {a[1]:.4f} {a[2]:.4f} {b[0]:.4f} {b[1]:.4f} {b[2]:.4f}" '
            f'size="0.009" material="mat_steel" contype="0" conaffinity="0"/>'
        )
    faucet_xml = "\n        ".join(faucet_segs)

    # Sink rim top metallic lip (visual-only thin strips flush around cutout)
    lip_w = 0.009
    lip_z = z_c + 0.0005

    # Palm visual details (white rounded Robotiq cover, 4 dark screw dots, silver wrist, dark band, curved white arm link)
    px_p, py_p = p["palm_x"], p["palm_y"]

    xml = f'''
    <mujoco model="toy_kitchen_sim">
      <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" iterations="60" noslip_iterations="8" cone="elliptic"/>
      <asset>
        <material name="mat_birch"       rgba="0.89 0.76 0.61 1" specular="0.15" shininess="0.2"/>
        <material name="mat_post"        rgba="0.74 0.63 0.51 1" specular="0.10" shininess="0.15"/>
        <material name="mat_wall"        rgba="0.15 0.18 0.19 1" specular="0.08" shininess="0.1"/>
        <material name="mat_stove_glass" rgba="0.11 0.12 0.13 1" specular="0.55" shininess="0.6"/>
        <material name="mat_bezel"       rgba="0.55 0.57 0.59 1" specular="0.50" shininess="0.5"/>
        <material name="mat_steel"       rgba="0.46 0.48 0.50 1" specular="0.68" shininess="0.6"/>
        <material name="mat_steel_lip"   rgba="0.52 0.54 0.56 1" specular="0.72" shininess="0.6"/>
        <material name="mat_pot_teal"    rgba="0.42 0.57 0.62 1" specular="0.32" shininess="0.3"/>
        <material name="mat_pot_wood"    rgba="0.82 0.71 0.58 1" specular="0.15" shininess="0.15"/>
        <material name="mat_white_robot" rgba="0.93 0.94 0.96 1" specular="0.35" shininess="0.4"/>
        <material name="mat_silver_w"    rgba="0.62 0.62 0.61 1" specular="0.60" shininess="0.5"/>
      </asset>
      <visual>
        <global offwidth="{IMG_W}" offheight="{IMG_H}"/>
        <headlight diffuse="0.45 0.45 0.45" ambient="0.32 0.32 0.32" specular="0.15 0.15 0.15"/>
        <rgba haze="0.12 0.15 0.16 1"/>
      </visual>
      <worldbody>
        <light pos="0.35 -0.45 0.85" dir="0 0.4 -1" diffuse="0.65 0.63 0.60" specular="0.3 0.3 0.3" castshadow="true"/>
        <light pos="0.75 -0.25 0.55" dir="-0.5 0.3 -0.8" diffuse="0.25 0.25 0.26" specular="0.1 0.1 0.1" castshadow="false"/>

        <camera name="cam" pos="{cp[0]:.6f} {cp[1]:.6f} {cp[2]:.6f}"
                xyaxes="{xa[0]:.6f} {xa[1]:.6f} {xa[2]:.6f} {ya[0]:.6f} {ya[1]:.6f} {ya[2]:.6f}"
                fovy="{fovy:.6f}"/>
        <camera name="novel" pos="{nov_pos[0]:.6f} {nov_pos[1]:.6f} {nov_pos[2]:.6f}"
                xyaxes="{n_xa[0]:.6f} {n_xa[1]:.6f} {n_xa[2]:.6f} {n_ya[0]:.6f} {n_ya[1]:.6f} {n_ya[2]:.6f}"
                fovy="40"/>

        <!-- Room floor & dark charcoal backsplash wall -->
        <geom name="vis_floor" type="plane" group="1" pos="0.35 0.30 -0.45" size="2 2 0.01" rgba="0.25 0.24 0.23 1" contype="0" conaffinity="0"/>
        <geom name="backsplash" type="box" pos="0.35 0.535 0.25" size="0.80 0.015 0.60" material="mat_wall" friction="{mu_cnt:.3f} 0.005 0.0001"/>

        <!-- Left birch wooden upright post -->
        <geom name="left_post" type="box" pos="0.015 0.420 0.17" size="0.012 0.095 0.19" material="mat_post" friction="{mu_cnt:.3f} 0.005 0.0001"/>

        <!-- Countertop slabs (birch wood) around sink cutout -->
        <geom name="cnt_front" type="box" pos="{x_cnt_mid:.5f} {fy_mid:.5f} {z_c-cnt_thick/2:.5f}" size="{x_cnt_half:.5f} {fy_half:.5f} {cnt_thick/2:.5f}" material="mat_birch" friction="{mu_cnt:.3f} 0.005 0.0001" solref="{sr_env}"/>
        <geom name="cnt_front_skirt" type="box" pos="0.510 {y_cab+0.015:.5f} -0.110" size="0.165 0.012 0.075" rgba="0.92 0.92 0.93 1" contype="0" conaffinity="0"/>
        <geom name="cnt_back"  type="box" pos="{x_cnt_mid:.5f} {by_mid:.5f} {z_c-cnt_thick/2:.5f}" size="{x_cnt_half:.5f} {by_half:.5f} {cnt_thick/2:.5f}" material="mat_birch" friction="{mu_cnt:.3f} 0.005 0.0001" solref="{sr_env}"/>
        <geom name="cnt_left"  type="box" pos="{lx_mid:.5f} {sy_mid:.5f} {z_c-cnt_thick/2:.5f}" size="{lx_half:.5f} {sy_half:.5f} {cnt_thick/2:.5f}" material="mat_birch" friction="{mu_cnt:.3f} 0.005 0.0001" solref="{sr_env}"/>
        <geom name="cnt_right" type="box" pos="{rx_mid:.5f} {sy_mid:.5f} {z_c-cnt_thick/2:.5f}" size="{rx_half:.5f} {sy_half:.5f} {cnt_thick/2:.5f}" material="mat_birch" friction="{mu_cnt:.3f} 0.005 0.0001" solref="{sr_env}"/>

        <!-- Stove top (black glass + silver bezel + glowing red burners) -->
        <geom name="stove" type="box" pos="{st_xm:.5f} {st_ym:.5f} {z_c+st_h/2:.5f}" size="{st_xh:.5f} {st_yh:.5f} {st_h/2:.5f}" material="mat_stove_glass" friction="{mu_stove:.3f} 0.002 0.0001" solref="{sr_env}" priority="1"/>
        <geom name="vis_stove_bezel" type="box" group="1" pos="{st_xm:.5f} {st_ym:.5f} {z_c+st_h*0.35:.5f}" size="{st_xh+0.004:.5f} {st_yh+0.004:.5f} {st_h*0.35:.5f}" material="mat_bezel" contype="0" conaffinity="0"/>
        <!-- Front burner -->
        <geom name="vis_b1_w" type="cylinder" group="1" pos="0.167 0.262 {z_b_vis:.5f}" size="0.047 0.0002" rgba="0.62 0.63 0.65 1" contype="0" conaffinity="0"/>
        <geom name="vis_b1_d" type="cylinder" group="1" pos="0.167 0.262 {z_b_vis+0.0001:.5f}" size="0.044 0.0002" rgba="0.12 0.12 0.13 1" contype="0" conaffinity="0"/>
        <geom name="vis_b1_r" type="cylinder" group="1" pos="0.167 0.262 {z_b_vis+0.0002:.5f}" size="0.032 0.0002" rgba="0.78 0.16 0.14 1" contype="0" conaffinity="0"/>
        <geom name="vis_b1_i" type="cylinder" group="1" pos="0.167 0.262 {z_b_vis+0.0003:.5f}" size="0.017 0.0002" rgba="0.32 0.12 0.12 1" contype="0" conaffinity="0"/>
        <!-- Back burner -->
        <geom name="vis_b2_w" type="cylinder" group="1" pos="0.167 0.398 {z_b_vis:.5f}" size="0.045 0.0002" rgba="0.52 0.53 0.55 1" contype="0" conaffinity="0"/>
        <geom name="vis_b2_d" type="cylinder" group="1" pos="0.167 0.398 {z_b_vis+0.0001:.5f}" size="0.042 0.0002" rgba="0.12 0.12 0.13 1" contype="0" conaffinity="0"/>
        <geom name="vis_b2_r" type="cylinder" group="1" pos="0.167 0.398 {z_b_vis+0.0002:.5f}" size="0.028 0.0002" rgba="0.52 0.14 0.13 1" contype="0" conaffinity="0"/>
        <geom name="vis_b2_i" type="cylinder" group="1" pos="0.167 0.398 {z_b_vis+0.0003:.5f}" size="0.014 0.0002" rgba="0.22 0.12 0.12 1" contype="0" conaffinity="0"/>
        <!-- Touch icons -->
        <geom name="vis_btn1" type="cylinder" group="1" pos="0.235 0.314 {z_b_vis+0.0002:.5f}" size="0.006 0.0002" rgba="0.72 0.20 0.18 1" contype="0" conaffinity="0"/>
        <geom name="vis_btn2" type="cylinder" group="1" pos="0.237 0.351 {z_b_vis+0.0002:.5f}" size="0.006 0.0002" rgba="0.72 0.20 0.18 1" contype="0" conaffinity="0"/>

        <!-- Recessed stainless-steel sink basin -->
        <geom name="sink_bot"   type="box" pos="{sx_mid:.5f} {sy_mid:.5f} {z_sink-0.01:.5f}" size="{sx_half+0.02:.5f} {sy_half+0.02:.5f} 0.01" material="mat_steel" friction="{mu_cnt:.3f} 0.005 0.0001" solref="{sr_env}"/>
        <geom name="sink_front" type="box" pos="{sx_mid:.5f} {sink_y0+taper/2-wall_t/2:.5f} {sz_mid:.5f}" euler="{tilt_deg:.3f} 0 0" size="{sx_half+0.01:.5f} {wall_t/2:.5f} {sink_depth/2-0.002:.5f}" material="mat_steel" friction="{mu_cnt:.3f} 0.005 0.0001" solref="{sr_env}"/>
        <geom name="sink_back"  type="box" pos="{sx_mid:.5f} {sink_y1-taper/2+wall_t/2:.5f} {sz_mid:.5f}" euler="{-tilt_deg:.3f} 0 0" size="{sx_half+0.01:.5f} {wall_t/2:.5f} {sink_depth/2-0.002:.5f}" material="mat_steel" friction="{mu_cnt:.3f} 0.005 0.0001" solref="{sr_env}"/>
        <geom name="sink_left"  type="box" pos="{sink_x0+taper/2-wall_t/2:.5f} {sy_mid:.5f} {sz_mid:.5f}" euler="0 {-tilt_deg:.3f} 0" size="{wall_t/2:.5f} {sy_half+0.01:.5f} {sink_depth/2-0.002:.5f}" material="mat_steel" friction="{mu_cnt:.3f} 0.005 0.0001" solref="{sr_env}"/>
        <geom name="sink_right" type="box" pos="{sink_x1-taper/2+wall_t/2:.5f} {sy_mid:.5f} {sz_mid:.5f}" euler="0 {tilt_deg:.3f} 0" size="{wall_t/2:.5f} {sy_half+0.01:.5f} {sink_depth/2-0.002:.5f}" material="mat_steel" friction="{mu_cnt:.3f} 0.005 0.0001" solref="{sr_env}"/>
        <!-- Sink brushed steel rim strips (visual only, group=1) -->
        <geom name="vis_slip_f" type="box" group="1" pos="{sx_mid:.5f} {sink_y0-lip_w/2:.5f} {lip_z:.5f}" size="{sx_half+lip_w:.5f} {lip_w/2:.5f} 0.001" material="mat_steel_lip" contype="0" conaffinity="0"/>
        <geom name="vis_slip_b" type="box" group="1" pos="{sx_mid:.5f} {sink_y1+lip_w/2:.5f} {lip_z:.5f}" size="{sx_half+lip_w:.5f} {lip_w/2:.5f} 0.001" material="mat_steel_lip" contype="0" conaffinity="0"/>
        <geom name="vis_slip_l" type="box" group="1" pos="{sink_x0-lip_w/2:.5f} {sy_mid:.5f} {lip_z:.5f}" size="{lip_w/2:.5f} {sy_half:.5f} 0.001" material="mat_steel_lip" contype="0" conaffinity="0"/>
        <geom name="vis_slip_r" type="box" group="1" pos="{sink_x1+lip_w/2:.5f} {sy_mid:.5f} {lip_z:.5f}" size="{lip_w/2:.5f} {sy_half:.5f} 0.001" material="mat_steel_lip" contype="0" conaffinity="0"/>

        <!-- Faucet behind sink (base collides, upper spout visual) -->
        <geom name="faucet_base" type="cylinder" pos="{fx:.4f} {fy:.4f} {z_c+0.048:.4f}" size="0.018 0.048" material="mat_steel" friction="{mu_cnt:.3f} 0.005 0.0001"/>
        <geom name="vis_faucet_collar" type="cylinder" group="1" pos="{fx:.4f} {fy:.4f} {z_c+0.006:.4f}" size="0.025 0.006" material="mat_steel_lip" contype="0" conaffinity="0"/>
        <geom name="vis_faucet_knob" type="capsule" group="1" fromto="{fx+0.015:.4f} {fy:.4f} {z_c+0.055:.4f} {fx+0.045:.4f} {fy:.4f} {z_c+0.062:.4f}" size="0.008" material="mat_steel" contype="0" conaffinity="0"/>
        {faucet_xml}

        <!-- White IKEA DUKTIG cabinet front below countertop (visual only, group=1) -->
        <geom name="vis_cab_top" type="box" group="1" pos="0.352 {y_cab:.4f} -0.058" size="0.320 0.010 0.024" rgba="0.95 0.95 0.96 1" contype="0" conaffinity="0"/>
        <geom name="vis_cab_rdoor" type="box" group="1" pos="0.510 {y_cab:.4f} -0.235" size="0.155 0.010 0.152" rgba="0.95 0.95 0.96 1" contype="0" conaffinity="0"/>
        <geom name="vis_oven_t" type="box" group="1" pos="0.194 {y_cab:.4f} -0.110" size="0.153 0.010 0.028" rgba="0.95 0.95 0.96 1" contype="0" conaffinity="0"/>
        <geom name="vis_oven_b" type="box" group="1" pos="0.194 {y_cab:.4f} -0.358" size="0.153 0.010 0.030" rgba="0.95 0.95 0.96 1" contype="0" conaffinity="0"/>
        <geom name="vis_oven_l" type="box" group="1" pos="0.068 {y_cab:.4f} -0.235" size="0.027 0.010 0.105" rgba="0.95 0.95 0.96 1" contype="0" conaffinity="0"/>
        <geom name="vis_oven_r" type="box" group="1" pos="0.322 {y_cab:.4f} -0.235" size="0.026 0.010 0.105" rgba="0.95 0.95 0.96 1" contype="0" conaffinity="0"/>
        <geom name="vis_oven_glass" type="box" group="1" pos="0.195 {y_cab+0.002:.4f} -0.235" size="0.102 0.001 0.098" rgba="0.86 0.89 0.92 0.18" contype="0" conaffinity="0"/>
        <geom name="vis_oven_back" type="box" group="1" pos="0.195 0.340 -0.235" size="0.145 0.010 0.145" rgba="0.46 0.39 0.33 1" contype="0" conaffinity="0"/>
        <geom name="vis_oven_shelf" type="box" group="1" pos="0.195 0.255 -0.235" size="0.140 0.085 0.008" rgba="0.86 0.75 0.63 1" contype="0" conaffinity="0"/>
        <geom name="vis_oven_floor" type="box" group="1" pos="0.195 0.255 -0.340" size="0.140 0.085 0.008" rgba="0.72 0.62 0.52 1" contype="0" conaffinity="0"/>
        <geom name="vis_cab_side_l" type="box" group="1" pos="0.030 0.335 -0.235" size="0.012 0.175 0.195" rgba="0.76 0.66 0.54 1" contype="0" conaffinity="0"/>
        <geom name="vis_cab_side_r" type="box" group="1" pos="0.680 0.335 -0.235" size="0.012 0.175 0.195" rgba="0.76 0.66 0.54 1" contype="0" conaffinity="0"/>
        <geom name="vis_cab_bot"    type="box" group="1" pos="0.355 {y_cab:.4f} -0.395" size="0.330 0.012 0.012" rgba="0.78 0.68 0.56 1" contype="0" conaffinity="0"/>
        <geom name="vis_cab_gap_v"  type="box" group="1" pos="0.351 {y_cab-0.002:.4f} -0.235" size="0.002 0.010 0.155" rgba="0.55 0.55 0.56 1" contype="0" conaffinity="0"/>
        <geom name="vis_cab_gap_h"  type="box" group="1" pos="0.352 {y_cab-0.002:.4f} -0.082" size="0.315 0.010 0.002" rgba="0.55 0.55 0.56 1" contype="0" conaffinity="0"/>
        <geom name="vis_hL_bar" type="capsule" group="1" fromto="0.124 {y_cab-0.022:.4f} -0.116 0.258 {y_cab-0.022:.4f} -0.116" size="0.009" rgba="0.46 0.49 0.52 1" contype="0" conaffinity="0"/>
        <geom name="vis_hL_p1"  type="capsule" group="1" fromto="0.124 {y_cab:.4f} -0.116 0.124 {y_cab-0.022:.4f} -0.116" size="0.008" rgba="0.46 0.49 0.52 1" contype="0" conaffinity="0"/>
        <geom name="vis_hL_p2"  type="capsule" group="1" fromto="0.258 {y_cab:.4f} -0.116 0.258 {y_cab-0.022:.4f} -0.116" size="0.008" rgba="0.46 0.49 0.52 1" contype="0" conaffinity="0"/>
        <geom name="vis_hR_bar" type="capsule" group="1" fromto="0.438 {y_cab-0.022:.4f} -0.114 0.571 {y_cab-0.022:.4f} -0.114" size="0.009" rgba="0.46 0.49 0.52 1" contype="0" conaffinity="0"/>
        <geom name="vis_hR_p1"  type="capsule" group="1" fromto="0.438 {y_cab:.4f} -0.114 0.438 {y_cab-0.022:.4f} -0.114" size="0.008" rgba="0.46 0.49 0.52 1" contype="0" conaffinity="0"/>
        <geom name="vis_hR_p2"  type="capsule" group="1" fromto="0.571 {y_cab:.4f} -0.114 0.571 {y_cab-0.022:.4f} -0.114" size="0.008" rgba="0.46 0.49 0.52 1" contype="0" conaffinity="0"/>

        <!-- Hollow Toy Pot (free rigid body) -->
        <body name="pot" pos="0.2 0.3 0.05">
          <freejoint name="pot_j"/>
          {wall_xml}
          <geom name="pot_bot" type="cylinder" pos="0 0 {-pot_h/2+pot_bot/2:.5f}" size="{pot_r-0.001:.5f} {pot_bot/2:.5f}"
                material="mat_pot_teal" condim="4" friction="{mu_cnt:.3f} 0.005 0.0001" solref="{sr_env}" mass="0.035"/>
          <geom name="pot_h1" type="box" pos="{pot_r+h_ext/2:.5f} 0 {h_z:.5f}" size="{h_ext/2:.5f} {h_w/2:.5f} {h_h/2:.5f}"
                material="mat_pot_wood" condim="4" friction="{mu_cnt:.3f} 0.005 0.0001" solref="{sr_env}" mass="0.005"/>
          <geom name="pot_h2" type="box" pos="{-(pot_r+h_ext/2):.5f} 0 {h_z:.5f}" size="{h_ext/2:.5f} {h_w/2:.5f} {h_h/2:.5f}"
                material="mat_pot_wood" condim="4" friction="{mu_cnt:.3f} 0.005 0.0001" solref="{sr_env}" mass="0.005"/>
        </body>

        <!-- Robot End-Effector & Gripper (6-DOF actuated palm + 2 force-limited 4-bar fingers) -->
        <body name="palm" pos="0 0 0">
          <joint name="px" type="slide" axis="1 0 0" damping="5"/>
          <joint name="py" type="slide" axis="0 1 0" damping="5"/>
          <joint name="pz" type="slide" axis="0 0 1" damping="5"/>
          <joint name="rx" type="hinge" axis="1 0 0" damping="1"/>
          <joint name="ry" type="hinge" axis="0 1 0" damping="1"/>
          <joint name="rz" type="hinge" axis="0 0 1" damping="1"/>

          <!-- Occluding palm core (group 0, tucked inside rounded housing) + massless smooth rounded white Robotiq housing & curved arm (group 1) -->
          <geom name="palm_core" type="box" pos="{px_p:.5f} {py_p:.5f} 0.006" size="0.024 0.032 0.030" material="mat_white_robot" mass="0.5" contype="0" conaffinity="0"/>
          <geom name="vis_palm_ell"  type="ellipsoid" group="1" pos="{px_p:.5f} {py_p:.5f} 0.004" size="0.038 0.050 0.052" material="mat_white_robot" mass="0" contype="0" conaffinity="0"/>
          <geom name="vis_palm_bot"  type="box" group="1" pos="{px_p:.5f} {py_p:.5f} 0.050" size="0.025 0.036 0.007" rgba="0.16 0.17 0.19 1" mass="0" contype="0" conaffinity="0"/>
          <geom name="vis_dot1" type="sphere" group="1" pos="{px_p-0.035:.5f} {py_p-0.025:.5f} -0.010" size="0.0025" rgba="0.18 0.19 0.21 1" mass="0" contype="0" conaffinity="0"/>
          <geom name="vis_dot2" type="sphere" group="1" pos="{px_p-0.035:.5f} {py_p+0.025:.5f} -0.010" size="0.0025" rgba="0.18 0.19 0.21 1" mass="0" contype="0" conaffinity="0"/>
          <geom name="vis_dot3" type="sphere" group="1" pos="{px_p-0.033:.5f} {py_p-0.025:.5f} 0.024"  size="0.0025" rgba="0.18 0.19 0.21 1" mass="0" contype="0" conaffinity="0"/>
          <geom name="vis_dot4" type="sphere" group="1" pos="{px_p-0.033:.5f} {py_p+0.025:.5f} 0.024"  size="0.0025" rgba="0.18 0.19 0.21 1" mass="0" contype="0" conaffinity="0"/>
          <!-- Metallic silver wrist cylinder + dark collar -->
          <geom name="vis_wrist_ring" type="cylinder" group="1" pos="{px_p:.5f} {py_p:.5f} -0.050" size="0.039 0.004" rgba="0.22 0.23 0.25 1" mass="0" contype="0" conaffinity="0"/>
          <geom name="vis_wrist_cyl"  type="cylinder" group="1" pos="{px_p:.5f} {py_p:.5f} -0.095" size="0.038 0.044" material="mat_silver_w" mass="0" contype="0" conaffinity="0"/>
          <!-- Curved white Franka-style arm link sweeping up and to the left (-y_ee = -X_world) -->
          <geom name="vis_arm_upper"  type="capsule" group="1" fromto="{px_p:.5f} {py_p:.5f} -0.140 {px_p-0.01:.5f} {py_p-0.11:.5f} -0.205" size="0.042" material="mat_white_robot" mass="0" contype="0" conaffinity="0"/>
          <geom name="vis_arm_elbow"  type="capsule" group="1" fromto="{px_p-0.01:.5f} {py_p-0.11:.5f} -0.205 {px_p+0.04:.5f} {py_p-0.24:.5f} -0.175" size="0.040" material="mat_white_robot" mass="0" contype="0" conaffinity="0"/>

          <!-- Left finger (-y_ee) -->
          <body name="finger_L" pos="{p['ee_x']:.5f} {p['ee_y']:.5f} 0">
            <joint name="fL_y" type="slide" axis="0 -1 0" damping="1.5"/>
            <joint name="fL_z" type="slide" axis="0 0 1" damping="1.5"/>
            {finger_geoms(-1, 'fL')}
          </body>

          <!-- Right finger (+y_ee) -->
          <body name="finger_R" pos="{p['ee_x']:.5f} {p['ee_y']:.5f} 0">
            <joint name="fR_y" type="slide" axis="0 1 0" damping="1.5"/>
            <joint name="fR_z" type="slide" axis="0 0 1" damping="1.5"/>
            {finger_geoms(+1, 'fR')}
          </body>
        </body>
      </worldbody>

      <actuator>
        <position name="a_px"  joint="px"   kp="12000" kv="250"/>
        <position name="a_py"  joint="py"   kp="12000" kv="250"/>
        <position name="a_pz"  joint="pz"   kp="12000" kv="250"/>
        <position name="a_rx"  joint="rx"   kp="500"   kv="20"/>
        <position name="a_ry"  joint="ry"   kp="500"   kv="20"/>
        <position name="a_rz"  joint="rz"   kp="500"   kv="20"/>
        <position name="a_fLy" joint="fL_y" kp="{p['grip_kp']}" kv="{p['grip_kv']}" forcerange="{-p['grip_fmax']} {p['grip_fmax']}"/>
        <position name="a_fLz" joint="fL_z" kp="10000" kv="150"/>
        <position name="a_fRy" joint="fR_y" kp="{p['grip_kp']}" kv="{p['grip_kv']}" forcerange="{-p['grip_fmax']} {p['grip_fmax']}"/>
        <position name="a_fRz" joint="fR_z" kp="10000" kv="150"/>
      </actuator>
    </mujoco>
    '''
    return xml


def surface_z(x, y, p):
    """Resting support surface height z(x, y) in meters."""
    if p["stove_x"][0] <= x <= p["stove_x"][1] and p["stove_y"][0] <= y <= p["stove_y"][1]:
        return p["z_stove"]
    if p["sink_x"][0] <= x <= p["sink_x"][1] and p["sink_y"][0] <= y <= p["sink_y"][1]:
        return p["z_sink"]
    return p["z_counter"]


def finger_targets(grip_val, p):
    """Map recorded gripper opening in [0, 4] to 4-bar parallel-jaw (half_gap, z_ee)."""
    g = float(np.clip(grip_val, 0.0, 4.5))
    hg = 0.5 * (g / 4.0) * p["W_max"] + p["gap_bias"]
    L = p["L_bar"]
    th0 = np.radians(p["th0_deg"])
    s_th = np.clip(np.sin(th0) + max(0.0, hg) / L, -0.98, 0.98)
    dz_retract = L * (np.cos(th0) - np.sqrt(1.0 - s_th * s_th))
    return hg, p["z_closed"] - dz_retract


def state_orientations_to_eulers(ori_arr):
    """Convert recorded (N, 3) orientations (extrinsic xyz deg/100) to unwrapped MuJoCo XYZ Eulers."""
    rots = [Rotation.from_euler("xyz", row * 100.0, degrees=True) for row in ori_arr]
    eulers = np.array([r.as_euler("XYZ", degrees=False) for r in rots], dtype=np.float64)
    for j in range(3):
        eulers[:, j] = np.unwrap(eulers[:, j])
    return rots, eulers


def make_renderer(model):
    """Create MuJoCo offscreen renderer with automatic EGL -> OSMesa fallback."""
    try:
        return mujoco.Renderer(model, height=IMG_H, width=IMG_W)
    except Exception:
        os.environ["MUJOCO_GL"] = "osmesa"
        return mujoco.Renderer(model, height=IMG_H, width=IMG_W)


def fit_initial_pose(model, data, renderer, seg_opt, pot_gids, mask0, p):
    """Fit initial pot (x, y, z, yaw) resting on the supporting surface to match frame-0 mask."""
    ys, xs = np.where(mask0)
    if len(xs) == 0:
        return 0.20, 0.30, p["z_stove"] + p["pot_h"] / 2.0, 0.0

    uc, vc = float(xs.mean()), float(ys.mean())
    d_w = CAM_R_CV.T @ np.array([(uc - CAM_CX) / CAM_F, (vc - CAM_CY) / CAM_F, 1.0])
    pot_h = p["pot_h"]

    # Coarse multi-surface, multi-yaw search
    best_loss = 1e9
    best_q = None
    z_candidates = [p["z_stove"], p["z_counter"]]
    if uc > 120.0:
        z_candidates.append(p["z_sink"])

    for z_try in z_candidates:
        s = (z_try + pot_h / 2.0 - CAM_POS_M[2]) / d_w[2]
        p0 = CAM_POS_M + s * d_w
        zb = surface_z(p0[0], p0[1], p)
        for yaw0 in np.linspace(0.0, np.pi, 12, endpoint=False):
            data.qpos[0:3] = [p0[0], p0[1], zb + pot_h / 2.0]
            data.qpos[3:7] = [np.cos(yaw0 / 2.0), 0.0, 0.0, np.sin(yaw0 / 2.0)]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera="cam", scene_option=seg_opt)
            pred = np.isin(renderer.render()[:, :, 0], pot_gids)
            inter = int((pred & mask0).sum())
            union = int((pred | mask0).sum())
            loss = 1.0 - inter / max(1, union)
            if loss < best_loss:
                best_loss = loss
                best_q = [p0[0], p0[1], yaw0]

    def loss_fn(q):
        x, y, yaw = q
        zb = surface_z(x, y, p)
        data.qpos[0:3] = [x, y, zb + pot_h / 2.0]
        data.qpos[3:7] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera="cam", scene_option=seg_opt)
        pred = np.isin(renderer.render()[:, :, 0], pot_gids)
        inter = int((pred & mask0).sum())
        union = int((pred | mask0).sum())
        return 1.0 - inter / max(1, union)

    res = minimize(loss_fn, best_q, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 180})
    x0, y0, yaw0 = res.x
    zb0 = surface_z(x0, y0, p)
    return float(x0), float(y0), float(zb0 + pot_h / 2.0), float(yaw0)


def write_mp4(path, rgb_frames, fps=5):
    """Encode list/array of (H, W, 3) uint8 RGB frames to H.264 MP4."""
    writer = imageio_ffmpeg.write_frames(
        path,
        (IMG_W, IMG_H),
        fps=fps,
        codec="libx264",
        pix_fmt_out="yuv420p",
        macro_block_size=1,
    )
    writer.send(None)
    for frame in rgb_frames:
        writer.send(np.ascontiguousarray(frame, dtype=np.uint8))
    writer.close()


def simulate(in_dir, out_dir, do_render=False):
    os.makedirs(out_dir, exist_ok=True)
    rob = np.load(os.path.join(in_dir, "robot.npz"))
    t_arr = np.asarray(rob["t"], dtype=np.float64)
    state = np.asarray(rob["state"], dtype=np.float64)
    n_frames = len(t_arr)

    mask0_img = cv2.imread(os.path.join(in_dir, "mask_pot.png"), cv2.IMREAD_GRAYSCALE)
    if mask0_img is None:
        raise FileNotFoundError(f"Could not read mask_pot.png in {in_dir}")
    mask0 = mask0_img > 127

    p = PARAMS
    xml = make_scene_xml(p)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    seg_renderer = make_renderer(model)
    seg_renderer.enable_segmentation_rendering()
    seg_opt = mujoco.MjvOption()
    seg_opt.geomgroup[1] = 0  # hide decorative visual-only geoms during segmentation & pose fitting
    rgb_renderer = make_renderer(model) if do_render else None

    pot_gids = [
        i
        for i in range(model.ngeom)
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("pot_")
    ]

    rots, eulers = state_orientations_to_eulers(state[:, 3:6])

    def set_robot_state(pos_m, eu, grip_val, set_qpos=False):
        hg, fz = finger_targets(grip_val, p)
        ctrl = np.array([pos_m[0], pos_m[1], pos_m[2], eu[0], eu[1], eu[2], hg, fz, hg, fz], dtype=np.float64)
        data.ctrl[:] = ctrl
        if set_qpos:
            data.qpos[7:17] = ctrl
            data.qvel[:] = 0.0

    # Place robot at frame 0 and fit initial pot pose to frame-0 silhouette
    set_robot_state(state[0, :3] * UNIT_SCALE, eulers[0], state[0, 6], set_qpos=True)
    x0, y0, z0, yaw0 = fit_initial_pose(model, data, seg_renderer, seg_opt, pot_gids, mask0, p)

    # Initialize simulation state
    data.qpos[0:3] = [x0, y0, z0]
    data.qpos[3:7] = [np.cos(yaw0 / 2.0), 0.0, 0.0, np.sin(yaw0 / 2.0)]
    set_robot_state(state[0, :3] * UNIT_SCALE, eulers[0], state[0, 6], set_qpos=True)
    mujoco.mj_forward(model, data)

    masks = np.zeros((n_frames, IMG_H, IMG_W), dtype=bool)
    cam_frames = [] if do_render else None
    novel_frames = [] if do_render else None

    def capture(frame_idx):
        seg_renderer.update_scene(data, camera="cam", scene_option=seg_opt)
        masks[frame_idx] = np.isin(seg_renderer.render()[:, :, 0], pot_gids)
        if do_render:
            rgb_renderer.update_scene(data, camera="cam")
            cam_frames.append(rgb_renderer.render().copy())
            rgb_renderer.update_scene(data, camera="novel")
            novel_frames.append(rgb_renderer.render().copy())

    capture(0)

    dt_sim = float(model.opt.timestep)
    for k in range(n_frames - 1):
        dt_frame = max(dt_sim, float(t_arr[k + 1] - t_arr[k]))
        n_sub = max(1, int(round(dt_frame / dt_sim)))
        pA = state[k, :3] * UNIT_SCALE
        pB = state[k + 1, :3] * UNIT_SCALE
        eA = eulers[k]
        eB = eulers[k + 1]
        gA = state[k, 6]
        gB = state[k + 1, 6]

        # Check if orientation changes meaningfully; use SLERP for large rotations
        rot_diff = (rots[k].inv() * rots[k + 1]).magnitude()
        use_slerp = rot_diff > 0.05
        slerp_obj = Slerp([0.0, 1.0], Rotation.concatenate([rots[k], rots[k + 1]])) if use_slerp else None
        prev_eu = eA.copy()

        for s_idx in range(1, n_sub + 1):
            alpha = s_idx / n_sub
            pos_m = (1.0 - alpha) * pA + alpha * pB
            if use_slerp:
                eu_raw = slerp_obj(alpha).as_euler("XYZ", degrees=False)
                eu = prev_eu + ((eu_raw - prev_eu + np.pi) % (2.0 * np.pi) - np.pi)
                prev_eu = eu
            else:
                eu = (1.0 - alpha) * eA + alpha * eB
            g_val = (1.0 - alpha) * gA + alpha * gB
            set_robot_state(pos_m, eu, g_val, set_qpos=False)
            mujoco.mj_step(model, data)

        capture(k + 1)

    seg_renderer.close()
    if rgb_renderer is not None:
        rgb_renderer.close()

    np.savez_compressed(os.path.join(out_dir, "masks.npz"), pot=masks)
    if do_render:
        write_mp4(os.path.join(out_dir, "camera.mp4"), cam_frames, fps=5)
        write_mp4(os.path.join(out_dir, "novel.mp4"), novel_frames, fps=5)


def main():
    parser = argparse.ArgumentParser(description="Physics simulator for the toy kitchen robot scene.")
    parser.add_argument("in_dir", help="Input directory containing first.png, mask_pot.png, robot.npz")
    parser.add_argument("out_dir", help="Output directory for masks.npz (and camera.mp4, novel.mp4 with --render)")
    parser.add_argument("--render", action="store_true", help="Also render camera.mp4 and novel.mp4 at 5 fps")
    args = parser.parse_args()
    simulate(args.in_dir, args.out_dir, do_render=args.render)


if __name__ == "__main__":
    main()
