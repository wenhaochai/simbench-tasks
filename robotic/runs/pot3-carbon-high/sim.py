"""3D rigid-body physics simulator of the toy-kitchen pot-picking scene (MuJoCo)."""
import argparse
import os
import numpy as np
import cv2
import mujoco
from scipy.interpolate import interp1d
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R, Slerp


# Camera intrinsics & extrinsics calibrated from 6 wrist-housing keypoints across dev trajectories.
# World frame = robot TCP base frame in SI meters (1 robot.npz position unit = 0.10 m).
RM_CW = np.array([
    [ 0.92878904,  0.37055881, -0.00609046],
    [ 0.13527495, -0.35426884, -0.92530767],
    [-0.34503857,  0.85859173, -0.37916834],
], dtype=np.float64)
C_WORLD = np.array([0.669490163, -0.824051951, 0.483246907], dtype=np.float64)
T_CW = -RM_CW @ C_WORLD
F_PX = 374.0554
CX_PX = 82.553
CY_PX = 112.210


def _make_stove_texture():
    """Procedural 256x256 RGB texture for the two-burner induction stove insert."""
    h, w = 256, 256
    img = np.full((h, w, 3), (34, 38, 40), dtype=np.uint8)
    b = 5
    border = (135, 138, 140)
    img[:b, :] = border
    img[-b:, :] = border
    img[:, :b] = border
    img[:, -b:] = border
    yy, xx = np.mgrid[0:h, 0:w]
    burners = [
        (112, 178, 62, 42, 16),  # Front burner
        (132,  76, 52, 34, 13),  # Rear burner
    ]
    for cx_t, cy_t, r_white, r_red_out, r_red_in in burners:
        dist = np.sqrt((xx - cx_t) ** 2 + (yy - cy_t) ** 2)
        img[np.abs(dist - r_white) < 2.2] = (185, 190, 192)
        red_mask = (dist >= r_red_in) & (dist <= r_red_out)
        mid = 0.5 * (r_red_in + r_red_out)
        half = 0.5 * (r_red_out - r_red_in) + 2.0
        alpha = np.clip(1.0 - np.abs(dist - mid) / half, 0.0, 1.0)
        for ci, val in enumerate((178, 42, 45)):
            blended = (img[:, :, ci] * (1.0 - 0.85 * alpha) + val * 0.85 * alpha).astype(np.uint8)
            img[:, :, ci] = np.where(red_mask, blended, img[:, :, ci])
        img[np.abs(dist - (r_red_out + 4.0)) < 1.5] = (140, 65, 65)
    for dx, dy in ((212, 146), (212, 164)):
        img[(xx - dx) ** 2 + (yy - dy) ** 2 <= 20] = (205, 48, 48)
    return img


STOVE_TEX = _make_stove_texture()


def world_to_uv(pts):
    pts = np.atleast_2d(pts)
    xc = (RM_CW @ pts.T).T + T_CW
    return np.column_stack([F_PX * xc[:, 0] / xc[:, 2] + CX_PX, F_PX * xc[:, 1] / xc[:, 2] + CY_PX])


def surface_z(x, y):
    """Resting surface elevation z(x, y) in meters on stove, countertop, or sink basin."""
    zc = 0.0998 - 0.018 * (x - 0.35)
    if 0.05 < x < 0.30 and 0.10 < y < 0.42:
        return zc + 0.0035
    if 0.435 < x < 0.615 and 0.165 < y < 0.345:
        return zc - 0.0680
    return zc


def build_mjcf(pot_pos=(0.15, 0.26, 0.107), pot_yaw=0.0, robot_collide=True):
    xyaxes = " ".join(f"{v:.7f}" for v in np.concatenate([RM_CW[0], -RM_CW[1]]))
    cpos = " ".join(f"{v:.7f}" for v in C_WORLD)
    ppx = 111.5 - CX_PX
    ppy = 111.5 - CY_PX
    stove_mu = 0.068
    tcp_dy = 0.0010
    rc_attr = "" if robot_collide else 'contype="0" conaffinity="0"'

    n_seg = 32
    r_mid = 0.0586
    wall_half = 0.0018
    seg_half_w = np.pi * r_mid / n_seg * 1.03
    pot_geoms = [
        f'<geom name="pot_btm" type="cylinder" pos="0 0 0.0020" size="0.0560 0.0020" '
        f'mass="0.014" friction="{stove_mu:.4f} 0.001 0.0001" rgba="0.43 0.58 0.62 1"/>',
        '<geom name="pot_btm_in" type="cylinder" pos="0 0 0.0042" size="0.0550 0.0004" '
        'mass="0" contype="0" conaffinity="0" rgba="0.37 0.51 0.55 1"/>',
    ]
    for i in range(n_seg):
        ang = 2.0 * np.pi * i / n_seg
        ca, sa = np.cos(ang), np.sin(ang)
        deg = np.rad2deg(ang)
        px, py = r_mid * ca, r_mid * sa
        pot_geoms.append(
            f'<geom name="pw_{i}" type="box" pos="{px:.5f} {py:.5f} 0.0290" euler="0 0 {deg:.2f}" '
            f'size="{wall_half:.5f} {seg_half_w:.5f} 0.0250" mass="0.0007" '
            f'friction="0.25 0.003 0.0002" rgba="0.47 0.62 0.66 1"/>'
        )
        cx_b, cy_b = 0.0598 * ca, 0.0598 * sa
        pot_geoms.append(
            f'<geom name="pc_{i}" type="box" pos="{cx_b:.5f} {cy_b:.5f} 0.0425" euler="0 0 {deg:.2f}" '
            f'size="0.0017 {seg_half_w * 1.02:.5f} 0.0064" mass="0.0002" '
            f'friction="0.25 0.003 0.0002" rgba="0.84 0.73 0.62 1"/>'
        )
        rx, ry = 0.0588 * ca, 0.0588 * sa
        pot_geoms.append(
            f'<geom name="pr_{i}" type="capsule" pos="{rx:.5f} {ry:.5f} 0.0543" euler="90 0 {deg:.2f}" '
            f'size="0.0022 {seg_half_w:.5f}" mass="0.0001" '
            f'solref="0.0025 0.60" friction="0.06 0.001 0.0001" priority="1" rgba="0.47 0.62 0.66 1"/>'
        )
    for sgn, nm in ((1.0, "h_pos"), (-1.0, "h_neg")):
        pot_geoms.append(
            f'<geom name="{nm}" type="box" pos="{sgn * 0.0668:.5f} 0 0.0430" '
            f'size="0.0072 0.0105 0.0052" mass="0.0012" friction="0.12 0.002 0.0001" rgba="0.85 0.75 0.63 1"/>'
        )

    screw_geoms = []
    screw_coords = [
        (-0.033, -0.111), (0.033, -0.111),
        (-0.038, -0.097), (0.038, -0.097),
        (-0.038, -0.072), (0.038, -0.072),
    ]
    for si, (sy, sz) in enumerate(screw_coords):
        screw_geoms.append(
            f'<geom name="scr_{si}" type="sphere" pos="-0.0285 {sy + tcp_dy:.4f} {sz:.4f}" '
            f'size="0.0021" mass="0" contype="0" conaffinity="0" rgba="0.18 0.19 0.20 1"/>'
        )

    pot_xml = "\n        ".join(pot_geoms)
    screw_xml = "\n      ".join(screw_geoms)
    pot_yaw_deg = np.rad2deg(pot_yaw)

    return f"""
<mujoco model="kitchen_pot_sim">
  <compiler angle="degree" eulerseq="xyz"/>
  <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <statistic extent="1.5"/>
  <visual>
    <global offwidth="224" offheight="224"/>
    <map znear="0.01" zfar="10.0" shadowclip="1.4"/>
    <quality shadowsize="2048"/>
    <headlight ambient="0.32 0.32 0.33" diffuse="0.25 0.25 0.25" specular="0.05 0.05 0.05"/>
  </visual>

  <asset>
    <texture name="stove_tex" type="2d" width="256" height="256" builtin="flat" rgb1="0.14 0.16 0.17"/>
    <material name="stove_mat" texture="stove_tex" texuniform="false" specular="0.35" shininess="0.5"/>
    <material name="wood_mat" rgba="0.93 0.80 0.67 1" specular="0.15" shininess="0.2"/>
    <material name="sink_mat" rgba="0.45 0.47 0.48 1" specular="0.55" shininess="0.45"/>
    <material name="white_cab" rgba="0.95 0.96 0.97 1" specular="0.12" shininess="0.2"/>
    <material name="grip_white" rgba="0.92 0.94 0.97 1" specular="0.25" shininess="0.35"/>
    <material name="wrist_silver" rgba="0.70 0.68 0.66 1" specular="0.65" shininess="0.6"/>
  </asset>

  <default>
    <geom solref="0.004 1.0" solimp="0.92 0.98 0.001"/>
  </default>

  <worldbody>
    <light pos="0.35 -0.85 1.65" dir="0.02 0.52 -0.85" diffuse="0.72 0.71 0.69" specular="0.25 0.25 0.25" castshadow="true"/>
    <light pos="0.75 -0.55 0.85" dir="-0.3 0.5 -0.6" diffuse="0.24 0.25 0.27" castshadow="false"/>

    <camera name="recorded" pos="{cpos}" xyaxes="{xyaxes}"
            sensorsize="224 224" resolution="224 224"
            focalpixel="{F_PX:.5f} {F_PX:.5f}" principalpixel="{ppx:.5f} {ppy:.5f}"/>
    <camera name="novel" pos="-0.24 -0.46 0.60" xyaxes="0.66 -0.75 0 0.42 0.37 0.83" fovy="44"/>

    <body name="kitchen" pos="0.35 0.265 0.0998" euler="0 1.03 0">
      <geom name="cnt_left"  type="box" pos="-0.129 0.001 -0.010" size="0.201 0.194 0.010" friction="0.32 0.005 0.0005" material="wood_mat"/>
      <geom name="cnt_right" type="box" pos="0.312  0.001 -0.010" size="0.033 0.194 0.010" friction="0.32 0.005 0.0005" material="wood_mat"/>
      <geom name="cnt_front" type="box" pos="0.1755 -0.1535 -0.010" size="0.1035 0.0395 0.010" friction="0.32 0.005 0.0005" material="wood_mat"/>
      <geom name="cnt_back"  type="box" pos="0.1755  0.1465 -0.010" size="0.1035 0.0485 0.010" friction="0.32 0.005 0.0005" material="wood_mat"/>

      <geom name="stove_glass" type="box" pos="-0.1775 -0.0035 0.0017" size="0.1055 0.1435 0.0017"
            friction="{stove_mu:.4f} 0.001 0.0001" priority="1" material="stove_mat"/>

      <geom name="sink_btm"     type="box" pos="0.1755 -0.008 -0.0712" size="0.108 0.110 0.003" friction="0.30 0.005 0.0005" material="sink_mat"/>
      <geom name="sink_w_front" type="box" pos="0.1755 -0.113 -0.035" euler="-6 0 0" size="0.106 0.003 0.037" friction="0.18 0.002 0.0001" material="sink_mat"/>
      <geom name="sink_w_back"  type="box" pos="0.1755  0.098 -0.035" euler="6 0 0"  size="0.106 0.003 0.037" friction="0.18 0.002 0.0001" material="sink_mat"/>
      <geom name="sink_w_left"  type="box" pos="0.071  -0.008 -0.035" euler="0 6 0"  size="0.003 0.107 0.037" friction="0.18 0.002 0.0001" material="sink_mat"/>
      <geom name="sink_w_right" type="box" pos="0.280  -0.008 -0.035" euler="0 -6 0" size="0.003 0.107 0.037" friction="0.18 0.002 0.0001" material="sink_mat"/>
      <geom name="sink_lip_f" type="box" pos="0.1755 -0.114 0.0008" size="0.111 0.0045 0.0008" material="sink_mat"/>
      <geom name="sink_lip_b" type="box" pos="0.1755  0.098 0.0008" size="0.111 0.0045 0.0008" material="sink_mat"/>
      <geom name="sink_lip_l" type="box" pos="0.068  -0.008 0.0008" size="0.0045 0.108 0.0008" material="sink_mat"/>
      <geom name="sink_lip_r" type="box" pos="0.282  -0.008 0.0008" size="0.0045 0.108 0.0008" material="sink_mat"/>

      <geom name="faucet_base"  type="cylinder" pos="0.215 0.128 0.045" size="0.017 0.045" material="sink_mat"/>
      <geom name="faucet_lever" type="cylinder" pos="0.238 0.128 0.052" euler="0 90 0" size="0.008 0.014" contype="0" conaffinity="0" material="sink_mat"/>
      <geom name="faucet_pin"   type="capsule" fromto="0.248 0.128 0.052 0.248 0.128 0.075" size="0.003" contype="0" conaffinity="0" material="sink_mat"/>
      <geom name="faucet_neck"  type="capsule" fromto="0.215 0.128 0.090 0.215 0.112 0.168" size="0.0095" material="sink_mat"/>
      <geom name="faucet_spout" type="capsule" fromto="0.215 0.112 0.168 0.215 0.076 0.130" size="0.0085" material="sink_mat"/>

      <geom name="left_post" type="box" pos="-0.320 0.115 0.18" size="0.012 0.075 0.18" rgba="0.76 0.65 0.54 1"/>
      <geom name="back_wall" type="box" pos="0.10 0.200 0.18" size="1.45 0.005 0.68" rgba="0.17 0.20 0.21 1"/>
      <geom name="side_wall_vis" type="box" pos="1.35 -0.40 0.18" size="0.005 0.80 0.68" contype="0" conaffinity="0" rgba="0.16 0.19 0.20 1"/>

      <geom name="frame_l"   type="box" pos="-0.318 0.00 -0.22" size="0.012 0.182 0.20" contype="0" conaffinity="0" rgba="0.80 0.69 0.57 1"/>
      <geom name="frame_r"   type="box" pos=" 0.332 0.00 -0.22" size="0.012 0.182 0.20" contype="0" conaffinity="0" rgba="0.80 0.69 0.57 1"/>
      <geom name="frame_btm" type="box" pos="0.007 -0.170 -0.395" size="0.315 0.012 0.012" contype="0" conaffinity="0" rgba="0.80 0.69 0.57 1"/>
      <geom name="cab_rail"  type="box" pos="0.007 -0.172 -0.042" size="0.313 0.012 0.022" contype="0" conaffinity="0" material="white_cab"/>
      <geom name="door_r"    type="box" pos="0.138 -0.174 -0.225" size="0.181 0.010 0.156" contype="0" conaffinity="0" material="white_cab"/>
      <geom name="hdl_r_bar" type="capsule" fromto="0.065 -0.192 -0.118 0.210 -0.192 -0.118" size="0.007" contype="0" conaffinity="0" material="sink_mat"/>
      <geom name="hdl_r_l"   type="cylinder" pos="0.065 -0.184 -0.118" euler="90 0 0" size="0.010 0.008" contype="0" conaffinity="0" material="sink_mat"/>
      <geom name="hdl_r_r"   type="cylinder" pos="0.210 -0.184 -0.118" euler="90 0 0" size="0.010 0.008" contype="0" conaffinity="0" material="sink_mat"/>

      <geom name="door_l_top" type="box" pos="-0.177 -0.174 -0.098" size="0.128 0.010 0.030" contype="0" conaffinity="0" material="white_cab"/>
      <geom name="door_l_btm" type="box" pos="-0.177 -0.174 -0.352" size="0.128 0.010 0.030" contype="0" conaffinity="0" material="white_cab"/>
      <geom name="door_l_lft" type="box" pos="-0.278 -0.174 -0.225" size="0.027 0.010 0.098" contype="0" conaffinity="0" material="white_cab"/>
      <geom name="door_l_rgt" type="box" pos="-0.076 -0.174 -0.225" size="0.027 0.010 0.098" contype="0" conaffinity="0" material="white_cab"/>
      <geom name="hdl_l_bar" type="capsule" fromto="-0.235 -0.192 -0.098 -0.118 -0.192 -0.098" size="0.0065" contype="0" conaffinity="0" material="sink_mat"/>
      <geom name="hdl_l_l"   type="cylinder" pos="-0.235 -0.184 -0.098" euler="90 0 0" size="0.009 0.008" contype="0" conaffinity="0" material="sink_mat"/>
      <geom name="hdl_l_r"   type="cylinder" pos="-0.118 -0.184 -0.098" euler="90 0 0" size="0.009 0.008" contype="0" conaffinity="0" material="sink_mat"/>
      <geom name="cubby_back"  type="box" pos="-0.177 -0.02 -0.225" size="0.13 0.01 0.15" contype="0" conaffinity="0" rgba="0.42 0.36 0.31 1"/>
      <geom name="cubby_side"  type="box" pos="-0.050 -0.10 -0.225" size="0.008 0.08 0.15" contype="0" conaffinity="0" rgba="0.65 0.58 0.52 1"/>
      <geom name="cubby_shelf" type="box" pos="-0.177 -0.10 -0.230" size="0.125 0.075 0.006" contype="0" conaffinity="0" rgba="0.88 0.84 0.80 1"/>

      <geom name="floor_vis" type="box" pos="0.0 0.0 -0.46" size="1.45 1.20 0.02" contype="0" conaffinity="0" rgba="0.45 0.42 0.38 1"/>
      <geom name="rob_table" type="box" pos="-0.46 -0.12 -0.11" size="0.12 0.18 0.012" contype="0" conaffinity="0" rgba="0.18 0.19 0.20 1"/>
      <geom name="rob_table_front" type="box" pos="-0.46 -0.12 -0.27" size="0.11 0.17 0.15" contype="0" conaffinity="0" rgba="0.82 0.82 0.82 1"/>
    </body>

    <body name="pot" pos="{pot_pos[0]:.5f} {pot_pos[1]:.5f} {pot_pos[2]:.5f}" euler="0 0 {pot_yaw_deg:.3f}">
      <freejoint name="pot_free"/>
      {pot_xml}
    </body>

    <!-- Visual-only connected robot arm links above wrist -->
    <body name="vis_link_elbow" mocap="true" pos="0 0 1.5">
      <geom name="vis_j4_cap" type="capsule" pos="0 0 0" size="0.040 0.058" contype="0" conaffinity="0" material="grip_white"/>
    </body>
    <body name="vis_link_upper" mocap="true" pos="0 0 1.5">
      <geom name="vis_j3_cap" type="capsule" pos="0 0 0" size="0.045 0.125" contype="0" conaffinity="0" material="grip_white"/>
    </body>

    <body name="robot_tcp" pos="0.09 0.20 0.20" gravcomp="1">
      <joint name="jx"  type="slide" axis="1 0 0" armature="0.5" damping="0"/>
      <joint name="jy"  type="slide" axis="0 1 0" armature="0.5" damping="0"/>
      <joint name="jz"  type="slide" axis="0 0 1" armature="0.5" damping="0"/>
      <joint name="jrx" type="hinge" axis="1 0 0" armature="0.05" damping="0"/>
      <joint name="jry" type="hinge" axis="0 1 0" armature="0.05" damping="0"/>
      <joint name="jrz" type="hinge" axis="0 0 1" armature="0.05" damping="0"/>

      <geom name="grip_shell" type="box" pos="0 {tcp_dy:.5f} -0.115" size="0.028 0.042 0.055" mass="0.4" {rc_attr} material="grip_white"/>
      <geom name="grip_round_l" type="capsule" fromto="0 {-0.033 + tcp_dy:.5f} -0.068 0 {-0.033 + tcp_dy:.5f} -0.155" size="0.011" mass="0" contype="0" conaffinity="0" material="grip_white"/>
      <geom name="grip_round_r" type="capsule" fromto="0 { 0.033 + tcp_dy:.5f} -0.068 0 { 0.033 + tcp_dy:.5f} -0.155" size="0.011" mass="0" contype="0" conaffinity="0" material="grip_white"/>
      <geom name="grip_top_cap" type="capsule" fromto="0 {-0.026 + tcp_dy:.5f} -0.158 0 { 0.026 + tcp_dy:.5f} -0.158" size="0.018" mass="0" contype="0" conaffinity="0" material="grip_white"/>
      <geom name="grip_dark_btm" type="box" pos="0 {tcp_dy:.5f} -0.062" size="0.018 0.032 0.006" mass="0" contype="0" conaffinity="0" rgba="0.16 0.17 0.18 1"/>
      {screw_xml}

      <geom name="wrist_cyl"  type="cylinder" pos="0 {tcp_dy:.5f} -0.195" size="0.038 0.032" mass="0.3" contype="0" conaffinity="0" material="wrist_silver"/>
      <geom name="wrist_cuff" type="cylinder" pos="0 {tcp_dy:.5f} -0.255" size="0.039 0.030" mass="0" contype="0" conaffinity="0" material="grip_white"/>

      <body name="left_finger" pos="0 {tcp_dy:.5f} 0" gravcomp="1">
        <joint name="jl" type="slide" axis="0 -1 0" range="-0.002 0.045" armature="0.02" damping="10"/>
        <geom name="lf_bar" type="box" pos="0 -0.0046 -0.031" size="0.0080 0.0032 0.024" mass="0.025"
              {rc_attr} friction="0.15 0.002 0.0001" rgba="0.15 0.16 0.17 1"/>
        <geom name="lf_tip" type="capsule" fromto="-0.0060 -0.0026 -0.0010 0.0060 -0.0026 -0.0010" size="0.0021" mass="0.005"
              {rc_attr} solref="0.0025 0.65" friction="0.06 0.001 0.0001" priority="1" rgba="0.15 0.16 0.17 1"/>
        <geom name="lf_pad" type="box" pos="0 -0.0008 -0.022" size="0.0080 0.0008 0.016" mass="0.005"
              {rc_attr} condim="4" friction="1.60 0.02 0.002" priority="2" solref="0.003 1.0" rgba="0.12 0.12 0.13 1"/>
      </body>

      <body name="right_finger" pos="0 {tcp_dy:.5f} 0" gravcomp="1">
        <joint name="jr" type="slide" axis="0 1 0" range="-0.002 0.045" armature="0.02" damping="10"/>
        <geom name="rf_bar" type="box" pos="0 0.0046 -0.031" size="0.0080 0.0032 0.024" mass="0.025"
              {rc_attr} friction="0.15 0.002 0.0001" rgba="0.15 0.16 0.17 1"/>
        <geom name="rf_tip" type="capsule" fromto="-0.0060 0.0026 -0.0010 0.0060 0.0026 -0.0010" size="0.0021" mass="0.005"
              {rc_attr} solref="0.0025 0.65" friction="0.06 0.001 0.0001" priority="1" rgba="0.15 0.16 0.17 1"/>
        <geom name="rf_pad" type="box" pos="0 0.0008 -0.022" size="0.0080 0.0008 0.016" mass="0.005"
              {rc_attr} condim="4" friction="1.60 0.02 0.002" priority="2" solref="0.003 1.0" rgba="0.12 0.12 0.13 1"/>
      </body>
    </body>
  </worldbody>

  <actuator>
    <position name="ax"  joint="jx"  kp="8000"/>
    <position name="ay"  joint="jy"  kp="8000"/>
    <position name="az"  joint="jz"  kp="8000"/>
    <velocity name="vx"  joint="jx"  kv="180"/>
    <velocity name="vy"  joint="jy"  kv="180"/>
    <velocity name="vz"  joint="jz"  kv="180"/>
    <position name="arx" joint="jrx" kp="500"/>
    <position name="ary" joint="jry" kp="500"/>
    <position name="arz" joint="jrz" kp="500"/>
    <velocity name="vrx" joint="jrx" kv="20"/>
    <velocity name="vry" joint="jry" kv="20"/>
    <velocity name="vrz" joint="jrz" kv="20"/>
    <position name="al"  joint="jl"  kp="3500" kv="25" forcerange="-16 16"/>
    <position name="ar"  joint="jr"  kp="3500" kv="25" forcerange="-16 16"/>
  </actuator>
</mujoco>
"""


def _align_quat_z(vec):
    norm = np.linalg.norm(vec)
    if norm < 1e-8:
        return [1.0, 0.0, 0.0, 0.0]
    u = vec / norm
    z_ax = np.array([0.0, 0.0, 1.0])
    cr = np.cross(z_ax, u)
    s = np.linalg.norm(cr)
    c = float(np.dot(z_ax, u))
    if s < 1e-6:
        return [1.0, 0.0, 0.0, 0.0] if c > 0 else [0.0, 1.0, 0.0, 0.0]
    q = R.from_rotvec(cr / s * np.arctan2(s, c)).as_quat()
    return [q[3], q[0], q[1], q[2]]


def update_visual_arm(d, tcp_bid):
    """Connect visual forearm & upper-arm capsules cleanly from wrist cuff toward robot shoulder."""
    p_tcp = d.xpos[tcp_bid]
    r_tcp = d.xmat[tcp_bid].reshape(3, 3)
    p_wrist_top = p_tcp + r_tcp @ np.array([0.0, 0.0, -0.275])
    p_elbow = p_wrist_top + np.array([-0.10, -0.06, 0.035])
    p_shoulder = np.array([-0.06, 0.06, 0.54])

    d.mocap_pos[0] = 0.5 * (p_wrist_top + p_elbow)
    d.mocap_quat[0] = _align_quat_z(p_elbow - p_wrist_top)

    d.mocap_pos[1] = 0.5 * (p_elbow + p_shoulder)
    d.mocap_quat[1] = _align_quat_z(p_shoulder - p_elbow)


def upload_stove_texture(m, ren=None):
    tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TEXTURE, "stove_tex")
    adr = m.tex_adr[tid]
    h, w = m.tex_height[tid], m.tex_width[tid]
    m.tex_data[adr:adr + h * w * 3] = np.flipud(STOVE_TEX).ravel()
    if ren is not None:
        mujoco.mjr_uploadTexture(m, ren._mjr_context, tid)


def fit_initial_pot(mask_pot, first_bgr, state0):
    """Fit 3D resting start pose (x, y, z, yaw) of the pot to IN/mask_pot.png and IN/first.png."""
    target = mask_pot > 0
    if not target.any():
        return (0.15, 0.25, surface_z(0.15, 0.25)), 0.0

    dt_target = cv2.distanceTransform((~target).astype(np.uint8), cv2.DIST_L2, 5)
    gray0 = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) if first_bgr is not None else None
    ys, xs = np.where(target)
    uc, vc = float(xs.mean()), float(ys.mean())
    ray_c = np.array([(uc - CX_PX) / F_PX, (vc - CY_PX) / F_PX, 1.0])
    ray_w = RM_CW.T @ ray_c
    p0 = C_WORLD + ((0.130 - C_WORLD[2]) / ray_w[2]) * ray_w

    xml = build_mjcf((p0[0], p0[1], surface_z(p0[0], p0[1])), 0.0, robot_collide=False)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    ren = mujoco.Renderer(m, 224, 224)
    ren.enable_segmentation_rendering()
    pot_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pot")

    # Place robot at its actual t=0 configuration so any frame-0 occlusion matches first.png
    base_p0 = np.array([0.09, 0.20, 0.20])
    r0_pos = state0[:3] * 0.10 - base_p0
    r0_eul = R.from_euler("xyz", state0[3:6] * 100.0, degrees=True).as_euler("XYZ", degrees=False)
    r0_fq = max(-0.001, 0.005 * float(state0[6]) - 0.0005)

    def rgb_handle_bonus(cx, cy, cz, yaw):
        if gray0 is None:
            return 0.0
        to_cam = C_WORLD[:2] - np.array([cx, cy])
        best_c = 0.0
        for ang in (yaw, yaw + np.pi):
            ca, sa = np.cos(ang), np.sin(ang)
            if ca * to_cam[0] + sa * to_cam[1] <= 0.05:
                continue
            uv_t = world_to_uv([cx + 0.068 * ca, cy + 0.068 * sa, cz + 0.043])[0]
            uv_s = world_to_uv([cx + 0.061 * ca, cy + 0.061 * sa, cz + 0.032])[0]
            itx, ity = int(round(uv_t[0])), int(round(uv_t[1]))
            isx, isy = int(round(uv_s[0])), int(round(uv_s[1]))
            if 1 <= itx < 223 and 1 <= ity < 223 and 1 <= isx < 223 and 1 <= isy < 223:
                if target[ity, itx] and target[isy, isx]:
                    vt = cv2.getRectSubPix(gray0, (1, 1), (float(uv_t[0]), float(uv_t[1])))[0, 0]
                    vs = cv2.getRectSubPix(gray0, (1, 1), (float(uv_s[0]), float(uv_s[1])))[0, 0]
                    best_c = max(best_c, float(vt - vs))
        return min(best_c, 70.0) * 0.00018

    def eval_pose(x, y, yaw, use_rgb=False):
        z = surface_z(x, y)
        d.qpos[0:3] = [x, y, z]
        q = R.from_euler("z", yaw).as_quat()
        d.qpos[3:7] = [q[3], q[0], q[1], q[2]]
        d.qpos[7:10] = r0_pos
        d.qpos[10:13] = r0_eul
        d.qpos[13:15] = [r0_fq, r0_fq]
        mujoco.mj_forward(m, d)
        ren.update_scene(d, camera="recorded")
        seg = ren.render()[:, :, 0]
        pred = (seg >= 0) & (m.geom_bodyid[np.maximum(seg, 0)] == pot_bid)
        if not pred.any():
            return 100.0
        dt_pred = cv2.distanceTransform((~pred).astype(np.uint8), cv2.DIST_L2, 5)
        a = pred & ~target
        b = target & ~pred
        chamfer = (dt_target[a].sum() + dt_pred[b].sum()) / max(target.sum(), 1)
        iou = (pred & target).sum() / max((pred | target).sum(), 1)
        loss = chamfer + (1.0 - iou)
        if use_rgb:
            loss -= rgb_handle_bonus(x, y, z, yaw)
        return float(loss)

    r_xy = minimize(
        lambda xy: eval_pose(xy[0], xy[1], 0.5 * np.pi, False),
        [p0[0], p0[1]],
        method="Nelder-Mead",
        options={"maxiter": 60, "xatol": 5e-4},
    )
    bx, by = float(r_xy.x[0]), float(r_xy.x[1])

    best = (1e9, bx, by, 0.0)
    for yaw_try in np.linspace(0.0, np.pi, 24, endpoint=False):
        loss = eval_pose(bx, by, yaw_try, True)
        if loss < best[0]:
            best = (loss, bx, by, float(yaw_try))

    res = minimize(
        lambda p: eval_pose(p[0], p[1], p[2], True),
        [best[1], best[2], best[3]],
        method="Nelder-Mead",
        options={"maxiter": 120, "xatol": 3e-4, "fatol": 1e-4},
    )
    xf, yf, yawf = float(res.x[0]), float(res.x[1]), float(res.x[2]) % np.pi
    ren.close()
    return (xf, yf, surface_z(xf, yf)), yawf


def simulate(in_dir, out_dir, render_videos=False):
    first_bgr = cv2.imread(os.path.join(in_dir, "first.png"))
    mask0 = cv2.imread(os.path.join(in_dir, "mask_pot.png"), cv2.IMREAD_GRAYSCALE)
    rob = np.load(os.path.join(in_dir, "robot.npz"))
    t_raw = np.round(rob["t"].astype(np.float64), 5)
    state = rob["state"].astype(np.float64)
    n_frames = len(t_raw)

    # Ensure strictly increasing timestamps for interpolation
    t_arr = t_raw.copy()
    for i in range(1, n_frames):
        if t_arr[i] <= t_arr[i - 1]:
            t_arr[i] = t_arr[i - 1] + 1e-4

    pot_pos, pot_yaw = fit_initial_pot(mask0, first_bgr, state[0])
    xml = build_mjcf(pot_pos, pot_yaw, robot_collide=True)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    upload_stove_texture(m)

    pot_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pot")
    tcp_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "robot_tcp")

    rots = R.from_euler("xyz", state[:, 3:6] * 100.0, degrees=True)
    base_p0 = np.array([0.09, 0.20, 0.20])
    pos_rel = state[:, 0:3] * 0.10 - base_p0

    if n_frames > 1:
        slerp = Slerp(t_arr, rots)
        f_pos = interp1d(t_arr, pos_rel, axis=0, kind="linear", fill_value="extrapolate")
        f_grip = interp1d(t_arr, state[:, 6], kind="linear", fill_value="extrapolate")
    else:
        slerp = None
        f_pos = lambda _: pos_rel[0]
        f_grip = lambda _: state[0, 6]

    eul0 = rots[0].as_euler("XYZ", degrees=False)
    fq0 = max(-0.0010, 0.005 * float(state[0, 6]) - 0.0005)
    p_prev = pos_rel[0].copy()

    d.qpos[7:10] = p_prev
    d.qpos[10:13] = eul0
    d.qpos[13:15] = [fq0, fq0]
    d.ctrl[0:3] = p_prev
    d.ctrl[3:6] = 0.0
    d.ctrl[6:9] = eul0
    d.ctrl[9:12] = 0.0
    d.ctrl[12:14] = [fq0, fq0]
    mujoco.mj_forward(m, d)

    for _ in range(30):
        mujoco.mj_step(m, d)

    ren_seg = mujoco.Renderer(m, 224, 224)
    ren_seg.enable_segmentation_rendering()

    ren_rgb = None
    cam_writer = nov_writer = None
    os.makedirs(out_dir, exist_ok=True)

    if render_videos:
        import imageio
        ren_rgb = mujoco.Renderer(m, 224, 224)
        upload_stove_texture(m, ren_rgb)
        cam_writer = imageio.get_writer(
            os.path.join(out_dir, "camera.mp4"),
            fps=5, codec="libx264", quality=8, pixelformat="yuv420p", macro_block_size=1,
        )
        nov_writer = imageio.get_writer(
            os.path.join(out_dir, "novel.mp4"),
            fps=5, codec="libx264", quality=8, pixelformat="yuv420p", macro_block_size=1,
        )

    masks = np.zeros((n_frames, 224, 224), dtype=bool)
    prev_eul = eul0.copy()
    dt = m.opt.timestep
    cur_step = 0

    for fi, tf_val in enumerate(t_arr):
        target_step = int(round((tf_val - t_arr[0]) / dt))
        while cur_step < target_step:
            cur_step += 1
            nxt_t = t_arr[0] + cur_step * dt
            p_des = f_pos(nxt_t)
            v_des = (p_des - p_prev) / dt
            p_prev = p_des

            if slerp is not None:
                eul_raw = slerp(np.clip(nxt_t, t_arr[0], t_arr[-1])).as_euler("XYZ", degrees=False)
            else:
                eul_raw = eul0
            eul_des = prev_eul + ((eul_raw - prev_eul + np.pi) % (2.0 * np.pi) - np.pi)
            w_des = (eul_des - prev_eul) / dt
            prev_eul = eul_des

            fq = max(-0.0010, 0.005 * float(f_grip(nxt_t)) - 0.0005)
            d.ctrl[0:3] = p_des
            d.ctrl[3:6] = v_des
            d.ctrl[6:9] = eul_des
            d.ctrl[9:12] = w_des
            d.ctrl[12:14] = [fq, fq]
            mujoco.mj_step(m, d)

        update_visual_arm(d, tcp_bid)
        mujoco.mj_kinematics(m, d)

        ren_seg.update_scene(d, camera="recorded")
        seg = ren_seg.render()[:, :, 0]
        masks[fi] = (seg >= 0) & (m.geom_bodyid[np.maximum(seg, 0)] == pot_bid)

        if render_videos:
            ren_rgb.update_scene(d, camera="recorded")
            cam_writer.append_data(ren_rgb.render().copy())
            ren_rgb.update_scene(d, camera="novel")
            nov_writer.append_data(ren_rgb.render().copy())

    ren_seg.close()
    if render_videos:
        cam_writer.close()
        nov_writer.close()
        ren_rgb.close()

    np.savez_compressed(os.path.join(out_dir, "masks.npz"), pot=masks)


def main():
    parser = argparse.ArgumentParser(description="Simulate robot pot-to-sink manipulation scene.")
    parser.add_argument("in_dir", help="Input episode directory containing first.png, mask_pot.png, robot.npz")
    parser.add_argument("out_dir", help="Output directory for masks.npz (and camera.mp4, novel.mp4 with --render)")
    parser.add_argument("--render", action="store_true", help="Render camera.mp4 and novel.mp4 at 5 FPS")
    args = parser.parse_args()
    simulate(args.in_dir, args.out_dir, render_videos=args.render)


if __name__ == "__main__":
    main()
