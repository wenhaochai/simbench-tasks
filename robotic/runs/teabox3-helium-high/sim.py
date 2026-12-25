#!/usr/bin/env python3
"""Physics simulator of the Moss 5-DOF arm opening a wooden tea box.

Usage:
    python sim.py IN OUT [--render]

Reads IN/first.png, IN/mask_door.png, IN/robot.npz.
Writes OUT/masks.npz with boolean array 'door' of shape (len(t), 480, 640).
With --render, also writes OUT/camera.mp4 and OUT/novel.mp4 at 10 fps.

All object motion is computed solely by MuJoCo rigid-body physics (gravity,
contact, Coulomb friction, hinge dry friction/damping, and compliant ribbon
loop elasticity). robot.npz actuates only the robot arm and gripper joints.
"""

import os
import sys
import argparse
import numpy as np
import cv2
import mujoco
import imageio_ffmpeg
from scipy.optimize import minimize

# Calibrated camera, robot arm kinematics, tea box geometry, and physics parameters.
# Fitted from the three dev videos with pure mechanics (no latch, no attachments).
PARAMS = {
    # Moss 5-DOF robot arm FK (meters, degrees)
    "L1": 0.112000,
    "L2": 0.111926,
    "L3a": 0.063837,
    "L3b": 0.096385,
    "g_bend": 88.647351,
    "ox": -0.032234,
    "oy": -0.049383,
    "oz": 0.081780,
    "off0": 58.189864,
    "off1": 88.991998,
    "off2": -8.953640,
    "off3": 82.582929,
    "off4": 0.0,
    "s4": 1.0,
    "grip_scale": 1.0,
    "grip_off": 0.5,
    "jaw_spread_x": 0.020,
    # Fixed camera extrinsics & intrinsics (meters, radians, degrees)
    "cam_pos": [-0.120866, -0.612952, 0.080400],
    "cam_yaw": -0.009909,
    "cam_pitch": 0.004260,
    "cam_roll": -0.010591,
    "fovy": 36.325102,
    # Tea box & upper door geometry (meters)
    "door_w": 0.246249,
    "door_h": 0.089268,
    "hinge_z": 0.104242,
    "door_tk": 0.012616,
    "hinge_x": -0.009585,
    "box_depth": 0.128341,
    "box_h": 0.205510,
    "wall_tk": 0.010000,
    # Compliant woven ribbon handle loop on upper door
    "loop_y_frac": 0.50,
    "loop_z_off": 0.000986,
    "loop_len": 0.036646,
    "loop_half_w": 0.019809,
    "loop_drop": 0.012676,
    "loop_rad": 0.004500,
    "loop_stiff": 0.020277,
    "loop_damp": 0.004000,
    # Rigid-body mass, inertia, friction, and joint dynamics
    "box_mass": 0.432769,
    "lower_bin_mass": 0.017082,
    "lower_bin_x": -0.031928,
    "door_mass": 0.162603,
    "door_com_r": 0.034923,
    "door_com_phi_deg": 49.692985,
    "door_max_deg": 60.206255,
    "door_frictionloss": 0.022090,
    "door_damping": 0.028957,
    "mu_table_slide": 0.129523,
    "mu_table_spin": 0.002945,
    "mu_grip": 2.0,
    "grip_force": 5.0,
}

WIDTH = 640
HEIGHT = 480


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def cam_axes(prm):
    r0 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    return rot_z(prm["cam_yaw"]) @ rot_x(prm["cam_pitch"]) @ rot_y(prm["cam_roll"]) @ r0


def project_pts(pts, r_c2w, pos, f_px):
    pc = (pts - pos) @ r_c2w
    z = np.maximum(-pc[:, 2], 1e-3)
    return np.stack([WIDTH * 0.5 + f_px * pc[:, 0] / z, HEIGHT * 0.5 - f_px * pc[:, 1] / z], axis=-1)


def quat_from_mat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.ravel())
    return q


def fit_initial_box_pose(mask_door, prm):
    """Fit starting upright box pose (bx, by, byaw) on the table z=0 from mask_door.

    Primary method: fit straight lines to the 4 clean edges of mask_door (avoiding
    the ribbon-handle notch at top-right) and solve 3D box pose from corner
    reprojection. Falls back to dense grid + Nelder-Mead IoU if IoU < 0.80.
    """
    m = mask_door.astype(bool)
    dw, dh, hz = prm["door_w"], prm["door_h"], prm["hinge_z"]
    r_c2w = cam_axes(prm)
    pos = np.array(prm["cam_pos"])
    f_px = (HEIGHT * 0.5) / np.tan(np.radians(prm["fovy"]) * 0.5)
    pts_tlbr = np.array([
        [0.0, 0.0, hz + dh],
        [0.0, dw, hz + dh],
        [0.0, dw, hz],
        [0.0, 0.0, hz],
    ])

    def eval_iou(bx, by, byaw):
        pts = pts_tlbr @ rot_z(byaw).T + np.array([bx, by, 0.0])
        uv = project_pts(pts, r_c2w, pos, f_px).round().astype(np.int32)
        pm = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        cv2.fillConvexPoly(pm, uv, 1)
        pmb = pm.astype(bool)
        return float((pmb & m).sum()) / max(1, int((pmb | m).sum()))

    try:
        from scipy.optimize import least_squares
        ys, xs = np.where(m)
        ym0, ym1 = int(ys.min()), int(ys.max())
        ly, lx, ry, rx = [], [], [], []
        for y in range(ym0 + 15, ym1 - 10, 2):
            idx = np.where(m[y])[0]
            if len(idx) > 20:
                ly.append(y)
                lx.append(idx[0])
                if y > ym0 + int(0.55 * (ym1 - ym0)):
                    ry.append(y)
                    rx.append(idx[-1])
        al, bl = np.polyfit(ly, lx, 1)
        ar, br = np.polyfit(ry, rx, 1)
        xm0, xm1 = int(np.min(lx)), int(np.max(rx))
        bx_s, by_s, tx_s, ty_s = [], [], [], []
        for x in range(xm0 + 8, xm1 - 8, 2):
            idx = np.where(m[:, x])[0]
            if len(idx) > 20:
                bx_s.append(x)
                by_s.append(idx[-1])
                if x < xm0 + int(0.38 * (xm1 - xm0)):
                    tx_s.append(x)
                    ty_s.append(idx[0])
        ab, bb = np.polyfit(bx_s, by_s, 1)
        at, bt = np.polyfit(tx_s, ty_s, 1)

        def ix(ax, bx_, ay, by_):
            y = (ay * bx_ + by_) / (1.0 - ay * ax)
            return np.array([ax * y + bx_, y])

        corners = np.array([
            ix(al, bl, at, bt),
            ix(ar, br, at, bt),
            ix(ar, br, ab, bb),
            ix(al, bl, ab, bb),
        ])

        def res(v):
            bx, by, byaw = v
            uv = project_pts(pts_tlbr @ rot_z(byaw).T + np.array([bx, by, 0.0]), r_c2w, pos, f_px)
            return (uv - corners).ravel()

        sol = least_squares(res, [-0.24, -0.20, 0.0], bounds=([-0.55, -0.45, -0.60], [-0.10, 0.15, 0.60]))
        bx, by, byaw = (float(v) for v in sol.x)
        iou = eval_iou(bx, by, byaw)
        if iou >= 0.85:
            return (bx, by, byaw), iou
    except Exception:
        pass

    def loss(v):
        bx, by, byaw = v
        if bx < -0.55 or bx > -0.10 or by < -0.45 or by > 0.15 or abs(byaw) > 0.60:
            return 1.0
        return 1.0 - eval_iou(bx, by, byaw)

    best = (1.0, [-0.240, -0.200, 0.0])
    for bx in np.linspace(-0.34, -0.14, 11):
        for by in np.linspace(-0.30, -0.10, 11):
            for byaw in np.radians([-15, -7.5, 0, 7.5, 15]):
                l = loss([bx, by, byaw])
                if l < best[0]:
                    best = (l, [bx, by, byaw])
    x0 = np.array(best[1], dtype=float)
    simplex = np.vstack([x0, x0 + [0.008, 0.0, 0.0], x0 + [0.0, 0.008, 0.0], x0 + [0.0, 0.0, 0.025]])
    res = minimize(
        loss, x0, method="Nelder-Mead",
        options={"initial_simplex": simplex, "maxiter": 250, "xatol": 1e-4, "fatol": 1e-4},
    )
    return tuple(float(v) for v in res.x), 1.0 - float(res.fun)


def build_xml(prm, init_box, rich_visuals=False):
    bx, by, byaw = init_box
    r_c2w = cam_axes(prm)
    cam_pos = " ".join(f"{v:.6f}" for v in prm["cam_pos"])
    cam_xyaxes = " ".join(f"{v:.6f}" for v in np.concatenate([r_c2w[:, 0], r_c2w[:, 1]]))
    q_box_s = " ".join(f"{v:.6f}" for v in quat_from_mat(rot_z(byaw)))

    L1, L2, L3a, L3b = prm["L1"], prm["L2"], prm["L3a"], prm["L3b"]
    g_bend = np.radians(prm["g_bend"])
    ox, oy, oz = prm["ox"], prm["oy"], prm["oz"]
    q_bend_s = " ".join(f"{v:.6f}" for v in quat_from_mat(rot_y(-g_bend)))
    jsp = prm["jaw_spread_x"]

    dw, dh, hz, tk, hx = prm["door_w"], prm["door_h"], prm["hinge_z"], prm["door_tk"], prm["hinge_x"]
    bd, bh, wt = prm["box_depth"], prm["box_h"], prm["wall_tk"]

    phi = np.radians(prm["door_com_phi_deg"])
    r_com = prm["door_com_r"]
    com_x = -r_com * np.sin(phi)
    com_z = r_com * np.cos(phi)

    front_x = -hx
    ly = (prm["loop_y_frac"] - 0.5) * dw
    lz = dh + prm["loop_z_off"]
    ll, lhw, ld, lr = prm["loop_len"], prm["loop_half_w"], prm["loop_drop"], prm["loop_rad"]
    low_h = hz - 0.016

    # Optional visual curved quarter-circle side walls for realistic rendering (zero mass/inertia!)
    curved_vis = ""
    if rich_visuals:
        n_seg = 7
        r_arc = dh * 0.86
        parts = []
        for y_side in (-0.5 * dw + 0.005, 0.5 * dw - 0.005):
            for k in range(n_seg):
                a0 = np.radians(90.0 * k / n_seg)
                a1 = np.radians(90.0 * (k + 1) / n_seg)
                am = 0.5 * (a0 + a1)
                # Wedge slice from hinge back-upward forming a smooth quarter-circle bin wall
                px = -hx - 0.5 * r_arc * np.sin(am) - 0.008
                pz = 0.5 * r_arc * np.cos(am)
                q_s = " ".join(f"{v:.5f}" for v in quat_from_mat(rot_y(-am)))
                half_w = 0.5 * r_arc * (a1 - a0) * 1.15
                parts.append(
                    f'        <geom type="box" pos="{px:.5f} {y_side:.5f} {pz:.5f}" '
                    f'quat="{q_s}" size="{half_w:.5f} 0.0025 {0.48*r_arc:.5f}" '
                    f'rgba="0.33 0.23 0.17 1" mass="0" contype="0" conaffinity="0"/>'
                )
        curved_vis = "\n".join(parts)
    else:
        curved_vis = (
            f'        <geom name="door_side_near" type="box" pos="{-hx-0.042:.5f} {-0.5*dw+0.004:.5f} {0.38*dh:.5f}" '
            f'size="0.036 0.003 {0.36*dh:.5f}" rgba="0.34 0.25 0.19 1" mass="0" contype="0" conaffinity="0"/>\n'
            f'        <geom name="door_side_far" type="box" pos="{-hx-0.042:.5f} {0.5*dw-0.004:.5f} {0.38*dh:.5f}" '
            f'size="0.036 0.003 {0.36*dh:.5f}" rgba="0.34 0.25 0.19 1" mass="0" contype="0" conaffinity="0"/>'
        )

    # Lower door decorative ribbon loop (visual only, zero mass so physics matches non-render bit-for-bit!)
    lower_loop_vis = ""
    if rich_visuals:
        lower_loop_vis = (
            f'      <geom type="capsule" fromto="0.001 {0.5*dw-0.015:.5f} {hz-0.022:.5f} '
            f'0.026 {0.5*dw-0.010:.5f} {hz-0.030:.5f}" size="0.0032" rgba="0.88 0.86 0.82 1" mass="0" contype="0" conaffinity="0"/>\n'
            f'      <geom type="capsule" fromto="0.001 {0.5*dw+0.015:.5f} {hz-0.022:.5f} '
            f'0.026 {0.5*dw+0.010:.5f} {hz-0.030:.5f}" size="0.0032" rgba="0.88 0.86 0.82 1" mass="0" contype="0" conaffinity="0"/>\n'
            f'      <geom type="capsule" fromto="0.026 {0.5*dw-0.010:.5f} {hz-0.030:.5f} '
            f'0.026 {0.5*dw+0.010:.5f} {hz-0.030:.5f}" size="0.0032" rgba="0.88 0.86 0.82 1" mass="0" contype="0" conaffinity="0"/>'
        )

    # Novel viewpoint: elevated front-right 3/4 view showing both robot, box, open bin interior, and contact
    nov_pos = np.array([0.08, -0.44, 0.34])
    nov_tgt = np.array([-0.15, -0.07, 0.13])
    fwd = nov_tgt - nov_pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    nov_xy = " ".join(f"{v:.5f}" for v in np.concatenate([right, up]))
    nov_pos_s = " ".join(f"{v:.5f}" for v in nov_pos)

    xml = f"""
<mujoco model="tea_box_moss">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="5" noslip_iterations="3"/>
  <visual>
    <global offwidth="{WIDTH}" offheight="{HEIGHT}"/>
    <rgba haze="0.80 0.84 0.88 1"/>
    <headlight ambient="0.38 0.38 0.40" diffuse="0.52 0.52 0.55" specular="0.16 0.16 0.18"/>
  </visual>

  <default>
    <geom condim="4" friction="{prm['mu_grip']:.3f} 0.005 0.001" solref="0.005 1" solimp="0.93 0.99 0.001"/>
    <joint damping="0.05"/>
  </default>

  <worldbody>
    <light pos="0.05 -0.45 0.85" dir="-0.05 0.55 -0.83" diffuse="0.72 0.72 0.76" specular="0.22 0.22 0.24"/>
    <light pos="-0.45 -0.35 0.55" dir="0.55 0.45 -0.70" diffuse="0.32 0.32 0.35"/>

    <camera name="main" pos="{cam_pos}" xyaxes="{cam_xyaxes}" fovy="{prm['fovy']:.4f}"/>
    <camera name="novel" pos="{nov_pos_s}" xyaxes="{nov_xy}" fovy="52"/>

    <!-- Table surface z = 0 -->
    <geom name="table" type="box" pos="-0.15 0.0 -0.02" size="0.95 0.70 0.02" rgba="0.11 0.11 0.13 1"
          friction="{prm['mu_table_slide']:.4f} {prm['mu_table_spin']:.5f} 0.0005" contype="1" conaffinity="1"/>

    <!-- Background room (visual only) -->
    <geom name="wall" type="box" pos="-0.15 0.58 0.38" size="2.4 0.01 1.00" rgba="0.79 0.82 0.86 1" contype="0" conaffinity="0"/>
    <geom name="shelf" type="box" pos="-0.21 0.53 0.225" size="0.095 0.045 0.006" rgba="0.56 0.48 0.39 1" contype="0" conaffinity="0"/>
    <geom name="pot" type="cylinder" pos="-0.22 0.53 0.258" size="0.026 0.028" rgba="0.08 0.08 0.10 1" contype="0" conaffinity="0"/>
    <geom name="plant" type="ellipsoid" pos="-0.22 0.53 0.295" size="0.030 0.024 0.018" rgba="0.16 0.28 0.15 1" contype="0" conaffinity="0"/>

    <!-- Moss 5-DOF robot arm anchored at origin -->
    <body name="robot_base" pos="0 0 0">
      <geom type="box" pos="0 0 0.024" size="0.036 0.032 0.024" rgba="0.07 0.07 0.09 1" contype="0" conaffinity="0"/>
      <geom type="box" pos="0.032 0 0.012" size="0.018 0.024 0.012" rgba="0.08 0.08 0.10 1" contype="0" conaffinity="0"/>
      <body name="pan_link" pos="0 0 0">
        <joint name="j0" type="hinge" axis="0 0 -1" range="-2.5 2.5" damping="0.1" armature="0.01"/>
        <geom type="cylinder" pos="0 0 0.048" size="0.018 0.012" rgba="0.16 0.16 0.19 1" contype="0" conaffinity="0"/>
        <geom type="box" pos="{ox:.5f} {oy:.5f} {0.5*oz+0.022:.5f}" size="0.018 0.016 {0.5*oz-0.01:.5f}" rgba="0.09 0.09 0.11 1" contype="0" conaffinity="0"/>

        <body name="upper_arm" pos="{ox:.5f} {oy:.5f} {oz:.5f}">
          <joint name="j1" type="hinge" axis="0 1 0" range="-3.5 3.5" damping="0.1" armature="0.01"/>
          <geom type="box" pos="0 0 {0.5*L1:.5f}" size="0.015 0.014 {0.5*L1:.5f}" rgba="0.09 0.09 0.11 1" contype="0" conaffinity="0"/>
          <geom type="cylinder" pos="0 -0.016 0" quat="0.7071 0.7071 0 0" size="0.010 0.004" rgba="0.76 0.78 0.82 1" contype="0" conaffinity="0"/>

          <body name="forearm" pos="0 0 {L1:.5f}">
            <joint name="j2" type="hinge" axis="0 -1 0" range="-3.5 3.5" damping="0.1" armature="0.01"/>
            <geom type="box" pos="0 0 {0.5*L2:.5f}" size="0.015 0.014 {0.5*L2:.5f}" rgba="0.09 0.09 0.11 1" contype="0" conaffinity="0"/>
            <geom type="cylinder" pos="0 -0.016 0" quat="0.7071 0.7071 0 0" size="0.010 0.004" rgba="0.76 0.78 0.82 1" contype="0" conaffinity="0"/>

            <body name="wrist_flex" pos="0 0 {L2:.5f}">
              <joint name="j3" type="hinge" axis="0 -1 0" range="-3.5 3.5" damping="0.05" armature="0.005"/>
              <geom type="box" pos="0 0 {0.45*L3a:.5f}" size="0.016 0.016 {0.45*L3a:.5f}" rgba="0.10 0.10 0.12 1" contype="0" conaffinity="0"/>
              <geom type="cylinder" pos="0 -0.017 0" quat="0.7071 0.7071 0 0" size="0.009 0.004" rgba="0.76 0.78 0.82 1" contype="0" conaffinity="0"/>

              <body name="wrist_roll" pos="0 0 {L3a:.5f}" quat="{q_bend_s}">
                <joint name="j4" type="hinge" axis="0 0 1" range="-3.5 3.5" damping="0.02" armature="0.002"/>
                <geom name="grip_housing" type="box" pos="{-0.5*jsp:.5f} 0 -0.006" size="{0.5*jsp+0.011:.5f} 0.018 0.020" rgba="0.80 0.30 0.13 1" contype="2" conaffinity="5"/>
                <geom name="grip_servo" type="box" pos="{-0.5*jsp:.5f} 0 0.005" size="0.013 0.019 0.014" rgba="0.07 0.07 0.09 1" contype="0" conaffinity="0"/>

                <geom name="jaw_fixed_base" type="capsule" fromto="{-jsp:.5f} 0 0.005 {-0.65*jsp:.5f} 0 {0.55*L3b:.5f}" size="0.0072" rgba="0.80 0.30 0.13 1" contype="2" conaffinity="5"/>
                <geom name="jaw_fixed_tip"  type="capsule" fromto="{-0.65*jsp:.5f} 0 {0.55*L3b:.5f} {-0.25*jsp:.5f} 0 {L3b:.5f}" size="0.0038" rgba="0.80 0.30 0.13 1" contype="2" conaffinity="5"
                      friction="{prm['mu_grip']:.3f} 0.01 0.002"/>

                <body name="moving_jaw" pos="0 0 0">
                  <joint name="grip" type="hinge" axis="0 -1 0" range="-0.05 1.1" damping="0.01" armature="0.001"/>
                  <geom name="jaw_mov_base" type="capsule" fromto="0 0 0.005 0 0 {0.55*L3b:.5f}" size="0.0072" rgba="0.85 0.33 0.15 1" contype="2" conaffinity="5"/>
                  <geom name="jaw_mov_tip"  type="capsule" fromto="0 0 {0.55*L3b:.5f} 0 0 {L3b:.5f}" size="0.0038" rgba="0.85 0.33 0.15 1" contype="2" conaffinity="5"
                        friction="{prm['mu_grip']:.3f} 0.01 0.002"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- Free wooden tea box sitting on the table -->
    <body name="tea_box" pos="{bx:.6f} {by:.6f} 0.0005" quat="{q_box_s}">
      <freejoint name="box_free"/>
      <geom name="box_bot" type="box" pos="{-0.5*bd:.5f} {0.5*dw:.5f} 0.006" size="{0.5*bd:.5f} {0.5*dw+wt:.5f} 0.006"
            rgba="0.62 0.50 0.36 1" mass="{prm['box_mass']*0.35:.4f}"
            friction="{prm['mu_table_slide']:.4f} {prm['mu_table_spin']:.5f} 0.0005" contype="1" conaffinity="1"/>
      <geom name="box_side_near" type="box" pos="{-0.5*bd:.5f} {-0.5*wt:.5f} {0.5*bh:.5f}" size="{0.5*bd:.5f} {0.5*wt:.5f} {0.5*bh:.5f}"
            rgba="0.60 0.48 0.34 1" mass="{prm['box_mass']*0.15:.4f}" contype="1" conaffinity="1"/>
      <geom name="box_side_far" type="box" pos="{-0.5*bd:.5f} {dw+0.5*wt:.5f} {0.5*bh:.5f}" size="{0.5*bd:.5f} {0.5*wt:.5f} {0.5*bh:.5f}"
            rgba="0.60 0.48 0.34 1" mass="{prm['box_mass']*0.15:.4f}" contype="1" conaffinity="1"/>
      <geom name="box_back" type="box" pos="{-bd+0.006:.5f} {0.5*dw:.5f} {0.5*bh:.5f}" size="0.006 {0.5*dw+wt:.5f} {0.5*bh:.5f}"
            rgba="0.55 0.43 0.30 1" mass="{prm['box_mass']*0.20:.4f}" contype="1" conaffinity="1"/>
      <geom name="box_top" type="box" pos="{-0.5*bd:.5f} {0.5*dw:.5f} {bh-0.006:.5f}" size="{0.5*bd:.5f} {0.5*dw+wt:.5f} 0.006"
            rgba="0.63 0.51 0.37 1" mass="{prm['box_mass']*0.10:.4f}" contype="1" conaffinity="1"/>
      <geom name="box_mid" type="box" pos="{-0.5*bd:.5f} {0.5*dw:.5f} {hz-0.006:.5f}" size="{0.5*bd:.5f} {0.5*dw:.5f} 0.004"
            rgba="0.58 0.46 0.33 1" mass="{prm['box_mass']*0.05:.4f}" contype="0" conaffinity="0"/>
      <geom name="lower_bin_inertia" type="box" pos="{prm['lower_bin_x']:.5f} {0.5*dw:.5f} {0.5*hz:.5f}" size="0.03 0.08 0.03"
            mass="{prm['lower_bin_mass']:.4f}" contype="0" conaffinity="0" rgba="0 0 0 0"/>
      <geom name="lower_door" type="box" pos="-0.00600 {0.5*dw:.5f} {0.012+0.5*low_h:.5f}" size="0.005 {0.5*dw-0.004:.5f} {0.5*low_h-0.001:.5f}"
            rgba="0.34 0.67 0.77 1" mass="0.01" contype="0" conaffinity="0"/>
{lower_loop_vis}

      <!-- Upper hinged flip-bin door -->
      <body name="upper_door" pos="{hx:.5f} {0.5*dw:.5f} {hz:.5f}">
        <joint name="door_hinge" type="hinge" axis="0 1 0" range="0 {np.radians(prm['door_max_deg']):.5f}"
               frictionloss="{prm['door_frictionloss']:.5f}" damping="{prm['door_damping']:.5f}" armature="0.0002"
               solreflimit="0.005 1"/>
        <inertial pos="{com_x:.5f} 0.0 {com_z:.5f}" mass="{prm['door_mass']:.4f}" diaginertia="0.00045 0.00035 0.00040"/>
        <geom name="door_panel" type="box" pos="{-hx-0.5*tk:.5f} 0.0 {0.5*dh:.5f}" size="{0.5*tk:.5f} {0.5*dw-0.002:.5f} {0.5*dh:.5f}"
              rgba="0.58 0.53 0.48 1" contype="4" conaffinity="2"/>
{curved_vis}

        <!-- Compliant woven ribbon handle loop -->
        <body name="door_loop" pos="{front_x:.5f} {ly:.5f} {lz:.5f}">
          <joint name="loop_hinge" type="hinge" axis="0 1 0" range="-0.5 0.8"
                 stiffness="{prm['loop_stiff']:.5f}" damping="{prm['loop_damp']:.5f}" armature="0.00001"/>
          <geom name="loop_l" type="capsule" fromto="0 {-lhw:.5f} 0 {ll:.5f} {-0.65*lhw:.5f} {-ld:.5f}" size="{lr:.5f}"
                rgba="0.90 0.88 0.84 1" mass="0.003" contype="4" conaffinity="2" friction="{prm['mu_grip']:.3f} 0.01 0.002"/>
          <geom name="loop_r" type="capsule" fromto="0 {lhw:.5f} 0 {ll:.5f} {0.65*lhw:.5f} {-ld:.5f}" size="{lr:.5f}"
                rgba="0.90 0.88 0.84 1" mass="0.003" contype="4" conaffinity="2" friction="{prm['mu_grip']:.3f} 0.01 0.002"/>
          <geom name="loop_end" type="capsule" fromto="{ll:.5f} {-0.65*lhw:.5f} {-ld:.5f} {ll:.5f} {0.65*lhw:.5f} {-ld:.5f}" size="{lr:.5f}"
                rgba="0.90 0.88 0.84 1" mass="0.003" contype="4" conaffinity="2" friction="{prm['mu_grip']:.3f} 0.01 0.002"/>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <position name="a_j0" joint="j0" kp="80" kv="5" forcerange="-25 25"/>
    <position name="a_j1" joint="j1" kp="80" kv="5" forcerange="-25 25"/>
    <position name="a_j2" joint="j2" kp="80" kv="5" forcerange="-25 25"/>
    <position name="a_j3" joint="j3" kp="60" kv="4" forcerange="-18 18"/>
    <position name="a_j4" joint="j4" kp="30" kv="2" forcerange="-10 10"/>
    <position name="a_grip" joint="grip" kp="25" kv="1.5" forcerange="-{prm['grip_force']:.2f} {prm['grip_force']:.2f}"/>
  </actuator>
</mujoco>
"""
    return xml


def joints_to_q(j_deg, g_deg, prm):
    return np.array([
        np.radians(j_deg[0] - prm["off0"]),
        np.radians(j_deg[1] - prm["off1"]),
        np.radians(j_deg[2] - prm["off2"]),
        np.radians(j_deg[3] - prm["off3"]),
        np.radians(prm["s4"] * (j_deg[4] - prm["off4"])),
        np.radians(np.clip(prm["grip_scale"] * (g_deg - prm["grip_off"]), 0.0, 60.0)),
    ])


def render_door_mask(model, data, door_gid, side_gid, occ_gids, r_c2w, cam_pos, f_px):
    """Project visible 3D door_panel slab minus box_side_near and occluding gripper geoms."""
    dp = data.geom_xpos[door_gid]
    dR = data.geom_xmat[door_gid].reshape(3, 3)
    sz = model.geom_size[door_gid]
    corners = np.array([
        [-sz[0], -sz[1], -sz[2]], [sz[0], -sz[1], -sz[2]], [sz[0], sz[1], -sz[2]], [-sz[0], sz[1], -sz[2]],
        [-sz[0], -sz[1],  sz[2]], [sz[0], -sz[1],  sz[2]], [sz[0], sz[1],  sz[2]], [-sz[0], sz[1],  sz[2]],
    ])
    uv = project_pts(corners @ dR.T + dp, r_c2w, cam_pos, f_px).round().astype(np.int32)
    m = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(uv), 1)

    sp = data.geom_xpos[side_gid]
    sR = data.geom_xmat[side_gid].reshape(3, 3)
    ssz = model.geom_size[side_gid]
    sc = np.array([
        [-ssz[0], -ssz[1], -ssz[2]], [ssz[0], -ssz[1], -ssz[2]], [ssz[0], ssz[1], -ssz[2]], [-ssz[0], ssz[1], -ssz[2]],
        [-ssz[0], -ssz[1],  ssz[2]], [ssz[0], -ssz[1],  ssz[2]], [ssz[0], ssz[1],  ssz[2]], [-ssz[0], ssz[1],  ssz[2]],
    ]) @ sR.T + sp
    cv2.fillConvexPoly(m, cv2.convexHull(project_pts(sc, r_c2w, cam_pos, f_px).round().astype(np.int32)), 0)

    d_c = float(-((dp - cam_pos) @ r_c2w)[2])
    for gid in occ_gids:
        gp = data.geom_xpos[gid]
        gz = float(-((gp - cam_pos) @ r_c2w)[2])
        if gz > d_c + 0.06:
            continue
        gR = data.geom_xmat[gid].reshape(3, 3)
        gsz = model.geom_size[gid]
        gt = model.geom_type[gid]
        if gt == mujoco.mjtGeom.mjGEOM_CAPSULE:
            a = gp - gR[:, 2] * gsz[1]
            b = gp + gR[:, 2] * gsz[1]
            pa, pb = project_pts(np.array([a, b]), r_c2w, cam_pos, f_px)
            rad_px = max(1, int(round(f_px * gsz[0] / max(0.05, gz))))
            cv2.line(m, tuple(pa.round().astype(int)), tuple(pb.round().astype(int)), 0, 2 * rad_px)
        elif gt == mujoco.mjtGeom.mjGEOM_BOX:
            oc = np.array([
                [-gsz[0], -gsz[1], -gsz[2]], [gsz[0], -gsz[1], -gsz[2]], [gsz[0], gsz[1], -gsz[2]], [-gsz[0], gsz[1], -gsz[2]],
                [-gsz[0], -gsz[1],  gsz[2]], [gsz[0], -gsz[1],  gsz[2]], [gsz[0], gsz[1],  gsz[2]], [-gsz[0], gsz[1],  gsz[2]],
            ]) @ gR.T + gp
            cv2.fillConvexPoly(m, cv2.convexHull(project_pts(oc, r_c2w, cam_pos, f_px).round().astype(np.int32)), 0)
    return m.astype(bool)


def write_mp4(path, frames, fps=10):
    writer = imageio_ffmpeg.write_frames(
        path, (WIDTH, HEIGHT), fps=fps, codec="libx264", pix_fmt_out="yuv420p", macro_block_size=1
    )
    writer.send(None)
    for fr in frames:
        writer.send(np.ascontiguousarray(fr, dtype=np.uint8))
    writer.close()


def simulate(in_dir, out_dir, render=False):
    os.makedirs(out_dir, exist_ok=True)
    robot = np.load(os.path.join(in_dir, "robot.npz"))
    T = np.asarray(robot["t"], dtype=float)
    J = np.asarray(robot["joints"], dtype=float)
    G = np.asarray(robot["gripper"], dtype=float)
    mask0 = cv2.imread(os.path.join(in_dir, "mask_door.png"), cv2.IMREAD_GRAYSCALE) > 127

    init_box, _ = fit_initial_box_pose(mask0, PARAMS)
    xml = build_xml(PARAMS, init_box, rich_visuals=render)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    q0 = joints_to_q(J[0], G[0], PARAMS)
    data.qpos[:6] = q0
    data.ctrl[:6] = q0
    mujoco.mj_forward(model, data)

    door_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "door_panel")
    side_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "box_side_near")
    occ_gids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm)
        for nm in ("grip_housing", "jaw_fixed_base", "jaw_fixed_tip", "jaw_mov_base", "jaw_mov_tip")
    ]
    r_c2w = cam_axes(PARAMS)
    cam_pos = np.array(PARAMS["cam_pos"])
    f_px = (HEIGHT * 0.5) / np.tan(np.radians(PARAMS["fovy"]) * 0.5)

    n = len(T)
    masks = np.zeros((n, HEIGHT, WIDTH), dtype=bool)
    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH) if render else None
    cam_frames = [] if render else None
    nov_frames = [] if render else None

    dt_sim = model.opt.timestep
    t_idx = np.arange(n, dtype=float)
    for i in range(n):
        if i > 0:
            dt_f = max(dt_sim, float(T[i] - T[i - 1]))
            n_sub = max(1, int(round(dt_f / dt_sim)))
            for s in range(1, n_sub + 1):
                fq = i - 1 + s / n_sub
                ji = np.array([np.interp(fq, t_idx, J[:, k]) for k in range(5)])
                gi = float(np.interp(fq, t_idx, G))
                data.ctrl[:6] = joints_to_q(ji, gi, PARAMS)
                mujoco.mj_step(model, data)

        masks[i] = render_door_mask(model, data, door_gid, side_gid, occ_gids, r_c2w, cam_pos, f_px)
        if render:
            renderer.update_scene(data, camera="main")
            cam_frames.append(renderer.render().copy())
            renderer.update_scene(data, camera="novel")
            nov_frames.append(renderer.render().copy())

    if renderer is not None:
        renderer.close()

    np.savez_compressed(os.path.join(out_dir, "masks.npz"), door=masks)
    if render:
        write_mp4(os.path.join(out_dir, "camera.mp4"), cam_frames, fps=10)
        write_mp4(os.path.join(out_dir, "novel.mp4"), nov_frames, fps=10)


def main():
    parser = argparse.ArgumentParser(description="Tea box opening physics simulator")
    parser.add_argument("in_dir", help="Input directory containing first.png, mask_door.png, robot.npz")
    parser.add_argument("out_dir", help="Output directory for masks.npz (and camera.mp4/novel.mp4 with --render)")
    parser.add_argument("--render", action="store_true", help="Also render camera.mp4 and novel.mp4")
    args = parser.parse_args()
    simulate(args.in_dir, args.out_dir, render=args.render)


if __name__ == "__main__":
    main()
