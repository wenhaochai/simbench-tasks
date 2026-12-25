"""Physical simulator for the AlphaBot 2 + Midea microwave scene.

Usage:
    python sim.py IN OUT [--render]

All motion of the microwave door and latch is computed solely by MuJoCo
rigid-body contact, friction, gravity, and spring-damper mechanics.
"""
import argparse
import os
import sys
import numpy as np
import cv2
import mujoco
from scipy.spatial.transform import Rotation as R
from scipy.optimize import least_squares

# ---------------------------------------------------------------------------
# Calibrated camera, robot-frame, and scene geometry constants
# ---------------------------------------------------------------------------
IMG_W, IMG_H = 640, 480
F_CAM = 579.7825
CX_CAM, CY_CAM = 320.0, 240.0
RC_CAM = np.array([
    [ 0.9994827, -0.0229705, -0.0226434],
    [-0.0318559, -0.5948269, -0.8032223],
    [ 0.0049825,  0.8035267, -0.5952480],
], dtype=np.float64)
CPOS_CAM = np.array([-0.0354255, 0.1102184, 0.1209896], dtype=np.float64)
TC_CAM = -RC_CAM @ CPOS_CAM

# Arm base frame -> unified world frame (X=right, Y=forward, Z=up)
DX_ARM = 0.1060725
ML = np.array([[0.0, 0.0, -1.0], [0.0,  1.0, 0.0], [1.0, 0.0, 0.0]])
MR = np.array([[0.0, 0.0,  1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])

# Exact 7-DOF kinematic chain (for visual/occlusion arm links & joint fallback)
R0_ARM = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
AXES_L = np.array([
    [0, 0, 1], [0, 1, 0], [-1, 0, 0], [0, 0, 1], [-1, 0, 0], [0, 0, 1], [0, 1, 0]
], dtype=np.float64)
AXES_R = np.array([
    [0, 0, 1], [0, 1, 0], [-1, 0, 0], [0, 0, -1], [-1, 0, 0], [0, 0, -1], [0, -1, 0]
], dtype=np.float64)

# Table/microwave frame tilt relative to torso world frame
TILT_XY = np.array([0.070827, 0.018341], dtype=np.float64)
R_TAB = R.from_euler("xy", TILT_XY).as_matrix()

# Microwave door & body geometry (metres, in microwave local frame, hinge at 0,0,0)
W_DOOR = 0.33432
H_DOOR = 0.23482
T_DOOR = 0.02300
X0_DOOR = -0.01654
Y0_DOOR = -0.01527
HZ_DOOR = -0.34614

# Fitted physical & contact parameters
M_DOOR = 0.50
I_DOOR = 0.0040
K_OPEN = 0.190
C_HINGE = 0.105
FRIC_HINGE = 0.002
THETA_EQ = 1.180
THETA_MAX = 1.16625
BTN_Y_FRONT = -0.0050
LATCH_OVERLAP = 0.0080
K_LATCH = 0.30
TIP_Z = 0.1380
TIP_R = 0.0080
KP_ARM = 4000.0
KV_ARM = 150.0
CAM_DX = -0.0080
GRIP_DY = -0.0060


def project_world(pts_w):
    pc = (RC_CAM @ pts_w.T).T + TC_CAM
    return np.stack([F_CAM * pc[:, 0] / pc[:, 2] + CX_CAM,
                     F_CAM * pc[:, 1] / pc[:, 2] + CY_CAM], axis=1)


def fit_start_pose(mask_door):
    """Fit microwave start pose (hx, hy, yaw) on the table from frame-0 mask_door.png."""
    m0 = (mask_door > 127).astype(np.uint8) if mask_door.dtype != bool else mask_door.astype(np.uint8)
    if m0.sum() < 200:
        return np.array([-0.197, 0.706, -0.04])

    sdt = cv2.distanceTransform(1 - m0, cv2.DIST_L2, 5) + cv2.distanceTransform(m0, cv2.DIST_L2, 5)
    cnts, _ = cv2.findContours(m0, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea).reshape(-1, 2)
    cnt_sub = cnt[np.linspace(0, len(cnt) - 1, 80).astype(int)]

    # Analytical initial guess from mask centroid ray intersected with mid-door height plane
    ys, xs = np.where(m0 > 0)
    uc, vc = float(xs.mean()), float(ys.mean())
    d_cam = np.array([(uc - CX_CAM) / F_CAM, (vc - CY_CAM) / F_CAM, 1.0])
    d_w = RC_CAM.T @ d_cam
    z_mid = HZ_DOOR + 0.5 * H_DOOR
    t_ray = (z_mid - CPOS_CAM[2]) / (d_w[2] if abs(d_w[2]) > 1e-6 else -1.0)
    p_mid = CPOS_CAM + t_ray * d_w
    hx_init = float(p_mid[0] - (X0_DOOR + 0.5 * W_DOOR))
    hy_init = float(p_mid[1] - Y0_DOOR)

    front_corners = np.array([
        [X0_DOOR, Y0_DOOR, 0.0],
        [X0_DOOR + W_DOOR, Y0_DOOR, 0.0],
        [X0_DOOR + W_DOOR, Y0_DOOR, H_DOOR],
        [X0_DOOR, Y0_DOOR, H_DOOR],
    ], dtype=np.float64)
    ts = np.linspace(0.0, 1.0, 16, endpoint=False)

    def res(p):
        hx, hy, yaw = p
        cc, ss = np.cos(yaw), np.sin(yaw)
        Rz = np.array([[cc, -ss, 0.0], [ss, cc, 0.0], [0.0, 0.0, 1.0]])
        uv = project_world((R_TAB @ (Rz @ front_corners.T)).T + np.array([hx, hy, HZ_DOOR]))
        pts = np.vstack([uv[i] * (1.0 - ts[:, None]) + uv[(i + 1) % 4] * ts[:, None] for i in range(4)])
        u = np.clip(pts[:, 0], 0.0, IMG_W - 1.01)
        v = np.clip(pts[:, 1], 0.0, IMG_H - 1.01)
        u0, v0 = u.astype(int), v.astype(int)
        du, dv = u - u0, v - v0
        d1 = ((1.0 - du) * (1.0 - dv) * sdt[v0, u0] + du * (1.0 - dv) * sdt[v0, u0 + 1] +
              (1.0 - du) * dv * sdt[v0 + 1, u0] + du * dv * sdt[v0 + 1, u0 + 1])
        h32 = uv.astype(np.float32)
        d2 = np.array([abs(cv2.pointPolygonTest(h32, (float(pt[0]), float(pt[1])), True)) for pt in cnt_sub])
        return np.concatenate([d1, d2])

    best_sol = None
    for yaw0 in (-0.04, -0.25, 0.20):
        sol = least_squares(
            res,
            [hx_init, hy_init, yaw0],
            bounds=([-0.55, 0.40, -0.70], [0.25, 1.15, 0.70]),
            loss="soft_l1",
            f_scale=1.5,
            diff_step=1e-4,
            max_nfev=120,
        )
        if best_sol is None or sol.cost < best_sol.cost:
            best_sol = sol
    return best_sol.x


def compute_arm_fk(joints, side):
    """Exact 7-DOF forward kinematics in world frame for upper arm, forearm, and flange."""
    axes = AXES_L if side == "left" else AXES_R
    sy = 1.0 if side == "left" else -1.0
    M_w = ML if side == "left" else MR
    base_off = np.array([-DX_ARM / 2.0 if side == "left" else DX_ARM / 2.0, 0.0, 0.0])
    ls = [
        np.array([0.0, 0.0, 0.1786]),
        np.array([0.0, 0.0, 0.0]),
        np.array([-0.2901, 0.0, 0.0]),
        np.array([0.0, sy * 0.0103, 0.0]),
        np.array([-0.3089, -sy * 0.0105, 0.0]),
        np.array([0.0, 0.0, 0.0]),
        np.array([-0.0088, 0.0, 0.0]),
        np.array([-0.1156, 0.0, 0.0]),
    ]
    N = len(joints)
    M = np.broadcast_to(np.eye(3), (N, 3, 3)).copy()
    p = np.broadcast_to(ls[0], (N, 3)).copy()
    pts = [p.copy()]
    Rs = [M.copy()]
    for k in range(7):
        M = M @ R.from_rotvec(joints[:, k:k + 1] * axes[k:k + 1]).as_matrix()
        p = p + np.einsum("nij,j->ni", M, ls[k + 1])
        pts.append(p.copy())
        Rs.append(M.copy())

    p_sh_w = (M_w @ pts[0].T).T + base_off
    p_elb_w = (M_w @ pts[3].T).T + base_off
    p_flange_w = (M_w @ pts[7].T).T + base_off
    R_ua_w = np.einsum("ij,njk->nik", M_w, Rs[2])
    R_fa_w = np.einsum("ij,njk->nik", M_w, Rs[4])
    R_flange_w = np.einsum("ij,njk->nik", M_w, Rs[7] @ R0_ARM)
    return p_sh_w, R_ua_w, p_elb_w, R_fa_w, p_flange_w, R_flange_w


def extract_arm_trajectories(rob, side):
    """Return world-frame hand pose, gripper opening, and visual arm link poses from robot.npz."""
    M_w = ML if side == "left" else MR
    base_off = np.array([-DX_ARM / 2.0 if side == "left" else DX_ARM / 2.0, 0.0, 0.0])

    p_hand = (M_w @ rob[f"hand_{side}"].T).T + base_off
    R_hand = np.einsum("ij,njk->nik", M_w, R.from_rotvec(rob[f"hand_rot_{side}"]).as_matrix())
    g_open = np.clip(rob[f"gripper_{side}"] / 1000.0, 0.0, 1.0) * 0.032

    p_sh, R_ua, p_elb, R_fa, p_fk, R_fk = compute_arm_fk(rob[f"joints_{side}"], side)

    # Support perturbations to either `hand` or `joints` cleanly:
    hand_motion = np.max(np.linalg.norm(p_hand - p_hand[0], axis=1))
    fk_motion = np.max(np.linalg.norm(p_fk - p_fk[0], axis=1))
    fk_diff = np.max(np.linalg.norm(p_fk - p_hand, axis=1))
    if hand_motion < 1e-3 and fk_motion > 5e-3:
        # Joints were modified while hand stayed static -> follow FK(joints)
        p_hand, R_hand = p_fk, R_fk
    elif fk_diff > 0.015:
        # Hand was modified directly without updating joints -> shift visual arm links to follow hand
        delta = p_hand - p_fk
        p_elb = p_elb + delta
        p_sh = p_sh + 0.3 * delta

    eul = np.zeros((len(R_hand), 3))
    for i, Rm in enumerate(R_hand):
        eul[i] = R.from_matrix(Rm).as_euler("XYZ", degrees=False)
    for k in range(3):
        eul[:, k] = np.unwrap(eul[:, k])

    q_fa = np.array([[q[3], q[0], q[1], q[2]] for q in R.from_matrix(R_fa).as_quat()])
    q_ua = np.array([[q[3], q[0], q[1], q[2]] for q in R.from_matrix(R_ua).as_quat()])
    return p_hand, eul, g_open, p_elb, q_fa, p_sh, q_ua


def lookat_xyaxes(cam_pos, target, up=(0.0, 0.0, 1.0)):
    """Compute MuJoCo camera xyaxes string looking from cam_pos toward target."""
    z_axis = np.asarray(cam_pos, float) - np.asarray(target, float)
    z_axis /= np.linalg.norm(z_axis)
    x_axis = np.cross(np.asarray(up, float), z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    return " ".join(f"{v:.7f}" for v in np.concatenate([x_axis, y_axis]))


def build_xml(hx, hy, yaw, render_mode=False):
    """Construct the MuJoCo XML for the microwave, physical latch, and dual robot arms."""
    R_mj = RC_CAM.T @ np.diag([1.0, -1.0, -1.0])
    fovy_deg = np.degrees(2.0 * np.arctan((IMG_H / 2.0) / F_CAM))
    xyaxes_main = " ".join(f"{v:.8f}" for v in np.concatenate([R_mj[:, 0], R_mj[:, 1]]))

    # Novel 3/4 oblique viewpoint showing torso, both arms, button press, door swing, and cavity clearly
    novel_pos = np.array([0.76, -0.12, 0.34])
    novel_tgt = np.array([-0.02, 0.54, -0.22])
    xyaxes_novel = lookat_xyaxes(novel_pos, novel_tgt, up=R_TAB @ np.array([0.0, 0.0, 1.0]))

    R_mw = R_TAB @ R.from_euler("z", yaw).as_matrix()
    q_mw = R.from_matrix(R_mw).as_quat()
    q_mw_str = f"{q_mw[3]:.7f} {q_mw[0]:.7f} {q_mw[1]:.7f} {q_mw[2]:.7f}"
    grav = R_TAB @ np.array([0.0, 0.0, -9.81])

    x_right_door = X0_DOOR + W_DOOR
    x_mw_right = 0.405
    y_mw_back = 0.285

    # Bellcrank latch coordinates (in microwave local frame)
    piv_x, piv_y, piv_z = 0.362, BTN_Y_FRONT + 0.025, 0.080
    lever = 0.062
    catch_y_rel = lever
    catch_y_mw = piv_y + catch_y_rel
    catch_z_center = (piv_z - LATCH_OVERLAP) + 0.006

    offsamples = 2 if render_mode else 0
    shadowsize = 1024 if render_mode else 0
    cast_shadow = "true" if render_mode else "false"

    # Visual-only detail geoms on the door (strictly inset within the door slab, included in door mask)
    door_win_cx = X0_DOOR + W_DOOR * 0.485
    door_win_cz = H_DOOR * 0.485
    door_visual_extras = ""
    if render_mode:
        door_visual_extras = f'''
        <!-- Dark tinted microwave window & bezel (strictly inset within door slab) -->
        <geom name="door_bezel" type="box" pos="{door_win_cx:.5f} {Y0_DOOR+0.0005:.5f} {door_win_cz:.5f}"
              size="0.118 0.0012 0.074" rgba="0.80 0.77 0.72 1" contype="0" conaffinity="0"/>
        <geom name="door_window" type="box" pos="{door_win_cx:.5f} {Y0_DOOR+0.0002:.5f} {door_win_cz:.5f}"
              size="0.104 0.0014 0.060" material="mat_glass" contype="0" conaffinity="0"/>
        <geom name="door_window_inner" type="box" pos="{door_win_cx:.5f} {Y0_DOOR+T_DOOR-0.0002:.5f} {door_win_cz:.5f}"
              size="0.104 0.0014 0.060" rgba="0.16 0.18 0.17 1" contype="0" conaffinity="0"/>
        <!-- Two black mechanical latch hooks protruding from inner right edge of door -->
        <geom name="door_hook_top" type="box" pos="{x_right_door-0.010:.5f} {Y0_DOOR+T_DOOR+0.013:.5f} 0.125"
              size="0.004 0.013 0.007" rgba="0.09 0.09 0.10 1" contype="0" conaffinity="0"/>
        <geom name="door_hook_bot" type="box" pos="{x_right_door-0.010:.5f} {Y0_DOOR+T_DOOR+0.013:.5f} 0.068"
              size="0.004 0.013 0.007" rgba="0.09 0.09 0.10 1" contype="0" conaffinity="0"/>'''

    # Extra visual details for microwave interior, control panel, table & backdrop (render_mode only)
    mw_visual_extras = ""
    if render_mode:
        cav_cx = (X0_DOOR + x_right_door) / 2.0
        cav_cy = (Y0_DOOR + 0.03 + y_mw_back) / 2.0
        pan_cx = (x_right_door + x_mw_right) / 2.0
        mw_visual_extras = f'''
      <!-- Interior cavity walls & turntable -->
      <geom name="cav_floor" type="box" pos="{cav_cx:.5f} {cav_cy:.5f} 0.012" size="0.155 0.125 0.004" rgba="0.82 0.78 0.72 1" contype="0" conaffinity="0"/>
      <geom name="cav_ceil" type="box" pos="{cav_cx:.5f} {cav_cy:.5f} {H_DOOR-0.012:.5f}" size="0.155 0.125 0.004" rgba="0.80 0.75 0.68 1" contype="0" conaffinity="0"/>
      <geom name="cav_back" type="box" pos="{cav_cx:.5f} {y_mw_back-0.014:.5f} {H_DOOR/2:.5f}" size="0.155 0.004 0.105" rgba="0.78 0.73 0.66 1" contype="0" conaffinity="0"/>
      <geom name="cav_right" type="box" pos="{x_right_door-0.003:.5f} {cav_cy:.5f} {H_DOOR/2:.5f}" size="0.003 0.125 0.105" rgba="0.84 0.78 0.69 1" contype="0" conaffinity="0"/>
      <geom name="cav_left" type="box" pos="{X0_DOOR+0.008:.5f} {cav_cy:.5f} {H_DOOR/2:.5f}" size="0.004 0.125 0.105" rgba="0.78 0.73 0.67 1" contype="0" conaffinity="0"/>
      <geom name="turntable_ring" type="cylinder" pos="{cav_cx:.5f} {cav_cy:.5f} 0.020" size="0.108 0.005" material="mat_turntable" contype="0" conaffinity="0"/>
      <geom name="turntable_hub" type="cylinder" pos="{cav_cx:.5f} {cav_cy:.5f} 0.027" size="0.016 0.005" rgba="0.82 0.78 0.74 1" contype="0" conaffinity="0"/>
      <!-- Warm interior cavity lamp glow -->
      <light name="cavity_light" pos="{x_right_door-0.025:.5f} {cav_cy-0.02:.5f} 0.15" dir="-1 0.2 -0.4" diffuse="0.95 0.62 0.30" attenuation="1 2 6" castshadow="false"/>
      <!-- Control panel details: black LED display, keypad buttons, orange start button -->
      <geom name="panel_screen" type="box" pos="{pan_cx:.5f} {Y0_DOOR-0.001:.5f} 0.190" size="0.030 0.0015 0.014" rgba="0.06 0.07 0.09 1" contype="0" conaffinity="0"/>
      <geom name="panel_digit" type="box" pos="{pan_cx+0.014:.5f} {Y0_DOOR-0.002:.5f} 0.190" size="0.005 0.001 0.008" rgba="0.75 0.88 1.0 1" contype="0" conaffinity="0"/>
      <geom name="panel_keys" type="box" pos="{pan_cx:.5f} {Y0_DOOR-0.001:.5f} 0.118" size="0.032 0.0012 0.042" rgba="0.76 0.72 0.66 1" contype="0" conaffinity="0"/>
      <geom name="panel_orange" type="box" pos="{pan_cx:.5f} {Y0_DOOR-0.0015:.5f} 0.064" size="0.030 0.0015 0.011" rgba="0.76 0.48 0.34 1" contype="0" conaffinity="0"/>
      <!-- Top instruction stickers -->
      <geom name="sticker_blue" type="box" pos="{x_right_door-0.005:.5f} {Y0_DOOR+0.085:.5f} {H_DOOR+0.0125:.5f}" size="0.058 0.032 0.0005" rgba="0.45 0.56 0.72 1" contype="0" conaffinity="0"/>
      <!-- Studio backdrop curtain behind table -->
      <geom name="backdrop" type="box" pos="0.18 0.48 0.35" size="2.8 0.02 1.4" rgba="0.76 0.76 0.75 1" contype="0" conaffinity="0"/>
      <!-- Microwave outer right wall -->
      <geom name="mw_right_wall" type="box" pos="{x_mw_right+0.003:.5f} {(Y0_DOOR+y_mw_back)/2:.5f} {H_DOOR/2:.5f}" size="0.003 {(y_mw_back-Y0_DOOR)/2:.5f} {H_DOOR/2:.5f}" rgba="0.84 0.81 0.76 1" contype="0" conaffinity="0"/>'''

    def arm_geoms(prefix, sy):
        led_rgba = "0.15 0.95 0.55 1" if sy > 0 else "0.20 0.75 1.0 1"
        gold_cap = ""
        if render_mode:
            gold_cap = f'''
      <geom name="{prefix}_led" type="sphere" pos="-0.024 {-sy*0.014:.4f} -0.025" size="0.006" rgba="{led_rgba}" contype="0" conaffinity="0"/>
      <geom name="{prefix}_j6_cap" type="cylinder" pos="0 {-sy*0.015:.4f} -0.105" euler="1.5708 0 0" size="0.042 0.049" material="mat_gold" contype="0" conaffinity="0"/>'''
        return f'''
      <geom name="{prefix}_wrist" type="cylinder" pos="0 0 -0.036" size="0.035 0.038" material="mat_silver" contype="0" conaffinity="0"/>
      <geom name="{prefix}_cam_clamp" type="box" pos="{0.012+CAM_DX:.4f} {sy*0.038:.4f} -0.036" size="0.018 0.022 0.020" rgba="0.76 0.78 0.80 1" contype="0" conaffinity="0"/>
      <geom name="{prefix}_cam_post" type="box" pos="{-0.004+CAM_DX:.4f} {sy*0.082:.4f} -0.024" size="0.016 0.030 0.016" rgba="0.76 0.78 0.80 1" contype="0" conaffinity="0"/>
      <geom name="{prefix}_cam_head" type="box" pos="{-0.010+CAM_DX:.4f} {sy*0.132:.4f} -0.014" size="0.020 0.032 0.024" rgba="0.80 0.82 0.84 1" contype="0" conaffinity="0"/>
      <geom name="{prefix}_j6" type="cylinder" pos="0 {-sy*0.015:.4f} -0.105" euler="1.5708 0 0" size="0.046 0.048" rgba="0.28 0.14 0.08 1" contype="0" conaffinity="0"/>
      {gold_cap}
      <geom name="{prefix}_neck" type="box" pos="0 {sy*GRIP_DY:.4f} 0.032" size="0.026 0.023 0.034" rgba="0.10 0.10 0.11 1" contype="0" conaffinity="0"/>
      <geom name="{prefix}_knuckle" type="box" pos="0 {sy*GRIP_DY:.4f} 0.082" size="0.046 0.023 0.024" rgba="0.10 0.10 0.11 1" contype="0" conaffinity="0"/>
      <body name="{prefix}_finger_a">
        <joint name="{prefix}_ga" type="slide" axis="1 0 0" damping="1"/>
        <inertial pos="0 0 {TIP_Z:.4f}" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
        <geom name="{prefix}_fa_bar" type="box" pos="0.014 {sy*GRIP_DY:.4f} 0.106" size="0.010 0.015 0.020" rgba="0.10 0.10 0.11 1" contype="0" conaffinity="0"/>
        <geom name="{prefix}_fa_tip" type="capsule" fromto="0.008 {sy*GRIP_DY:.4f} {TIP_Z-0.026:.4f} 0.008 {sy*GRIP_DY:.4f} {TIP_Z-TIP_R:.4f}" size="{TIP_R:.4f}" rgba="0.12 0.12 0.13 1" contype="1" conaffinity="4"/>
      </body>
      <body name="{prefix}_finger_b">
        <joint name="{prefix}_gb" type="slide" axis="-1 0 0" damping="1"/>
        <inertial pos="0 0 {TIP_Z:.4f}" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
        <geom name="{prefix}_fb_bar" type="box" pos="-0.014 {sy*GRIP_DY:.4f} 0.106" size="0.010 0.015 0.020" rgba="0.10 0.10 0.11 1" contype="0" conaffinity="0"/>
        <geom name="{prefix}_fb_tip" type="capsule" fromto="-0.008 {sy*GRIP_DY:.4f} {TIP_Z-0.026:.4f} -0.008 {sy*GRIP_DY:.4f} {TIP_Z-TIP_R:.4f}" size="{TIP_R:.4f}" rgba="0.12 0.12 0.13 1" contype="1" conaffinity="4"/>
      </body>'''

    torso_and_upper = ""
    if render_mode:
        torso_and_upper = f'''
    <!-- Robot torso & head (visible in novel.mp4) -->
    <body name="robot_torso" pos="0.0 -0.02 -0.18">
      <geom name="torso_chest" type="box" pos="0 0 0.06" size="0.15 0.09 0.22" rgba="0.88 0.88 0.87 1" contype="0" conaffinity="0"/>
      <geom name="torso_sh_bar" type="cylinder" pos="0 0 0.18" euler="0 1.5708 0" size="0.055 0.22" rgba="0.30 0.16 0.10 1" contype="0" conaffinity="0"/>
      <geom name="robot_head" type="box" pos="-0.02 0.05 0.34" size="0.075 0.070 0.055" rgba="0.88 0.88 0.87 1" contype="0" conaffinity="0"/>
      <geom name="robot_visor" type="box" pos="-0.02 0.121 0.335" size="0.060 0.005 0.022" rgba="0.08 0.09 0.12 1" contype="0" conaffinity="0"/>
    </body>'''

    xml = f'''<mujoco model="alphabot2_microwave">
  <compiler angle="radian"/>
  <option timestep="0.004" gravity="{grav[0]:.5f} {grav[1]:.5f} {grav[2]:.5f}" integrator="implicitfast" iterations="40"/>
  <visual>
    <global offwidth="{IMG_W}" offheight="{IMG_H}"/>
    <quality offsamples="{offsamples}" shadowsize="{shadowsize}"/>
    <headlight ambient="0.32 0.32 0.32" diffuse="0.35 0.35 0.35" specular="0.15 0.15 0.15"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.78 0.78 0.77" rgb2="0.62 0.62 0.61" width="64" height="64"/>
    <material name="mat_shell" rgba="0.86 0.83 0.78 1" specular="0.35" shininess="0.5"/>
    <material name="mat_glass" rgba="0.14 0.17 0.16 1" specular="0.7" shininess="0.85"/>
    <material name="mat_turntable" rgba="0.88 0.85 0.80 0.88" specular="0.6" shininess="0.8"/>
    <material name="mat_silver" rgba="0.72 0.74 0.76 1" specular="0.45" shininess="0.6"/>
    <material name="mat_gold" rgba="0.74 0.64 0.36 1" specular="0.7" shininess="0.75"/>
  </asset>
  <default>
    <geom friction="0.35 0.005 0.0001" solref="0.006 1" solimp="0.92 0.98 0.001"/>
  </default>
  <worldbody>
    <light pos="0.1 -0.35 1.15" dir="-0.05 0.45 -1.0" diffuse="0.65 0.65 0.63" specular="0.25 0.25 0.25" castshadow="{cast_shadow}"/>
    <light pos="-0.5 0.2 0.9" dir="0.5 0.2 -1.0" diffuse="0.25 0.25 0.25" castshadow="false"/>
    <camera name="main" pos="{CPOS_CAM[0]:.6f} {CPOS_CAM[1]:.6f} {CPOS_CAM[2]:.6f}" xyaxes="{xyaxes_main}" fovy="{fovy_deg:.6f}"/>
    <camera name="novel" pos="{novel_pos[0]:.5f} {novel_pos[1]:.5f} {novel_pos[2]:.5f}" xyaxes="{xyaxes_novel}" fovy="48"/>

    {torso_and_upper}

    <body name="microwave" pos="{hx:.6f} {hy:.6f} {HZ_DOOR:.6f}" quat="{q_mw_str}">
      <!-- White studio table -->
      <geom name="table" type="box" pos="0.18 -0.10 -0.025" size="1.1 0.85 0.020" rgba="0.72 0.73 0.72 1" contype="0" conaffinity="0"/>
      <!-- Microwave outer shell -->
      <geom name="mw_roof" type="box" pos="{(X0_DOOR+x_mw_right)/2:.5f} {(Y0_DOOR+0.003+y_mw_back)/2:.5f} {H_DOOR+0.006:.5f}" size="{(x_mw_right-X0_DOOR)/2:.5f} {(y_mw_back-Y0_DOOR-0.003)/2:.5f} 0.006" material="mat_shell" contype="0" conaffinity="0"/>
      <geom name="mw_bottom" type="box" pos="{(X0_DOOR+x_mw_right)/2:.5f} {(Y0_DOOR+0.015+y_mw_back)/2:.5f} -0.005" size="{(x_mw_right-X0_DOOR)/2:.5f} {(y_mw_back-Y0_DOOR-0.015)/2:.5f} 0.005" rgba="0.82 0.79 0.74 1" contype="0" conaffinity="0"/>
      <geom name="mw_left" type="box" pos="{X0_DOOR-0.005:.5f} {(Y0_DOOR+0.005+y_mw_back)/2:.5f} {H_DOOR/2:.5f}" size="0.005 {(y_mw_back-Y0_DOOR-0.005)/2:.5f} {H_DOOR/2:.5f}" rgba="0.84 0.81 0.76 1" contype="0" conaffinity="0"/>
      <geom name="mw_back" type="box" pos="{(X0_DOOR+x_mw_right)/2:.5f} {y_mw_back:.5f} {H_DOOR/2:.5f}" size="{(x_mw_right-X0_DOOR)/2:.5f} 0.008 {H_DOOR/2:.5f}" rgba="0.78 0.75 0.70 1" contype="0" conaffinity="0"/>
      <geom name="mw_panel_top" type="box" pos="{(x_right_door+x_mw_right)/2:.5f} {(Y0_DOOR+y_mw_back)/2:.5f} {(0.055+H_DOOR)/2:.5f}" size="{(x_mw_right-x_right_door)/2:.5f} {(y_mw_back-Y0_DOOR)/2:.5f} {(H_DOOR-0.055)/2:.5f}" rgba="0.85 0.82 0.77 1" contype="4" conaffinity="1"/>
      <geom name="mw_panel_back" type="box" pos="{(x_right_door+x_mw_right)/2:.5f} {(BTN_Y_FRONT+0.030+y_mw_back)/2:.5f} 0.027" size="{(x_mw_right-x_right_door)/2:.5f} {(y_mw_back-BTN_Y_FRONT-0.030)/2:.5f} 0.027" rgba="0.84 0.81 0.76 1" contype="0" conaffinity="0"/>
      {mw_visual_extras}

      <!-- Hinged microwave door with opening torsion spring and damping -->
      <body name="door" pos="0 0 0">
        <joint name="door_hinge" type="hinge" axis="0 0 -1" pos="0 0 0"
               limited="true" range="-0.002 {THETA_MAX:.5f}"
               stiffness="{K_OPEN:.5f}" springref="{THETA_EQ:.5f}" damping="{C_HINGE:.5f}" frictionloss="{FRIC_HINGE:.5f}"/>
        <inertial pos="{X0_DOOR+W_DOOR/2:.5f} {Y0_DOOR+T_DOOR/2:.5f} {H_DOOR/2:.5f}" mass="{M_DOOR:.4f}" diaginertia="{I_DOOR:.5f} {I_DOOR:.5f} {I_DOOR:.5f}"/>
        <geom name="door_geom" type="box" pos="{X0_DOOR+W_DOOR/2:.5f} {Y0_DOOR+T_DOOR/2:.5f} {H_DOOR/2:.5f}"
              size="{W_DOOR/2:.5f} {T_DOOR/2:.5f} {H_DOOR/2:.5f}" rgba="0.86 0.83 0.78 1" contype="4" conaffinity="1"/>
        {door_visual_extras}
        <!-- Internal door latch striker (bit 2: collides only with internal bellcrank catch) -->
        <geom name="door_striker" type="sphere" pos="{piv_x:.5f} {catch_y_mw+0.011:.5f} {piv_z-0.004:.5f}"
              size="0.004" rgba="0.1 0.1 0.1 0" contype="2" conaffinity="2" friction="0.01 0.001 0.0001"/>
      </body>

      <!-- Physical 1-DOF self-locking bellcrank latch and push-button -->
      <body name="button_latch" pos="{piv_x:.5f} {piv_y:.5f} {piv_z:.5f}">
        <joint name="latch_hinge" type="hinge" axis="1 0 0" pos="0 0 0"
               limited="true" range="0.0 0.50"
               stiffness="{K_LATCH:.5f}" springref="-0.04" damping="0.004"/>
        <inertial pos="0 0.02 -0.02" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
        <geom name="push_button" type="box" pos="0 -0.017 {0.018-piv_z:.5f}" size="0.036 0.008 0.024"
              rgba="0.80 0.77 0.72 1" contype="4" conaffinity="1"/>
        {f'<geom name="push_button_cap" type="box" pos="0 -0.027 {0.018-piv_z:.5f}" size="0.034 0.006 0.022" rgba="0.84 0.81 0.76 1" contype="0" conaffinity="0"/>' if render_mode else ''}
        <geom name="latch_catch_back" type="box" pos="0 {catch_y_rel+0.003:.5f} {catch_z_center-piv_z:.5f}"
              size="0.020 0.003 0.006" rgba="0.2 0.2 0.2 0" contype="2" conaffinity="2" friction="0.01 0.001 0.0001"/>
        <geom name="latch_catch_ramp" type="box" pos="0 {catch_y_rel-0.004:.5f} {catch_z_center-piv_z+0.003:.5f}"
              euler="0.70 0 0" size="0.020 0.009 0.003" rgba="0.2 0.2 0.2 0" contype="2" conaffinity="2" friction="0.01 0.001 0.0001"/>
      </body>
    </body>

    <!-- Articulated upper-arm & forearm visual/occlusion links (driven by 7-DOF FK) -->
    <body name="left_forearm" mocap="true" pos="-0.2 0.2 -0.2">
      <geom name="lfa_cyl" type="capsule" fromto="0 0 0 -0.28 0 0" size="0.046" rgba="0.28 0.14 0.08 1" contype="0" conaffinity="0"/>
    </body>
    <body name="right_forearm" mocap="true" pos="0.2 0.2 -0.2">
      <geom name="rfa_cyl" type="capsule" fromto="0 0 0 -0.28 0 0" size="0.046" rgba="0.28 0.14 0.08 1" contype="0" conaffinity="0"/>
    </body>
    <body name="left_upperarm" mocap="true" pos="-0.2 0.0 0.0">
      <geom name="lua_cyl" type="capsule" fromto="0 0 0 -0.27 0 0" size="0.048" rgba="0.30 0.16 0.10 1" contype="0" conaffinity="0"/>
    </body>
    <body name="right_upperarm" mocap="true" pos="0.2 0.0 0.0">
      <geom name="rua_cyl" type="capsule" fromto="0 0 0 -0.27 0 0" size="0.048" rgba="0.30 0.16 0.10 1" contype="0" conaffinity="0"/>
    </body>

    <!-- Left Robot Hand (6-DOF servo + 2 parallel sliding finger jaws) -->
    <body name="left_hand" pos="-0.25 0.37 -0.28">
      <joint name="lh_x" type="slide" axis="1 0 0" damping="15"/>
      <joint name="lh_y" type="slide" axis="0 1 0" damping="15"/>
      <joint name="lh_z" type="slide" axis="0 0 1" damping="15"/>
      <joint name="lh_rx" type="hinge" axis="1 0 0" damping="2"/>
      <joint name="lh_ry" type="hinge" axis="0 1 0" damping="2"/>
      <joint name="lh_rz" type="hinge" axis="0 0 1" damping="2"/>
      <inertial pos="0 0 0.05" mass="0.8" diaginertia="0.002 0.002 0.002"/>
      {arm_geoms("lh", +1.0)}
    </body>

    <!-- Right Robot Hand -->
    <body name="right_hand" pos="0.16 0.37 -0.29">
      <joint name="rh_x" type="slide" axis="1 0 0" damping="15"/>
      <joint name="rh_y" type="slide" axis="0 1 0" damping="15"/>
      <joint name="rh_z" type="slide" axis="0 0 1" damping="15"/>
      <joint name="rh_rx" type="hinge" axis="1 0 0" damping="2"/>
      <joint name="rh_ry" type="hinge" axis="0 1 0" damping="2"/>
      <joint name="rh_rz" type="hinge" axis="0 0 1" damping="2"/>
      <inertial pos="0 0 0.05" mass="0.8" diaginertia="0.002 0.002 0.002"/>
      {arm_geoms("rh", -1.0)}
    </body>
  </worldbody>

  <actuator>
    <position joint="lh_x" kp="{KP_ARM}" kv="{KV_ARM}"/>
    <position joint="lh_y" kp="{KP_ARM}" kv="{KV_ARM}"/>
    <position joint="lh_z" kp="{KP_ARM}" kv="{KV_ARM}"/>
    <position joint="lh_rx" kp="400" kv="20"/>
    <position joint="lh_ry" kp="400" kv="20"/>
    <position joint="lh_rz" kp="400" kv="20"/>
    <position joint="lh_ga" kp="500" kv="20"/>
    <position joint="lh_gb" kp="500" kv="20"/>
    <position joint="rh_x" kp="{KP_ARM}" kv="{KV_ARM}"/>
    <position joint="rh_y" kp="{KP_ARM}" kv="{KV_ARM}"/>
    <position joint="rh_z" kp="{KP_ARM}" kv="{KV_ARM}"/>
    <position joint="rh_rx" kp="400" kv="20"/>
    <position joint="rh_ry" kp="400" kv="20"/>
    <position joint="rh_rz" kp="400" kv="20"/>
    <position joint="rh_ga" kp="500" kv="20"/>
    <position joint="rh_gb" kp="500" kv="20"/>
  </actuator>
</mujoco>'''
    return xml


def simulate(in_dir, out_dir, render=False):
    os.makedirs(out_dir, exist_ok=True)
    mask0_path = os.path.join(in_dir, "mask_door.png")
    rob_path = os.path.join(in_dir, "robot.npz")

    m0 = cv2.imread(mask0_path, cv2.IMREAD_GRAYSCALE)
    if m0 is None:
        raise FileNotFoundError(f"Could not read {mask0_path}")
    rob = np.load(rob_path)

    # 1. Fit microwave start pose on table from frame-0 mask
    hx, hy, yaw = fit_start_pose(m0 > 127)

    # 2. Extract robot trajectories from robot.npz
    ts = rob["t"]
    N = len(ts)
    pL, eulL, gL, p_elb_L, q_fa_L, p_sh_L, q_ua_L = extract_arm_trajectories(rob, "left")
    pR, eulR, gR, p_elb_R, q_fa_R, p_sh_R, q_ua_R = extract_arm_trajectories(rob, "right")

    offL = np.array([-0.25, 0.37, -0.28])
    offR = np.array([0.16, 0.37, -0.29])
    ctrls = np.zeros((N, 16), dtype=np.float64)
    for i in range(N):
        ctrls[i] = [
            pL[i, 0] - offL[0], pL[i, 1] - offL[1], pL[i, 2] - offL[2],
            eulL[i, 0], eulL[i, 1], eulL[i, 2], gL[i], gL[i],
            pR[i, 0] - offR[0], pR[i, 1] - offR[1], pR[i, 2] - offR[2],
            eulR[i, 0], eulR[i, 1], eulR[i, 2], gR[i], gR[i],
        ]

    # 3. Single forward physics simulation run from frame 0 to frame N-1
    xml_seg = build_xml(hx, hy, yaw, render_mode=False)
    model = mujoco.MjModel.from_xml_string(xml_seg)
    data = mujoco.MjData(model)

    data.qpos[0] = 0.0  # door closed
    data.qpos[1] = 0.0  # latch engaged
    data.qpos[2:18] = ctrls[0]
    data.ctrl[:] = ctrls[0]

    def set_visual_links(d, f):
        d.mocap_pos[0] = p_elb_L[f]
        d.mocap_quat[0] = q_fa_L[f]
        d.mocap_pos[1] = p_elb_R[f]
        d.mocap_quat[1] = q_fa_R[f]
        d.mocap_pos[2] = p_sh_L[f]
        d.mocap_quat[2] = q_ua_L[f]
        d.mocap_pos[3] = p_sh_R[f]
        d.mocap_quat[3] = q_ua_R[f]

    set_visual_links(data, 0)
    mujoco.mj_forward(model, data)

    ren_seg = mujoco.Renderer(model, height=IMG_H, width=IMG_W)
    ren_seg.enable_segmentation_rendering()
    ren_seg.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
    ren_seg.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
    door_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "door_geom"))
    geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)

    masks = np.zeros((N, IMG_H, IMG_W), dtype=bool)
    qpos_hist = np.zeros((N, model.nq), dtype=np.float64) if render else None

    for f in range(N):
        if f > 0:
            dt_frame = max(1e-4, float(ts[f] - ts[f - 1]))
            n_sub = max(1, int(round(dt_frame / model.opt.timestep)))
            c0, c1 = ctrls[f - 1], ctrls[f]
            for s in range(1, n_sub + 1):
                alpha = s / n_sub
                data.ctrl[:] = c0 * (1.0 - alpha) + c1 * alpha
                mujoco.mj_step(model, data)
        set_visual_links(data, f)
        mujoco.mj_forward(model, data)
        if qpos_hist is not None:
            qpos_hist[f] = data.qpos
        ren_seg.update_scene(data, camera="main")
        seg = ren_seg.render()
        masks[f] = (seg[:, :, 1] == geom_type) & (seg[:, :, 0] == door_gid)

    ren_seg.close()
    np.savez_compressed(os.path.join(out_dir, "masks.npz"), door=masks)

    # 4. Optional high-quality RGB video rendering from recorded camera and novel viewpoint
    if render:
        import imageio
        xml_rgb = build_xml(hx, hy, yaw, render_mode=True)
        m_rgb = mujoco.MjModel.from_xml_string(xml_rgb)
        d_rgb = mujoco.MjData(m_rgb)
        cav_light_id = mujoco.mj_name2id(m_rgb, mujoco.mjtObj.mjOBJ_LIGHT, "cavity_light")
        ren_rgb = mujoco.Renderer(m_rgb, height=IMG_H, width=IMG_W)

        w_cam = imageio.get_writer(
            os.path.join(out_dir, "camera.mp4"), fps=10, codec="libx264", macro_block_size=16
        )
        w_nov = imageio.get_writer(
            os.path.join(out_dir, "novel.mp4"), fps=10, codec="libx264", macro_block_size=16
        )
        for f in range(N):
            d_rgb.qpos[:] = qpos_hist[f]
            set_visual_links(d_rgb, f)
            # Cavity interior lamp turns on physically when latch switch is depressed or door is ajar
            lamp_on = (d_rgb.qpos[0] > 0.015) or (d_rgb.qpos[1] > 0.04)
            m_rgb.light_diffuse[cav_light_id] = [0.95, 0.62, 0.30] if lamp_on else [0.02, 0.02, 0.02]
            mujoco.mj_forward(m_rgb, d_rgb)

            ren_rgb.update_scene(d_rgb, camera="main")
            w_cam.append_data(ren_rgb.render())

            ren_rgb.update_scene(d_rgb, camera="novel")
            w_nov.append_data(ren_rgb.render())

        w_cam.close()
        w_nov.close()
        ren_rgb.close()


def main():
    parser = argparse.ArgumentParser(description="AlphaBot 2 microwave physics simulator")
    parser.add_argument("in_dir", help="Input directory containing first.png, mask_door.png, robot.npz")
    parser.add_argument("out_dir", help="Output directory for masks.npz (and camera.mp4, novel.mp4)")
    parser.add_argument("--render", action="store_true", help="Also render camera.mp4 and novel.mp4")
    args = parser.parse_args()
    simulate(args.in_dir, args.out_dir, render=args.render)


if __name__ == "__main__":
    main()
