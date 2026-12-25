#!/usr/bin/env python3
"""Physics-based 3D MuJoCo simulator for the Moss robot arm & wooden tea box scene.

Usage:
    python sim.py IN OUT [--render]
"""
import os

# Configure headless CPU EGL rendering and single-thread execution before native imports.
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("LP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import numpy as np
import cv2
import mujoco
from scipy.optimize import least_squares

# Calibrated static camera, 5-DOF + 2-jaw Moss arm kinematics, and wooden tea box dimensions (SI meters / radians).
CALIB = {
    "fovy": 37.94877783389554,
    "cam_pos": [-0.24599727984046976, -0.5706455897753072, 0.0829566955183097],
    "cam_eul": [-0.21438178157368784, -0.0009195518127312968, 0.008400446143502889],
    "z1": 0.07345741769303449,
    "f1": 0.003069119099958112,
    "L1": 0.135,
    "L2": 0.133,
    "L_tip": 0.1288234446723938,
    "d_tip": 0.05189030480007933,
    "lat_grip": -0.025,
    "psi0": 3.902895491183944,
    "d1_off": -0.01627197133095687,
    "d2_off": -0.13250358490904401,
    "d3_off": 0.03829971395467529,
    "W_box": 0.3227851794810001,
    "D_box": 0.08612607986264355,
    "H_box": 0.20152075758504676,
    "wall_t": 0.016,
    "recess": 0.0002,
    "z_d_bot": 0.1055016451277531,
    "z_d_top": 0.19793910035326773,
    "z_c_bot": 0.006416848484536003,
    "z_c_top": 0.09604021683859394,
    "loop_x_frac": 0.53,
}

# Fitted physical material, mass/CoM, contact, and servo linkage parameters.
PHYS = {
    "loop_len": 0.0212,
    "loop_half_w": 0.0024,
    "l1_frac": 0.30,
    "mu_table": 0.180,
    "mu_torsion": 0.0010,
    "foot_inset": 0.065,
    "mu_grip": 1.8,
    "box_mass": 0.76,
    "box_com_y_frac": 0.41,
    "bin_mass": 0.26,
    "r_com": 0.054,
    "alpha_com_deg": 53.5,
    "door_max_deg": 60.0,
    "hinge_damp": 0.029,
    "hinge_fric": 0.0003,
    "catch_interf": -0.0001,
    "catch_solref": 0.008,
    "mu_catch": 0.25,
    "mu_jam": 0.90,
    "pin_z_k": 25.0,
    "pin_x_k": 25.0,
    "grip_scale": 0.85,
    "grip_preload_deg": 4.20,
}

R_CAM0 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def _rotx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def make_camera_projector(u=CALIB):
    R_cam = _rotz(u["cam_eul"][0]) @ R_CAM0 @ _rotx(u["cam_eul"][1]) @ _rotz(u["cam_eul"][2])
    f_px = 240.0 / np.tan(0.5 * np.deg2rad(u["fovy"]))
    cpos = np.asarray(u["cam_pos"], dtype=np.float64)

    def proj(Pw):
        Pc = (Pw - cpos) @ R_cam
        d = np.maximum(-Pc[..., 2], 1e-4)
        return np.stack([320.0 + f_px * (Pc[..., 0] / d), 240.0 - f_px * (Pc[..., 1] / d)], axis=-1)

    return proj, R_cam


def _intersect_lines(l1, l2):
    p = np.cross(l1, l2)
    return p[:2] / p[2]


def fit_quad_from_mask(mask, is_cyan=False):
    """Extract the 4 perspective corners [TL, TR, BR, BL] of a door panel silhouette."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = max(cnts, key=cv2.contourArea)[:, 0, :].astype(np.float64)
    xmin, ymin = pts.min(axis=0)
    xmax, ymax = pts.max(axis=0)
    w = max(1.0, xmax - xmin)
    left_pts = pts[(pts[:, 0] < xmin + 8) & (pts[:, 1] > ymin + 12) & (pts[:, 1] < ymax - 12)]
    if is_cyan:
        right_pts = pts[(pts[:, 0] > xmax - 9) & (pts[:, 1] > ymin + 25) & (pts[:, 1] < ymax - 48)]
        top_pts = np.array(
            [[x, pts[pts[:, 0] == x, 1].min()] for x in range(int(xmin) + 6, int(xmin + 0.45 * w)) if np.any(pts[:, 0] == x)],
            dtype=np.float64,
        )
    else:
        right_pts = pts[(pts[:, 0] > xmax - 8) & (pts[:, 1] > ymin + 15) & (pts[:, 1] < ymax - 10)]
        top_pts = np.array(
            [
                [x, pts[pts[:, 0] == x, 1].min()]
                for x in range(int(xmin) + 6, int(xmax) - 6)
                if not (0.35 < (x - xmin) / w < 0.82) and np.any(pts[:, 0] == x)
            ],
            dtype=np.float64,
        )
    bot_pts = np.array(
        [[x, pts[pts[:, 0] == x, 1].max()] for x in range(int(xmin) + 8, int(xmax) - 8) if np.any(pts[:, 0] == x)],
        dtype=np.float64,
    )

    if len(left_pts) < 3:
        left_pts = pts[pts[:, 0] <= np.percentile(pts[:, 0], 15)]
    if len(right_pts) < 3:
        right_pts = pts[pts[:, 0] >= np.percentile(pts[:, 0], 85)]
    if len(top_pts) < 3:
        top_pts = pts[pts[:, 1] <= np.percentile(pts[:, 1], 15)]
    if len(bot_pts) < 3:
        bot_pts = pts[pts[:, 1] >= np.percentile(pts[:, 1], 85)]

    def fit_line(P):
        m = P.mean(axis=0)
        _, _, vt = np.linalg.svd(P - m, full_matrices=False)
        n = vt[-1]
        return np.array([n[0], n[1], -np.dot(n, m)])

    Lt, Lr, Lb, Ll = fit_line(top_pts), fit_line(right_pts), fit_line(bot_pts), fit_line(left_pts)
    return np.array([
        _intersect_lines(Lt, Ll),
        _intersect_lines(Lt, Lr),
        _intersect_lines(Lb, Lr),
        _intersect_lines(Lb, Ll),
    ])


def estimate_initial_pose(first_bgr, mask_door_bool, u=CALIB):
    """Fit initial 3D tea-box table pose (xb, yb, yaw, door_angle0) to first.png and mask_door.png."""
    door_quad = fit_quad_from_mask(mask_door_bool, is_cyan=False)
    proj, _ = make_camera_projector(u)

    xmin_box = max(0, int(round(min(door_quad[0, 0], door_quad[3, 0]))) - 40)
    xmax_box = min(first_bgr.shape[1], int(round(max(door_quad[1, 0], door_quad[2, 0]))) + 15)
    ymin_cyan = max(0, int(round(min(door_quad[2, 1], door_quad[3, 1]))) - 20)

    sub = first_bgr[:, xmin_box:xmax_box].astype(np.int16)
    has_cyan = False
    cyan_quad = None
    if sub.size > 0:
        b, _, r = cv2.split(sub)
        mk_cyan = ((b - r) > 50) & (b > 85) & (np.arange(first_bgr.shape[0])[:, None] > ymin_cyan)
        num, labels, stats, _ = cv2.connectedComponentsWithStats(mk_cyan.astype(np.uint8))
        if num > 1 and stats[1:, cv2.CC_STAT_AREA].max() > 1500:
            best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            mk_cyan_full = np.zeros(first_bgr.shape[:2], dtype=bool)
            mk_cyan_full[:, xmin_box:xmax_box] = labels == best
            cyan_quad = fit_quad_from_mask(mk_cyan_full, is_cyan=True)
            has_cyan = True

    W, wt, rec = u["W_box"], u["wall_t"], u["recess"]
    H_d = u["z_d_top"] - u["z_d_bot"]

    def residuals(x):
        xb, yb, yaw, th0 = x
        ex = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        ey = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        ez = np.array([0.0, 0.0, 1.0])
        O = np.array([xb, yb, 0.0])
        door_up = -np.sin(th0) * ey + np.cos(th0) * ez
        hL = O + wt * ex + rec * ey + u["z_d_bot"] * ez
        hR = O + (W - wt) * ex + rec * ey + u["z_d_bot"] * ez
        d3 = np.stack([hL + H_d * door_up, hR + H_d * door_up, hR, hL])
        res = [(proj(d3) - door_quad).ravel() * 3.0]
        if has_cyan:
            c3 = np.stack([
                O + wt * ex + rec * ey + u["z_c_top"] * ez,
                O + (W - wt) * ex + rec * ey + u["z_c_top"] * ez,
                O + (W - wt) * ex + rec * ey + u["z_c_bot"] * ez,
                O + wt * ex + rec * ey + u["z_c_bot"] * ez,
            ])
            res.append((proj(c3) - cyan_quad).ravel() * 0.8)
        res.append(np.array([th0 * 10.0]))
        return np.concatenate(res)

    sol = least_squares(
        residuals,
        [-0.285, -0.17, np.deg2rad(79.0), 0.0],
        bounds=([-0.75, -0.55, -0.5, 0.0], [0.25, 0.35, 3.0, 1.2]),
    )
    return sol.x


def make_procedural_textures():
    """Generate deterministic in-memory 2D RGB wood, cyan panel, and MDF textures."""
    rng = np.random.default_rng(42)
    H, W = 256, 256
    y = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]

    # 1. Warm pine outer wood grain
    grain = (
        0.50 * np.sin(2.0 * np.pi * (14.0 * x + 0.35 * np.sin(2.0 * np.pi * 2.0 * y)))
        + 0.30 * np.sin(2.0 * np.pi * (31.0 * x + 0.20 * np.cos(2.0 * np.pi * 3.0 * y)))
        + 0.20 * np.sin(2.0 * np.pi * 67.0 * x)
    )
    noise = cv2.GaussianBlur(rng.normal(0.0, 1.0, (H, W)).astype(np.float32), (3, 25), 0)
    g = 0.055 * grain + 0.035 * noise
    tex_pine = (
        np.stack([
            np.clip(0.67 + g * 0.95, 0.0, 1.0),
            np.clip(0.56 + g * 0.85, 0.0, 1.0),
            np.clip(0.43 + g * 0.72, 0.0, 1.0),
        ], axis=-1) * 255.0
    ).astype(np.uint8)

    # 2. Upper door light fine-grain wood
    grain_d = (
        0.55 * np.sin(2.0 * np.pi * (9.0 * y + 0.25 * np.sin(2.0 * np.pi * 1.5 * x)))
        + 0.30 * np.sin(2.0 * np.pi * 23.0 * y)
    )
    noise_d = cv2.GaussianBlur(rng.normal(0.0, 1.0, (H, W)).astype(np.float32), (21, 3), 0)
    gd = 0.028 * grain_d + 0.018 * noise_d
    tex_door = (
        np.stack([
            np.clip(0.66 + gd - 0.03 * y, 0.0, 1.0),
            np.clip(0.59 + gd * 0.9 - 0.03 * y, 0.0, 1.0),
            np.clip(0.50 + gd * 0.8 - 0.02 * y, 0.0, 1.0),
        ], axis=-1) * 255.0
    ).astype(np.uint8)

    # 3. Lower turquoise-cyan door with subtle "Tea box" lettering
    cyan_base = np.zeros((H, W, 3), dtype=np.float32)
    cyan_base[:, :, 0] = 0.33 - 0.02 * y[:, 0][:, None]
    cyan_base[:, :, 1] = 0.69 - 0.02 * y[:, 0][:, None]
    cyan_base[:, :, 2] = 0.80 - 0.02 * y[:, 0][:, None]
    tex_cyan = (np.clip(cyan_base, 0.0, 1.0) * 255.0).astype(np.uint8)
    txt_layer = np.zeros((H, W), dtype=np.uint8)
    cv2.putText(txt_layer, "Tea box", (56, 146), cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 1.15, 255, 2, cv2.LINE_AA)
    txt_blur = cv2.GaussianBlur(txt_layer, (3, 3), 0).astype(np.float32) / 255.0
    for c_i, tgt in enumerate([165.0, 208.0, 224.0]):
        tex_cyan[:, :, c_i] = np.clip(
            tex_cyan[:, :, c_i] * (1.0 - 0.28 * txt_blur) + tgt * (0.28 * txt_blur), 0, 255
        ).astype(np.uint8)

    # 4. Dark brown inner 3-compartment MDF hopper
    Hm, Wm = 128, 128
    nm = cv2.GaussianBlur(rng.normal(0.0, 1.0, (Hm, Wm)).astype(np.float32), (7, 7), 0) * 0.02
    tex_mdf = (
        np.stack([
            np.clip(0.39 + nm, 0.0, 1.0),
            np.clip(0.26 + nm * 0.8, 0.0, 1.0),
            np.clip(0.18 + nm * 0.6, 0.0, 1.0),
        ], axis=-1) * 255.0
    ).astype(np.uint8)

    return {
        "tex_pine": tex_pine,
        "tex_door": tex_door,
        "tex_cyan": tex_cyan,
        "tex_mdf": tex_mdf,
    }


def upload_textures_to_model(m, tex_dict):
    for tname, arr in tex_dict.items():
        tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TEXTURE, tname)
        if tid < 0:
            continue
        adr = m.tex_adr[tid]
        h, w = m.tex_height[tid], m.tex_width[tid]
        nc = m.tex_nchannel[tid] if hasattr(m, "tex_nchannel") else 3
        resized = cv2.resize(arr, (w, h), interpolation=cv2.INTER_AREA)
        nbytes = h * w * nc
        m.tex_data[adr:adr + nbytes] = resized[:, :, :nc].ravel()


def build_scene_xml(pose0, p=PHYS, u=CALIB):
    xb, yb, yaw, _ = pose0
    _, R_cam = make_camera_projector(u)
    xyaxes = f"{R_cam[0,0]} {R_cam[1,0]} {R_cam[2,0]} {R_cam[0,1]} {R_cam[1,1]} {R_cam[2,1]}"
    cpos_str = f"{u['cam_pos'][0]} {u['cam_pos'][1]} {u['cam_pos'][2]}"
    psi0_deg, d1_deg, d2_deg, d3_deg = map(np.rad2deg, [u["psi0"], u["d1_off"], u["d2_off"], u["d3_off"]])

    W, D, H = u["W_box"], u["D_box"], u["H_box"]
    wt, rec = u["wall_t"], u["recess"]
    Wd = (W - 2.0 * wt) / 2.0
    Hd = (u["z_d_top"] - u["z_d_bot"]) / 2.0
    Hc = (u["z_c_top"] - u["z_c_bot"]) / 2.0
    td = 0.004

    lx = u["loop_x_frac"] * W - W / 2.0
    lp, lw = p["loop_len"], p["loop_half_w"]
    L1 = lp * p["l1_frac"]
    L2 = lp - L1

    L_tip = u["L_tip"]
    L_jaw = 0.084
    x_pivot = L_tip - L_jaw
    z_pivot = 0.0150

    mu_table = p["mu_table"]
    mu_grip = p["mu_grip"]
    box_mass, bin_mass = p["box_mass"], p["bin_mass"]
    y_com_bin = p["r_com"] * np.sin(np.deg2rad(p["alpha_com_deg"]))
    z_com_bin = p["r_com"] * np.cos(np.deg2rad(p["alpha_com_deg"]))
    z_rc = u["z_d_top"] - 0.0010 + np.sqrt(max(1e-6, 0.0034**2 - 0.0024**2)) - p["catch_interf"]
    foot_inset = p["foot_inset"]

    # Elevated front-right 3/4 novel viewpoint showing 3D arm, pinch grasp, 3-compartment bin, and table motion.
    cam_nov_pos = np.array([0.21, -0.48, 0.39])
    nov_target = np.array([-0.15, -0.09, 0.12])
    nov_fwd = nov_target - cam_nov_pos
    nov_fwd /= np.linalg.norm(nov_fwd)
    nov_right = np.cross(nov_fwd, np.array([0.0, 0.0, 1.0]))
    nov_right /= np.linalg.norm(nov_right)
    nov_up = np.cross(nov_right, nov_fwd)
    nov_xyaxes = f"{nov_right[0]} {nov_right[1]} {nov_right[2]} {nov_up[0]} {nov_up[1]} {nov_up[2]}"

    return f"""
    <mujoco model="teabox_moss_sim">
      <compiler angle="degree"/>
      <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="10"/>
      <visual>
        <global offwidth="640" offheight="480"/>
        <quality shadowsize="2048"/>
        <headlight ambient="0.35 0.36 0.39" diffuse="0.25 0.26 0.28" specular="0.07 0.07 0.07"/>
      </visual>
      <default><geom solref="0.005 1.0" solimp="0.93 0.98 0.001"/></default>

      <asset>
        <texture name="sky" type="skybox" builtin="gradient" rgb1="0.76 0.79 0.84" rgb2="0.60 0.63 0.68" width="256" height="256"/>
        <texture name="tex_pine" type="2d" builtin="flat" rgb1="0.68 0.56 0.43" width="256" height="256"/>
        <texture name="tex_door" type="2d" builtin="flat" rgb1="0.66 0.59 0.50" width="256" height="256"/>
        <texture name="tex_cyan" type="2d" builtin="flat" rgb1="0.32 0.69 0.80" width="256" height="256"/>
        <texture name="tex_mdf"  type="2d" builtin="flat" rgb1="0.39 0.26 0.18" width="128" height="128"/>

        <material name="mat_table" rgba="0.11 0.12 0.135 1" specular="0.40" shininess="0.34" reflectance="0.10"/>
        <material name="mat_pine" texture="tex_pine" texrepeat="1 1" specular="0.09" shininess="0.14"/>
        <material name="mat_door" texture="tex_door" texrepeat="1 1" specular="0.08" shininess="0.12"/>
        <material name="mat_cyan" texture="tex_cyan" texrepeat="1 1" specular="0.12" shininess="0.18"/>
        <material name="mat_mdf"  texture="tex_mdf"  texrepeat="1 1" specular="0.04" shininess="0.10"/>
        <material name="mat_strap" rgba="0.91 0.89 0.86 1" specular="0.06" shininess="0.08"/>
        <material name="mat_alu_blk" rgba="0.10 0.105 0.115 1" specular="0.38" shininess="0.42"/>
        <material name="mat_servo" rgba="0.075 0.08 0.09 1" specular="0.25" shininess="0.28"/>
        <material name="mat_silver" rgba="0.78 0.80 0.83 1" specular="0.68" shininess="0.62"/>
        <material name="mat_orange" rgba="0.83 0.33 0.13 1" specular="0.18" shininess="0.18"/>
        <material name="mat_wall_main" rgba="0.77 0.80 0.84 1" specular="0.02" shininess="0.05"/>
        <material name="mat_wall_recess" rgba="0.69 0.72 0.76 1" specular="0.02" shininess="0.05"/>
        <material name="mat_wall_side" rgba="0.60 0.63 0.67 1" specular="0.02" shininess="0.05"/>
        <material name="mat_pot" rgba="0.07 0.075 0.085 1" specular="0.28" shininess="0.30"/>
        <material name="mat_leaf" rgba="0.12 0.23 0.13 1" specular="0.20" shininess="0.25"/>
      </asset>

      <worldbody>
        <!-- Overhead shadow key light casts clean grounding shadows onto table without wall stair-stepping -->
        <light pos="-0.22 -0.18 1.35" dir="0.08 0.10 -0.99" diffuse="0.42 0.43 0.45" specular="0.18 0.18 0.18" castshadow="true"/>
        <!-- Diffuse left-window studio fill light -->
        <light pos="-0.60 -0.65 0.55" dir="0.48 0.68 -0.55" diffuse="0.42 0.43 0.45" specular="0.14 0.14 0.14" castshadow="false"/>

        <camera name="main" pos="{cpos_str}" xyaxes="{xyaxes}" fovy="{u['fovy']}"/>
        <camera name="novel" pos="{cam_nov_pos[0]} {cam_nov_pos[1]} {cam_nov_pos[2]}" xyaxes="{nov_xyaxes}" fovy="43"/>

        <!-- Horizontal Z=0 tabletop (infinite Z<=0 collision half-space; finite visual desk ending at Y=+0.21m) -->
        <geom name="table" solref="0.010 1.8" type="plane" pos="-0.10 -0.22 0" size="0.56 0.43 0.05"
              contype="1" conaffinity="1" condim="4" friction="{mu_table} 0.005 {p['mu_torsion']}" material="mat_table"/>
        <geom name="table_apron" type="box" pos="-0.10 -0.22 -0.016" size="0.56 0.43 0.015" contype="0" conaffinity="0" material="mat_servo"/>

        <!-- Static Room Background (contype=0 conaffinity=0) -->
        <body name="room_env" pos="0 0 0">
          <geom name="bg_wall_left" type="box" pos="-0.38 0.35 0.22" size="0.46 0.015 0.52" contype="0" conaffinity="0" material="mat_wall_main"/>
          <geom name="bg_door_step" type="box" pos="0.07 0.42 0.22" size="0.015 0.085 0.52" contype="0" conaffinity="0" material="mat_wall_side"/>
          <geom name="bg_wall_recess" type="box" pos="0.24 0.49 0.22" size="0.18 0.015 0.52" contype="0" conaffinity="0" material="mat_wall_recess"/>
          <geom name="bg_wall_right" type="box" pos="0.40 0.05 0.22" size="0.015 0.52 0.52" contype="0" conaffinity="0" material="mat_wall_side"/>

          <geom name="shelf_board" type="box" pos="-0.235 0.295 0.205" size="0.105 0.048 0.0055" euler="0 0 -9" contype="0" conaffinity="0" material="mat_pine"/>
          <geom name="shelf_strut_R" type="capsule" fromto="-0.140 0.258 0.208 -0.170 0.336 0.276" size="0.0038" contype="0" conaffinity="0" material="mat_alu_blk"/>
          <geom name="shelf_bar_R" type="capsule" fromto="-0.140 0.255 0.205 -0.132 0.338 0.205" size="0.0035" contype="0" conaffinity="0" material="mat_alu_blk"/>
          <geom name="plant_pot" type="cylinder" pos="-0.195 0.292 0.244" size="0.030 0.029" contype="0" conaffinity="0" material="mat_pot"/>
          <geom name="pot_leg1" type="capsule" fromto="-0.218 0.274 0.210 -0.218 0.274 0.230" size="0.002" contype="0" conaffinity="0" material="mat_alu_blk"/>
          <geom name="pot_leg2" type="capsule" fromto="-0.172 0.274 0.210 -0.172 0.274 0.230" size="0.002" contype="0" conaffinity="0" material="mat_alu_blk"/>
          <geom name="leaf1" type="ellipsoid" pos="-0.214 0.284 0.280" size="0.020 0.009 0.004" euler="18 -22 30" contype="0" conaffinity="0" material="mat_leaf"/>
          <geom name="leaf2" type="ellipsoid" pos="-0.176 0.282 0.278" size="0.021 0.009 0.004" euler="15 24 -25" contype="0" conaffinity="0" material="mat_leaf"/>
          <geom name="leaf3" type="ellipsoid" pos="-0.195 0.270 0.275" size="0.018 0.010 0.004" euler="28 0 5" contype="0" conaffinity="0" material="mat_leaf"/>
          <geom name="leaf4" type="ellipsoid" pos="-0.204 0.298 0.286" size="0.022 0.008 0.004" euler="-12 -18 55" contype="0" conaffinity="0" material="mat_leaf"/>
          <geom name="leaf5" type="ellipsoid" pos="-0.182 0.296 0.283" size="0.019 0.008 0.004" euler="-10 22 -40" contype="0" conaffinity="0" material="mat_leaf"/>
        </body>

        <!-- Free-standing Wooden Tea Box -->
        <body name="box" pos="{xb} {yb} 0.0001" euler="0 0 {np.rad2deg(yaw)}">
          <freejoint name="box_free"/>
          <inertial pos="{W/2} {D*p['box_com_y_frac']} {H*0.38}" mass="{box_mass}"
                    diaginertia="{box_mass*0.0045} {box_mass*0.011} {box_mass*0.0095}"/>

          <geom solref="0.010 1.8" name="foot_FL" type="box" pos="{foot_inset} 0.0025 0.002" size="0.020 0.0025 0.002"
                contype="1" conaffinity="1" condim="4" friction="{mu_table} 0.005 {p['mu_torsion']}" rgba="0 0 0 0"/>
          <geom solref="0.010 1.8" name="foot_FR" type="box" pos="{W - foot_inset} 0.0025 0.002" size="0.020 0.0025 0.002"
                contype="1" conaffinity="1" condim="4" friction="{mu_table} 0.005 {p['mu_torsion']}" rgba="0 0 0 0"/>
          <geom solref="0.010 1.8" name="foot_BL" type="box" pos="{foot_inset} {D - 0.0025} 0.002" size="0.020 0.0025 0.002"
                contype="1" conaffinity="1" condim="4" friction="{mu_table} 0.005 {p['mu_torsion']}" rgba="0 0 0 0"/>
          <geom solref="0.010 1.8" name="foot_BR" type="box" pos="{W - foot_inset} {D - 0.0025} 0.002" size="0.020 0.0025 0.002"
                contype="1" conaffinity="1" condim="4" friction="{mu_table} 0.005 {p['mu_torsion']}" rgba="0 0 0 0"/>

          <geom name="wall_L" type="box" pos="{wt/2} {D/2} {H/2}" size="{wt/2} {D/2} {H/2}" contype="0" conaffinity="0" material="mat_pine"/>
          <geom name="pin_dot_L" type="cylinder" pos="-0.0002 {rec + 0.007} {u['z_d_bot'] + 0.003}" size="0.0018 0.0004" euler="0 90 0" contype="0" conaffinity="0" material="mat_servo"/>
          <geom name="wall_R" type="box" pos="{W - wt/2} {D/2} {H/2}" size="{wt/2} {D/2} {H/2}" contype="0" conaffinity="0" material="mat_pine"/>
          <geom name="wall_T" type="box" pos="{W/2} {D/2} {H - (H - u['z_d_top'])/2}" size="{W/2 - wt} {D/2} {(H - u['z_d_top'])/2}" contype="0" conaffinity="0" material="mat_pine"/>
          <geom name="wall_B" type="box" pos="{W/2} {D/2} {u['z_c_bot']/2}" size="{W/2 - wt} {D/2} {u['z_c_bot']/2}" contype="0" conaffinity="0" material="mat_pine"/>
          <geom name="wall_mid" type="box" pos="{W/2} {D/2} {0.5*(u['z_c_top'] + u['z_d_bot'])}" size="{W/2 - wt} {D/2} {0.5*(u['z_d_bot'] - u['z_c_top'])}" contype="0" conaffinity="0" material="mat_pine"/>
          <geom name="wall_back" type="box" pos="{W/2} {D - 0.003} {H/2}" size="{W/2 - wt} 0.003 {H/2}" contype="0" conaffinity="0" material="mat_pine"/>
          <geom name="cyan_door" type="box" pos="{W/2} {rec + td} {u['z_c_bot'] + Hc}" size="{Wd} {td} {Hc}" contype="0" conaffinity="0" material="mat_cyan"/>
          <geom name="cyan_loop_L" type="capsule" fromto="{lx + W/2 - 0.007} 0.0 {u['z_c_top'] - 0.004} {lx + W/2 - 0.004} -0.017 {u['z_c_top'] - 0.006}" size="0.0022" contype="0" conaffinity="0" material="mat_strap"/>
          <geom name="cyan_loop_R" type="capsule" fromto="{lx + W/2 + 0.007} 0.0 {u['z_c_top'] - 0.004} {lx + W/2 + 0.004} -0.017 {u['z_c_top'] - 0.006}" size="0.0022" contype="0" conaffinity="0" material="mat_strap"/>
          <geom name="cyan_loop_T" type="capsule" fromto="{lx + W/2 - 0.004} -0.017 {u['z_c_top'] - 0.006} {lx + W/2 + 0.004} -0.017 {u['z_c_top'] - 0.006}" size="0.0026" contype="0" conaffinity="0" material="mat_strap"/>

          <geom name="roof_catch" type="capsule" fromto="{W*0.35} {rec + 0.0032} {z_rc} {W*0.65} {rec + 0.0032} {z_rc}" size="0.0018" contype="0" conaffinity="0" rgba="0 0 0 0"/>
          <geom name="jam_sideL" type="box" pos="{wt - 0.0013} 0.025 {u['z_d_top'] - 0.025}" size="0.001 0.022 0.022" contype="0" conaffinity="0" rgba="0 0 0 0"/>
          <geom name="jam_sideR" type="box" pos="{W - wt + 0.0013} 0.025 {u['z_d_top'] - 0.025}" size="0.001 0.022 0.022" contype="0" conaffinity="0" rgba="0 0 0 0"/>

          <!-- Upper Tilt-Out 3-Compartment Tea Hopper Door -->
          <body name="door" pos="{W/2} {rec} {u['z_d_bot']}">
            <inertial pos="0 {y_com_bin} {z_com_bin}" mass="{bin_mass}"
                      diaginertia="{bin_mass*0.0014} {bin_mass*0.0030} {bin_mass*0.0026}"/>
            <joint name="pin_x" type="slide" axis="1 0 0" limited="true" range="-0.0015 0.0015" stiffness="{p['pin_x_k']}" damping="2.5"/>
            <joint name="pin_z" type="slide" axis="0 0 1" limited="true" range="-0.0002 0.0018" stiffness="{p['pin_z_k']}" damping="2.5"/>
            <joint name="door_hinge" type="hinge" axis="1 0 0" limited="true" range="0 {p['door_max_deg']}"
                   solreflimit="0.016 2.2" solimplimit="0.95 0.99 0.001"
                   damping="{p['hinge_damp']}" frictionloss="{p['hinge_fric']}"/>

            <!-- Scored upper door wooden panel -->
            <geom name="door_panel" type="box" pos="0 {td} {Hd}" size="{Wd} {td} {Hd}" contype="8" conaffinity="8" material="mat_door"/>
            <geom name="door_collider" type="box" pos="0 {td + 0.006} {Hd - 0.010}" size="{Wd} {td} {Hd - 0.010}" contype="2" conaffinity="2" rgba="0 0 0 0"/>

            <geom name="door_catch" type="capsule" fromto="{-W*0.15} 0.0056 {2*Hd - 0.0010} {W*0.15} 0.0056 {2*Hd - 0.0010}" size="0.0016" contype="0" conaffinity="0" rgba="0 0 0 0"/>
            <geom name="bin_side_tabL" type="box" pos="{-Wd + 0.0008} 0.025 {2*Hd - 0.025}" size="0.0005 0.018 0.018" contype="0" conaffinity="0" rgba="0 0 0 0"/>
            <geom name="bin_side_tabR" type="box" pos="{Wd - 0.0008} 0.025 {2*Hd - 0.025}" size="0.0005 0.018 0.018" contype="0" conaffinity="0" rgba="0 0 0 0"/>

            <geom name="cheek_Lf" type="box" pos="{-Wd + 0.003} 0.022 {Hd*0.85}" size="0.0022 0.014 {Hd*0.78}" contype="0" conaffinity="0" material="mat_mdf"/>
            <geom name="cheek_Lb" type="box" pos="{-Wd + 0.003} 0.041 {Hd*0.64}" size="0.0021 0.020 {Hd*0.62}" euler="-26 0 0" contype="0" conaffinity="0" material="mat_mdf"/>
            <geom name="cheek_Rf" type="box" pos="{Wd - 0.003} 0.022 {Hd*0.85}" size="0.0022 0.014 {Hd*0.78}" contype="0" conaffinity="0" material="mat_mdf"/>
            <geom name="cheek_Rb" type="box" pos="{Wd - 0.003} 0.041 {Hd*0.64}" size="0.0021 0.020 {Hd*0.62}" euler="-26 0 0" contype="0" conaffinity="0" material="mat_mdf"/>
            <geom name="div_1f" type="box" pos="{-Wd*0.33} 0.022 {Hd*0.85}" size="0.0018 0.014 {Hd*0.78}" contype="0" conaffinity="0" material="mat_mdf"/>
            <geom name="div_1b" type="box" pos="{-Wd*0.33} 0.041 {Hd*0.64}" size="0.0017 0.020 {Hd*0.62}" euler="-26 0 0" contype="0" conaffinity="0" material="mat_mdf"/>
            <geom name="div_2f" type="box" pos="{Wd*0.33} 0.022 {Hd*0.85}" size="0.0018 0.014 {Hd*0.78}" contype="0" conaffinity="0" material="mat_mdf"/>
            <geom name="div_2b" type="box" pos="{Wd*0.33} 0.041 {Hd*0.64}" size="0.0017 0.020 {Hd*0.62}" euler="-26 0 0" contype="0" conaffinity="0" material="mat_mdf"/>
            <geom name="bin_back" type="box" pos="0 0.056 {Hd*0.52}" size="{Wd - 0.002} 0.0020 {Hd*0.54}" euler="-26 0 0" contype="0" conaffinity="0" material="mat_mdf"/>
            <geom name="bin_floor" type="box" pos="0 0.030 0.005" size="{Wd - 0.002} 0.024 0.002" contype="0" conaffinity="0" material="mat_mdf"/>

            <!-- 2-Link Flexible Woven Fabric D-Loop Handle -->
            <body name="pull_loop" pos="{lx} -0.0015 {2*Hd - 0.0018}">
              <inertial pos="0 {-L1*0.5} 0" mass="0.002" diaginertia="1e-7 1e-7 1e-7"/>
              <joint name="loop_pitch" type="hinge" axis="1 0 0" limited="true" range="-95 95" stiffness="0.0028" springref="5" damping="0.0006"/>
              <joint name="loop_yaw" type="hinge" axis="0 0 1" limited="true" range="-12 12" stiffness="0.18" damping="0.005"/>
              <geom name="loop_rootL" type="capsule" fromto="{-lw*1.8} 0 0 {-lw*1.3} {-L1} 0" size="0.0022" contype="0" conaffinity="0" material="mat_strap"/>
              <geom name="loop_rootR" type="capsule" fromto="{lw*1.8} 0 0 {lw*1.3} {-L1} 0" size="0.0022" contype="0" conaffinity="0" material="mat_strap"/>
              <body name="loop_pinch" pos="0 {-L1} 0">
                <inertial pos="0 {-L2*0.55} 0" mass="0.0025" diaginertia="1e-7 1e-7 1e-7"/>
                <joint name="loop_flex" type="hinge" axis="1 0 0" limited="true" range="-110 110" stiffness="0.0018" springref="3" damping="0.0005"/>
                <geom name="loop_L" type="capsule" fromto="{-lw*1.25} 0 0 {-lw} {-L2} 0" size="0.0024"
                      contype="2" conaffinity="2" condim="4" solref="0.006 1.0" friction="{mu_grip} 0.01 0.001" material="mat_strap"/>
                <geom name="loop_R" type="capsule" fromto="{lw*1.25} 0 0 {lw} {-L2} 0" size="0.0024"
                      contype="2" conaffinity="2" condim="4" solref="0.006 1.0" friction="{mu_grip} 0.01 0.001" material="mat_strap"/>
                <geom name="loop_tip" type="capsule" fromto="{-lw} {-L2} 0 {lw} {-L2} 0" size="0.0038"
                      contype="10" conaffinity="10" condim="4" solref="0.006 1.0" friction="{mu_grip} 0.01 0.001" material="mat_strap"/>
                <geom name="loop_core" type="box" pos="0 {-L2*0.52} 0" size="{lw + 0.0016} {L2*0.46} 0.0035"
                      contype="2" conaffinity="2" condim="4" solref="0.006 1.0" friction="{mu_grip} 0.01 0.001" rgba="0 0 0 0"/>
              </body>
            </body>
          </body>
        </body>

        <!-- 5-DOF + 2-Finger Moss Robot Arm -->
        <body name="base_clamp" pos="0 0 0">
          <geom name="base_plate" type="box" pos="0.010 0.004 0.005" size="0.048 0.042 0.005" contype="0" conaffinity="0" material="mat_alu_blk"/>
          <geom name="base_block" type="box" pos="0.012 0.004 0.025" size="0.038 0.032 0.020" contype="0" conaffinity="0" material="mat_servo"/>
          <geom name="base_flange" type="box" pos="-0.030 0.016 0.022" size="0.005 0.020 0.022" contype="0" conaffinity="0" material="mat_alu_blk"/>
          <body name="turret" pos="0 0 0" euler="0 0 {psi0_deg}">
            <inertial pos="0 0 0.05" mass="0.25" diaginertia="2e-4 2e-4 2e-4"/>
            <joint name="j0" type="hinge" axis="0 0 -1" armature="0.05" damping="4.0"/>
            <geom name="turret_disc" type="cylinder" pos="0 0 0.046" size="0.016 0.002" contype="0" conaffinity="0" material="mat_silver"/>
            <geom name="turret_servo" type="box" pos="{u['f1'] - 0.006} 0 0.068" size="0.019 0.017 0.023" contype="0" conaffinity="0" material="mat_servo"/>
            <geom name="j1_horn_L" type="cylinder" pos="{u['f1']} -0.0218 {u['z1']}" size="0.0095 0.0015" euler="90 0 0" contype="0" conaffinity="0" material="mat_silver"/>
            <geom name="j1_horn_R" type="cylinder" pos="{u['f1']}  0.0218 {u['z1']}" size="0.0095 0.0015" euler="90 0 0" contype="0" conaffinity="0" material="mat_silver"/>

            <body name="link1" pos="{u['f1']} 0 {u['z1']}" axisangle="0 -1 0 {d1_deg}">
              <inertial pos="0.067 0 0" mass="0.22" diaginertia="1e-4 4e-4 4e-4"/>
              <joint name="j1" type="hinge" axis="0 -1 0" armature="0.05" damping="5.0"/>
              <geom name="l1_rail_L" type="box" pos="0.0675 -0.019 0" size="0.072 0.0025 0.012" contype="0" conaffinity="0" material="mat_alu_blk"/>
              <geom name="l1_rail_R" type="box" pos="0.0675  0.019 0" size="0.072 0.0025 0.012" contype="0" conaffinity="0" material="mat_alu_blk"/>
              <geom name="l1_servo" type="box" pos="0.072 0 0" size="0.026 0.015 0.016" contype="0" conaffinity="0" material="mat_servo"/>
              <geom name="l1_bolt_mid" type="cylinder" pos="0.0675 0 0" size="0.004 0.020" euler="90 0 0" contype="0" conaffinity="0" material="mat_silver"/>
              <geom name="j2_horn_L" type="cylinder" pos="{u['L1']} -0.0215 0" size="0.0095 0.0015" euler="90 0 0" contype="0" conaffinity="0" material="mat_silver"/>
              <geom name="j2_horn_R" type="cylinder" pos="{u['L1']}  0.0215 0" size="0.0095 0.0015" euler="90 0 0" contype="0" conaffinity="0" material="mat_silver"/>

              <body name="link2" pos="{u['L1']} 0 0" axisangle="0 -1 0 {d2_deg}">
                <inertial pos="0.066 0 0" mass="0.20" diaginertia="1e-4 3.5e-4 3.5e-4"/>
                <joint name="j2" type="hinge" axis="0 1 0" armature="0.05" damping="4.5"/>
                <geom name="l2_rail_L" type="box" pos="{u['L2']/2} -0.018 0" size="{u['L2']/2 + 0.006} 0.0025 0.012" contype="0" conaffinity="0" material="mat_alu_blk"/>
                <geom name="l2_rail_R" type="box" pos="{u['L2']/2}  0.018 0" size="{u['L2']/2 + 0.006} 0.0025 0.012" contype="0" conaffinity="0" material="mat_alu_blk"/>
                <geom name="l2_bolt_mid" type="cylinder" pos="0.048 0 0" size="0.004 0.019" euler="90 0 0" contype="0" conaffinity="0" material="mat_silver"/>
                <geom name="l2_servo" type="box" pos="{u['L2'] - 0.028} 0 0" size="0.025 0.015 0.017" contype="0" conaffinity="0" material="mat_servo"/>
                <geom name="j3_horn_L" type="cylinder" pos="{u['L2']} -0.0205 0" size="0.0095 0.0015" euler="90 0 0" contype="0" conaffinity="0" material="mat_silver"/>
                <geom name="j3_horn_R" type="cylinder" pos="{u['L2']}  0.0205 0" size="0.0095 0.0015" euler="90 0 0" contype="0" conaffinity="0" material="mat_silver"/>

                <body name="link3" pos="{u['L2']} 0 0" axisangle="0 -1 0 {d3_deg}">
                  <inertial pos="0 0 0.025" mass="0.15" diaginertia="1e-4 1.5e-4 1.5e-4"/>
                  <joint name="j3" type="hinge" axis="0 1 0" armature="0.04" damping="3.5"/>
                  <geom name="w_rail_L" type="box" pos="0 -0.017 {u['d_tip']*0.35}" size="0.011 0.0025 {u['d_tip']*0.42}" contype="0" conaffinity="0" material="mat_alu_blk"/>
                  <geom name="w_rail_R" type="box" pos="0  0.017 {u['d_tip']*0.35}" size="0.011 0.0025 {u['d_tip']*0.42}" contype="0" conaffinity="0" material="mat_alu_blk"/>
                  <geom name="wrist_plate" type="box" pos="-0.006 {-u['lat_grip']/2} {u['d_tip']*0.62}" size="0.012 0.016 {u['d_tip']*0.38}" contype="0" conaffinity="0" material="mat_alu_blk"/>

                  <body name="wrist_roll" pos="0 {-u['lat_grip']} {u['d_tip']}">
                    <inertial pos="0.04 0 0" mass="0.18" diaginertia="1e-4 2e-4 2e-4"/>
                    <joint name="j4" type="hinge" axis="1 0 0" armature="0.02" damping="1.5"/>
                    <geom name="roll_servo" type="box" pos="0.002 0 0" size="0.020 0.015 0.017" contype="0" conaffinity="0" material="mat_servo"/>
                    <geom name="grip_inner_servo" type="box" pos="{x_pivot - 0.010} 0 0" size="0.016 0.013 0.018" contype="0" conaffinity="0" material="mat_servo"/>
                    <geom name="grip_back" type="box" pos="{x_pivot - 0.024} 0 0" size="0.008 0.018 0.027" contype="0" conaffinity="0" material="mat_orange"/>
                    <geom name="grip_cheek_L" type="box" pos="{x_pivot - 0.006} -0.0155 0" size="0.015 0.0035 0.027" contype="0" conaffinity="0" material="mat_orange"/>
                    <geom name="grip_cheek_R" type="box" pos="{x_pivot - 0.006}  0.0155 0" size="0.015 0.0035 0.027" contype="0" conaffinity="0" material="mat_orange"/>
                    <geom name="pin_bolt_UL" type="cylinder" pos="{x_pivot} 0 {z_pivot}" size="0.0032 0.0195" euler="90 0 0" contype="0" conaffinity="0" material="mat_silver"/>
                    <geom name="pin_bolt_LR" type="cylinder" pos="{x_pivot} 0 {-z_pivot}" size="0.0032 0.0195" euler="90 0 0" contype="0" conaffinity="0" material="mat_silver"/>

                    <body name="finger_L" pos="{x_pivot} 0 {z_pivot}">
                      <inertial pos="0.04 0 -0.007" mass="0.035" diaginertia="1e-5 3e-5 3e-5"/>
                      <joint name="jf_L" type="hinge" axis="0 -1 0" limited="true" range="-6 48" armature="0.004" damping="0.35"/>
                      <geom name="fL_vis_base" type="capsule" fromto="0.002 0 0.003 {L_jaw*0.45} 0 {-z_pivot*0.30}" size="0.0078" contype="0" conaffinity="0" material="mat_orange"/>
                      <geom name="fL_vis" type="capsule" fromto="{L_jaw*0.32} 0 {-z_pivot*0.24} {L_jaw - 0.003} 0 {-z_pivot + 0.0045}" size="0.0048" contype="0" conaffinity="0" material="mat_orange"/>
                      <geom name="fL_pad" type="box" pos="{L_jaw - 0.015} 0 {-z_pivot + 0.0030}" size="0.0155 0.0068 0.0029"
                            contype="2" conaffinity="2" condim="4" solref="0.006 1.0" friction="{mu_grip} 0.01 0.001" material="mat_orange"/>
                    </body>

                    <body name="finger_R" pos="{x_pivot} 0 {-z_pivot}">
                      <inertial pos="0.04 0 0.007" mass="0.035" diaginertia="1e-5 3e-5 3e-5"/>
                      <joint name="jf_R" type="hinge" axis="0 1 0" limited="true" range="-6 48" armature="0.004" damping="0.35"/>
                      <geom name="fR_vis_base" type="capsule" fromto="0.002 0 -0.003 {L_jaw*0.45} 0 {z_pivot*0.30}" size="0.0078" contype="0" conaffinity="0" material="mat_orange"/>
                      <geom name="fR_vis" type="capsule" fromto="{L_jaw*0.32} 0 {z_pivot*0.24} {L_jaw - 0.003} 0 {z_pivot - 0.0045}" size="0.0048" contype="0" conaffinity="0" material="mat_orange"/>
                      <geom name="fR_pad" type="box" pos="{L_jaw - 0.015} 0 {z_pivot - 0.0030}" size="0.0155 0.0068 0.0029"
                            contype="2" conaffinity="2" condim="4" solref="0.006 1.0" friction="{mu_grip} 0.01 0.001" material="mat_orange"/>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </worldbody>

      <contact>
        <pair geom1="roof_catch" geom2="door_catch" condim="3" solref="{p['catch_solref']} 1.3" friction="{p['mu_catch']} {p['mu_catch']} 0.001"/>
        <pair geom1="jam_sideL" geom2="bin_side_tabL" condim="3" solref="0.004 1.1" friction="{p['mu_jam']} {p['mu_jam']} 0.001"/>
        <pair geom1="jam_sideR" geom2="bin_side_tabR" condim="3" solref="0.004 1.1" friction="{p['mu_jam']} {p['mu_jam']} 0.001"/>
      </contact>

      <actuator>
        <position name="act_j0" joint="j0" kp="900" kv="32"/>
        <position name="act_j1" joint="j1" kp="1200" kv="42"/>
        <position name="act_j2" joint="j2" kp="1000" kv="36"/>
        <position name="act_j3" joint="j3" kp="800" kv="28"/>
        <position name="act_j4" joint="j4" kp="300" kv="10"/>
        <position name="act_fL" joint="jf_L" kp="48" kv="1.2" forcerange="-3.2 3.2"/>
        <position name="act_fR" joint="jf_R" kp="48" kv="1.2" forcerange="-3.2 3.2"/>
      </actuator>
    </mujoco>
    """


def run_simulation(in_dir, out_dir, render_videos=False):
    first_path = os.path.join(in_dir, "first.png")
    mask_path = os.path.join(in_dir, "mask_door.png")
    robot_path = os.path.join(in_dir, "robot.npz")

    first_bgr = cv2.imread(first_path, cv2.IMREAD_COLOR)
    if first_bgr is None:
        raise FileNotFoundError(f"Could not read {first_path}")
    mask_gray = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask_gray is None:
        raise FileNotFoundError(f"Could not read {mask_path}")
    mask_door_bool = mask_gray > 0

    rob = np.load(robot_path)
    t_arr = np.asarray(rob["t"], dtype=np.float64)
    joints_deg = np.asarray(rob["joints"], dtype=np.float64)
    grip_deg = np.asarray(rob["gripper"], dtype=np.float64)
    N = len(t_arr)

    pose0 = estimate_initial_pose(first_bgr, mask_door_bool, CALIB)
    xml = build_scene_xml(pose0, PHYS, CALIB)
    m = mujoco.MjModel.from_xml_string(xml)
    if render_videos:
        upload_textures_to_model(m, make_procedural_textures())
    d = mujoco.MjData(m)

    def jid_qpos(name):
        return m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)]

    def grip_to_jaw_rad(g):
        return np.deg2rad(PHYS["grip_scale"] * g - PHYS["grip_preload_deg"])

    # Initialize robot & object start state at frame 0, then settle under gravity.
    for idx, jn in enumerate(["j0", "j1", "j2", "j3", "j4"]):
        d.qpos[jid_qpos(jn)] = np.deg2rad(joints_deg[0, idx])
    g0 = grip_to_jaw_rad(grip_deg[0])
    d.qpos[jid_qpos("jf_L")] = max(0.0, g0)
    d.qpos[jid_qpos("jf_R")] = max(0.0, g0)
    d.qpos[jid_qpos("loop_pitch")] = np.deg2rad(5.0)
    if pose0[3] > np.deg2rad(4.0):
        d.qpos[jid_qpos("door_hinge")] = min(pose0[3], np.deg2rad(PHYS["door_max_deg"]))

    d.ctrl[:5] = np.deg2rad(joints_deg[0])
    d.ctrl[5] = g0
    d.ctrl[6] = g0
    mujoco.mj_forward(m, d)
    for _ in range(25):
        mujoco.mj_step(m, d)

    os.makedirs(out_dir, exist_ok=True)
    ren_seg = mujoco.Renderer(m, 480, 640)
    ren_seg.enable_segmentation_rendering()
    door_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "door_panel")

    ren_rgb = None
    cam_writer = None
    nov_writer = None
    if render_videos:
        import imageio_ffmpeg

        ren_rgb = mujoco.Renderer(m, 480, 640)
        cam_writer = imageio_ffmpeg.write_frames(
            os.path.join(out_dir, "camera.mp4"),
            (640, 480),
            fps=10,
            codec="libx264",
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            quality=8,
            macro_block_size=16,
        )
        cam_writer.send(None)
        nov_writer = imageio_ffmpeg.write_frames(
            os.path.join(out_dir, "novel.mp4"),
            (640, 480),
            fps=10,
            codec="libx264",
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            quality=8,
            macro_block_size=16,
        )
        nov_writer.send(None)

    masks = np.zeros((N, 480, 640), dtype=bool)
    dt = m.opt.timestep

    try:
        for k in range(N):
            if k > 0:
                dt_frame = max(0.0, float(t_arr[k] - t_arr[k - 1]))
                n_sub = int(round(dt_frame / dt))
                if n_sub > 0:
                    j_p, j_c = np.deg2rad(joints_deg[k - 1]), np.deg2rad(joints_deg[k])
                    g_p, g_c = grip_to_jaw_rad(grip_deg[k - 1]), grip_to_jaw_rad(grip_deg[k])
                    for s in range(1, n_sub + 1):
                        a = s / n_sub
                        d.ctrl[:5] = (1.0 - a) * j_p + a * j_c
                        gv = (1.0 - a) * g_p + a * g_c
                        d.ctrl[5] = gv
                        d.ctrl[6] = gv
                        mujoco.mj_step(m, d)

            ren_seg.update_scene(d, camera="main")
            masks[k] = ren_seg.render()[:, :, 0] == door_gid

            if render_videos:
                ren_rgb.update_scene(d, camera="main")
                cam_writer.send(np.ascontiguousarray(ren_rgb.render()))
                ren_rgb.update_scene(d, camera="novel")
                nov_writer.send(np.ascontiguousarray(ren_rgb.render()))
    finally:
        ren_seg.close()
        if ren_rgb is not None:
            ren_rgb.close()
        if cam_writer is not None:
            cam_writer.close()
        if nov_writer is not None:
            nov_writer.close()

    np.savez_compressed(os.path.join(out_dir, "masks.npz"), door=masks)


def main():
    parser = argparse.ArgumentParser(description="Simulate Moss robot opening the wooden tea box.")
    parser.add_argument("in_dir", metavar="IN", help="Input directory with first.png, mask_door.png, robot.npz")
    parser.add_argument("out_dir", metavar="OUT", help="Output directory for masks.npz (and MP4s with --render)")
    parser.add_argument("--render", action="store_true", help="Also render OUT/camera.mp4 and OUT/novel.mp4")
    args = parser.parse_args()
    run_simulation(args.in_dir, args.out_dir, render_videos=args.render)


if __name__ == "__main__":
    main()
