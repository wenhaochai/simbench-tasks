"""Physics-based MuJoCo scene simulator for the SO-100 cube-throwing benchmark.

Usage:
    python sim.py IN OUT [--render]
"""
import argparse
import os
import cv2
import imageio_ffmpeg
import mujoco
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

# Calibrated static pinhole camera & metric scene geometry (fitted on dev/1..3)
IMG_W = 640
IMG_H = 480
FPS = 30.0
F_LEN = 606.9700152969257
CX = 320.0
CY = 240.0
FOVY = float(2.0 * np.degrees(np.arctan(240.0 / F_LEN)))

Z_TAB = 0.00956141403689861
L_RED = 0.028586905299884446
L_BK = 0.018878312576240126

# STS3215 servo calibration: 1440 / 4096 * 360 deg mapped to [0, 100]
GRIPPER_DEG_PER_UNIT = 1.265625
T_CAM_DELAY = 0.025  # USB camera frame latency relative to serial bus (s)

_R_BASE = np.array([
    [0.13652464679976034, -0.9904050323374015, -0.021438908663189888],
    [-0.0357047819993255, 0.0167081147546478, -0.9992229922988991],
    [0.9899925978503987, 0.13718440472625265, -0.03308112636482617],
], dtype=np.float64)
_CP_BASE = np.array([-0.4301043206651342, -0.4418098585334073, 0.12356933922452668], dtype=np.float64)
_PIVOT = np.array([0.0, -0.24, 0.0], dtype=np.float64)
_YAW_RAD = np.radians(3.5)
_RZ = np.array([
    [np.cos(_YAW_RAD), -np.sin(_YAW_RAD), 0.0],
    [np.sin(_YAW_RAD),  np.cos(_YAW_RAD), 0.0],
    [0.0,               0.0,              1.0],
], dtype=np.float64)

R_CAM = _R_BASE @ _RZ
CAM_POS = _PIVOT + _RZ.T @ (_CP_BASE - _PIVOT)
TVEC = -R_CAM @ CAM_POS
CAM_X = R_CAM[0]
CAM_Y = -R_CAM[1]

# 47 table photogrammetry ring target pixel centers (back-projected onto z = Z_TAB)
RING_UVS = (
    (246.3, 347.8), (446.0, 340.2), (221.3, 362.1), (255.5, 360.5), (291.2, 360.2),
    (331.7, 359.2), (376.6, 357.9), (411.4, 357.6), (121.0, 369.2), (152.6, 367.2),
    (179.8, 365.6), (251.1, 370.5), (295.6, 369.7), (337.9, 368.5), (378.2, 367.9),
    (417.7, 366.5), (116.5, 378.3), (146.6, 376.9), (179.2, 374.5), (214.3, 372.1),
    (343.2, 378.4), (381.2, 376.1), (425.5, 374.4), (173.9, 385.7), (212.0, 381.9),
    (249.1, 381.3), (296.5, 380.8), (385.0, 386.2), (437.8, 383.8), (101.6, 390.8),
    (141.2, 388.4), (211.2, 395.6), (253.6, 393.3), (297.4, 393.1), (338.5, 390.8),
    (442.2, 393.5), (92.3, 403.3),  (132.0, 400.0), (170.2, 398.1), (345.6, 401.2),
    (391.4, 398.1), (125.5, 410.8), (162.3, 409.4), (208.8, 406.5), (255.5, 406.3),
    (299.3, 405.0), (87.7, 412.4),
)

CUBE_CORNERS = np.array(
    [[sx, sy, sz] for sx in (-0.5, 0.5) for sy in (-0.5, 0.5) for sz in (-0.5, 0.5)],
    dtype=np.float64,
)


def project_pts(pts_world):
    """Project 3D points in the robot base frame into (u, v) image coordinates."""
    pts_cam = pts_world @ R_CAM.T + TVEC
    z = np.maximum(pts_cam[..., 2:3], 0.02)
    u = F_LEN * pts_cam[..., 0:1] / z + CX
    v = F_LEN * pts_cam[..., 1:2] / z + CY
    return np.concatenate([u, v], axis=-1)


def render_cube_hull_mask(x, y, yaw, side_len):
    """Rasterize the projected convex hull of a resting 3D cube on z = Z_TAB."""
    c, s = np.cos(yaw), np.sin(yaw)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    pts3 = np.array([x, y, Z_TAB + 0.5 * side_len]) + (CUBE_CORNERS * side_len) @ rz.T
    uv = project_pts(pts3).astype(np.float32)
    hull = cv2.convexHull(uv).reshape(-1, 2)
    mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(hull).astype(np.int32), 1)
    return mask.astype(bool)


def fit_cube_to_mask(mask_bool, side_len):
    """Fit 3D resting pose (x, y, yaw) on z = Z_TAB to a 2D binary silhouette."""
    if not np.any(mask_bool):
        return (0.0, -0.24, 0.0), 0.0

    ys, xs = np.where(mask_bool)
    u_m, v_m = float(xs.mean()), float(ys.mean())
    ray_cam = np.array([(u_m - CX) / F_LEN, (v_m - CY) / F_LEN, 1.0])
    ray_world = R_CAM.T @ ray_cam
    t_hit = ((Z_TAB + 0.5 * side_len) - CAM_POS[2]) / ray_world[2]
    p_init = CAM_POS + t_hit * ray_world
    x0, y0 = float(p_init[0]), float(p_init[1])

    m_u8 = mask_bool.astype(np.uint8)
    dt_out = cv2.distanceTransform(1 - m_u8, cv2.DIST_L2, 5)
    dt_in = cv2.distanceTransform(m_u8, cv2.DIST_L2, 5)

    pad = 40
    r0, r1 = max(0, int(ys.min()) - pad), min(IMG_H, int(ys.max()) + pad + 1)
    c0, c1 = max(0, int(xs.min()) - pad), min(IMG_W, int(xs.max()) + pad + 1)
    target_roi = mask_bool[r0:r1, c0:c1]
    weight_roi = dt_out[r0:r1, c0:c1] - dt_in[r0:r1, c0:c1]
    offset_uv = np.array([c0, r0], dtype=np.float32)

    def loss(q):
        x, y, yaw = q
        c, s = np.cos(yaw), np.sin(yaw)
        rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        pts3 = np.array([x, y, Z_TAB + 0.5 * side_len]) + (CUBE_CORNERS * side_len) @ rz.T
        uv = project_pts(pts3).astype(np.float32) - offset_uv
        hull = cv2.convexHull(uv).reshape(-1, 2)
        m = np.zeros((r1 - r0, c1 - c0), dtype=np.uint8)
        cv2.fillConvexPoly(m, np.round(hull).astype(np.int32), 1)
        mb = m.astype(bool)
        return float(weight_roi[mb].sum() + 0.5 * (mb ^ target_roi).sum())

    best_q, best_val = (x0, y0, 0.0), 1e18
    for yaw_i in np.linspace(0.0, 0.5 * np.pi, 10, endpoint=False):
        val = loss((x0, y0, float(yaw_i)))
        if val < best_val:
            best_val, best_q = val, (x0, y0, float(yaw_i))

    res = minimize(
        loss,
        best_q,
        method="Nelder-Mead",
        options={"xatol": 1e-4, "fatol": 0.1, "maxiter": 200},
    )
    xf, yf, yawf = float(res.x[0]), float(res.x[1]), float(res.x[2] % (0.5 * np.pi))
    pred_full = render_cube_hull_mask(xf, yf, yawf, side_len)
    iou = float((pred_full & mask_bool).sum()) / float(max(1, (pred_full | mask_bool).sum()))
    return (xf, yf, yawf), iou


def build_mjcf(red_pose, bk_pose, wall_rgb=None):
    """Construct the MuJoCo XML scene with exact 56nm FK, contact physics, and visual links."""
    hr = 0.5 * L_RED
    hb = 0.5 * L_BK
    xr, yr, yawr = red_pose
    qr_w, qr_z = float(np.cos(0.5 * yawr)), float(np.sin(0.5 * yawr))

    # Calibrated gripper pad & table contact parameters
    cz_loc = 0.0155
    preload_mm = 0.8
    tip_y = -0.110
    zpiv_off = 0.0275
    mu_jaw = 1.15
    mu_tab = 0.21
    k_tab = 5500.0
    b_tab = 28.0
    tor_tab = 0.0004
    rol_tab = 0.00005
    cube_mass = 0.022

    z_fixed_wall = cz_loc - hr
    z_mov_wall_at_ref = z_fixed_wall + L_RED - (preload_mm / 1000.0)
    z_piv = z_fixed_wall + zpiv_off
    dz_mov_wall = z_mov_wall_at_ref - z_piv

    y_top_pad = -0.038
    y_bot_box = tip_y + 0.0025
    y_mid_box = 0.5 * (y_top_pad + y_bot_box)
    h_box = 0.5 * (y_top_pad - y_bot_box)
    ym_mid_box = y_mid_box - (-0.028)
    ym_tip_cap = (tip_y + 0.002) - (-0.028)

    if wall_rgb is None:
        w_r, w_g, w_b = 0.58, 0.59, 0.61
    else:
        w_r, w_g, w_b = np.clip((wall_rgb / 255.0) * 1.05, 0.20, 0.96)

    bk_xml = ""
    if bk_pose is not None:
        xb, yb, yawb = bk_pose
        qb_w, qb_z = float(np.cos(0.5 * yawb)), float(np.sin(0.5 * yawb))
        bk_xml = f"""
        <body name="black_cube" pos="{xb:.6f} {yb:.6f} {Z_TAB + hb:.6f}" quat="{qb_w:.6f} 0 0 {qb_z:.6f}">
            <freejoint name="bk_free"/>
            <geom name="black_cube_geom" type="box" contype="3" conaffinity="3"
                  size="{hb:.6f} {hb:.6f} {hb:.6f}" mass="{cube_mass * 0.45:.5f}"
                  rgba="0.09 0.09 0.10 1" condim="4" friction="{mu_tab * 1.5:.4f} 0.001 0.0001"
                  solref="-{k_tab:.1f} -{b_tab * 1.5:.2f}" solimp="0.95 0.99 0.001"/>
        </body>"""

    return f"""<mujoco model="so100_throw">
    <compiler angle="degree" autolimits="true"/>
    <statistic center="0.0 -0.25 0.05" extent="0.65"/>
    <option timestep="0.0005" gravity="0 0 -9.80665" integrator="implicitfast"
            cone="elliptic" impratio="10" iterations="60"/>
    <visual>
        <global offwidth="{IMG_W}" offheight="{IMG_H}"/>
        <quality shadowsize="4096" offsamples="1"/>
        <map znear="0.04" zfar="6.0" shadowclip="1.1"/>
    </visual>
    <asset>
        <texture name="tab_tex" type="2d" builtin="flat" rgb1="0.69 0.62 0.54" width="1024" height="1024"/>
        <material name="tab_mat" texture="tab_tex" texrepeat="1 1" texuniform="false"
                  specular="0.05" shininess="0.12" reflectance="0.0"/>
        <material name="wall_mat" rgba="{w_r:.3f} {w_g:.3f} {w_b:.3f} 1" specular="0.01" shininess="0.05"/>
        <material name="pla_red" rgba="0.80 0.09 0.07 1" specular="0.18" shininess="0.35"/>
        <material name="pla_blue" rgba="0.09 0.22 0.66 1" specular="0.18" shininess="0.35"/>
        <material name="servo_blk" rgba="0.11 0.11 0.12 1" specular="0.12" shininess="0.25"/>
        <material name="cube_red" rgba="0.82 0.08 0.06 1" specular="0.14" shininess="0.25"/>
    </asset>
    <default>
        <joint armature="0.02" damping="0.3"/>
        <geom solimp="0.95 0.99 0.001"/>
        <default class="robot_vis"><geom contype="0" conaffinity="0"/></default>
        <default class="decor_vis"><geom contype="0" conaffinity="0" mass="0"/></default>
        <default class="jaw_col">
            <geom group="3" contype="1" conaffinity="1" condim="4"
                  friction="{mu_jaw:.4f} 0.006 0.0005" solref="0.004 1.0" solimp="0.90 0.98 0.0015"/>
        </default>
    </default>
    <worldbody>
        <light pos="-0.18 -0.34 0.92" dir="0.18 0.02 -1.0" diffuse="0.36 0.35 0.34"
               ambient="0.57 0.57 0.58" specular="0.08 0.08 0.08" castshadow="true"/>
        <light pos="-0.45 -0.15 0.55" dir="0.55 -0.25 -0.75" diffuse="0.18 0.18 0.19"
               ambient="0 0 0" specular="0.04 0.04 0.04" castshadow="false"/>

        <camera name="main_cam" pos="{CAM_POS[0]:.6f} {CAM_POS[1]:.6f} {CAM_POS[2]:.6f}"
                xyaxes="{CAM_X[0]:.7f} {CAM_X[1]:.7f} {CAM_X[2]:.7f} {CAM_Y[0]:.7f} {CAM_Y[1]:.7f} {CAM_Y[2]:.7f}"
                fovy="{FOVY:.5f}"/>
        <camera name="novel_cam" pos="-0.36 -0.78 0.36" xyaxes="0.80 -0.60 0.0 0.28 0.38 0.88" fovy="47"/>

        <geom name="table" group="3" type="plane" contype="2" conaffinity="2"
              pos="0 0 {Z_TAB:.6f}" size="1.2 1.2 0.01"
              condim="4" friction="{mu_tab:.4f} {tor_tab:.6f} {rol_tab:.6f}" solref="-{k_tab:.1f} -{b_tab:.2f}"/>
        <geom name="table_vis" class="decor_vis" type="box"
              pos="0.05 -0.38 {Z_TAB - 0.0122:.6f}" size="0.55 0.65 0.012" material="tab_mat"/>
        <geom name="back_wall" class="decor_vis" type="box"
              pos="0.376 -0.351 0.45" euler="0 0 -4.3" size="0.012 1.25 0.47" material="wall_mat"/>
        <geom name="side_wall" class="decor_vis" type="box"
              pos="-0.12 0.27 0.45" size="0.65 0.012 0.47" material="wall_mat"/>

        <body name="red_cube" pos="{xr:.6f} {yr:.6f} {Z_TAB + hr:.6f}" quat="{qr_w:.6f} 0 0 {qr_z:.6f}">
            <freejoint name="red_free"/>
            <geom name="red_cube_geom" type="box" contype="3" conaffinity="3"
                  size="{hr:.6f} {hr:.6f} {hr:.6f}" mass="{cube_mass:.5f}" material="cube_red"
                  condim="4" friction="{mu_tab:.4f} {tor_tab:.6f} {rol_tab:.6f}" solref="-{k_tab:.1f} -{b_tab:.2f}"/>
        </body>
        {bk_xml}

        <body name="base" pos="0 0 0">
            <geom class="robot_vis" type="cylinder" pos="0 -0.02 0.025" size="0.042 0.025" material="pla_blue"/>
            <geom class="decor_vis" type="box" pos="0 0.005 0.022" size="0.032 0.040 0.014" material="pla_blue"/>
            <geom class="decor_vis" type="box" pos="0 -0.038 0.030" size="0.021 0.022 0.020" material="servo_blk"/>
            <body name="shoulder_pan" pos="0 -0.0452 0.0165">
                <joint name="j0" type="hinge" axis="0 0 -1"/>
                <geom class="robot_vis" type="box" pos="0 -0.015 0.05" size="0.024 0.026 0.048" material="pla_red"/>
                <geom class="decor_vis" type="box" pos="0 -0.024 0.078" size="0.020 0.022 0.022" material="servo_blk"/>
                <geom class="decor_vis" type="cylinder" pos="0 -0.0306 0.1025" euler="0 90 0" size="0.022 0.025" material="pla_blue"/>
                <body name="upper_arm" pos="0 -0.0306 0.1025">
                    <joint name="j1" type="hinge" axis="-1 0 0"/>
                    <geom class="robot_vis" type="capsule" fromto="0 0 0 0 -0.11257 -0.0280" size="0.020" material="pla_red"/>
                    <geom class="decor_vis" type="box" pos="0 -0.056 -0.006" euler="-14 0 0" size="0.019 0.052 0.006" material="pla_blue"/>
                    <geom class="decor_vis" type="cylinder" pos="0 -0.11257 -0.0280" euler="0 90 0" size="0.021 0.022" material="pla_red"/>
                    <body name="lower_arm" pos="0 -0.11257 -0.0280">
                        <joint name="j2" type="hinge" axis="1 0 0"/>
                        <geom class="robot_vis" type="box" pos="0 -0.068 0.0026" size="0.016 0.058 0.016" material="pla_red"/>
                        <geom class="decor_vis" type="box" pos="0 -0.068 0.016" size="0.0165 0.055 0.0045" material="pla_blue"/>
                        <geom class="decor_vis" type="box" pos="0 -0.105 0.004" size="0.017 0.020 0.014" material="servo_blk"/>
                        <geom class="decor_vis" type="cylinder" pos="0 -0.1349 0.0052" euler="0 90 0" size="0.018 0.019" material="pla_red"/>
                        <body name="wrist" pos="0 -0.1349 0.0052">
                            <joint name="j3" type="hinge" axis="1 0 0"/>
                            <geom class="robot_vis" type="box" pos="0 -0.032 0.003" size="0.016 0.024 0.017" material="pla_red"/>
                            <geom class="decor_vis" type="box" pos="-0.002 -0.033 0.003" size="0.0165 0.015 0.014" material="servo_blk"/>
                            <geom class="decor_vis" type="box" pos="0 -0.032 0.018" size="0.0165 0.023 0.004" material="pla_blue"/>
                            <geom class="decor_vis" type="capsule" fromto="0 -0.012 0.022 0 -0.032 0.038" size="0.0018" material="servo_blk"/>
                            <geom class="decor_vis" type="capsule" fromto="0 -0.032 0.038 0 -0.055 0.024" size="0.0018" material="servo_blk"/>
                            <body name="fixed_jaw" pos="0 -0.0601 0">
                                <joint name="j4" type="hinge" axis="0 -1 0"/>
                                <geom class="robot_vis" type="box" pos="0 -0.024 0.010" size="0.015 0.014 0.022" material="pla_blue"/>
                                <geom class="decor_vis" type="box" pos="0 -0.022 -0.016" size="0.0145 0.015 0.007" material="pla_red"/>
                                <geom class="decor_vis" type="box" pos="0 -0.022 0.016" size="0.0155 0.013 0.012" material="servo_blk"/>
                                <geom class="decor_vis" type="capsule" fromto="0 -0.036 -0.019 0 -0.102 -0.0045" size="0.0055" material="pla_red"/>
                                <geom class="decor_vis" type="box" pos="0 {y_mid_box:.6f} {z_fixed_wall - 0.0022:.6f}" size="0.0145 {h_box:.6f} 0.0022" material="pla_blue"/>
                                <geom name="fixed_pad" class="jaw_col" type="box" pos="0 {y_mid_box:.6f} {z_fixed_wall - 0.0022:.6f}" size="0.0150 {h_box:.6f} 0.0022"/>
                                <geom name="fixed_tip" class="jaw_col" type="capsule" fromto="-0.0150 {tip_y + 0.002:.6f} {z_fixed_wall - 0.0022:.6f} 0.0150 {tip_y + 0.002:.6f} {z_fixed_wall - 0.0022:.6f}" size="0.0022"/>
                                <site name="hand_site" pos="0 -0.1000 0" size="0.002"/>

                                <body name="moving_jaw_mount" pos="0 -0.028 {z_piv:.6f}" euler="20.390625 0 0">
                                    <joint name="jg" type="hinge" axis="-1 0 0" armature="0.0006" damping="0.008"/>
                                    <geom class="robot_vis" type="cylinder" pos="0 0 0" euler="0 90 0" size="0.013 0.014" material="servo_blk"/>
                                    <geom class="decor_vis" type="capsule" fromto="0 -0.004 0.006 0 -0.074 {dz_mov_wall + 0.0045:.6f}" size="0.0055" material="pla_red"/>
                                    <geom class="decor_vis" type="box" pos="0 {ym_mid_box:.6f} {dz_mov_wall + 0.0022:.6f}" size="0.0145 {h_box:.6f} 0.0022" material="pla_red"/>
                                    <geom name="moving_pad" class="jaw_col" type="box" pos="0 {ym_mid_box:.6f} {dz_mov_wall + 0.0022:.6f}" size="0.0150 {h_box:.6f} 0.0022"/>
                                    <geom name="moving_tip" class="jaw_col" type="capsule" fromto="-0.0150 {ym_tip_cap:.6f} {dz_mov_wall + 0.0022:.6f} 0.0150 {ym_tip_cap:.6f} {dz_mov_wall + 0.0022:.6f}" size="0.0022"/>
                                </body>
                            </body>
                        </body>
                    </body>
                </body>
            </body>
        </body>
    </worldbody>
    <contact>
        <pair geom1="table" geom2="red_cube_geom" condim="4"
              friction="{mu_tab:.4f} {mu_tab:.4f} {tor_tab:.6f} {rol_tab:.6f}"
              solref="-{k_tab:.1f} -{b_tab:.2f}" solimp="0.95 0.99 0.001"/>
    </contact>
    <actuator>
        <position name="a0" joint="j0" kp="1000" kv="22" forcerange="-25 25"/>
        <position name="a1" joint="j1" kp="1000" kv="22" forcerange="-35 35"/>
        <position name="a2" joint="j2" kp="1000" kv="22" forcerange="-30 30"/>
        <position name="a3" joint="j3" kp="1000" kv="22" forcerange="-20 20"/>
        <position name="a4" joint="j4" kp="1000" kv="22" forcerange="-15 15"/>
        <position name="ag" joint="jg" kp="90" kv="0.9" forcerange="-2.4 2.4"/>
    </actuator>
</mujoco>"""


def render_initial_robot_mask(q0_rad):
    """Render the 3D robot silhouette at frame 0 to exclude dark arm servos from black-cube detection."""
    m = mujoco.MjModel.from_xml_string(build_mjcf((2.0, 0.0, 0.0), None))
    d = mujoco.MjData(m)
    j_qadr = np.array([
        m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nm)]
        for nm in ("j0", "j1", "j2", "j3", "j4", "jg")
    ])
    d.qpos[j_qadr] = q0_rad
    mujoco.mj_forward(m, d)

    non_rob_gids = {
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, nm)
        for nm in ("table_vis", "back_wall", "side_wall", "red_cube_geom")
    }
    rend = mujoco.Renderer(m, IMG_H, IMG_W)
    rend.enable_segmentation_rendering()
    rend.update_scene(d, camera="main_cam")
    seg = rend.render()
    rend.close()

    gids = seg[:, :, 0]
    is_geom = seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    rob_mask = is_geom & (gids >= 0) & (~np.isin(gids, list(non_rob_gids)))
    return cv2.dilate(rob_mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0


def detect_initial_scene(in_dir, q0_rad):
    """Fit initial 3D poses of the red cube and optional standing black cube from frame 0."""
    first_bgr = cv2.imread(os.path.join(in_dir, "first.png"), cv2.IMREAD_COLOR)
    mask_raw = cv2.imread(os.path.join(in_dir, "mask_cube.png"), cv2.IMREAD_GRAYSCALE)
    if first_bgr is None or mask_raw is None:
        raise FileNotFoundError(f"Missing first.png or mask_cube.png in {in_dir}")

    mcube = mask_raw > 127
    red_pose, _ = fit_cube_to_mask(mcube, L_RED)

    # Detect standing black cube from first.png without any stored background image
    rob_mask0 = render_initial_robot_mask(q0_rad)
    red_dil = cv2.dilate(mcube.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0

    b = first_bgr[:, :, 0].astype(np.int32)
    g = first_bgr[:, :, 1].astype(np.int32)
    r = first_bgr[:, :, 2].astype(np.int32)
    max_c = np.maximum(np.maximum(b, g), r)
    sat_c = np.maximum(np.abs(r - g), np.abs(b - g))

    dark = (max_c < 62) & (sat_c < 28) & (~red_dil) & (~rob_mask0)
    dark[:312, :] = False  # above table horizon is wall

    dark_clean = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    nl, lbl, stats, _ = cv2.connectedComponentsWithStats(dark_clean)
    nl_raw, lbl_raw = cv2.connectedComponents(dark.astype(np.uint8))

    bk_pose = None
    best_iou = 0.0
    for i in range(1, nl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        w_b = int(stats[i, cv2.CC_STAT_WIDTH])
        h_b = int(stats[i, cv2.CC_STAT_HEIGHT])
        fill_ratio = area / float(max(1, w_b * h_b))
        if area >= 320 and h_b >= 20 and w_b >= 14 and fill_ratio > 0.52:
            orig_id = int(lbl_raw[lbl == i][0])
            cand_mask = lbl_raw == orig_id if orig_id > 0 else (lbl == i)
            cand_pose, cand_iou = fit_cube_to_mask(cand_mask, L_BK)
            if cand_iou > max(0.55, best_iou):
                best_iou = cand_iou
                bk_pose = cand_pose

    # Sample ambient wall and table tint from unoccluded background regions of first.png
    valid_bg = (~rob_mask0) & (~red_dil) & (~dark)
    wall_zone = valid_bg.copy()
    wall_zone[140:, :] = False
    tab_zone = valid_bg.copy()
    tab_zone[:425, :] = False

    wall_bgr = np.median(first_bgr[wall_zone], axis=0) if np.any(wall_zone) else np.array([145.0, 140.0, 136.0])
    tab_bgr = np.median(first_bgr[tab_zone], axis=0) if np.any(tab_zone) else np.array([115.0, 128.0, 136.0])
    return red_pose, bk_pose, wall_bgr[::-1], tab_bgr[::-1]


def paint_table_texture(model, tab_rgb=None):
    """Procedurally generate the 3D table surface texture with the 47 ring targets."""
    tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, "tab_tex")
    adr = int(model.tex_adr[tid])
    h_tex = int(model.tex_height[tid])
    w_tex = int(model.tex_width[tid])
    n_ch = int(model.tex_nchannel[tid])

    if tab_rgb is None:
        base_rgb = np.array([180, 163, 143], dtype=np.uint8)
    else:
        base_rgb = np.clip(tab_rgb * 1.08, 80, 235).astype(np.uint8)

    img = np.broadcast_to(base_rgb, (h_tex, w_tex, 3)).copy()
    for u, v in RING_UVS:
        rc = np.array([(u - CX) / F_LEN, (v - CY) / F_LEN, 1.0])
        rw = R_CAM.T @ rc
        pw = CAM_POS + ((Z_TAB - CAM_POS[2]) / rw[2]) * rw
        col = int(round((pw[0] - (-0.50)) / 1.10 * w_tex))
        row = int(round((0.27 - pw[1]) / 1.30 * h_tex))
        if 0 <= col < w_tex and 0 <= row < h_tex:
            cv2.circle(img, (col, row), 4, (50, 48, 44), -1, lineType=cv2.LINE_AA)
            cv2.circle(img, (col, row), 2, (215, 208, 198), -1, lineType=cv2.LINE_AA)

    model.tex_data[adr : adr + h_tex * w_tex * n_ch] = img.ravel()


def open_mp4_writer(path):
    """Open a 30 fps H.264 yuv420p MP4 stream via imageio-ffmpeg."""
    writer = imageio_ffmpeg.write_frames(
        path,
        (IMG_W, IMG_H),
        fps=FPS,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        quality=8,
        macro_block_size=16,
    )
    writer.send(None)
    return writer


def simulate(in_dir, out_dir, do_render=False):
    """Run one continuous physics simulation from t[0] to t[-1] and save outputs."""
    os.makedirs(out_dir, exist_ok=True)
    rob = np.load(os.path.join(in_dir, "robot.npz"))
    t_arr = np.asarray(rob["t"], dtype=np.float64)
    joints_deg = np.asarray(rob["joints"], dtype=np.float64)
    gripper_raw = np.asarray(rob["gripper"], dtype=np.float64)

    n_frames = len(t_arr)
    if joints_deg.shape != (n_frames, 5) or gripper_raw.shape != (n_frames,):
        raise ValueError("Mismatched trajectory array shapes in robot.npz")

    q_rad = np.radians(np.column_stack([joints_deg, gripper_raw * GRIPPER_DEG_PER_UNIT]))
    red_pose, bk_pose, wall_rgb, tab_rgb = detect_initial_scene(in_dir, q_rad[0])

    xml = build_mjcf(red_pose, bk_pose, wall_rgb=wall_rgb)
    model = mujoco.MjModel.from_xml_string(xml)
    if do_render:
        paint_table_texture(model, tab_rgb=tab_rgb)
    data = mujoco.MjData(model)

    j_qadr = np.array([
        model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, nm)]
        for nm in ("j0", "j1", "j2", "j3", "j4", "jg")
    ])
    red_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "red_cube_geom")

    t0 = float(t_arr[0])
    data.time = t0
    data.qpos[j_qadr] = q_rad[0]
    data.ctrl[:] = q_rad[0]
    mujoco.mj_forward(model, data)

    ff_gain = np.array([22.0 / 1000.0] * 5 + [0.9 / 90.0], dtype=np.float64)
    if n_frames >= 3:
        cs = CubicSpline(t_arr, q_rad, bc_type="natural")
        cs_dot = cs.derivative(1)
        eval_ctrl = lambda tm: cs(tm) + (ff_gain * cs_dot(tm) if tm > t0 else 0.0)
    elif n_frames == 2:
        dt_span = max(1e-6, float(t_arr[1] - t_arr[0]))
        slope = (q_rad[1] - q_rad[0]) / dt_span
        eval_ctrl = lambda tm: q_rad[0] + (tm - t0) * slope + (ff_gain * slope if tm > t0 else 0.0)
    else:
        eval_ctrl = lambda tm: q_rad[0]

    dt = float(model.opt.timestep)
    masks = np.zeros((n_frames, IMG_H, IMG_W), dtype=bool)

    seg_renderer = mujoco.Renderer(model, height=IMG_H, width=IMG_W)
    seg_renderer.enable_segmentation_rendering()

    rgb_renderer = None
    cam_writer = None
    nov_writer = None
    if do_render:
        rgb_renderer = mujoco.Renderer(model, height=IMG_H, width=IMG_W)
        cam_writer = open_mp4_writer(os.path.join(out_dir, "camera.mp4"))
        nov_writer = open_mp4_writer(os.path.join(out_dir, "novel.mp4"))

    try:
        for i in range(n_frames):
            t_target = float(t_arr[i])
            while data.time < t_target - 1e-7:
                t_next = min(data.time + dt, t_target)
                tm = max(t0, 0.5 * (data.time + t_next) - T_CAM_DELAY)
                data.ctrl[:] = eval_ctrl(tm)
                mujoco.mj_step(model, data)

            seg_renderer.update_scene(data, camera="main_cam")
            seg = seg_renderer.render()
            masks[i] = (seg[:, :, 0] == red_gid) & (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))

            if do_render:
                rgb_renderer.update_scene(data, camera="main_cam")
                cam_writer.send(np.ascontiguousarray(rgb_renderer.render()))
                rgb_renderer.update_scene(data, camera="novel_cam")
                nov_writer.send(np.ascontiguousarray(rgb_renderer.render()))
    finally:
        seg_renderer.close()
        if rgb_renderer is not None:
            rgb_renderer.close()
        if cam_writer is not None:
            cam_writer.close()
        if nov_writer is not None:
            nov_writer.close()

    np.savez_compressed(os.path.join(out_dir, "masks.npz"), cube=masks)


def main():
    parser = argparse.ArgumentParser(description="SO-100 cube throw physics simulator.")
    parser.add_argument("in_dir", help="Input episode directory containing first.png, mask_cube.png, robot.npz")
    parser.add_argument("out_dir", help="Output directory for masks.npz (and camera.mp4, novel.mp4 with --render)")
    parser.add_argument("--render", action="store_true", help="Also render camera.mp4 and novel.mp4 at 30 fps")
    args = parser.parse_args()
    simulate(args.in_dir, args.out_dir, do_render=args.render)


if __name__ == "__main__":
    main()
