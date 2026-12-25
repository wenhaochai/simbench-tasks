import os
os.environ.setdefault('MUJOCO_GL', 'egl')
import sys
import time
import argparse
import numpy as np
import cv2
import mujoco
from scipy.spatial.transform import Rotation as R
from scipy.optimize import minimize

# Calibrated Camera & Robot Constants
F_PX = 555.0
CX_PX, CY_PX = 320.0, 240.0
CAM_W = np.array([0.13397177, 0.03451785, 0.10816608])
RC = np.array([
    [ 0.02016245, -0.99899977, -0.03991148],
    [-0.63395195,  0.01809406, -0.77316074],
    [ 0.77310957,  0.04089077, -0.63295303],
])
TV = -RC @ CAM_W
K_MAT = np.array([[F_PX, 0.0, CX_PX], [0.0, F_PX, CY_PX], [0.0, 0.0, 1.0]])

R_SH_L = np.array([
    [ 0.0066402,  0.9999589, -0.0061693],
    [ 0.0079199,  0.0061168,  0.9999499],
    [ 0.9999466, -0.0066887, -0.0078790],
])
R_SH_R = np.array([
    [ 0.05743613, -0.99816610,  0.01911888],
    [ 0.00531943, -0.01884425, -0.99980828],
    [ 0.99833501,  0.05752682,  0.00422733],
])
D_SH = 0.05808042

P_LED_L = np.array([ 0.013376,  0.017128, -0.043493])
P_LED_R = np.array([-0.034796, -0.010085, -0.018215])
P_TIP_L = np.array([-0.039806, -0.093530,  0.066888])
P_TIP_R = np.array([-0.072258,  0.033613,  0.109179])

# 7-DOF Product-of-Exponentials FK Parameters (fallback when joints are modified directly)
FK_W_L = np.array([
    [-0.603662, -0.330370,  0.725567],
    [ 0.688845,  0.142086,  0.710848],
    [-0.974449,  0.217980,  0.054174],
    [-0.371017, -0.459558,  0.806940],
    [-0.584288,  0.811496,  0.009004],
    [-0.238764, -0.292044,  0.926122],
    [-0.270396,  0.949203,  0.160932],
])
FK_R0_L = np.array([
    [-0.437838,  0.821497, -0.365294],
    [ 0.036512,  0.422221,  0.905757],
    [ 0.898312,  0.383238, -0.214859],
])
FK_LS_L = np.array([
    [-0.141749,  0.050091, -0.118094],
    [ 0.006260, -0.154221, -0.087982],
    [-0.111277, -0.126320,  0.020339],
    [-0.021389,  0.245730,  0.140167],
    [-0.274080, -0.023142, -0.129140],
    [-0.113386,  0.092054, -0.083451],
    [ 0.339156,  0.118480,  0.041552],
    [-0.387904, -0.086176,  0.027047],
])

FK_W_R = np.array([
    [-0.276764, -0.224043,  0.934455],
    [-0.976008,  0.152807,  0.155110],
    [-0.993136, -0.066210,  0.096420],
    [ 0.180519, -0.003826, -0.983564],
    [-0.594914, -0.783683,  0.178654],
    [-0.184747,  0.071835, -0.980157],
    [ 0.594721, -0.786337, -0.167277],
])
FK_R0_R = np.array([
    [ 0.149520, -0.758240, -0.634598],
    [-0.276187,  0.584238, -0.763142],
    [ 0.949402,  0.289373, -0.122061],
])
FK_LS_R = np.array([
    [-0.103697,  0.202187,  0.087356],
    [-0.151074, -0.300259, -0.047142],
    [-0.060976,  0.093335,  0.132036],
    [-0.075501,  0.073744, -0.031016],
    [-0.362105,  0.076147, -0.083628],
    [-0.018390, -0.170937, -0.022921],
    [-0.087687, -0.010124,  0.001927],
    [-0.045105,  0.017671,  0.022658],
])

# Physical Microwave & Door Dimensions
W_DOOR = 0.3530
H_DOOR = 0.2282
D_DOOR = 0.0195
HX_OFF = -0.0072   # front face of door is at x0 = +0.0072 m
HY_OFF =  0.0134   # left edge of door is at y0 = +0.0134 m
DISP_LOC = np.array([-HX_OFF, -0.3786, 0.1985])

# Preloaded Torsion Spring + Hinge Hard Open Stop Parameters
OMEGA_N = 5.68
ZETA_DAMP = 1.86
SPRING_REF = 1.370   # 78.5 deg spring preload angle
THETA_MAX = 1.156    # 66.23 deg physical hinge open stop

# Visual shoulder anchors on humanoid torso for upper-arm / forearm rendering
SH_VIS_L = np.array([-0.02,  0.180, -0.055])
SH_VIS_R = np.array([-0.02, -0.180, -0.055])


def fk_7dof(joints, ws_base, R0_base, ls):
    N = len(joints)
    cur = np.broadcast_to(np.eye(3), (N, 3, 3)).copy()
    pos = np.broadcast_to(ls[0], (N, 3)).copy()
    for k in range(7):
        w = ws_base[k] / np.linalg.norm(ws_base[k])
        cur = cur @ R.from_rotvec(joints[:, k:k+1] * w[None, :]).as_matrix()
        pos = pos + np.einsum('nij,j->ni', cur, ls[k + 1])
    rot_mats = cur @ R0_base
    return pos, rot_mats


def door_poly_2d(Xh, Yh, Zb, yaw, th=0.0):
    x0, x1 = -HX_OFF, -HX_OFF + D_DOOR
    y0, y1 = HY_OFF, HY_OFF - W_DOOR
    r_bl = 0.018
    pts_yz = [[y0, H_DOOR], [y1, H_DOOR], [y1, 0.0]]
    for a in np.linspace(1.5 * np.pi, 2.0 * np.pi, 6):
        pts_yz.append([y0 - r_bl + r_bl * np.cos(a), r_bl + r_bl * np.sin(a)])
    yz = np.array(pts_yz)
    cl = np.vstack([
        np.column_stack([np.full(len(yz), x0), yz]),
        np.column_stack([np.full(len(yz), x1), yz]),
    ])
    ca, sa = np.cos(yaw - th), np.sin(yaw - th)
    Rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    cw = (Rz @ cl.T).T + np.array([Xh, Yh, Zb])
    Pc = (RC @ cw.T).T + TV
    if (Pc[:, 2] <= 0.05).any():
        return np.zeros((480, 640), dtype=bool)
    uv = (K_MAT @ (Pc / Pc[:, 2:3]).T).T[:, :2]
    hull = cv2.convexHull(uv.astype(np.float32)).astype(np.int32)
    msk = np.zeros((480, 640), dtype=np.uint8)
    cv2.fillConvexPoly(msk, hull, 1)
    return msk > 0


def fit_initial_pose(first_bgr, mask_door_bool):
    """Fit 3D microwave pose (Xh, Yh, Zb, yaw, theta0) strictly from frame 0."""
    gray = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2GRAY)
    ys_m, xs_m = np.where(mask_door_bool)
    if len(xs_m) < 50:
        return 0.676, 0.242, -0.3835, -0.035, 0.0
    w_px = xs_m.max() - xs_m.min()
    h_px = ys_m.max() - ys_m.min()
    starts_open = (h_px > 1.3 * w_px)

    u_d, v_d = None, None
    x_s0 = min(638, (xs_m.max() + 4) if not starts_open else 450)
    x_s1 = min(639, x_s0 + 95)
    y_s0 = max(0, ys_m.min() + 8)
    y_s1 = min(479, ys_m.min() + 75)
    if x_s1 > x_s0 + 10 and y_s1 > y_s0 + 10:
        roi = gray[y_s0:y_s1, x_s0:x_s1]
        num, _, st, cent = cv2.connectedComponentsWithStats((roi < 48).astype(np.uint8))
        if num > 1:
            best = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
            if st[best, cv2.CC_STAT_AREA] >= 60:
                u_d = x_s0 + cent[best, 0]
                v_d = y_s0 + cent[best, 1]

    sl_s = None
    if not starts_open and w_px > 120:
        xs_col = np.arange(xs_m.min() + 25, xs_m.max() - 20)
        ys_seam = []
        for x in xs_col:
            col_ys = np.where(mask_door_bool[:, x])[0]
            if len(col_ys) == 0:
                continue
            yt = col_ys.min()
            lo, hi = max(0, yt - 8), min(479, yt + 8)
            ys_seam.append((x, lo + int(np.argmin(gray[lo:hi+1, x]))))
        if len(ys_seam) > 30:
            xs_a, ys_a = zip(*ys_seam)
            sl_s, _ = np.polyfit(xs_a, ys_a, 1)

    th0_init = THETA_MAX if starts_open else 0.0

    def loss(q):
        Xh, Yh, Zb, yaw = q[:4]
        th0 = q[4] if starts_open else 0.0
        if not (0.45 < Xh < 0.95 and -0.10 < Yh < 0.55 and -0.55 < Zb < -0.20 and -0.6 < yaw < 0.6):
            return 1e9
        mc = door_poly_2d(Xh, Yh, Zb, yaw, th0)
        val = float((mc ^ mask_door_bool).sum())
        val += ((Zb - (-0.3835)) * 8000.0) ** 2
        ca, sa = np.cos(yaw), np.sin(yaw)
        Rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
        if u_d is not None:
            pw_d = Rz @ DISP_LOC + np.array([Xh, Yh, Zb])
            pc_d = RC @ pw_d + TV
            ud_p = F_PX * pc_d[0] / pc_d[2] + CX_PX
            vd_p = F_PX * pc_d[1] / pc_d[2] + CY_PX
            val += (ud_p - u_d) ** 2 * 18.0 + (vd_p - v_d) ** 2 * 3.0
        if sl_s is not None:
            c_top = (Rz @ np.array([[-HX_OFF, HY_OFF, H_DOOR], [-HX_OFF, HY_OFF - W_DOOR, H_DOOR]]).T).T + np.array([Xh, Yh, Zb])
            pc_t = (RC @ c_top.T).T + TV
            uv_t = (K_MAT @ (pc_t / pc_t[:, 2:3]).T).T[:, :2]
            sl_p = (uv_t[1, 1] - uv_t[0, 1]) / (uv_t[1, 0] - uv_t[0, 0]) + 0.0164
            val += ((sl_p - sl_s) * 3200.0) ** 2
        return val

    q_init = [0.675, 0.242, -0.3835, -0.035] + ([th0_init] if starts_open else [])
    sol = minimize(loss, q_init, method='Powell', options={'maxiter': 45, 'ftol': 1e-3})
    sol = minimize(loss, sol.x, method='Nelder-Mead', options={'maxiter': 350})
    Xh, Yh, Zb, yaw = sol.x[:4]
    th0 = float(np.clip(sol.x[4], 0.0, THETA_MAX)) if starts_open else 0.0
    return Xh, Yh, Zb, yaw, th0


def build_scene_xml(Xh, Yh, Zb, yaw):
    x_mj = RC[0, :]
    y_mj = -RC[1, :]
    fovy_deg = np.degrees(2.0 * np.arctan(240.0 / F_PX))
    cam_pos_str = f"{CAM_W[0]:.6f} {CAM_W[1]:.6f} {CAM_W[2]:.6f}"
    cam_xy_str = f"{x_mj[0]:.6f} {x_mj[1]:.6f} {x_mj[2]:.6f} {y_mj[0]:.6f} {y_mj[1]:.6f} {y_mj[2]:.6f}"

    # Wide elevated front-right three-quarter view framing full humanoid robot, both arms, button press, cavity & door closing
    nov_pos = np.array([0.02, -0.82, 0.26])
    nov_tgt = np.array([0.44,  0.02, -0.17])
    nov_fwd = nov_tgt - nov_pos; nov_fwd /= np.linalg.norm(nov_fwd)
    nov_x = np.cross(nov_fwd, np.array([0.0, 0.0, 1.0])); nov_x /= np.linalg.norm(nov_x)
    nov_y = np.cross(nov_x, nov_fwd); nov_y /= np.linalg.norm(nov_y)
    nov_pos_str = f"{nov_pos[0]:.5f} {nov_pos[1]:.5f} {nov_pos[2]:.5f}"
    nov_xy_str = f"{nov_x[0]:.5f} {nov_x[1]:.5f} {nov_x[2]:.5f} {nov_y[0]:.5f} {nov_y[1]:.5f} {nov_y[2]:.5f}"

    qw, qx, qy, qz = np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)
    x0 = -HX_OFF  # +0.0072 m
    y0, y1 = HY_OFF, HY_OFF - W_DOOR
    r_bl = 0.018
    cx_slab = x0 + 0.5 * D_DOOR
    hx_slab = 0.5 * D_DOOR

    # Window opening coordinates inside door ([y1, y0] x [0, H_DOOR]):
    yw_L = y0 - 0.0625   # -0.0491
    yw_R = y1 + 0.0713   # -0.2683
    zw_B = 0.0472
    zw_T = 0.1547

    cy_top = 0.5 * (y0 + y1); hy_top = 0.5 * (y0 - y1)
    cz_top = 0.5 * (zw_T + H_DOOR); hz_top = 0.5 * (H_DOOR - zw_T)
    cy_bot = 0.5 * ((y0 - r_bl) + y1); hy_bot = 0.5 * ((y0 - r_bl) - y1)
    cz_bot = 0.5 * zw_B; hz_bot = 0.5 * zw_B
    cy_blf = y0 - 0.5 * r_bl; hy_blf = 0.5 * r_bl
    cz_blf = 0.5 * (r_bl + zw_B); hz_blf = 0.5 * (zw_B - r_bl)
    cy_lft = 0.5 * (y0 + yw_L); hy_lft = 0.5 * (y0 - yw_L)
    cz_mid = 0.5 * (zw_B + zw_T); hz_mid = 0.5 * (zw_T - zw_B)
    cy_rgt = 0.5 * (yw_R + y1); hy_rgt = 0.5 * (yw_R - y1)
    cy_win = 0.5 * (yw_L + yw_R); hy_win = 0.5 * (yw_L - yw_R)
    cy_cyl = y0 - r_bl; cz_cyl = r_bl

    x_pin0 = x0 + D_DOOR + 0.015
    y_pin = -0.320
    z_pin = 0.110

    I_hinge = 0.0024 + 0.20 * (0.16 ** 2 + 0.017 ** 2)
    K_hinge = I_hinge * (OMEGA_N ** 2)
    B_hinge = I_hinge * 2.0 * ZETA_DAMP * OMEGA_N

    # Soft fabric curtain folds across back and left walls
    pleats = []
    for ip, yp in enumerate(np.linspace(-0.96, 0.96, 33)):
        shade = 0.75 + 0.016 * np.sin(ip * 1.7) + 0.010 * ((ip % 2) * 2 - 1)
        xp = 1.145 + 0.004 * np.sin(ip * 2.1)
        pleats.append(
            f'<geom name="curtain_{ip}" group="1" type="capsule" fromto="{xp:.4f} {yp:.4f} -0.50 {xp:.4f} {yp+0.010:.4f} 0.85" '
            f'size="0.044" rgba="{shade:.3f} {shade:.3f} {shade-0.004:.3f} 1"/>'
        )
    pleats_xml = "\n        ".join(pleats)

    keypad_geoms = []
    for ir, zr in enumerate([0.156, 0.138, 0.120, 0.104]):
        for ic, yc in enumerate([-0.354, -0.373, -0.392]):
            if ir == 0:
                keypad_geoms.append(
                    f'<geom name="kp_{ir}_{ic}" group="1" type="cylinder" pos="{x0 + 0.004:.5f} {yc:.5f} {zr:.5f}" '
                    f'euler="0 1.5708 0" size="0.0035 0.0012" rgba="0.32 0.31 0.30 1"/>'
                )
            else:
                keypad_geoms.append(
                    f'<geom name="kp_{ir}_{ic}" group="1" type="box" pos="{x0 + 0.004:.5f} {yc:.5f} {zr:.5f}" '
                    f'size="0.0012 0.0072 0.0055" rgba="0.72 0.70 0.66 1"/>'
                )
    keypad_xml = "\n          ".join(keypad_geoms)

    xml = f"""<mujoco model="microwave_scene">
      <compiler angle="radian"/>
      <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"/>
      <visual>
        <global offwidth="640" offheight="480"/>
        <quality shadowsize="2048"/>
        <headlight ambient="0.44 0.44 0.44" diffuse="0.44 0.44 0.43" specular="0.12 0.12 0.12"/>
      </visual>
      <default>
        <geom contype="0" conaffinity="0" solref="0.005 1.0" solimp="0.93 0.98 0.001"/>
      </default>
      <asset>
        <texture name="sky_tex" type="skybox" builtin="gradient" rgb1="0.78 0.79 0.80" rgb2="0.64 0.65 0.67" width="256" height="256"/>
        <material name="mat_metal_brown" specular="0.55" shininess="0.45"/>
        <material name="mat_metal_gold" specular="0.80" shininess="0.65"/>
        <material name="mat_silver" specular="0.65" shininess="0.50"/>
        <material name="mat_mw_shell" specular="0.25" shininess="0.30"/>
        <material name="mat_glass" specular="0.70" shininess="0.75"/>
        <material name="mat_glow" emission="0.85" specular="0.20"/>
        <material name="mat_table" specular="0.10" shininess="0.12"/>
      </asset>

      <worldbody>
        <light name="room_key" pos="0.42 0.05 0.95" dir="0.15 -0.05 -1.0" diffuse="0.36 0.36 0.35" specular="0.18 0.18 0.18" castshadow="true"/>
        <light name="room_fill" pos="-0.10 -0.55 0.60" dir="0.45 0.45 -0.75" diffuse="0.22 0.22 0.23" specular="0.08 0.08 0.08" castshadow="false"/>

        <camera name="record_cam" pos="{cam_pos_str}" xyaxes="{cam_xy_str}" fovy="{fovy_deg:.5f}"/>
        <camera name="novel_cam" pos="{nov_pos_str}" xyaxes="{nov_xy_str}" fovy="55"/>

        <!-- Matte Lab Tabletop, Room Walls, Power Cord & Soft Draped Curtain -->
        <geom name="lab_floor" group="1" type="box" pos="0.45 0.0 {Zb - 0.55:.5f}" size="1.20 1.40 0.02" rgba="0.56 0.57 0.58 1"/>
        <geom name="left_wall" group="1" type="box" pos="0.40 0.96 0.15" size="0.90 0.02 0.78" rgba="0.74 0.75 0.75 1"/>
        <geom name="back_left_wall" group="1" type="box" pos="-0.45 0.0 0.15" size="0.02 1.05 0.78" rgba="0.72 0.73 0.74 1"/>
        <geom name="table_top" group="1" material="mat_table" type="box" pos="0.56 0.0 {Zb - 0.024:.5f}" size="0.62 0.94 0.020" rgba="0.66 0.68 0.68 1"/>
        <geom name="wall_socket" group="1" type="box" pos="0.72 0.56 {Zb + 0.012:.5f}" size="0.045 0.032 0.016" euler="0 0 0.22" rgba="0.86 0.86 0.85 1"/>
        <geom name="cord_1" group="1" type="capsule" fromto="0.72 0.53 {Zb + 0.006:.5f} 0.77 0.41 {Zb + 0.004:.5f}" size="0.0038" rgba="0.10 0.10 0.11 1"/>
        <geom name="cord_2" group="1" type="capsule" fromto="0.77 0.41 {Zb + 0.004:.5f} 0.83 0.29 {Zb + 0.006:.5f}" size="0.0038" rgba="0.10 0.10 0.11 1"/>
        <geom name="backdrop" group="1" type="box" pos="1.16 0.0 0.15" size="0.02 1.05 0.78" rgba="0.74 0.74 0.73 1"/>
        {pleats_xml}

        <!-- AlphaBot 2 Humanoid Torso & Head Assembly (strictly behind record_cam, visible in novel_cam) -->
        <body name="robot_torso" pos="0 0 0">
          <geom name="torso_column" group="1" type="cylinder" pos="-0.06 0.0 -0.32" size="0.095 0.28" rgba="0.20 0.21 0.23 1"/>
          <geom name="torso_chest" group="1" material="mat_silver" type="box" pos="-0.05 0.0 -0.10" size="0.082 0.148 0.115" rgba="0.74 0.76 0.78 1"/>
          <geom name="torso_trim" group="1" type="box" pos="0.030 0.0 -0.10" size="0.008 0.125 0.095" rgba="0.16 0.17 0.19 1"/>
          <geom name="sh_mount_L" group="1" material="mat_metal_brown" type="cylinder" pos="{SH_VIS_L[0]:.4f} {SH_VIS_L[1]-0.025:.4f} {SH_VIS_L[2]:.4f}" euler="1.5708 0 0" size="0.045 0.035" rgba="0.26 0.13 0.09 1"/>
          <geom name="sh_cap_L" group="1" material="mat_metal_gold" type="cylinder" pos="{SH_VIS_L[0]:.4f} {SH_VIS_L[1]+0.012:.4f} {SH_VIS_L[2]:.4f}" euler="1.5708 0 0" size="0.042 0.005" rgba="0.74 0.62 0.36 1"/>
          <geom name="sh_mount_R" group="1" material="mat_metal_brown" type="cylinder" pos="{SH_VIS_R[0]:.4f} {SH_VIS_R[1]+0.025:.4f} {SH_VIS_R[2]:.4f}" euler="1.5708 0 0" size="0.045 0.035" rgba="0.26 0.13 0.09 1"/>
          <geom name="sh_cap_R" group="1" material="mat_metal_gold" type="cylinder" pos="{SH_VIS_R[0]:.4f} {SH_VIS_R[1]-0.012:.4f} {SH_VIS_R[2]:.4f}" euler="1.5708 0 0" size="0.042 0.005" rgba="0.74 0.62 0.36 1"/>
          <geom name="neck_post" group="1" type="cylinder" pos="-0.01 0.02 0.06" euler="0 0.35 0" size="0.028 0.065" rgba="0.22 0.23 0.25 1"/>
          <geom name="head_visor" group="1" material="mat_silver" type="box" pos="0.042 0.034 0.140" euler="0 0.62 0" size="0.042 0.072 0.034" rgba="0.78 0.80 0.82 1"/>
          <geom name="head_glass" group="1" type="box" pos="0.076 0.034 0.122" euler="0 0.62 0" size="0.010 0.062 0.022" rgba="0.08 0.10 0.12 1"/>
        </body>

        <!-- Visual-Only Mocap Upper-Arm, Forearm & 4-Bar Gripper Linkage Bodies -->
        <body name="vis_upper_L" mocap="true" pos="0.1 0.22 -0.05">
          <geom name="g_upper_L" group="1" material="mat_metal_brown" type="capsule" size="0.037 0.125" rgba="0.26 0.13 0.09 1"/>
          <geom name="g_elbow_L" group="1" material="mat_metal_gold" type="cylinder" pos="0 0 0.120" size="0.038 0.014" rgba="0.74 0.62 0.36 1"/>
        </body>
        <body name="vis_fore_L" mocap="true" pos="0.2 0.25 -0.08">
          <geom name="g_fore_L" group="1" material="mat_metal_brown" type="capsule" size="0.034 0.115" rgba="0.26 0.13 0.09 1"/>
        </body>
        <body name="vis_upper_R" mocap="true" pos="0.1 -0.22 -0.05">
          <geom name="g_upper_R" group="1" material="mat_metal_brown" type="capsule" size="0.037 0.125" rgba="0.26 0.13 0.09 1"/>
          <geom name="g_elbow_R" group="1" material="mat_metal_gold" type="cylinder" pos="0 0 0.120" size="0.038 0.014" rgba="0.74 0.62 0.36 1"/>
        </body>
        <body name="vis_fore_R" mocap="true" pos="0.2 -0.25 -0.08">
          <geom name="g_fore_R" group="1" material="mat_metal_brown" type="capsule" size="0.034 0.115" rgba="0.26 0.13 0.09 1"/>
        </body>

        <!-- Articulated AG-95 Parallel-Linkage Bars (connect fixed palm pivots to moving jaw knuckles when --render) -->
        <body name="vis_bar_L1" mocap="true" pos="0 0 -1"><geom name="g_bar_L1" group="1" type="capsule" size="0.0065 0.025" rgba="0.11 0.12 0.13 1"/></body>
        <body name="vis_bar_L2" mocap="true" pos="0 0 -1"><geom name="g_bar_L2" group="1" type="capsule" size="0.0065 0.025" rgba="0.11 0.12 0.13 1"/></body>
        <body name="vis_bar_R1" mocap="true" pos="0 0 -1"><geom name="g_bar_R1" group="1" type="capsule" size="0.0065 0.025" rgba="0.11 0.12 0.13 1"/></body>
        <body name="vis_bar_R2" mocap="true" pos="0 0 -1"><geom name="g_bar_R2" group="1" type="capsule" size="0.0065 0.025" rgba="0.11 0.12 0.13 1"/></body>

        <!-- Microwave Base Body -->
        <body name="mw_body" pos="{Xh:.6f} {Yh:.6f} {Zb:.6f}" quat="{qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}">
          <light name="oven_light" pos="{x0 + 0.120:.5f} {-0.295:.5f} {0.165:.5f}" dir="-0.35 0.85 -0.40" diffuse="0 0 0" specular="0.25 0.18 0.10" attenuation="1.0 0.8 1.5" castshadow="false"/>

          <geom name="mw_roof" material="mat_mw_shell" type="box" pos="{x0 + D_DOOR + 0.160:.5f} {-0.195:.5f} {H_DOOR + 0.006:.5f}" size="0.160 0.212 0.006" rgba="0.73 0.75 0.73 1"/>
          <geom name="mw_sticker_b" type="box" pos="{x0 + D_DOOR + 0.038:.5f} {-0.342:.5f} {H_DOOR + 0.0125:.5f}" size="0.028 0.045 0.0006" rgba="0.24 0.34 0.48 1"/>
          <geom name="mw_sticker_w" type="box" pos="{x0 + D_DOOR + 0.038:.5f} {-0.342:.5f} {H_DOOR + 0.0130:.5f}" size="0.024 0.041 0.0005" rgba="0.82 0.84 0.86 1"/>
          <geom name="mw_caution_w" type="box" pos="{x0 + D_DOOR + 0.032:.5f} {-0.165:.5f} {H_DOOR + 0.0125:.5f}" size="0.012 0.105 0.0006" rgba="0.81 0.83 0.82 1"/>

          <geom name="mw_floor" type="box" pos="{x0 + D_DOOR + 0.160:.5f} {-0.195:.5f} {-0.006:.5f}" size="0.160 0.212 0.006" rgba="0.75 0.73 0.69 1"/>
          <geom name="mw_back" type="box" pos="{x0 + 0.334:.5f} {-0.195:.5f} {0.5*H_DOOR:.5f}" size="0.008 0.212 {0.5*H_DOOR:.5f}" rgba="0.73 0.72 0.69 1"/>
          <geom name="mw_left_wall" type="box" pos="{x0 + D_DOOR + 0.158:.5f} {y0 - 0.012:.5f} {0.5*H_DOOR:.5f}" size="0.158 0.010 {0.5*H_DOOR:.5f}" rgba="0.76 0.75 0.72 1"/>
          <geom name="mw_right_ext" type="box" pos="{x0 + D_DOOR + 0.158:.5f} {-0.402:.5f} {0.5*H_DOOR:.5f}" size="0.158 0.005 {0.5*H_DOOR:.5f}" rgba="0.75 0.73 0.69 1"/>

          <geom name="mw_face_top" type="box" pos="{x0 + D_DOOR + 0.004:.5f} {-0.170:.5f} {H_DOOR - 0.012:.5f}" size="0.004 0.168 0.012" rgba="0.81 0.79 0.76 1"/>
          <geom name="mw_face_bot" type="box" pos="{x0 + D_DOOR + 0.004:.5f} {-0.170:.5f} {0.013:.5f}" size="0.004 0.168 0.013" rgba="0.81 0.79 0.76 1"/>
          <geom name="mw_face_mid" type="box" pos="{x0 + D_DOOR + 0.004:.5f} {-0.322:.5f} {0.5*H_DOOR:.5f}" size="0.004 0.018 {0.5*H_DOOR:.5f}" rgba="0.81 0.79 0.76 1"/>
          <geom name="mw_slot_up" type="box" pos="{x0 + D_DOOR + 0.001:.5f} {-0.322:.5f} {0.145:.5f}" size="0.002 0.004 0.008" rgba="0.10 0.10 0.10 1"/>
          <geom name="mw_slot_lo" type="box" pos="{x0 + D_DOOR + 0.001:.5f} {-0.322:.5f} {0.075:.5f}" size="0.002 0.004 0.008" rgba="0.10 0.10 0.10 1"/>

          <geom name="mw_cav_back" type="box" pos="{x0 + 0.295:.5f} {-0.165:.5f} {0.114:.5f}" size="0.004 0.148 0.092" rgba="0.18 0.16 0.15 1"/>
          <geom name="mw_cav_ceil" type="box" pos="{x0 + 0.162:.5f} {-0.165:.5f} {0.204:.5f}" size="0.132 0.148 0.003" rgba="0.20 0.18 0.16 1"/>
          <geom name="mw_cav_floor" type="box" pos="{x0 + 0.162:.5f} {-0.165:.5f} {0.022:.5f}" size="0.132 0.148 0.003" rgba="0.22 0.19 0.17 1"/>
          <geom name="mw_cav_right" type="box" pos="{x0 + 0.162:.5f} {-0.304:.5f} {0.114:.5f}" size="0.132 0.003 0.092" rgba="0.20 0.18 0.16 1"/>
          <geom name="mw_lamp_glow" type="box" pos="{x0 + 0.095:.5f} {-0.300:.5f} {0.162:.5f}" size="0.022 0.002 0.024" rgba="0.24 0.22 0.20 1"/>
          <geom name="mw_roller_ring" type="cylinder" pos="{x0 + 0.165:.5f} {-0.165:.5f} {0.026:.5f}" size="0.086 0.003" rgba="0.38 0.32 0.28 1"/>
          <geom name="mw_plate" type="cylinder" pos="{x0 + 0.165:.5f} {-0.165:.5f} {0.031:.5f}" size="0.106 0.0035" rgba="0.26 0.24 0.22 0.88"/>
          <geom name="mw_coupler" type="cylinder" pos="{x0 + 0.165:.5f} {-0.165:.5f} {0.036:.5f}" size="0.014 0.003" rgba="0.30 0.27 0.25 1"/>

          <geom name="mw_panel_upper" type="box" pos="{x0 + 0.164:.5f} {-0.373:.5f} {0.151:.5f}" size="0.161 0.033 0.077" rgba="0.79 0.76 0.70 1"/>
          <geom name="mw_panel_back" type="box" pos="{x0 + 0.180:.5f} {-0.373:.5f} {0.037:.5f}" size="0.145 0.033 0.037" rgba="0.79 0.76 0.70 1"/>
          <geom name="mw_panel_bot_lip" type="box" pos="{x0 + 0.010:.5f} {-0.373:.5f} {0.012:.5f}" size="0.008 0.033 0.012" rgba="0.77 0.74 0.68 1"/>
          <geom name="mw_thumb_notch" type="cylinder" pos="{x0 + 0.008:.5f} {-0.373:.5f} {0.071:.5f}" euler="0 1.5708 0" size="0.013 0.005" rgba="0.54 0.51 0.46 1"/>
          <geom name="mw_disp" type="box" pos="{x0 + 0.002:.5f} {-0.374:.5f} {0.194:.5f}" size="0.002 0.024 0.012" rgba="0.04 0.05 0.06 1"/>
          <geom name="seg0_t" material="mat_glow" type="box" pos="{x0 + 0.0002:.5f} {-0.386:.5f} {0.200:.5f}" size="0.0008 0.0038 0.0009" rgba="0.92 0.98 1.0 1"/>
          <geom name="seg0_b" material="mat_glow" type="box" pos="{x0 + 0.0002:.5f} {-0.386:.5f} {0.188:.5f}" size="0.0008 0.0038 0.0009" rgba="0.92 0.98 1.0 1"/>
          <geom name="seg0_l" material="mat_glow" type="box" pos="{x0 + 0.0002:.5f} {-0.3825:.5f} {0.194:.5f}" size="0.0008 0.0009 0.0058" rgba="0.92 0.98 1.0 1"/>
          <geom name="seg0_r" material="mat_glow" type="box" pos="{x0 + 0.0002:.5f} {-0.3895:.5f} {0.194:.5f}" size="0.0008 0.0009 0.0058" rgba="0.92 0.98 1.0 1"/>
          <geom name="mw_orange_btn" type="box" pos="{x0 + 0.002:.5f} {-0.373:.5f} {0.086:.5f}" size="0.002 0.023 0.0085" rgba="0.72 0.46 0.32 1"/>
          {keypad_xml}

          <geom name="mw_door_stop" type="box" pos="{x0 + D_DOOR + 0.0085:.5f} {-0.170:.5f} {0.110:.5f}" size="0.006 0.140 0.090" rgba="0 0 0 0" contype="2" conaffinity="2"/>

          <body name="mw_button" pos="0 0 0">
            <inertial pos="0.014 -0.373 0.048" mass="0.04" diaginertia="1e-5 1e-5 1e-5"/>
            <joint name="btn_slide" type="slide" axis="1 0 0" range="0 0.018" stiffness="45.0" damping="1.8"/>
            <geom name="btn_pad" type="box" pos="{0.0145:.5f} {-0.369:.5f} {0.049:.5f}" size="0.0055 0.028 0.021" rgba="0.80 0.77 0.71 1" contype="8" conaffinity="8" friction="0.08 0.005 0.0001"/>
          </body>

          <body name="mw_latch" pos="0 0 0">
            <inertial pos="{x_pin0 - 0.010:.5f} {y_pin:.5f} {z_pin:.5f}" mass="0.02" diaginertia="1e-5 1e-5 1e-5"/>
            <joint name="latch_slide" type="slide" axis="0 -1 0" range="0 0.022" stiffness="15.0" damping="0.5"/>
            <geom name="latch_catch" type="box" pos="{x_pin0 - 0.0042:.5f} {y_pin - 0.0036:.5f} {z_pin:.5f}" size="0.0018 0.0070 0.014" rgba="0 0 0 0" contype="4" conaffinity="4" friction="0.005 0.001 0.0001"/>
            <geom name="latch_ramp" type="box" pos="{x_pin0 - 0.0180:.5f} {y_pin - 0.0042:.5f} {z_pin:.5f}" euler="0 0 0.29" size="0.0135 0.0036 0.014" rgba="0 0 0 0" contype="4" conaffinity="4" friction="0.005 0.001 0.0001"/>
          </body>

          <body name="mw_door" pos="0 0 0">
            <inertial pos="{cx_slab:.5f} {-0.160:.5f} {0.110:.5f}" mass="0.20" diaginertia="0.0033 0.0011 0.0024"/>
            <joint name="door_hinge" type="hinge" axis="0 0 -1" range="-0.012 {THETA_MAX:.5f}" solreflimit="0.025 1.1" stiffness="{K_hinge:.5f}" springref="{SPRING_REF:.5f}" damping="{B_hinge:.5f}" frictionloss="0.0005"/>

            <geom name="door_vis_top" type="box" pos="{cx_slab:.5f} {cy_top:.5f} {cz_top:.5f}" size="{hx_slab:.5f} {hy_top:.5f} {hz_top:.5f}" rgba="0.82 0.78 0.72 1" contype="1" conaffinity="1" friction="0.25 0.005 0.0001"/>
            <geom name="door_vis_bot" type="box" pos="{cx_slab:.5f} {cy_bot:.5f} {cz_bot:.5f}" size="{hx_slab:.5f} {hy_bot:.5f} {hz_bot:.5f}" rgba="0.82 0.78 0.72 1" contype="1" conaffinity="1" friction="0.25 0.005 0.0001"/>
            <geom name="door_vis_blf" type="box" pos="{cx_slab:.5f} {cy_blf:.5f} {cz_blf:.5f}" size="{hx_slab:.5f} {hy_blf:.5f} {hz_blf:.5f}" rgba="0.82 0.78 0.72 1" contype="1" conaffinity="1" friction="0.25 0.005 0.0001"/>
            <geom name="door_vis_lft" type="box" pos="{cx_slab:.5f} {cy_lft:.5f} {cz_mid:.5f}" size="{hx_slab:.5f} {hy_lft:.5f} {hz_mid:.5f}" rgba="0.82 0.78 0.72 1" contype="1" conaffinity="1" friction="0.25 0.005 0.0001"/>
            <geom name="door_vis_rgt" type="box" pos="{cx_slab:.5f} {cy_rgt:.5f} {cz_mid:.5f}" size="{hx_slab:.5f} {hy_rgt:.5f} {hz_mid:.5f}" rgba="0.82 0.78 0.72 1" contype="1" conaffinity="1" friction="0.25 0.005 0.0001"/>
            <geom name="door_vis_BL" type="cylinder" pos="{cx_slab:.5f} {cy_cyl:.5f} {cz_cyl:.5f}" euler="0 1.5707963 0" size="{r_bl:.5f} {hx_slab:.5f}" rgba="0.82 0.78 0.72 1" contype="1" conaffinity="1"/>

            <geom name="door_vis_trim_t" type="box" pos="{x0 + 0.001:.5f} {cy_win:.5f} {zw_T - 0.0025:.5f}" size="0.0015 {hy_win:.5f} 0.0025" rgba="0.54 0.55 0.53 1"/>
            <geom name="door_vis_trim_b" type="box" pos="{x0 + 0.001:.5f} {cy_win:.5f} {zw_B + 0.0025:.5f}" size="0.0015 {hy_win:.5f} 0.0025" rgba="0.54 0.55 0.53 1"/>
            <geom name="door_vis_trim_l" type="box" pos="{x0 + 0.001:.5f} {yw_L - 0.0025:.5f} {cz_mid:.5f}" size="0.0015 0.0025 {hz_mid:.5f}" rgba="0.54 0.55 0.53 1"/>
            <geom name="door_vis_trim_r" type="box" pos="{x0 + 0.001:.5f} {yw_R + 0.0025:.5f} {cz_mid:.5f}" size="0.0015 0.0025 {hz_mid:.5f}" rgba="0.54 0.55 0.53 1"/>
            <geom name="door_vis_win" material="mat_glass" type="box" pos="{cx_slab:.5f} {cy_win:.5f} {cz_mid:.5f}" size="{hx_slab - 0.001:.5f} {hy_win - 0.004:.5f} {hz_mid - 0.004:.5f}" rgba="0.05 0.07 0.06 0.93" contype="1" conaffinity="1" friction="0.25 0.005 0.0001"/>

            <geom name="inner_choke_t" group="1" type="box" pos="{x0 + D_DOOR + 0.003:.5f} {-0.165:.5f} {0.198:.5f}" size="0.003 0.145 0.008" rgba="0.76 0.74 0.70 1"/>
            <geom name="inner_choke_b" group="1" type="box" pos="{x0 + D_DOOR + 0.003:.5f} {-0.165:.5f} {0.026:.5f}" size="0.003 0.145 0.008" rgba="0.76 0.74 0.70 1"/>
            <geom name="inner_choke_r" group="1" type="box" pos="{x0 + D_DOOR + 0.003:.5f} {-0.304:.5f} {0.112:.5f}" size="0.003 0.010 0.082" rgba="0.76 0.74 0.70 1"/>
            <geom name="door_stop_pad" type="box" pos="{x0 + D_DOOR - 0.002:.5f} {-0.170:.5f} {0.110:.5f}" size="0.002 0.120 0.080" rgba="0 0 0 0" contype="2" conaffinity="2"/>
            <geom name="door_latch_pin" type="sphere" pos="{x_pin0:.5f} {y_pin:.5f} {z_pin:.5f}" size="0.0020" rgba="0 0 0 0" contype="4" conaffinity="4" friction="0.005 0.001 0.0001"/>
            <geom name="hook_upper" group="1" type="box" pos="{x0 + D_DOOR + 0.013:.5f} {-0.322:.5f} {0.145:.5f}" size="0.013 0.0028 0.0045" rgba="0.10 0.10 0.11 1"/>
            <geom name="hook_upper_tip" group="1" type="box" pos="{x0 + D_DOOR + 0.024:.5f} {-0.322:.5f} {0.149:.5f}" size="0.003 0.0028 0.0035" rgba="0.10 0.10 0.11 1"/>
            <geom name="hook_lower" group="1" type="box" pos="{x0 + D_DOOR + 0.013:.5f} {-0.322:.5f} {0.075:.5f}" size="0.013 0.0028 0.0045" rgba="0.10 0.10 0.11 1"/>
            <geom name="hook_lower_tip" group="1" type="box" pos="{x0 + D_DOOR + 0.024:.5f} {-0.322:.5f} {0.079:.5f}" size="0.003 0.0028 0.0035" rgba="0.10 0.10 0.11 1"/>
          </body>
        </body>

        <!-- LEFT ROBOT ARM -->
        <body name="hand_L" pos="0.3 0.3 -0.1">
          <inertial pos="0 0 0" mass="1.2" diaginertia="0.01 0.01 0.01"/>
          <joint name="Lx" type="slide" axis="1 0 0" damping="120"/>
          <joint name="Ly" type="slide" axis="0 1 0" damping="120"/>
          <joint name="Lz" type="slide" axis="0 0 1" damping="120"/>
          <joint name="Lrx" type="hinge" axis="1 0 0" damping="10"/>
          <joint name="Lry" type="hinge" axis="0 1 0" damping="10"/>
          <joint name="Lrz" type="hinge" axis="0 0 1" damping="10"/>

          <!-- Exact calibrated occlusion geoms from sim_v4 (2.08 px occlusion accuracy!) -->
          <geom name="L_collar" material="mat_silver" type="cylinder" pos="-0.004 0.033 0.000" euler="1.5707963 0 0" size="0.028 0.030" rgba="0.74 0.76 0.79 1"/>
          <geom name="L_collar_vis" group="1" material="mat_silver" type="cylinder" pos="-0.008 0.004 0.008" euler="1.20 0 0.12" size="0.027 0.020" rgba="0.74 0.76 0.79 1"/>
          <geom name="L_led" material="mat_glow" type="sphere" pos="{P_LED_L[0]:.4f} {P_LED_L[1]:.4f} {P_LED_L[2]:.4f}" size="0.0055" rgba="0.20 0.98 0.58 1"/>
          <geom name="L_cam_stalk" material="mat_silver" type="box" pos="0.038 0.036 0.052" size="0.011 0.014 0.054" rgba="0.74 0.76 0.78 1"/>
          <geom name="L_cam_box" material="mat_silver" type="box" pos="0.036 0.032 0.116" size="0.024 0.020 0.021" rgba="0.72 0.74 0.76 1"/>
          <geom name="L_palm" type="box" pos="-0.014 -0.035 0.024" euler="0.58 0 0.18" size="0.025 0.033 0.015" rgba="0.11 0.12 0.13 1"/>
          <site name="s_palm_L1" pos="0.005 -0.032 0.022"/>
          <site name="s_palm_L2" pos="-0.028 -0.032 0.022"/>
          <body name="L_jaw1" pos="0 0 0">
            <inertial pos="-0.02 -0.08 0.05" mass="0.1" diaginertia="0.001 0.001 0.001"/>
            <joint name="Lg1" type="slide" axis="1 0 0" range="0 0.050" damping="10"/>
            <site name="s_knuck_L1" pos="0.004 -0.056 0.040"/>
            <geom name="L_finger1" type="capsule" fromto="0.006 -0.042 0.028 {P_TIP_L[0]+0.026:.4f} {P_TIP_L[1]:.4f} {P_TIP_L[2]:.4f}" size="0.0100" rgba="0.10 0.11 0.12 1" contype="9" conaffinity="9" friction="0.25 0.005 0.0001"/>
            <geom name="L_tip_pad1" type="sphere" pos="{P_TIP_L[0]+0.026:.4f} {P_TIP_L[1]:.4f} {P_TIP_L[2]:.4f}" size="0.0125" rgba="0.10 0.11 0.12 1" contype="9" conaffinity="9" friction="0.25 0.005 0.0001"/>
          </body>
          <body name="L_jaw2" pos="0 0 0">
            <inertial pos="-0.03 -0.08 0.05" mass="0.1" diaginertia="0.001 0.001 0.001"/>
            <joint name="Lg2" type="slide" axis="-1 0 0" range="0 0.050" damping="10"/>
            <site name="s_knuck_L2" pos="-0.028 -0.056 0.040"/>
            <geom name="L_finger2" type="capsule" fromto="-0.030 -0.042 0.028 {P_TIP_L[0]:.4f} {P_TIP_L[1]:.4f} {P_TIP_L[2]:.4f}" size="0.0095" rgba="0.10 0.11 0.12 1" contype="9" conaffinity="9" friction="0.25 0.005 0.0001"/>
            <geom name="L_tip_pad2" type="sphere" pos="{P_TIP_L[0]:.4f} {P_TIP_L[1]:.4f} {P_TIP_L[2]:.4f}" size="0.0125" rgba="0.10 0.11 0.12 1" contype="9" conaffinity="9" friction="0.25 0.005 0.0001"/>
          </body>
          <body name="L_j6_body" pos="-0.005 0.105 -0.008">
            <inertial pos="0 0 0" mass="0.2" diaginertia="0.001 0.001 0.001"/>
            <joint name="L_unrot_q7" type="hinge" axis="0 1 0" damping="2"/>
            <geom name="L_j6_cyl" material="mat_metal_brown" type="cylinder" pos="0 0 0" euler="0.35 0 0" size="0.037 0.044" rgba="0.26 0.13 0.09 1"/>
            <geom name="L_j6_gold" material="mat_metal_gold" type="cylinder" pos="0 -0.016 0.042" euler="0.35 0 0" size="0.034 0.004" rgba="0.74 0.62 0.36 1"/>
            <body name="L_forearm" pos="0 0.02 -0.03">
              <inertial pos="0 0.1 0" mass="0.2" diaginertia="0.001 0.001 0.001"/>
              <joint name="L_unrot_q6" type="hinge" axis="0 0 1" damping="2"/>
              <geom name="L_link5" material="mat_metal_brown" type="capsule" fromto="0 0 0 0.04 0.18 -0.08" size="0.037" rgba="0.26 0.13 0.09 1"/>
              <site name="s_fore_end_L" pos="0.04 0.18 -0.08"/>
            </body>
          </body>
        </body>

        <!-- RIGHT ROBOT ARM -->
        <body name="hand_R" pos="0.3 -0.3 -0.2">
          <inertial pos="0 0 0" mass="1.2" diaginertia="0.01 0.01 0.01"/>
          <joint name="Rx" type="slide" axis="1 0 0" damping="120"/>
          <joint name="Ry" type="slide" axis="0 1 0" damping="120"/>
          <joint name="Rz" type="slide" axis="0 0 1" damping="120"/>
          <joint name="Rrx" type="hinge" axis="1 0 0" damping="10"/>
          <joint name="Rry" type="hinge" axis="0 1 0" damping="10"/>
          <joint name="Rrz" type="hinge" axis="0 0 1" damping="10"/>

          <geom name="R_collar" material="mat_silver" type="cylinder" pos="-0.015 -0.020 -0.028" euler="1.15 -0.35 0" size="0.030 0.032" rgba="0.74 0.76 0.79 1"/>
          <geom name="R_led" material="mat_glow" type="sphere" pos="{P_LED_R[0]:.4f} {P_LED_R[1]:.4f} {P_LED_R[2]:.4f}" size="0.0055" rgba="0.30 0.80 1.00 1"/>
          <geom name="R_cam_stalk" material="mat_silver" type="box" pos="0.005 0.010 0.055" size="0.013 0.015 0.055" rgba="0.74 0.76 0.78 1"/>
          <geom name="R_cam_box" material="mat_silver" type="box" pos="0.005 0.012 0.118" size="0.025 0.021 0.021" rgba="0.72 0.74 0.76 1"/>
          <geom name="R_palm" type="box" pos="-0.045 0.015 0.048" euler="-0.35 -0.50 0" size="0.027 0.020 0.035" rgba="0.11 0.12 0.13 1"/>
          <site name="s_palm_R1" pos="-0.026 0.016 0.050"/>
          <site name="s_palm_R2" pos="-0.062 0.016 0.050"/>
          <body name="R_jaw1" pos="0 0 0">
            <inertial pos="-0.05 0.03 0.09" mass="0.1" diaginertia="0.001 0.001 0.001"/>
            <joint name="Rg1" type="slide" axis="1 0 0" range="0 0.050" damping="10"/>
            <site name="s_knuck_R1" pos="-0.030 0.022 0.068"/>
            <geom name="R_finger1" type="capsule" fromto="-0.030 0.018 0.055 {P_TIP_R[0]+0.018:.4f} {P_TIP_R[1]:.4f} {P_TIP_R[2]:.4f}" size="0.0085" rgba="0.10 0.11 0.12 1" contype="9" conaffinity="9" friction="0.15 0.005 0.0001"/>
          </body>
          <body name="R_jaw2" pos="0 0 0">
            <inertial pos="-0.07 0.03 0.09" mass="0.1" diaginertia="0.001 0.001 0.001"/>
            <joint name="Rg2" type="slide" axis="-1 0 0" range="0 0.050" damping="10"/>
            <site name="s_knuck_R2" pos="-0.060 0.024 0.072"/>
            <geom name="R_finger2" type="capsule" fromto="-0.062 0.018 0.055 {P_TIP_R[0]:.4f} {P_TIP_R[1]:.4f} {P_TIP_R[2]:.4f}" size="0.0085" rgba="0.10 0.11 0.12 1" contype="9" conaffinity="9" friction="0.15 0.005 0.0001"/>
            <geom name="R_tip_pad" type="sphere" pos="{P_TIP_R[0]:.4f} {P_TIP_R[1]:.4f} {P_TIP_R[2]:.4f}" size="0.0085" rgba="0.10 0.11 0.12 1" contype="9" conaffinity="9" friction="0.15 0.005 0.0001"/>
          </body>
          <body name="R_j6_body" pos="0.025 -0.045 -0.085">
            <inertial pos="0 0 0" mass="0.2" diaginertia="0.001 0.001 0.001"/>
            <joint name="R_unrot_q7" type="hinge" axis="0 0 1" damping="2"/>
            <geom name="R_j6_cyl" material="mat_metal_brown" type="cylinder" pos="0 0 0" euler="-0.55 0.2 0" size="0.038 0.045" rgba="0.26 0.13 0.09 1"/>
            <geom name="R_j6_gold" material="mat_metal_gold" type="cylinder" pos="0 0.024 0.040" euler="-0.55 0.2 0" size="0.035 0.004" rgba="0.74 0.62 0.36 1"/>
            <geom name="R_link5" material="mat_metal_brown" type="capsule" fromto="0 0 -0.02 0.04 -0.08 -0.14" size="0.036" rgba="0.26 0.13 0.09 1"/>
            <site name="s_fore_end_R" pos="0.04 -0.08 -0.14"/>
          </body>
        </body>
      </worldbody>

      <tendon>
        <fixed name="btn_to_latch_cam" limited="true" range="-0.050 0.0012" solreflimit="0.004 1.0">
          <joint joint="btn_slide" coef="1.0"/>
          <joint joint="latch_slide" coef="-1.0"/>
        </fixed>
      </tendon>

      <actuator>
        <position name="a_Lx" joint="Lx" kp="8500"/>
        <position name="a_Ly" joint="Ly" kp="8500"/>
        <position name="a_Lz" joint="Lz" kp="8500"/>
        <position name="a_Lrx" joint="Lrx" kp="600"/>
        <position name="a_Lry" joint="Lry" kp="600"/>
        <position name="a_Lrz" joint="Lrz" kp="600"/>
        <position name="a_Lg1" joint="Lg1" kp="300"/>
        <position name="a_Lg2" joint="Lg2" kp="300"/>
        <position name="a_Lq7" joint="L_unrot_q7" kp="40"/>
        <position name="a_Lq6" joint="L_unrot_q6" kp="40"/>

        <position name="a_Rx" joint="Rx" kp="5000"/>
        <position name="a_Ry" joint="Ry" kp="5000"/>
        <position name="a_Rz" joint="Rz" kp="5000"/>
        <position name="a_Rrx" joint="Rrx" kp="400"/>
        <position name="a_Rry" joint="Rry" kp="400"/>
        <position name="a_Rrz" joint="Rrz" kp="400"/>
        <position name="a_Rg1" joint="Rg1" kp="300"/>
        <position name="a_Rg2" joint="Rg2" kp="300"/>
        <position name="a_Rq7" joint="R_unrot_q7" kp="40"/>
      </actuator>
    </mujoco>"""
    return xml


def seg_quat_from_z(vec):
    norm = float(np.linalg.norm(vec))
    z_ax = vec / max(norm, 1e-8)
    ref = np.array([1.0, 0.0, 0.0]) if abs(z_ax[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    y_ax = np.cross(z_ax, ref); y_ax /= np.linalg.norm(y_ax)
    x_ax = np.cross(y_ax, z_ax)
    mat = np.column_stack([x_ax, y_ax, z_ax]).ravel()
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, mat)
    return quat, norm


def update_visual_rig(model, data, vis_ids):
    # 1) Upper-arm & forearm links from torso shoulders to proximal end of link5
    for S, sid_w, n_pref, mid_u, mid_f, gid_u, gid_f, gid_elb in [
        (SH_VIS_L, vis_ids['sid_wL'], np.array([-0.28,  0.75, -0.60]), vis_ids['mid_uL'], vis_ids['mid_fL'], vis_ids['gid_uL'], vis_ids['gid_fL'], vis_ids['gid_eL']),
        (SH_VIS_R, vis_ids['sid_wR'], np.array([-0.28, -0.75, -0.60]), vis_ids['mid_uR'], vis_ids['mid_fR'], vis_ids['gid_uR'], vis_ids['gid_fR'], vis_ids['gid_eR']),
    ]:
        W = data.site_xpos[sid_w].copy()
        d = W - S
        dist = float(np.linalg.norm(d))
        u = d / max(dist, 1e-6)
        L1, L2 = 0.25, 0.22
        if dist > L1 + L2 - 0.012:
            L1 = 0.53 * dist + 0.006
            L2 = 0.49 * dist + 0.006
        a = (L1 * L1 - L2 * L2 + dist * dist) / max(2.0 * dist, 1e-6)
        h = np.sqrt(max(0.0, L1 * L1 - a * a))
        np_vec = n_pref - np.dot(n_pref, u) * u
        np_vec = np_vec / max(float(np.linalg.norm(np_vec)), 1e-6)
        E = S + a * u + h * np_vec

        q_u, len_u = seg_quat_from_z(E - S)
        data.mocap_pos[mid_u] = 0.5 * (S + E)
        data.mocap_quat[mid_u] = q_u
        model.geom_size[gid_u, 1] = 0.5 * len_u
        model.geom_pos[gid_elb, 2] = 0.5 * len_u

        q_f, len_f = seg_quat_from_z(W - E)
        data.mocap_pos[mid_f] = 0.5 * (E + W)
        data.mocap_quat[mid_f] = q_f
        model.geom_size[gid_f, 1] = 0.5 * len_f

    # 2) Articulated AG-95 4-bar parallel gripper linkages (palm base -> moving jaw knuckle)
    for sid_p, sid_k, mid_b, gid_b in vis_ids['bars']:
        P0 = data.site_xpos[sid_p]
        P1 = data.site_xpos[sid_k]
        qb, lb = seg_quat_from_z(P1 - P0)
        data.mocap_pos[mid_b] = 0.5 * (P0 + P1)
        data.mocap_quat[mid_b] = qb
        model.geom_size[gid_b, 1] = max(0.004, 0.5 * lb)


def compute_arm_targets(rob):
    N = len(rob['t'])

    fk_pos_L, fk_rot_L = fk_7dof(rob['joints_left'], FK_W_L, FK_R0_L, FK_LS_L)
    fk_pos_R, fk_rot_R = fk_7dof(rob['joints_right'], FK_W_R, FK_R0_R, FK_LS_R)

    err_vec_L = np.linalg.norm(fk_pos_L - rob['hand_left'], axis=1)
    err_vec_R = np.linalg.norm(fk_pos_R - rob['hand_right'], axis=1)

    if np.median(err_vec_L) > 0.025 or np.max(err_vec_L) > 0.085:
        h_L, r_L_mats = fk_pos_L, fk_rot_L
    else:
        h_L = rob['hand_left']
        r_L_mats = R.from_euler('xyz', rob['hand_rot_left']).as_matrix()

    if np.median(err_vec_R) > 0.025 or np.max(err_vec_R) > 0.085:
        h_R, r_R_mats = fk_pos_R, fk_rot_R
    else:
        h_R = rob['hand_right']
        r_R_mats = R.from_euler('xyz', rob['hand_rot_right']).as_matrix()

    pos_L = (R_SH_L @ h_L.T).T + np.array([0.0, D_SH, 0.0])
    pos_R = (R_SH_R @ h_R.T).T + np.array([0.0, -D_SH, 0.0])

    pos0_L = np.array([0.3, 0.3, -0.1])
    pos0_R = np.array([0.3, -0.3, -0.2])

    rot_L_mats = R_SH_L @ r_L_mats
    rot_R_mats = R_SH_R @ r_R_mats
    eul_L = np.unwrap(R.from_matrix(rot_L_mats).as_euler('XYZ'), axis=0)
    eul_R = np.unwrap(R.from_matrix(rot_R_mats).as_euler('XYZ'), axis=0)

    g_L = np.clip(rob['gripper_left'], 0.0, 1000.0) / 1000.0 * 0.044
    g_R = np.clip(rob['gripper_right'], 0.0, 1000.0) / 1000.0 * 0.044

    q7_L = -(rob['joints_left'][:, 6] - rob['joints_left'][0, 6])
    q6_L = -(rob['joints_left'][:, 5] - rob['joints_left'][0, 5])
    q7_R = -(rob['joints_right'][:, 6] - rob['joints_right'][0, 6])

    ctrl_frames = np.zeros((N, 19), dtype=np.float64)
    ctrl_frames[:, 0:3] = pos_L - pos0_L
    ctrl_frames[:, 3:6] = eul_L
    ctrl_frames[:, 6] = g_L
    ctrl_frames[:, 7] = g_L
    ctrl_frames[:, 8] = q7_L
    ctrl_frames[:, 9] = q6_L

    ctrl_frames[:, 10:13] = pos_R - pos0_R
    ctrl_frames[:, 13:16] = eul_R
    ctrl_frames[:, 16] = g_R
    ctrl_frames[:, 17] = g_R
    ctrl_frames[:, 18] = q7_R
    return ctrl_frames


def get_vis_ids(model):
    bars = []
    for tag in ['L1', 'L2', 'R1', 'R2']:
        sid_p = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f's_palm_{tag}')
        sid_k = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f's_knuck_{tag}')
        mid_b = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'vis_bar_{tag}')]
        gid_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f'g_bar_{tag}')
        bars.append((sid_p, sid_k, mid_b, gid_b))
    return {
        'mid_uL': model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'vis_upper_L')],
        'mid_fL': model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'vis_fore_L')],
        'mid_uR': model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'vis_upper_R')],
        'mid_fR': model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'vis_fore_R')],
        'sid_wL': mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 's_fore_end_L'),
        'sid_wR': mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 's_fore_end_R'),
        'gid_uL': mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'g_upper_L'),
        'gid_fL': mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'g_fore_L'),
        'gid_uR': mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'g_upper_R'),
        'gid_fR': mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'g_fore_R'),
        'gid_eL': mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'g_elbow_L'),
        'gid_eR': mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'g_elbow_R'),
        'bars': bars,
        'lid_oven': mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, 'oven_light'),
        'gid_lamp': mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'mw_lamp_glow'),
        'gid_win': mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'door_vis_win'),
        'gid_plate': mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'mw_plate'),
        'gids_cav': [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ['mw_cav_back', 'mw_cav_ceil', 'mw_cav_floor', 'mw_cav_right']],
    }


def apply_visual_lighting(model, data, vis_ids, qadr_door, qadr_btn):
    update_visual_rig(model, data, vis_ids)
    mujoco.mj_kinematics(model, data)
    interlock_open = (data.qpos[qadr_door] > 0.006) or (data.qpos[qadr_btn] > 0.0035)
    if interlock_open:
        model.light_diffuse[vis_ids['lid_oven']] = [1.10, 0.68, 0.38]
        model.geom_rgba[vis_ids['gid_lamp']] = [1.00, 0.88, 0.58, 1.0]
        model.geom_rgba[vis_ids['gid_win'], 3] = 0.78
        model.geom_rgba[vis_ids['gid_plate']] = [0.84, 0.74, 0.64, 0.90]
        for gc in vis_ids['gids_cav']:
            model.geom_rgba[gc] = [0.84, 0.66, 0.52, 1.0]
    else:
        model.light_diffuse[vis_ids['lid_oven']] = [0.0, 0.0, 0.0]
        model.geom_rgba[vis_ids['gid_lamp']] = [0.24, 0.22, 0.20, 1.0]
        model.geom_rgba[vis_ids['gid_win'], 3] = 0.94
        model.geom_rgba[vis_ids['gid_plate']] = [0.22, 0.20, 0.18, 0.90]
        for gc in vis_ids['gids_cav']:
            model.geom_rgba[gc] = [0.18, 0.16, 0.15, 1.0]


def run_sim(in_dir, out_dir, render=False, verbose=False):
    os.makedirs(out_dir, exist_ok=True)
    first_bgr = cv2.imread(os.path.join(in_dir, 'first.png'))
    mask0 = cv2.imread(os.path.join(in_dir, 'mask_door.png'), cv2.IMREAD_GRAYSCALE) > 127
    rob = np.load(os.path.join(in_dir, 'robot.npz'))
    t_arr = rob['t']
    N = len(t_arr)

    Xh, Yh, Zb, yaw, th0 = fit_initial_pose(first_bgr, mask0)
    if verbose:
        print(f"Fitted initial pose: Hinge=({Xh:.4f}, {Yh:.4f}, {Zb:.4f}), yaw={np.degrees(yaw):+.2f} deg, th0={np.degrees(th0):.1f} deg")

    xml = build_scene_xml(Xh, Yh, Zb, yaw)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    ctrl_frames = compute_arm_targets(rob)

    j_door = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'door_hinge')
    qadr_door = model.jnt_qposadr[j_door]
    data.qpos[qadr_door] = th0

    joint_names = [
        'Lx', 'Ly', 'Lz', 'Lrx', 'Lry', 'Lrz', 'Lg1', 'Lg2', 'L_unrot_q7', 'L_unrot_q6',
        'Rx', 'Ry', 'Rz', 'Rrx', 'Rry', 'Rrz', 'Rg1', 'Rg2', 'R_unrot_q7'
    ]
    for idx_j, jn in enumerate(joint_names):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        data.qpos[model.jnt_qposadr[jid]] = ctrl_frames[0, idx_j]
    data.ctrl[:] = ctrl_frames[0]
    mujoco.mj_forward(model, data)

    vis_ids = get_vis_ids(model) if render else None

    door_geom_ids = set()
    for gid in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        if gname and gname.startswith('door_vis_'):
            door_geom_ids.add(gid)
    door_gid_arr = np.array(sorted(list(door_geom_ids)), dtype=np.int32)

    seg_renderer = mujoco.Renderer(model, 480, 640)
    seg_renderer.enable_segmentation_rendering()
    seg_vopt = mujoco.MjvOption()
    seg_vopt.geomgroup[1] = 0

    rgb_renderer = None
    cam_writer = None
    nov_writer = None
    if render:
        import imageio_ffmpeg
        rgb_renderer = mujoco.Renderer(model, 480, 640)
        cam_writer = imageio_ffmpeg.write_frames(os.path.join(out_dir, 'camera.mp4'), (640, 480), fps=10.0, quality=8)
        cam_writer.send(None)
        nov_writer = imageio_ffmpeg.write_frames(os.path.join(out_dir, 'novel.mp4'), (640, 480), fps=10.0, quality=8)
        nov_writer.send(None)

    masks = np.zeros((N, 480, 640), dtype=bool)
    dt_mj = model.opt.timestep
    j_btn = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'btn_slide')
    qadr_btn = model.jnt_qposadr[j_btn]
    j_lat = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'latch_slide')

    for f_idx in range(N):
        target_t = float(t_arr[f_idx])
        if f_idx > 0:
            t_prev = float(t_arr[f_idx - 1])
            span = max(1e-6, target_t - t_prev)
            n_sub = max(1, int(round(span / dt_mj)))
            for s in range(1, n_sub + 1):
                alpha = s / n_sub
                data.ctrl[:] = (1.0 - alpha) * ctrl_frames[f_idx - 1] + alpha * ctrl_frames[f_idx]
                mujoco.mj_step(model, data)

        # Render segmentation mask using group 0 only (fast & exact door occlusion, identical with/without --render)
        seg_renderer.update_scene(data, camera='record_cam', scene_option=seg_vopt)
        seg_img = seg_renderer.render()
        masks[f_idx] = np.isin(seg_img[:, :, 0], door_gid_arr)

        if render:
            apply_visual_lighting(model, data, vis_ids, qadr_door, qadr_btn)
            rgb_renderer.update_scene(data, camera='record_cam')
            cam_writer.send(np.ascontiguousarray(rgb_renderer.render()))
            rgb_renderer.update_scene(data, camera='novel_cam')
            nov_writer.send(np.ascontiguousarray(rgb_renderer.render()))

        if verbose and (f_idx % 20 == 0 or (80 <= f_idx <= 108) or (170 <= f_idx <= 255 and f_idx % 5 == 0)):
            th_deg = np.degrees(data.qpos[qadr_door])
            qb = data.qpos[qadr_btn] * 1000.0
            ql = data.qpos[model.jnt_qposadr[j_lat]] * 1000.0
            print(f"  f={f_idx:3d} t={target_t:5.2f}s | door={th_deg:5.1f}deg | btn={qb:4.1f}mm | latch={ql:4.1f}mm | area={masks[f_idx].sum():5d}")

    seg_renderer.close()
    if render:
        rgb_renderer.close()
        cam_writer.close()
        nov_writer.close()

    np.savez_compressed(os.path.join(out_dir, 'masks.npz'), door=masks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('in_dir')
    parser.add_argument('out_dir')
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()
    t0 = time.perf_counter()
    run_sim(args.in_dir, args.out_dir, render=args.render, verbose=args.verbose)
    if args.verbose:
        print(f"Finished in {time.perf_counter() - t0:.2f}s")
