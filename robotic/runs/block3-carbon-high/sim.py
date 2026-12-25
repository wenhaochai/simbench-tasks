"""3D rigid-body physics simulator for the xArm tabletop hexagonal block scene.

Usage:
    python sim.py IN OUT [--render]
"""
import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import subprocess
import cv2
import imageio_ffmpeg
import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation as Rot, Slerp

cv2.setNumThreads(1)

# Calibrated camera intrinsics & extrinsics in SI meters (1 robot.npz unit = 0.10 m)
F_LEN = 400.723
FOVY_DEG = float(2.0 * np.rad2deg(np.arctan(112.0 / F_LEN)))
_R_CAM_RAW = np.array([
    [0.99984, 0.01804, 0.00146],
    [0.00960, -0.46008, -0.88783],
    [-0.01535, 0.88769, -0.46018],
], dtype=np.float64)
_U, _, _Vt = np.linalg.svd(_R_CAM_RAW)
R_CAM = _U @ _Vt
C_W_M = np.array([4.4128, -9.5069, 5.0884], dtype=np.float64) * 0.10
CAM_X = R_CAM[0, :]
CAM_Y = -R_CAM[1, :]

# Fitted regular hexagonal prism block dimensions (meters) and mass (kg)
R_HEX_M = 0.0216
H_HEX_M = 0.0422
BLOCK_MASS_KG = 0.035

# 3D tabletop and curtain backdrop planes for rendering
TAB_CX, TAB_CY = 0.36, -0.31
TAB_HX, TAB_HY = 0.90, 0.40
WALL_CX, WALL_Y, WALL_CZ = 0.36, 0.090, 0.60
WALL_HX, WALL_HZ = 1.80, 0.60

# Visual articulated xArm6 base/shoulder kinematics (purely visual links above wrist)
BASE_XY = np.array([-0.14, 0.01], dtype=np.float64)
SHOULDER_POS = np.array([-0.14, 0.01, 0.240], dtype=np.float64)
L_UPPER = 0.270
L_FOREARM = 0.320


def project_pts_m(pts_w):
    """Project 3D world coordinates (N, 3) in meters to 224x224 pixel coordinates."""
    pts_c = (R_CAM @ (pts_w - C_W_M).T).T
    z = np.maximum(1e-4, pts_c[:, 2])
    u = F_LEN * (pts_c[:, 0] / z) + 111.5
    v = F_LEN * (pts_c[:, 1] / z) + 111.5
    return u, v, pts_c[:, 2]


def hex_silhouette(x_m, y_m, yaw_deg, supersample=2):
    """Rasterize 2D silhouette of upright 3D hexagonal prism resting on Z=0."""
    angs = np.deg2rad(yaw_deg + np.arange(6) * 60.0)
    vx = x_m + R_HEX_M * np.cos(angs)
    vy = y_m + R_HEX_M * np.sin(angs)
    pts = np.vstack([
        np.stack([vx, vy, np.zeros(6)], axis=1),
        np.stack([vx, vy, np.full(6, H_HEX_M)], axis=1),
    ])
    u, v, _ = project_pts_m(pts)
    uv = np.stack([u, v], axis=1)
    hull = cv2.convexHull((uv * supersample).astype(np.float32))
    canvas = np.zeros((224 * supersample, 224 * supersample), dtype=np.uint8)
    cv2.fillConvexPoly(canvas, np.round(hull).astype(np.int32), 1)
    if supersample == 1:
        return canvas.astype(bool)
    return canvas.reshape(224, supersample, 224, supersample).sum(axis=(1, 3)) >= (supersample * supersample // 2)


def fit_initial_block_pose(first_bgr, mask_block_bool):
    """Fit initial (x, y, yaw) of the hexagonal block resting on the table Z=0 from frame 0."""
    b = first_bgr[:, :, 0].astype(np.float32)
    g = first_bgr[:, :, 1].astype(np.float32)
    r = first_bgr[:, :, 2].astype(np.float32)

    if mask_block_bool.any():
        roi = cv2.dilate(mask_block_bool.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        # Include bright orange-red top face while excluding dim specular tabletop reflection
        true_fg = roi & (r > 148.0) & ((r - b) > 80.0) & ((r - g) > 55.0)
        if true_fg.sum() < 30:
            true_fg = mask_block_bool
    else:
        true_fg = (r > 155.0) & ((r - b) > 90.0) & ((r - g) > 60.0)
        if not true_fg.any():
            return 0.35, -0.18, 30.0

    ys, xs = np.where(true_fg)
    uc = 0.5 * (float(xs.min()) + float(xs.max()))
    yb = float(ys.max())

    # Ray-plane intersection of front-bottom point with Z = 0 table plane
    d_c = np.array([(uc - 111.5) / F_LEN, (yb - 111.5) / F_LEN, 1.0])
    d_w = R_CAM.T @ d_c
    lam = (0.0 - C_W_M[2]) / d_w[2]
    p0 = C_W_M + lam * d_w + np.array([0.0, R_HEX_M, 0.0])

    # Coarse-to-fine IoU optimization over (x, y, yaw)
    best = (-1.0, float(p0[0]), float(p0[1]), 30.0)
    for yaw in np.linspace(0.0, 50.0, 6):
        for dx in np.linspace(-0.004, 0.004, 7):
            for dy in np.linspace(-0.006, 0.006, 7):
                sil = hex_silhouette(p0[0] + dx, p0[1] + dy, yaw, supersample=2)
                iou = float((sil & true_fg).sum()) / max(1, int((sil | true_fg).sum()))
                if iou > best[0]:
                    best = (iou, float(p0[0] + dx), float(p0[1] + dy), float(yaw))

    _, bx, by, byaw = best
    for yaw in np.linspace(byaw - 6.0, byaw + 6.0, 7):
        yaw_mod = float(yaw % 60.0)
        for dx in np.linspace(-0.0012, 0.0012, 7):
            for dy in np.linspace(-0.0018, 0.0018, 7):
                sil = hex_silhouette(bx + dx, by + dy, yaw_mod, supersample=4)
                iou = float((sil & true_fg).sum()) / max(1, int((sil | true_fg).sum()))
                if iou > best[0]:
                    best = (iou, float(bx + dx), float(by + dy), yaw_mod)

    return best[1], best[2], best[3]


def g_to_crank_angle(g):
    """Map recorded xArm gripper opening g (0..8.5, 1 unit = 10 mm jaw opening) to 4-bar crank angle."""
    x_inner = np.clip(0.005 * g, 0.0, 0.045)
    sin_theta = np.clip((x_inner + 0.008) / 0.055, 0.0, 0.985)
    return np.arcsin(sin_theta)


def solve_arm_ik(tcp_pos_m, R_tcp_world):
    """Analytical 2-link elbow-up IK from shoulder pedestal to xArm offset wrist."""
    wrist_top = tcp_pos_m + R_tcp_world @ np.array([0.0, 0.0, 0.242])
    j5_pos = tcp_pos_m + R_tcp_world @ np.array([-0.076, 0.012, 0.228])
    d_vec = j5_pos - SHOULDER_POS
    dist = float(np.linalg.norm(d_vec))
    max_reach = L_UPPER + L_FOREARM - 0.004
    if dist >= max_reach:
        elbow_pos = SHOULDER_POS + d_vec * (L_UPPER / max(dist, 1e-6))
    else:
        u_dir = d_vec / max(dist, 1e-6)
        up_pref = np.array([-0.20, 0.18, 1.0])
        perp = up_pref - np.dot(up_pref, u_dir) * u_dir
        p_norm = float(np.linalg.norm(perp))
        perp = np.array([0.0, 1.0, 0.0]) if p_norm < 1e-5 else perp / p_norm
        cos_a = np.clip((L_UPPER**2 + dist**2 - L_FOREARM**2) / (2.0 * L_UPPER * max(dist, 1e-6)), -1.0, 1.0)
        sin_a = np.sqrt(max(0.0, 1.0 - cos_a**2))
        elbow_pos = SHOULDER_POS + L_UPPER * (cos_a * u_dir + sin_a * perp)
    return wrist_top, j5_pos, elbow_pos


def capsule_pose(p1, p2):
    """Compute midpoint, wxyz quaternion, and half-length for a capsule between p1 and p2."""
    mid = 0.5 * (p1 + p2)
    diff = p2 - p1
    length = float(np.linalg.norm(diff))
    if length < 1e-6:
        return mid, np.array([1.0, 0.0, 0.0, 0.0]), 0.001
    z_axis = diff / length
    ref = np.array([0.0, 0.0, 1.0])
    c = float(np.dot(ref, z_axis))
    if c > 0.999999:
        quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0])
    elif c < -0.999999:
        quat_wxyz = np.array([0.0, 1.0, 0.0, 0.0])
    else:
        axis = np.cross(ref, z_axis)
        axis /= np.linalg.norm(axis)
        ang = np.arccos(np.clip(c, -1.0, 1.0))
        q = Rot.from_rotvec(axis * ang).as_quat()
        quat_wxyz = np.array([q[3], q[0], q[1], q[2]])
    return mid, quat_wxyz, 0.5 * length


def estimate_robot_mask_t0(tcp0_m, R_rel0_mat):
    """Analytical 2D projection of the initial t=0 robot links for clean background extraction."""
    mask = np.zeros((224, 224), dtype=np.uint8)
    wrist_top, j5_pos, elbow_pos = solve_arm_ik(tcp0_m, R_rel0_mat)
    spheres = [
        (tcp0_m + R_rel0_mat @ np.array([0.0, 0.0, 0.025]), 0.056),
        (tcp0_m + R_rel0_mat @ np.array([0.0, 0.0, 0.060]), 0.062),
        (tcp0_m + R_rel0_mat @ np.array([0.0, 0.0, 0.100]), 0.064),
        (tcp0_m + R_rel0_mat @ np.array([0.0, 0.0, 0.160]), 0.056),
        (tcp0_m + R_rel0_mat @ np.array([0.0, 0.0, 0.215]), 0.056),
        (wrist_top, 0.058),
        (j5_pos, 0.062),
    ]
    for s_t in np.linspace(0.0, 1.0, 8):
        spheres.append(((1.0 - s_t) * j5_pos + s_t * elbow_pos, 0.062))
        spheres.append(((1.0 - s_t) * elbow_pos + s_t * SHOULDER_POS, 0.065))

    pts = np.array([p for p, _ in spheres])
    u, v, zc = project_pts_m(pts)
    for i, (_, rad) in enumerate(spheres):
        if zc[i] > 0.1:
            r_px = int(np.ceil(F_LEN * rad / zc[i])) + 4
            cv2.circle(mask, (int(round(u[i])), int(round(v[i]))), r_px, 255, -1)
    return mask > 0


def build_scene_textures(first_bgr, mask_block_bool, tcp0_m, R_rel0_mat):
    """Project clean background from IN/first.png onto 3D table and curtain planes."""
    robot_t0 = estimate_robot_mask_t0(tcp0_m, R_rel0_mat)
    b = first_bgr[:, :, 0].astype(np.int32)
    g = first_bgr[:, :, 1].astype(np.int32)
    r = first_bgr[:, :, 2].astype(np.int32)
    max_rgb = np.maximum(r, np.maximum(g, b))

    # Reconstruct ghost-free curtain wall above table horizon (v <= 104)
    clean_wall_2d = first_bgr.copy()
    bad_wall = robot_t0 | (max_rgb > 85)
    clean_cols = np.where(bad_wall[:102, :].mean(axis=0) < 0.05)[0]
    if len(clean_cols) >= 16:
        donor = first_bgr[:108, clean_cols, :]
        reps = int(np.ceil(224.0 / donor.shape[1])) + 2
        blocks = [(donor[:, ::-1, :] if idx % 2 == 1 else donor) for idx in range(reps)]
        tiled = np.hstack(blocks)[:, :224, :]
        alpha_bad = cv2.GaussianBlur(bad_wall[:108, :].astype(np.float32), (9, 9), 2.5)[:, :, None]
        clean_wall_2d[:108] = np.clip(alpha_bad * tiled + (1.0 - alpha_bad) * first_bgr[:108], 0, 255).astype(np.uint8)

    # Reconstruct clean tabletop preserving blue painter's tape markers
    blue_tape = (b - r > 35) & (b > 95)
    occ_block = cv2.dilate(mask_block_bool.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    inpaint_tab = ((occ_block | (robot_t0 & (~blue_tape))).astype(np.uint8)) * 255
    base_for_tab = first_bgr.copy()
    base_for_tab[:104] = clean_wall_2d[:104]
    inpaint_tab[:100] = 0
    clean_tab_2d = cv2.inpaint(base_for_tab, inpaint_tab, inpaintRadius=6, flags=cv2.INPAINT_TELEA)

    tab_roi = clean_tab_2d[135:215, :, :]
    non_tape = (tab_roi[:, :, 0].astype(np.int32) - tab_roi[:, :, 2].astype(np.int32)) < 25
    med_table_bgr = (
        np.median(tab_roi[non_tape], axis=0).astype(np.float32)
        if non_tape.any()
        else np.array([32.0, 34.0, 30.0], dtype=np.float32)
    )
    wall_roi = clean_wall_2d[10:92, 95:218, :]
    med_wall_bgr = np.median(wall_roi.reshape(-1, 3), axis=0).astype(np.float32)

    # High-resolution 1024x1024 tabletop texture for crisp tape edges
    tw_tab, th_tab = 1024, 1024
    u_tab = np.linspace(0.0, 1.0, tw_tab)
    v_tab = np.linspace(0.0, 1.0, th_tab)
    x_grid, y_grid = np.meshgrid(
        TAB_CX + TAB_HX * (2.0 * u_tab - 1.0),
        TAB_CY + TAB_HY * (1.0 - 2.0 * v_tab),
    )
    p_tab = np.stack([x_grid.ravel(), y_grid.ravel(), np.zeros(tw_tab * th_tab)], axis=1)
    u_px, v_px, _ = project_pts_m(p_tab)
    map_x = u_px.reshape(th_tab, tw_tab).astype(np.float32)
    map_y = v_px.reshape(th_tab, tw_tab).astype(np.float32)
    sampled_tab = cv2.remap(clean_tab_2d, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    margin_x = np.minimum(map_x - 2.0, 221.0 - map_x) / 16.0
    margin_y = np.minimum(map_y - 103.0, 221.0 - map_y) / 10.0
    alpha_tab = np.clip(np.minimum(margin_x, margin_y), 0.0, 1.0)[:, :, None]
    tex_tab = np.clip(alpha_tab * sampled_tab + (1.0 - alpha_tab) * med_table_bgr, 0, 255).astype(np.uint8)

    # 512x512 curtain backdrop texture with seamless fold continuation outside camera frustum
    tw_w, th_w = 512, 512
    u_w = np.linspace(0.0, 1.0, tw_w)
    v_w = np.linspace(0.0, 1.0, th_w)
    xw_grid, zw_grid = np.meshgrid(
        WALL_CX + WALL_HX * (2.0 * u_w - 1.0),
        WALL_CZ + WALL_HZ * (1.0 - 2.0 * v_w),
    )
    p_wall = np.stack([xw_grid.ravel(), np.full(tw_w * th_w, WALL_Y), zw_grid.ravel()], axis=1)
    uw_px, vw_px, _ = project_pts_m(p_wall)
    map_wx = uw_px.reshape(th_w, tw_w).astype(np.float32)
    map_wy = vw_px.reshape(th_w, tw_w).astype(np.float32)
    sampled_wall = cv2.remap(clean_wall_2d, map_wx, map_wy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    folds = (1.0 + 0.055 * np.sin(xw_grid * 36.0) + 0.03 * np.cos(xw_grid * 79.0))[:, :, None]
    proc_wall = np.clip(med_wall_bgr * folds, 0, 255)
    m_wx = np.minimum(map_wx - 3.0, 220.0 - map_wx) / 18.0
    m_wy = np.minimum(map_wy - 3.0, 102.0 - map_wy) / 10.0
    alpha_wall = np.clip(np.minimum(m_wx, m_wy), 0.0, 1.0)[:, :, None]
    tex_wall = np.clip((alpha_wall * sampled_wall + (1.0 - alpha_wall) * proc_wall) * 1.28, 0, 255).astype(np.uint8)

    return cv2.imencode(".png", tex_tab)[1].tobytes(), cv2.imencode(".png", tex_wall)[1].tobytes()


def build_mjcf(with_textures=False):
    """Build MuJoCo XML model of table, hexagonal block, and 4-bar linkage xArm gripper."""
    sx = R_HEX_M * np.sqrt(3.0) / 2.0
    sy = R_HEX_M * 0.5
    sz = H_HEX_M * 0.5
    ixx = BLOCK_MASS_KG * ((5.0 / 16.0) * R_HEX_M**2 + (1.0 / 12.0) * H_HEX_M**2)
    izz = BLOCK_MASS_KG * ((5.0 / 8.0) * R_HEX_M**2)

    cam_pos_str = f"{C_W_M[0]:.6f} {C_W_M[1]:.6f} {C_W_M[2]:.6f}"
    cam_xy_str = f"{CAM_X[0]:.6f} {CAM_X[1]:.6f} {CAM_X[2]:.6f} {CAM_Y[0]:.6f} {CAM_Y[1]:.6f} {CAM_Y[2]:.6f}"

    # Novel viewpoint: elevated 3/4 side-front view showing full robot arm, table markers, and block motion
    nov_pos = np.array([0.88, -0.70, 0.50])
    nov_target = np.array([0.21, -0.10, 0.17])
    nov_fwd = nov_target - nov_pos
    nov_fwd /= np.linalg.norm(nov_fwd)
    nov_right = np.cross(nov_fwd, np.array([0.0, 0.0, 1.0]))
    nov_right /= np.linalg.norm(nov_right)
    nov_up = np.cross(nov_right, nov_fwd)
    nov_pos_str = f"{nov_pos[0]:.5f} {nov_pos[1]:.5f} {nov_pos[2]:.5f}"
    nov_xy_str = f"{nov_right[0]:.5f} {nov_right[1]:.5f} {nov_right[2]:.5f} {nov_up[0]:.5f} {nov_up[1]:.5f} {nov_up[2]:.5f}"

    pad_hx = 0.0065
    pad_hy = 0.0203
    pad_cx = 0.0210 - pad_hx
    palm_z_bot = 0.041
    palm_hz = 0.5 * (0.064 - palm_z_bot)
    palm_cz = palm_z_bot + palm_hz

    if with_textures:
        asset_xml = """
  <asset>
    <texture name="tex_table" type="2d" file="table.png"/>
    <texture name="tex_wall" type="2d" file="wall.png"/>
    <material name="mat_table" texture="tex_table" texrepeat="1 1" texuniform="false" reflectance="0.10" specular="0.12" shininess="0.4"/>
    <material name="mat_wall" texture="tex_wall" texrepeat="1 1" texuniform="false" specular="0.02" shininess="0.1"/>
    <material name="mat_white" rgba="0.98 0.98 0.99 1" emission="0.22" specular="0.20" shininess="0.35"/>
    <material name="mat_silver" rgba="0.78 0.81 0.84 1" emission="0.07" specular="0.65" shininess="0.75"/>
    <material name="mat_dark" rgba="0.11 0.11 0.12 1" specular="0.12" shininess="0.3"/>
    <material name="mat_block_side" rgba="0.98 0.17 0.08 1" emission="0.06" specular="0.15" shininess="0.3"/>
    <material name="mat_block_top" rgba="1.00 0.38 0.13 1" emission="0.04" specular="0.22" shininess="0.35"/>
  </asset>"""
        table_mat = 'material="mat_table"'
        wall_geom = (
            f'<geom name="backdrop" type="plane" pos="{WALL_CX} {WALL_Y} {WALL_CZ}" euler="90 0 0" '
            f'size="{WALL_HX} {WALL_HZ} 0.01" material="mat_wall" contype="0" conaffinity="0"/>'
            f'<geom name="side_wall" type="plane" pos="-0.54 -0.31 0.60" euler="90 90 0" '
            f'size="0.45 0.60 0.01" material="mat_wall" contype="0" conaffinity="0"/>'
        )
    else:
        asset_xml = """
  <asset>
    <material name="mat_white" rgba="0.98 0.98 0.99 1"/>
    <material name="mat_silver" rgba="0.78 0.81 0.84 1"/>
    <material name="mat_dark" rgba="0.11 0.11 0.12 1"/>
    <material name="mat_block_side" rgba="0.98 0.17 0.08 1"/>
    <material name="mat_block_top" rgba="1.00 0.38 0.13 1"/>
  </asset>"""
        table_mat = 'rgba="0.13 0.13 0.12 1"'
        wall_geom = ""

    return f"""
<mujoco model="xarm_hex_sim">
  <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="10" iterations="80" noslip_iterations="10"/>
  <visual>
    <global offwidth="224" offheight="224"/>
    <quality shadowsize="2048" offsamples="4"/>
    <headlight ambient="0.54 0.54 0.54" diffuse="0.12 0.12 0.12" specular="0.04 0.04 0.04"/>
  </visual>
  <default>
    <geom solref="0.004 1.0" solimp="0.95 0.995 0.0005" condim="4"/>
  </default>
  {asset_xml}
  <worldbody>
    <light name="ov1" pos="0.24 -0.20 0.92" dir="0.08 0.05 -1" diffuse="0.16 0.155 0.15" specular="0.08 0.08 0.08" castshadow="true"/>
    <light name="ov2" pos="0.38 -0.15 0.92" dir="0.00 0.02 -1" diffuse="0.17 0.165 0.16" specular="0.08 0.08 0.08" castshadow="true"/>
    <light name="ov3" pos="0.50 -0.26 0.92" dir="-0.08 0.08 -1" diffuse="0.16 0.155 0.15" specular="0.08 0.08 0.08" castshadow="true"/>
    <light name="front_fill" pos="0.44 -0.95 0.48" dir="-0.05 0.90 -0.35" diffuse="0.20 0.20 0.21" specular="0.05 0.05 0.05" castshadow="false"/>

    <camera name="recorded_cam" pos="{cam_pos_str}" xyaxes="{cam_xy_str}" fovy="{FOVY_DEG:.5f}"/>
    <camera name="novel_cam" pos="{nov_pos_str}" xyaxes="{nov_xy_str}" fovy="47.0"/>

    <!-- Horizontal table plane at Z = 0 -->
    <geom name="table" type="plane" pos="{TAB_CX} {TAB_CY} 0" size="{TAB_HX} {TAB_HY} 0.01"
          {table_mat} contype="1" conaffinity="3" priority="1" friction="0.14 0.0015 0.0001"/>

    <!-- Free 6-DOF hexagonal prism block (exact union of 3 rotated boxes + analytical inertia) -->
    <body name="block" pos="0.35 -0.15 {sz:.6f}">
      <freejoint name="block_joint"/>
      <inertial pos="0 0 0" mass="{BLOCK_MASS_KG}" diaginertia="{ixx:.8e} {ixx:.8e} {izz:.8e}"/>
      <geom name="block_b0" type="box" size="{sy:.6f} {sx:.6f} {sz:.6f}" euler="0 0 0"
            material="mat_block_side" contype="1" conaffinity="3" friction="0.90 0.005 0.0002"/>
      <geom name="block_b1" type="box" size="{sy:.6f} {sx:.6f} {sz:.6f}" euler="0 0 60"
            material="mat_block_side" contype="1" conaffinity="3" friction="0.90 0.005 0.0002"/>
      <geom name="block_b2" type="box" size="{sy:.6f} {sx:.6f} {sz:.6f}" euler="0 0 120"
            material="mat_block_side" contype="1" conaffinity="3" friction="0.90 0.005 0.0002"/>
      <geom name="block_top0" type="box" pos="0 0 {sz - 0.0003:.6f}" size="{sy*0.99:.6f} {sx*0.99:.6f} 0.0004" euler="0 0 0"
            material="mat_block_top" contype="0" conaffinity="0"/>
      <geom name="block_top1" type="box" pos="0 0 {sz - 0.0003:.6f}" size="{sy*0.99:.6f} {sx*0.99:.6f} 0.0004" euler="0 0 60"
            material="mat_block_top" contype="0" conaffinity="0"/>
      <geom name="block_top2" type="box" pos="0 0 {sz - 0.0003:.6f}" size="{sy*0.99:.6f} {sx*0.99:.6f} 0.0004" euler="0 0 120"
            material="mat_block_top" contype="0" conaffinity="0"/>
    </body>

    <!-- Robot wrist & 4-bar parallelogram xArm Gripper driven exclusively by robot.npz -->
    <body name="tcp_body" pos="0.25 0.0 0.02">
      <joint name="tcp_x" type="slide" axis="1 0 0" damping="40"/>
      <joint name="tcp_y" type="slide" axis="0 1 0" damping="40"/>
      <joint name="tcp_z" type="slide" axis="0 0 1" damping="40"/>
      <joint name="tcp_rx" type="hinge" axis="1 0 0" damping="5"/>
      <joint name="tcp_ry" type="hinge" axis="0 1 0" damping="5"/>
      <joint name="tcp_rz" type="hinge" axis="0 0 1" damping="5"/>
      <inertial pos="0 0 0.09" mass="0.8" diaginertia="0.002 0.002 0.001"/>

      <geom name="gripper_palm" type="box" pos="0 0 {palm_cz:.5f}" size="0.036 0.024 {palm_hz:.5f}"
            material="mat_dark" contype="2" conaffinity="1"/>
      <geom name="palm_wing_L" type="box" pos="-0.038 0 0.058" euler="0 22 0" size="0.012 0.023 0.010"
            material="mat_dark" contype="0" conaffinity="0"/>
      <geom name="palm_wing_R" type="box" pos="0.038 0 0.058" euler="0 -22 0" size="0.012 0.023 0.010"
            material="mat_dark" contype="0" conaffinity="0"/>
      <geom name="pin_uL1" type="cylinder" pos="-0.014 0 0.056" euler="90 0 0" size="0.0024 0.0255" material="mat_silver" contype="0" conaffinity="0"/>
      <geom name="pin_uL2" type="cylinder" pos="-0.031 0 0.063" euler="90 0 0" size="0.0024 0.0255" material="mat_silver" contype="0" conaffinity="0"/>
      <geom name="pin_uR1" type="cylinder" pos="0.014 0 0.056" euler="90 0 0" size="0.0024 0.0255" material="mat_silver" contype="0" conaffinity="0"/>
      <geom name="pin_uR2" type="cylinder" pos="0.031 0 0.063" euler="90 0 0" size="0.0024 0.0255" material="mat_silver" contype="0" conaffinity="0"/>

      <geom name="gripper_housing" type="box" pos="0 0 0.098" size="0.045 0.027 0.034"
            material="mat_white" contype="2" conaffinity="1"/>
      <geom name="housing_cheek_L" type="capsule" fromto="-0.042 -0.016 0.073 -0.035 -0.016 0.132" size="0.011"
            material="mat_white" contype="0" conaffinity="0"/>
      <geom name="housing_cheek_R" type="capsule" fromto="0.042 -0.016 0.073 0.035 -0.016 0.132" size="0.011"
            material="mat_white" contype="0" conaffinity="0"/>
      <geom name="housing_cheek_Lb" type="capsule" fromto="-0.042 0.016 0.073 -0.035 0.016 0.132" size="0.011"
            material="mat_white" contype="0" conaffinity="0"/>
      <geom name="housing_cheek_Rb" type="capsule" fromto="0.042 0.016 0.073 0.035 0.016 0.132" size="0.011"
            material="mat_white" contype="0" conaffinity="0"/>
      <geom name="housing_top" type="cylinder" pos="0 0 0.136" size="0.0365 0.009"
            material="mat_white" contype="0" conaffinity="0"/>

      <geom name="wrist_collar" type="cylinder" pos="0 0 0.165" size="0.0335 0.021"
            material="mat_silver" contype="2" conaffinity="1"/>
      <geom name="wrist_seam" type="cylinder" pos="0 0 0.165" size="0.0340 0.0010"
            material="mat_dark" contype="0" conaffinity="0"/>
      <geom name="cable_plug" type="cylinder" pos="-0.039 0 0.156" euler="0 90 0" size="0.0055 0.007"
            material="mat_silver" contype="0" conaffinity="0"/>
      <geom name="cable_boot" type="cylinder" pos="-0.047 0 0.156" euler="0 90 0" size="0.0040 0.004"
            material="mat_dark" contype="0" conaffinity="0"/>
      <geom name="wrist_link6" type="cylinder" pos="0 0 0.215" size="0.0375 0.029"
            material="mat_white" contype="0" conaffinity="0"/>
      <geom name="wrist_dome" type="sphere" pos="0 0 0.244" size="0.0375"
            material="mat_white" contype="0" conaffinity="0"/>

      <body name="crank_L" pos="-0.013 0 0.073">
        <joint name="j_crank_L" type="hinge" axis="0 1 0" range="-5 80" damping="0.15" armature="0.001"/>
        <inertial pos="0 0 -0.027" mass="0.04" diaginertia="1e-5 1e-5 1e-5"/>
        <geom name="bar_L_in" type="capsule" fromto="-0.001 0 -0.016 0.004 0 -0.052" size="0.0045" material="mat_dark" contype="0" conaffinity="0"/>
        <geom name="bar_L_out" type="capsule" fromto="-0.018 0 -0.010 -0.010 0 -0.047" size="0.0055" material="mat_dark" contype="0" conaffinity="0"/>
        <body name="finger_L" pos="0 0 -0.055">
          <joint name="j_finger_L" type="hinge" axis="0 1 0" range="-80 15" damping="0.03" armature="0.0005"/>
          <inertial pos="0.015 0 -0.004" mass="0.05" diaginertia="2e-5 2e-5 1e-5"/>
          <geom name="pad_L" type="box" pos="{pad_cx:.6f} 0 -0.0040" size="{pad_hx:.6f} {pad_hy:.6f} 0.0220"
                material="mat_dark" contype="2" conaffinity="1" friction="0.90 0.005 0.0002"/>
          <geom name="silver_strip_L" type="box" pos="0.01975 0 -0.0040" size="0.0012 0.0204 0.0218"
                material="mat_silver" contype="0" conaffinity="0"/>
          <geom name="pin_lL" type="cylinder" pos="0.005 0 0.002" euler="90 0 0" size="0.0023 0.0215"
                material="mat_silver" contype="0" conaffinity="0"/>
        </body>
      </body>

      <body name="crank_R" pos="0.013 0 0.073">
        <joint name="j_crank_R" type="hinge" axis="0 -1 0" range="-5 80" damping="0.15" armature="0.001"/>
        <inertial pos="0 0 -0.027" mass="0.04" diaginertia="1e-5 1e-5 1e-5"/>
        <geom name="bar_R_in" type="capsule" fromto="0.001 0 -0.016 -0.004 0 -0.052" size="0.0045" material="mat_dark" contype="0" conaffinity="0"/>
        <geom name="bar_R_out" type="capsule" fromto="0.018 0 -0.010 0.010 0 -0.047" size="0.0055" material="mat_dark" contype="0" conaffinity="0"/>
        <body name="finger_R" pos="0 0 -0.055">
          <joint name="j_finger_R" type="hinge" axis="0 -1 0" range="-80 15" damping="0.03" armature="0.0005"/>
          <inertial pos="-0.015 0 -0.004" mass="0.05" diaginertia="2e-5 2e-5 1e-5"/>
          <geom name="pad_R" type="box" pos="{-pad_cx:.6f} 0 -0.0040" size="{pad_hx:.6f} {pad_hy:.6f} 0.0220"
                material="mat_dark" contype="2" conaffinity="1" friction="0.90 0.005 0.0002"/>
          <geom name="silver_strip_R" type="box" pos="-0.01975 0 -0.0040" size="0.0012 0.0204 0.0218"
                material="mat_silver" contype="0" conaffinity="0"/>
          <geom name="pin_lR" type="cylinder" pos="-0.005 0 0.002" euler="90 0 0" size="0.0023 0.0215"
                material="mat_silver" contype="0" conaffinity="0"/>
        </body>
      </body>
    </body>

    <!-- Visual-only robot arm links & backdrop placed after dynamic bodies so physics is bit-identical -->
    <geom name="base_flange" type="cylinder" pos="{BASE_XY[0]} {BASE_XY[1]} 0.008" size="0.068 0.008" material="mat_dark" contype="0" conaffinity="0"/>
    <geom name="base_col" type="cylinder" pos="{BASE_XY[0]} {BASE_XY[1]} 0.122" size="0.046 0.108" material="mat_white" contype="0" conaffinity="0"/>
    <geom name="shoulder_hub" type="sphere" pos="{SHOULDER_POS[0]} {SHOULDER_POS[1]} {SHOULDER_POS[2]}" size="0.048" material="mat_white" contype="0" conaffinity="0"/>

    <body name="vis_upper_arm" mocap="true" pos="0.08 0.02 0.36">
      <geom name="g_upper_arm" type="capsule" size="0.043 0.14" material="mat_white" contype="0" conaffinity="0"/>
    </body>
    <body name="vis_elbow" mocap="true" pos="0.16 0.02 0.44">
      <geom name="g_elbow" type="sphere" size="0.044" material="mat_white" contype="0" conaffinity="0"/>
    </body>
    <body name="vis_forearm" mocap="true" pos="0.22 -0.05 0.35">
      <geom name="g_forearm" type="capsule" size="0.039 0.16" material="mat_white" contype="0" conaffinity="0"/>
    </body>
    <body name="vis_wrist_bend" mocap="true" pos="0.25 -0.08 0.25">
      <geom name="g_j5_sphere" type="sphere" size="0.039" material="mat_white" contype="0" conaffinity="0"/>
      <geom name="g_j5_bridge" type="capsule" size="0.037 0.040" material="mat_white" contype="0" conaffinity="0"/>
    </body>
    {wall_geom}
  </worldbody>

  <equality>
    <joint joint1="j_crank_L" joint2="j_finger_L" polycoef="0 -1 0 0 0" solref="0.001 1" solimp="0.999 0.9999 0.0001"/>
    <joint joint1="j_crank_R" joint2="j_finger_R" polycoef="0 -1 0 0 0" solref="0.001 1" solimp="0.999 0.9999 0.0001"/>
    <joint joint1="j_crank_L" joint2="j_crank_R" polycoef="0 1 0 0 0" solref="0.002 1" solimp="0.99 0.999 0.0005"/>
  </equality>

  <actuator>
    <position name="act_x" joint="tcp_x" kp="15000"/>
    <position name="act_y" joint="tcp_y" kp="15000"/>
    <position name="act_z" joint="tcp_z" kp="15000"/>
    <position name="act_rx" joint="tcp_rx" kp="400"/>
    <position name="act_ry" joint="tcp_ry" kp="400"/>
    <position name="act_rz" joint="tcp_rz" kp="400"/>
    <position name="act_g_L" joint="j_crank_L" kp="18.0" forcerange="-1.4 1.4"/>
    <position name="act_g_R" joint="j_crank_R" kp="18.0" forcerange="-1.4 1.4"/>
  </actuator>
</mujoco>
"""


def update_visual_arm(model, data, tcp_pos_m, R_tcp_world):
    """Update visual-only upper-arm mocap links from current TCP pose."""
    wrist_top, j5_pos, elbow_pos = solve_arm_ik(tcp_pos_m, R_tcp_world)
    id_ua = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "vis_upper_arm")]
    id_el = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "vis_elbow")]
    id_fa = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "vis_forearm")]
    id_wb = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "vis_wrist_bend")]

    mid_ua, q_ua, hlen_ua = capsule_pose(SHOULDER_POS, elbow_pos)
    data.mocap_pos[id_ua] = mid_ua
    data.mocap_quat[id_ua] = q_ua
    model.geom_size[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "g_upper_arm"), 1] = hlen_ua

    data.mocap_pos[id_el] = elbow_pos

    mid_fa, q_fa, hlen_fa = capsule_pose(elbow_pos, j5_pos)
    data.mocap_pos[id_fa] = mid_fa
    data.mocap_quat[id_fa] = q_fa
    model.geom_size[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "g_forearm"), 1] = hlen_fa

    _, q_wb, hlen_wb = capsule_pose(j5_pos, wrist_top)
    data.mocap_pos[id_wb] = j5_pos
    data.mocap_quat[id_wb] = q_wb
    gid_br = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "g_j5_bridge")
    model.geom_pos[gid_br] = [0.0, 0.0, hlen_wb]
    model.geom_size[gid_br, 1] = hlen_wb


def write_mp4(path, frames_rgb, fps=5):
    """Encode list of (H, W, 3) uint8 RGB frames into an H.264 MP4 at 5 FPS."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    h, w, _ = frames_rgb[0].shape
    cmd = [
        ffmpeg_exe, "-y",
        "-threads", "1",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "rgb24",
        "-r", str(fps), "-i", "-",
        "-an", "-vcodec", "libx264",
        "-threads", "1",
        "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "fast",
        path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    for fr in frames_rgb:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    err = proc.stderr.read()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}): {err.decode(errors='ignore')}")


def run_simulation(in_dir, out_dir, render=False):
    """Run one continuous forward physics simulation and save predicted masks (and optional videos)."""
    os.makedirs(out_dir, exist_ok=True)
    first_bgr = cv2.imread(os.path.join(in_dir, "first.png"), cv2.IMREAD_COLOR)
    if first_bgr is None:
        raise FileNotFoundError(f"Missing first.png in {in_dir}")
    mask0_img = cv2.imread(os.path.join(in_dir, "mask_block.png"), cv2.IMREAD_GRAYSCALE)
    if mask0_img is None:
        raise FileNotFoundError(f"Missing mask_block.png in {in_dir}")
    mask0 = mask0_img > 0

    rob = np.load(os.path.join(in_dir, "robot.npz"))
    tf = rob["t"].astype(np.float64)
    st = rob["state"].astype(np.float64)
    n_frames = len(tf)

    bx0, by0, byaw0 = fit_initial_block_pose(first_bgr, mask0)
    R_ref = Rot.from_euler("xyz", [180.0, 0.0, 90.0], degrees=True)
    R_rel_frames = Rot.from_euler("xyz", st[:, 3:6] * 100.0, degrees=True) * R_ref.inv()

    if render:
        tab_png, wall_png = build_scene_textures(first_bgr, mask0, st[0, :3] * 0.10, R_rel_frames[0].as_matrix())
        model = mujoco.MjModel.from_xml_string(
            build_mjcf(with_textures=True),
            assets={"table.png": tab_png, "wall.png": wall_png},
        )
    else:
        model = mujoco.MjModel.from_xml_string(build_mjcf(with_textures=False))

    data = mujoco.MjData(model)

    # Initialize free hexagonal block on table Z = 0
    qadr_b = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "block_joint")]
    quat = Rot.from_euler("z", byaw0, degrees=True).as_quat()
    data.qpos[qadr_b : qadr_b + 7] = [bx0, by0, H_HEX_M * 0.5, quat[3], quat[0], quat[1], quat[2]]

    tcp_base = np.array([0.25, 0.0, 0.02])
    joint_names = ["tcp_x", "tcp_y", "tcp_z", "tcp_rx", "tcp_ry", "tcp_rz", "j_crank_L", "j_finger_L", "j_crank_R", "j_finger_R"]
    qadrs = {nm: model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, nm)] for nm in joint_names}

    dt = model.opt.timestep
    if n_frames > 1:
        step_counts = [max(1, int(round((tf[k] - tf[k - 1]) / dt))) for k in range(1, n_frames)]
        t_all = [tf[0]]
        for k in range(1, n_frames):
            t_all.extend(np.linspace(tf[k - 1], tf[k], step_counts[k - 1] + 1)[1:])
        t_all = np.array(t_all, dtype=np.float64)
        pos_m_all = PchipInterpolator(tf, st[:, :3] * 0.10, axis=0)(t_all)
        R_rel_all = Slerp(tf, R_rel_frames)(t_all)
        th_all = g_to_crank_angle(PchipInterpolator(tf, st[:, 6])(t_all))
    else:
        step_counts = []
        pos_m_all = st[:, :3] * 0.10
        R_rel_all = R_rel_frames
        th_all = g_to_crank_angle(st[:, 6])

    pos_all = pos_m_all - tcp_base
    eul_all = R_rel_all.as_euler("xyz")

    for i, nm in enumerate(["tcp_x", "tcp_y", "tcp_z"]):
        data.qpos[qadrs[nm]] = pos_all[0, i]
    for i, nm in enumerate(["tcp_rx", "tcp_ry", "tcp_rz"]):
        data.qpos[qadrs[nm]] = eul_all[0, i]
    for nm, sgn in [("j_crank_L", 1), ("j_finger_L", -1), ("j_crank_R", 1), ("j_finger_R", -1)]:
        data.qpos[qadrs[nm]] = sgn * th_all[0]

    data.ctrl[:] = [
        pos_all[0, 0], pos_all[0, 1], pos_all[0, 2],
        eul_all[0, 0], eul_all[0, 1], eul_all[0, 2],
        th_all[0], th_all[0],
    ]
    update_visual_arm(model, data, pos_m_all[0], R_rel_all[0].as_matrix())
    mujoco.mj_forward(model, data)

    block_geom_ids = np.array([
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm)
        for nm in ["block_b0", "block_b1", "block_b2", "block_top0", "block_top1", "block_top2"]
    ])

    renderer = mujoco.Renderer(model, 224, 224)
    if not render:
        renderer.enable_segmentation_rendering()

    masks = np.zeros((n_frames, 224, 224), dtype=bool)
    cam_frames = []
    nov_frames = []

    def capture(frame_idx, sub_idx):
        update_visual_arm(model, data, pos_m_all[sub_idx], R_rel_all[sub_idx].as_matrix())
        mujoco.mj_kinematics(model, data)
        if render:
            renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera="recorded_cam")
        masks[frame_idx] = np.isin(renderer.render()[:, :, 0], block_geom_ids)

        if render:
            renderer.disable_segmentation_rendering()
            renderer.update_scene(data, camera="recorded_cam")
            cam_frames.append(renderer.render().copy())
            renderer.update_scene(data, camera="novel_cam")
            nov_frames.append(renderer.render().copy())

    capture(0, 0)
    idx = 1
    for k in range(1, n_frames):
        for _ in range(step_counts[k - 1]):
            data.ctrl[:3] = pos_all[idx]
            data.ctrl[3:6] = eul_all[idx]
            data.ctrl[6:8] = th_all[idx]
            mujoco.mj_step(model, data)
            idx += 1
        capture(k, idx - 1)

    renderer.close()

    np.savez_compressed(os.path.join(out_dir, "masks.npz"), block=masks)
    if render:
        write_mp4(os.path.join(out_dir, "camera.mp4"), cam_frames, fps=5)
        write_mp4(os.path.join(out_dir, "novel.mp4"), nov_frames, fps=5)


def main():
    parser = argparse.ArgumentParser(description="Simulate xArm block grasping scene.")
    parser.add_argument("in_dir", help="Input directory containing first.png, mask_block.png, robot.npz")
    parser.add_argument("out_dir", help="Output directory for masks.npz (and camera.mp4, novel.mp4 with --render)")
    parser.add_argument("--render", action="store_true", help="Also render camera.mp4 and novel.mp4")
    args = parser.parse_args()
    run_simulation(args.in_dir, args.out_dir, render=args.render)


if __name__ == "__main__":
    main()
