#!/usr/bin/env python3
"""Physics-based real-to-sim MuJoCo simulator for the SO-100 cube-throwing scene.

Usage:
    python sim.py IN OUT [--render]

Inputs in IN/:
    first.png      (480x640 RGB first camera frame)
    mask_cube.png  (480x640 binary mask of the red cube in first.png)
    robot.npz      (t, joints [deg], gripper, hand [m])

Outputs in OUT/:
    masks.npz      (cube: bool (len(t), 480, 640))
    camera.mp4     (with --render: 640x480 @ 30 fps from recorded camera)
    novel.mp4      (with --render: 640x480 @ 30 fps from elevated 3/4 viewpoint)
"""
import argparse
import os
import numpy as np
import cv2
import mujoco
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

# ---------------------------------------------------------------------------
# Calibrated scene, camera, robot, and physical constants
# ---------------------------------------------------------------------------
IMG_H, IMG_W = 480, 640

# Camera intrinsics and extrinsics (world = horizontal table frame, Z up; OpenCV cam: X right, Y down, Z forward)
CAM_F = 574.25176305
CAM_CX = 320.0
CAM_CY = 240.0
CAM_POS = np.array([-0.43295324771381605, -0.38250540091893737, 0.13407067631427796], dtype=np.float64)
CAM_R = np.array([
    [ 0.025489410607496137, -0.9991697647613929,  -0.03178161628277475],
    [-0.06658491163849424,   0.030024442363442892, -0.9973289238776033],
    [ 0.9974551315668171,    0.027537502563365575, -0.0657643251588295],
], dtype=np.float64)
CAM_T = -CAM_R @ CAM_POS

# Robot base orientation relative to world table frame (small measured clamp/base tilt)
R_RW = np.array([
    [ 0.9999936430510972,  9.220149461889027e-05, -0.0035644573610955884],
    [ 0.0,                 0.9996656192967961,     0.025858259723985907],
    [ 0.0035656496455314397, -0.02585809534435013, 0.9996592644735344],
], dtype=np.float64)

# Scene geometry (meters)
Z_TABLE = 0.00412539
L_RED = 0.02939309
L_BLK = 0.01966099

# Physical & gripper parameters (fitted on dev/1..3 in the smooth non-chaotic regime)
PHYS = dict(
    dt=0.0005,                # 2000 Hz physics timestep
    tau_cam=0.03808709,       # ~1.14 frame USB camera capture latency (s)
    mu_table=0.10887898,      # red cube <-> laminated table kinetic friction
    spin_fric=0.00688279,     # torsional friction on table
    table_tc=0.00679678,      # contact time constant (s, well-resolved: ~13.6*dt)
    table_dr=0.43025162,      # contact damping ratio (PLA-on-laminate restitution)
    mu_jaw=2.24224264,        # serrated/lined jaw pad <-> cube friction
    kp_grip=24.33944330,      # gripper servo proportional stiffness (N*m/rad)
    kv_grip=0.13459018,       # gripper servo damping (N*m*s/rad)
    z_fixed_inner=-0.01769123,# fixed jaw inner gripping face z in Fixed_Jaw frame (m)
    gap_par=0.02857465,       # unloaded jaw gap when pads are parallel at grip=16.1 (m)
    jaw_y_bot=-0.11649277,    # bottom y of gripping pad in Fixed_Jaw frame (m)
    jaw_y_top=-0.0450,        # top y of gripping pad in Fixed_Jaw frame (m)
    sg_deg=1.45880555,        # moving jaw angle scale (deg per gripper unit)
    impratio=1.0,             # MuJoCo elliptic cone impratio
    mass_red=0.015,           # red cube mass (kg)
    mass_blk=0.150,           # heavy black obstacle cube mass (kg)
)

# Unit cube vertices & triangle indices (CCW outward)
CUBE_VERTS = np.array(
    [[sx, sy, sz] for sx in (-0.5, 0.5) for sy in (-0.5, 0.5) for sz in (-0.5, 0.5)],
    dtype=np.float64,
)
BOX_TRIS = np.array([
    [0, 2, 3], [0, 3, 1],
    [4, 5, 7], [4, 7, 6],
    [0, 1, 5], [0, 5, 4],
    [2, 6, 7], [2, 7, 3],
    [0, 4, 6], [0, 6, 2],
    [1, 3, 7], [1, 7, 5],
], dtype=np.int32)


# ---------------------------------------------------------------------------
# Camera projection, start-state fitting, and black-cube detection
# ---------------------------------------------------------------------------
def proj_points(X):
    Xc = X @ CAM_R.T + CAM_T[None, :]
    return np.stack([CAM_F * Xc[:, 0] / Xc[:, 2] + CAM_CX,
                     CAM_F * Xc[:, 1] / Xc[:, 2] + CAM_CY], axis=1)


def fit_cube_on_table(mask, L, z_table=Z_TABLE):
    """Fit (x, y, yaw) of a cube of side L resting flat on z=z_table to a binary silhouette."""
    ys, xs = np.where(mask)
    if len(ys) < 20:
        return None
    u0, v0 = float(xs.mean()), float(ys.mean())
    ray_w = CAM_R.T @ np.array([(u0 - CAM_CX) / CAM_F, (v0 - CAM_CY) / CAM_F, 1.0])
    s = (z_table + 0.5 * L - CAM_POS[2]) / ray_w[2]
    p_init = CAM_POS + s * ray_w

    x_min = max(0, int(xs.min()) - 18)
    x_max = min(IMG_W, int(xs.max()) + 19)
    y_min = max(0, int(ys.min()) - 18)
    y_max = min(IMG_H, int(ys.max()) + 19)
    m_crop = mask[y_min:y_max, x_min:x_max]
    ch, cw = m_crop.shape

    def iou_cost(q):
        xc, yc, yaw = q
        cyw, syw = np.cos(yaw), np.sin(yaw)
        Rz = np.array([[cyw, -syw, 0.0], [syw, cyw, 0.0], [0.0, 0.0, 1.0]])
        V = (CUBE_VERTS * L) @ Rz.T + np.array([xc, yc, z_table + 0.5 * L])
        uv = proj_points(V)
        hull = cv2.convexHull(uv.astype(np.float32))
        hull[:, 0, 0] -= x_min
        hull[:, 0, 1] -= y_min
        pm = np.zeros((ch, cw), dtype=np.uint8)
        cv2.fillConvexPoly(pm, np.round(hull).astype(np.int32), 1)
        pm = pm.astype(bool)
        inter = int((pm & m_crop).sum())
        union = int((pm | m_crop).sum())
        return 1.0 - inter / max(1, union)

    best_val, best_q = 1e9, None
    for yaw0 in np.linspace(0.0, np.pi / 2.0, 6, endpoint=False):
        q0 = np.array([p_init[0], p_init[1], yaw0], dtype=np.float64)
        simp = np.vstack([
            q0,
            q0 + np.array([0.005, 0.0, 0.0]),
            q0 + np.array([0.0, 0.005, 0.0]),
            q0 + np.array([0.0, 0.0, 0.12]),
        ])
        res = minimize(
            iou_cost,
            q0,
            method="Nelder-Mead",
            options={"initial_simplex": simp, "maxiter": 140, "xatol": 1e-4, "fatol": 1e-4},
        )
        if res.fun < best_val:
            best_val = res.fun
            best_q = res.x
    return float(best_q[0]), float(best_q[1]), float(best_q[2]), float(1.0 - best_val)


def robot_arm_mask_at_frame0(joints0_deg, grip0):
    """Project approximate bounding silhouette of the SO-100 arm at frame 0 to mask it out."""
    q = np.radians(joints0_deg)
    def rx(a): c, s = np.cos(a), np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
    def ry(a): c, s = np.cos(a), np.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]])
    def rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1]])
    R0 = rz(-q[0]); R1 = R0 @ rx(-q[1]); R2 = R1 @ rx(q[2]); R3 = R2 @ rx(q[3]); R4 = R3 @ ry(-q[4])
    p0 = np.array([0.0, -0.0452, 0.0165])
    p1 = p0 + R0 @ np.array([0.0, -0.0306, 0.1025])
    p2 = p1 + R1 @ np.array([0.0, -0.11257, -0.028])
    p3 = p2 + R2 @ np.array([0.0, -0.1349, 0.0052])
    p4 = p3 + R3 @ np.array([0.0, -0.0601, 0.0])
    p5_f = p4 + R4 @ np.array([0.0, -0.115, -0.020])
    ga = np.radians(PHYS["sg_deg"] * grip0)
    piv = np.array([0.0, -0.0244, 0.0202])
    p5_m = p4 + R4 @ (piv + rx(-ga) @ np.array([0.0, -0.088, -0.028]))
    pts = np.vstack([p0, p1, p2, p3, p4, p5_f, p5_m]) @ R_RW.T
    uv = proj_points(pts)
    m = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (4, 6)]:
        cv2.line(m, tuple(np.round(uv[a]).astype(int)), tuple(np.round(uv[b]).astype(int)), 255, 50)
    return m > 0


def detect_black_cube(first_bgr, red_mask, joints0_deg, grip0):
    """Detect and fit the optional black cube anywhere on the table in first.png."""
    hsv = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2HSV)

    # Allow cube top to protrude slightly above the table back edge (y_edge = 316 - 0.031*x),
    # while requiring the cube's bottom to rest on the table surface.
    yy, xx = np.mgrid[0:IMG_H, 0:IMG_W]
    table_band = yy > (265.0 - 0.031 * xx)

    # Mask out red cube and robot arm at frame 0
    red_dil = cv2.dilate(red_mask.astype(np.uint8) * 255, np.ones((15, 15), np.uint8)) > 0
    arm_m = robot_arm_mask_at_frame0(joints0_deg, grip0)
    valid = table_band & (~red_dil) & (~arm_m)

    # Solid dark core of black cube (morphological open removes table dots/rings)
    core = ((hsv[:, :, 2] < 55) & (hsv[:, :, 1] < 150) & valid).astype(np.uint8)
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))

    num, labels, stats, _ = cv2.connectedComponentsWithStats(core)
    best_k, best_area = -1, 0
    for k in range(1, num):
        area = stats[k, cv2.CC_STAT_AREA]
        xk = stats[k, cv2.CC_STAT_LEFT]
        yk = stats[k, cv2.CC_STAT_TOP]
        w, h = stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT]
        y_edge = 316.0 - 0.031 * (xk + 0.5 * w)
        if area >= 350 and 14 <= w <= 115 and 14 <= h <= 95 and (yk + h) > y_edge:
            if area > best_area:
                best_area = area
                best_k = k
    if best_k < 0:
        return None

    # Expand to connected slightly brighter lit top face (V < 96) within local ROI
    x0 = stats[best_k, cv2.CC_STAT_LEFT]
    y0 = stats[best_k, cv2.CC_STAT_TOP]
    w = stats[best_k, cv2.CC_STAT_WIDTH]
    h = stats[best_k, cv2.CC_STAT_HEIGHT]
    roi = np.zeros((IMG_H, IMG_W), dtype=bool)
    roi[max(0, y0 - 20):min(IMG_H, y0 + h + 8), max(0, x0 - 8):min(IMG_W, x0 + w + 8)] = True
    full_dark = ((hsv[:, :, 2] < 96) & (hsv[:, :, 1] < 145) & roi & valid).astype(np.uint8)
    num2, labels2, _, _ = cv2.connectedComponentsWithStats(full_dark)
    core_m = (labels == best_k)
    best_k2, best_ov = -1, 0
    for k2 in range(1, num2):
        ov = int(((labels2 == k2) & core_m).sum())
        if ov > best_ov:
            best_ov = ov
            best_k2 = k2
    if best_k2 < 0:
        return None

    blk_mask = (labels2 == best_k2)
    fit = fit_cube_on_table(blk_mask, L_BLK, Z_TABLE)
    if fit is None or fit[3] < 0.65:
        return None
    return fit[:3]


# ---------------------------------------------------------------------------
# Fast exact 1/z z-buffered mask rasterizer (for non-render mode, <0.2ms/frame)
# ---------------------------------------------------------------------------
def rasterize_box_zbuf(zbuf, idbuf, obj_id, center, rot_mat, half_sizes, x0, y0, w, h):
    V_w = (CUBE_VERTS * (2.0 * half_sizes)[None, :]) @ rot_mat.T + center[None, :]
    V_c = V_w @ CAM_R.T + CAM_T[None, :]
    if np.any(V_c[:, 2] <= 0.02):
        return
    u = CAM_F * V_c[:, 0] / V_c[:, 2] + CAM_CX - x0
    v = CAM_F * V_c[:, 1] / V_c[:, 2] + CAM_CY - y0
    invz = 1.0 / V_c[:, 2]
    if u.max() < 0 or u.min() >= w or v.max() < 0 or v.min() >= h:
        return

    for t0, t1, t2 in BOX_TRIS:
        xA, yA, zA = u[t0], v[t0], invz[t0]
        xB, yB, zB = u[t1], v[t1], invz[t1]
        xC, yC, zC = u[t2], v[t2], invz[t2]
        area = (xB - xA) * (yC - yA) - (yB - yA) * (xC - xA)
        if abs(area) < 1e-4:
            continue
        if area < 0:
            xB, yB, zB, xC, yC, zC = xC, yC, zC, xB, yB, zB
            area = -area
        ix0 = max(0, int(np.floor(min(xA, xB, xC))))
        ix1 = min(w - 1, int(np.ceil(max(xA, xB, xC))))
        iy0 = max(0, int(np.floor(min(yA, yB, yC))))
        iy1 = min(h - 1, int(np.ceil(max(yA, yB, yC))))
        if ix0 > ix1 or iy0 > iy1:
            continue
        xs = np.arange(ix0, ix1 + 1, dtype=np.float64)[None, :] + 0.5
        ys = np.arange(iy0, iy1 + 1, dtype=np.float64)[:, None] + 0.5
        w0 = (xB - xA) * (ys - yA) - (yB - yA) * (xs - xA)
        w1 = (xC - xB) * (ys - yB) - (yC - yB) * (xs - xB)
        w2 = (xA - xC) * (ys - yC) - (yA - yC) * (xs - xC)
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not inside.any():
            continue
        iz = (w1 * zA + w2 * zB + w0 * zC) / area
        sub_z = zbuf[iy0:iy1 + 1, ix0:ix1 + 1]
        sub_id = idbuf[iy0:iy1 + 1, ix0:ix1 + 1]
        closer = inside & (iz > sub_z)
        sub_z[closer] = iz[closer]
        sub_id[closer] = obj_id


def render_red_mask_fast(model, data, red_gid, occ_gids):
    pos_r = data.geom_xpos[red_gid]
    mat_r = data.geom_xmat[red_gid].reshape(3, 3)
    sz_r = model.geom_size[red_gid]
    V_w = (CUBE_VERTS * (2.0 * sz_r)[None, :]) @ mat_r.T + pos_r[None, :]
    V_c = V_w @ CAM_R.T + CAM_T[None, :]
    if np.any(V_c[:, 2] <= 0.02):
        return np.zeros((IMG_H, IMG_W), dtype=bool)
    uv = np.stack([CAM_F * V_c[:, 0] / V_c[:, 2] + CAM_CX,
                   CAM_F * V_c[:, 1] / V_c[:, 2] + CAM_CY], axis=1)
    x0 = max(0, int(np.floor(uv[:, 0].min())) - 2)
    x1 = min(IMG_W, int(np.ceil(uv[:, 0].max())) + 3)
    y0 = max(0, int(np.floor(uv[:, 1].min())) - 2)
    y1 = min(IMG_H, int(np.ceil(uv[:, 1].max())) + 3)
    if x0 >= x1 or y0 >= y1:
        return np.zeros((IMG_H, IMG_W), dtype=bool)
    w, h = x1 - x0, y1 - y0
    zbuf = np.zeros((h, w), dtype=np.float64)
    idbuf = np.zeros((h, w), dtype=np.int32)
    rasterize_box_zbuf(zbuf, idbuf, 1, pos_r, mat_r, sz_r, x0, y0, w, h)
    for gid in occ_gids:
        rasterize_box_zbuf(
            zbuf, idbuf, 2,
            data.geom_xpos[gid], data.geom_xmat[gid].reshape(3, 3), model.geom_size[gid],
            x0, y0, w, h,
        )
    mask = np.zeros((IMG_H, IMG_W), dtype=bool)
    mask[y0:y1, x0:x1] = (idbuf == 1)
    return mask


# ---------------------------------------------------------------------------
# MuJoCo scene builder (faithful SO-100 visuals + pure physics contact model)
# ---------------------------------------------------------------------------
def make_camera_quat_lookat(pos, target, up=np.array([0.0, 0.0, 1.0])):
    """Return MuJoCo camera quat 'w x y z' looking from pos to target."""
    fwd = np.asarray(target, dtype=np.float64) - np.asarray(pos, dtype=np.float64)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, fwd)
    # MuJoCo camera looks along -Z, with +X right, +Y up
    R_cam = np.column_stack([right, cam_up, -fwd])
    q = Rotation.from_matrix(R_cam).as_quat()  # x,y,z,w
    return f"{q[3]:.8f} {q[0]:.8f} {q[1]:.8f} {q[2]:.8f}"


def build_table_texture(tex_size=1024):
    """Procedural tan laminated table texture with subtle 5x9 geometric reference rings."""
    # Table top spans x in [-0.6, +0.4], y in [-0.8, +0.2] (1.0m x 1.0m centered at [-0.1, -0.3])
    img = np.full((tex_size, tex_size, 3), (158, 143, 123), dtype=np.uint8)  # warm beige tan
    rng = np.random.default_rng(0)
    noise = rng.integers(-2, 3, size=(tex_size, tex_size, 1), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Subtle 5x9 grid of small reference rings: x in [-0.075..+0.015], y in [-0.45..-0.21]
    cx_t, cy_t = -0.10, -0.30
    half_s = 0.50
    for r in range(5):
        xw = 0.010 - r * 0.021
        for c in range(9):
            yw = -0.210 - c * 0.030
            u = int(round((xw - (cx_t - half_s)) / (2.0 * half_s) * tex_size))
            v = int(round((1.0 - (yw - (cy_t - half_s)) / (2.0 * half_s)) * tex_size))
            if 10 <= u < tex_size - 10 and 10 <= v < tex_size - 10:
                cv2.circle(img, (u, v), 3, (108, 98, 86), 1, lineType=cv2.LINE_AA)
    return img


def build_mjcf(red_pose, blk_pose, p=PHYS, include_render_assets=False):
    # Main camera orientation: OpenCV (X right, Y down, Z fwd) -> MuJoCo (X right, Y up, Z back)
    R_mj = CAM_R.T @ np.diag([1.0, -1.0, -1.0])
    qc = Rotation.from_matrix(R_mj).as_quat()
    q_cam_mj = f"{qc[3]:.8f} {qc[0]:.8f} {qc[1]:.8f} {qc[2]:.8f}"
    fovy_deg = np.degrees(2.0 * np.arctan((IMG_H / 2.0) / CAM_F))

    # Novel camera: elevated 3/4 view from front-right-above showing whole robot arm + table + cubes
    novel_pos = np.array([-0.46, -0.78, 0.43])
    novel_tgt = np.array([-0.02, -0.31, 0.07])
    q_novel_mj = make_camera_quat_lookat(novel_pos, novel_tgt)

    qrw = Rotation.from_matrix(R_RW).as_quat()
    q_rw_mj = f"{qrw[3]:.8f} {qrw[0]:.8f} {qrw[1]:.8f} {qrw[2]:.8f}"

    mu_tbl = p["mu_table"]
    mu_jaw = p["mu_jaw"]
    e_solref = f"{p['table_tc']:.5f} {p['table_dr']:.4f}"
    e_solimp = "0.95 0.99 0.001"
    jaw_solref = "0.004 1.0"
    jaw_solimp = "0.9 0.95 0.002"
    kp_grip = p["kp_grip"]
    kv_grip = p["kv_grip"]
    zf = p["z_fixed_inner"]
    gap_par = p["gap_par"]
    th = np.radians(p["sg_deg"] * 16.1)
    y_bot = p["jaw_y_bot"]
    y_top = p["jaw_y_top"]

    pad_len = y_top - y_bot
    pad_ymid = 0.5 * (y_top + y_bot)
    pad_thick = 0.004
    fpad_z = zf - 0.5 * pad_thick

    piv = np.array([0.0, -0.0244, 0.0202])
    mpad_pos_R4 = np.array([0.0, pad_ymid, zf + gap_par + 0.5 * pad_thick])
    Rx_p = np.array([[1.0, 0.0, 0.0],
                     [0.0, np.cos(th), -np.sin(th)],
                     [0.0, np.sin(th),  np.cos(th)]])
    mpad_pos_loc = Rx_p @ (mpad_pos_R4 - piv)
    mpad_quat = Rotation.from_matrix(Rx_p).as_quat()
    mpad_q_mj = f"{mpad_quat[3]:.8f} {mpad_quat[0]:.8f} {mpad_quat[1]:.8f} {mpad_quat[2]:.8f}"

    # Visual outer bevel on moving jaw (purely visual, density=0, contype=0)
    mvis_pos_R4 = np.array([0.0, pad_ymid + 0.004, zf + gap_par + 0.0065])
    mvis_pos_loc = Rx_p @ (mvis_pos_R4 - piv)
    # Tapered red outer spine on moving jaw
    mspine_top_loc = Rx_p @ (np.array([0.0, -0.036, zf + gap_par + 0.011]) - piv)
    mspine_bot_loc = Rx_p @ (np.array([0.0, y_bot + 0.003, zf + gap_par + 0.003]) - piv)

    # Fixed jaw outer red dorsal reinforcement rib (purely visual, matches real SO-100!)
    fspine_top = np.array([0.0, -0.044, zf - 0.016])
    fspine_bot = np.array([0.0, y_bot + 0.004, zf - 0.003])

    rx_c, ry_c, ryaw = red_pose
    rz_c = Z_TABLE + 0.5 * L_RED
    rq = Rotation.from_euler("z", ryaw).as_quat()
    rq_mj = f"{rq[3]:.8f} {rq[0]:.8f} {rq[1]:.8f} {rq[2]:.8f}"

    mat_red_cube = 'material="red_cube_mat"' if include_render_assets else 'rgba="0.82 0.07 0.05 1"'
    mat_blk_cube = 'material="blk_cube_mat"' if include_render_assets else 'rgba="0.08 0.08 0.09 1"'

    blk_xml = ""
    if blk_pose is not None:
        bx, by, byaw = blk_pose
        bz = Z_TABLE + 0.5 * L_BLK
        bq = Rotation.from_euler("z", byaw).as_quat()
        bq_mj = f"{bq[3]:.8f} {bq[0]:.8f} {bq[1]:.8f} {bq[2]:.8f}"
        hb = 0.5 * L_BLK
        blk_xml = f"""
    <body name="black_cube" pos="{bx:.6f} {by:.6f} {bz:.6f}" quat="{bq_mj}">
      <freejoint name="black_cube_free"/>
      <geom name="black_cube_geom" type="box" size="{hb:.6f} {hb:.6f} {hb:.6f}" mass="{p['mass_blk']:.5f}"
            {mat_blk_cube}
            friction="{mu_tbl * 3.0:.4f} 0.005 0.001" contype="5" conaffinity="7"
            solref="{e_solref}" solimp="{e_solimp}"/>
    </body>"""

    assets_xml = ""
    table_mat_attr = 'rgba="0.69 0.63 0.54 1"'
    wall_xml = ""
    if include_render_assets:
        assets_xml = """
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.68 0.71 0.74" rgb2="0.54 0.57 0.60" width="256" height="256"/>
    <texture name="table_tex" type="2d" builtin="flat" width="1024" height="1024" rgb1="0.62 0.56 0.48"/>
    <material name="table_mat" texture="table_tex" texuniform="false" specular="0.06" shininess="0.10" reflectance="0.01"/>
    <material name="wall_mat" rgba="0.62 0.65 0.68 1" specular="0.02" shininess="0.05"/>
    <material name="red_pla" rgba="0.76 0.08 0.07 1" specular="0.22" shininess="0.35"/>
    <material name="blue_pla" rgba="0.09 0.22 0.66 1" specular="0.22" shininess="0.35"/>
    <material name="servo_blk" rgba="0.08 0.08 0.09 1" specular="0.15" shininess="0.25"/>
    <material name="silver_pin" rgba="0.78 0.78 0.80 1" specular="0.6" shininess="0.7"/>
    <material name="red_cube_mat" rgba="0.80 0.07 0.05 1" specular="0.20" shininess="0.30"/>
    <material name="blk_cube_mat" rgba="0.07 0.07 0.08 1" specular="0.18" shininess="0.25"/>
  </asset>"""
        table_mat_attr = 'material="table_mat"'
        # Visual-only table surface box with texture + back/side walls matching room & table edge
        wall_xml = f"""
    <geom name="table_vis_top" type="box" pos="-0.10 -0.30 {Z_TABLE - 0.0102:.6f}" size="0.50 0.50 0.010"
          material="table_mat" contype="0" conaffinity="0"/>
    <geom name="back_wall" type="box" pos="0.165 -0.35 0.40" size="0.01 1.6 0.65"
          material="wall_mat" contype="0" conaffinity="0"/>
    <geom name="left_wall" type="box" pos="-0.45 0.22 0.40" size="0.65 0.01 0.65"
          material="wall_mat" contype="0" conaffinity="0"/>
    <geom name="table_skirt_r" type="box" pos="0.165 -0.35 {Z_TABLE - 0.12:.6f}" size="0.015 1.6 0.12"
          rgba="0.48 0.43 0.37 1" contype="0" conaffinity="0"/>"""

    # Use material names if render assets present, else raw rgba
    mat_red = 'material="red_pla"' if include_render_assets else 'rgba="0.78 0.08 0.07 1"'
    mat_blue = 'material="blue_pla"' if include_render_assets else 'rgba="0.09 0.22 0.68 1"'
    mat_blk = 'material="servo_blk"' if include_render_assets else 'rgba="0.09 0.09 0.10 1"'
    mat_sil = 'material="silver_pin"' if include_render_assets else 'rgba="0.8 0.8 0.8 1"'

    # Table plane visual alpha: transparent when textured visual box is on top so texture shows cleanly
    tbl_plane_rgba = 'rgba="0.69 0.63 0.54 0"' if include_render_assets else 'rgba="0.69 0.63 0.54 1"'

    hr = 0.5 * L_RED
    xml = f"""<mujoco model="so100_throw">
  <option timestep="{p['dt']:.6f}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="{p['impratio']:.2f}" iterations="80"/>
  <visual>
    <global offwidth="{IMG_W}" offheight="{IMG_H}"/>
    <headlight ambient="0.44 0.44 0.45" diffuse="0.46 0.46 0.46" specular="0.12 0.12 0.12"/>
    <quality shadowsize="2048"/>
  </visual>
  {assets_xml}
  <worldbody>
    <light pos="-0.15 -0.30 1.25" dir="0.12 0.04 -1.0" diffuse="0.44 0.44 0.43" specular="0.14 0.14 0.14" castshadow="true"/>
    <light pos="-0.55 -0.10 0.55" dir="0.65 -0.25 -0.60" diffuse="0.20 0.20 0.21" specular="0.04 0.04 0.04" castshadow="false"/>
    <camera name="main_cam" pos="{CAM_POS[0]:.6f} {CAM_POS[1]:.6f} {CAM_POS[2]:.6f}" quat="{q_cam_mj}" fovy="{fovy_deg:.6f}"/>
    <camera name="novel_cam" pos="{novel_pos[0]:.6f} {novel_pos[1]:.6f} {novel_pos[2]:.6f}" quat="{q_novel_mj}" fovy="44"/>

    <geom name="table" type="plane" pos="0 0 {Z_TABLE:.6f}" size="1.5 1.5 0.05"
          {tbl_plane_rgba} friction="{mu_tbl:.4f} {p['spin_fric']:.5f} 0.001" contype="1" conaffinity="1"
          solref="{e_solref}" solimp="{e_solimp}" priority="1"/>
    {wall_xml}

    <body name="robot_base" pos="0 0 0" quat="{q_rw_mj}">
      <geom name="base_cyl" type="cylinder" pos="0 -0.045 0.018" size="0.042 0.018" {mat_blue} density="0" contype="0" conaffinity="0"/>
      <geom name="base_srv" type="box" pos="0 -0.045 0.036" size="0.022 0.024 0.018" {mat_blk} density="0" contype="0" conaffinity="0"/>

      <body name="shoulder" pos="0 -0.0452 0.0165">
        <joint name="j0" type="hinge" axis="0 0 -1" armature="0.005"/>
        <inertial pos="0 -0.015 0.05" mass="0.2" diaginertia="1e-4 1e-4 1e-4"/>
        <geom name="sh_red" type="box" pos="0 -0.018 0.062" size="0.021 0.024 0.040" {mat_red} density="0" contype="0" conaffinity="0"/>
        <geom name="sh_srv" type="box" pos="0 -0.030 0.095" size="0.015 0.018 0.022" {mat_blk} density="0" contype="0" conaffinity="0"/>

        <body name="upper_arm" pos="0 -0.0306 0.1025">
          <joint name="j1" type="hinge" axis="-1 0 0" armature="0.005"/>
          <inertial pos="0 -0.056 -0.014" mass="0.2" diaginertia="1e-4 1e-4 1e-4"/>
          <geom name="ua_red" type="box" pos="0 -0.056 -0.014" size="0.014 0.058 0.013" {mat_red} density="0" contype="0" conaffinity="0"/>
          <geom name="ua_blue" type="box" pos="0 -0.056 -0.002" size="0.015 0.055 0.005" {mat_blue} density="0" contype="0" conaffinity="0"/>
          <geom name="el_hub" type="cylinder" pos="0 -0.11257 -0.028" quat="0.7071068 0 0.7071068 0" size="0.017 0.016" {mat_red} density="0" contype="0" conaffinity="0"/>

          <body name="lower_arm" pos="0 -0.11257 -0.028">
            <joint name="j2" type="hinge" axis="1 0 0" armature="0.005"/>
            <inertial pos="0 -0.067 0.002" mass="0.15" diaginertia="1e-4 1e-4 1e-4"/>
            <geom name="la_red" type="box" pos="0 -0.067 0.001" size="0.013 0.064 0.011" {mat_red} density="0" contype="0" conaffinity="0"/>
            <geom name="la_blue_top" type="box" pos="0 -0.067 0.011" size="0.014 0.062 0.004" {mat_blue} density="0" contype="0" conaffinity="0"/>
            <geom name="la_collar" type="box" pos="0 -0.095 0.003" size="0.016 0.008 0.016" {mat_blue} density="0" contype="0" conaffinity="0"/>
            <geom name="la_end" type="box" pos="0 -0.115 0.004" size="0.016 0.014 0.016" {mat_red} density="0" contype="0" conaffinity="0"/>

            <body name="wrist_pitch" pos="0 -0.1349 0.0052">
              <joint name="j3" type="hinge" axis="1 0 0" armature="0.005"/>
              <inertial pos="0 -0.03 0" mass="0.1" diaginertia="5e-5 5e-5 5e-5"/>
              <geom name="wp_hub" type="cylinder" pos="0 0 0" quat="0.7071068 0 0.7071068 0" size="0.017 0.015" {mat_red} density="0" contype="0" conaffinity="0"/>
              <geom name="wp_hub_b" type="box" pos="0 -0.004 0.014" size="0.014 0.015 0.008" {mat_blk} density="0" contype="0" conaffinity="0"/>
              <geom name="wp_shell_r" type="box" pos="0 -0.037 -0.001" size="0.013 0.023 0.017" {mat_red} density="0" contype="0" conaffinity="0"/>
              <geom name="wp_vis" type="box" pos="-0.003 -0.038 -0.001" size="0.012 0.019 0.013" {mat_blk} density="0" contype="0" conaffinity="0"/>
              <geom name="wp_shell_b" type="box" pos="0 -0.035 0.016" size="0.012 0.020 0.006" {mat_blue} density="0" contype="0" conaffinity="0"/>

              <body name="fixed_jaw" pos="0 -0.0601 0">
                <joint name="j4" type="hinge" axis="0 -1 0" armature="0.005"/>
                <inertial pos="0 -0.05 -0.01" mass="0.08" diaginertia="3e-5 3e-5 3e-5"/>
                <geom name="fj_base" type="box" pos="0 -0.022 0.001" size="0.014 0.019 0.020" {mat_blue} density="0" contype="0" conaffinity="0"/>
                <geom name="fj_srv" type="box" pos="0 -0.025 0.015" size="0.012 0.016 0.012" {mat_blk} density="0" contype="0" conaffinity="0"/>
                <geom name="fj_outer_red" type="capsule" fromto="{fspine_top[0]:.5f} {fspine_top[1]:.5f} {fspine_top[2]:.5f} {fspine_bot[0]:.5f} {fspine_bot[1]:.5f} {fspine_bot[2]:.5f}"
                      size="0.0075" {mat_red} density="0" contype="0" conaffinity="0"/>
                <geom name="fj_block_red" type="box" pos="0 -0.028 {zf - 0.015:.5f}" size="0.011 0.022 0.008" {mat_red} density="0" contype="0" conaffinity="0"/>
                <geom name="fixed_jaw_pad" type="box" pos="0 {pad_ymid:.6f} {fpad_z:.6f}" size="0.011 {0.5 * pad_len:.6f} {0.5 * pad_thick:.6f}"
                      {mat_blue} friction="{mu_jaw:.4f} 0.02 0.005" condim="4" contype="2" conaffinity="4"
                      solref="{jaw_solref}" solimp="{jaw_solimp}" priority="2"/>

                <body name="moving_jaw" pos="{piv[0]:.6f} {piv[1]:.6f} {piv[2]:.6f}">
                  <joint name="j_grip" type="hinge" axis="-1 0 0" armature="0.0002"/>
                  <inertial pos="{mpad_pos_loc[0]:.6f} {mpad_pos_loc[1]:.6f} {mpad_pos_loc[2]:.6f}" mass="0.02" diaginertia="5e-6 5e-6 5e-6"/>
                  <geom name="mj_horn" type="cylinder" pos="0 0 0" quat="0.7071068 0 0.7071068 0" size="0.013 0.014" {mat_blk} density="0" contype="0" conaffinity="0"/>
                  <geom name="mj_cap" type="cylinder" pos="-0.004 0 0" quat="0.7071068 0 0.7071068 0" size="0.011 0.012" {mat_red} density="0" contype="0" conaffinity="0"/>
                  <geom name="mj_s1" type="sphere" pos="-0.016 0.005 0.005" size="0.0018" {mat_sil} density="0" contype="0" conaffinity="0"/>
                  <geom name="mj_s2" type="sphere" pos="-0.016 -0.005 0.005" size="0.0018" {mat_sil} density="0" contype="0" conaffinity="0"/>
                  <geom name="mj_s3" type="sphere" pos="-0.016 0.005 -0.005" size="0.0018" {mat_sil} density="0" contype="0" conaffinity="0"/>
                  <geom name="mj_s4" type="sphere" pos="-0.016 -0.005 -0.005" size="0.0018" {mat_sil} density="0" contype="0" conaffinity="0"/>
                  <geom name="mj_spine" type="capsule" fromto="{mspine_top_loc[0]:.5f} {mspine_top_loc[1]:.5f} {mspine_top_loc[2]:.5f} {mspine_bot_loc[0]:.5f} {mspine_bot_loc[1]:.5f} {mspine_bot_loc[2]:.5f}"
                        size="0.007" {mat_red} density="0" contype="0" conaffinity="0"/>
                  <geom name="mj_outer" type="box" pos="{mvis_pos_loc[0]:.6f} {mvis_pos_loc[1]:.6f} {mvis_pos_loc[2]:.6f}" quat="{mpad_q_mj}"
                        size="0.010 {0.42 * pad_len:.6f} 0.0045" {mat_red} density="0" contype="0" conaffinity="0"/>
                  <geom name="moving_jaw_pad" type="box" pos="{mpad_pos_loc[0]:.6f} {mpad_pos_loc[1]:.6f} {mpad_pos_loc[2]:.6f}" quat="{mpad_q_mj}"
                        size="0.011 {0.5 * pad_len:.6f} {0.5 * pad_thick:.6f}"
                        {mat_red} friction="{mu_jaw:.4f} 0.02 0.005" condim="4" contype="2" conaffinity="4"
                        solref="{jaw_solref}" solimp="{jaw_solimp}" priority="2"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <body name="red_cube" pos="{rx_c:.6f} {ry_c:.6f} {rz_c:.6f}" quat="{rq_mj}">
      <freejoint name="red_cube_free"/>
      <geom name="red_cube_geom" type="box" size="{hr:.6f} {hr:.6f} {hr:.6f}" mass="{p['mass_red']:.5f}"
            {mat_red_cube}
            friction="{mu_tbl:.4f} {p['spin_fric']:.5f} 0.001" condim="4" contype="5" conaffinity="7"
            solref="{e_solref}" solimp="{e_solimp}"/>
    </body>
    {blk_xml}
  </worldbody>
  <actuator>
    <position name="a0" joint="j0" kp="2500" kv="7.0"/>
    <position name="a1" joint="j1" kp="2500" kv="7.0"/>
    <position name="a2" joint="j2" kp="2500" kv="7.0"/>
    <position name="a3" joint="j3" kp="2000" kv="6.0"/>
    <position name="a4" joint="j4" kp="1500" kv="5.0"/>
    <position name="a_grip" joint="j_grip" kp="{kp_grip:.4f}" kv="{kv_grip:.4f}"/>
  </actuator>
</mujoco>
"""
    return xml


def create_mujoco_renderer(model):
    """Create a MuJoCo Renderer with automatic GL backend selection (egl -> osmesa -> glfw)."""
    if "MUJOCO_GL" in os.environ:
        try:
            return mujoco.Renderer(model, IMG_H, IMG_W)
        except Exception:
            pass
    for backend in ("egl", "osmesa", "glfw"):
        os.environ["MUJOCO_GL"] = backend
        try:
            return mujoco.Renderer(model, IMG_H, IMG_W)
        except Exception:
            continue
    raise RuntimeError("Failed to initialize any MuJoCo OpenGL backend (egl/osmesa/glfw).")


def write_mp4(path, frames_rgb, fps=30):
    """Write list/array of RGB uint8 (H, W, 3) frames to H.264 MP4 at 30 fps."""
    import imageio_ffmpeg
    h, w = frames_rgb[0].shape[:2]
    gen = imageio_ffmpeg.write_frames(
        path,
        size=(w, h),
        fps=fps,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        quality=8,
        macro_block_size=None,
    )
    gen.send(None)
    try:
        for fr in frames_rgb:
            gen.send(np.ascontiguousarray(fr, dtype=np.uint8))
    finally:
        gen.close()


def run_simulation(in_dir, out_dir, do_render=False):
    os.makedirs(out_dir, exist_ok=True)
    first_bgr = cv2.imread(os.path.join(in_dir, "first.png"))
    mask_cube = cv2.imread(os.path.join(in_dir, "mask_cube.png"), cv2.IMREAD_GRAYSCALE) > 127
    rob = np.load(os.path.join(in_dir, "robot.npz"))
    t_arr = np.asarray(rob["t"], dtype=np.float64)
    J_deg = np.asarray(rob["joints"], dtype=np.float64)
    grip = np.asarray(rob["gripper"], dtype=np.float64)
    N = len(t_arr)

    # 1. Fit start state from first frame (red cube + optional black cube)
    red_fit = fit_cube_on_table(mask_cube, L_RED, Z_TABLE)
    if red_fit is None:
        raise RuntimeError("Failed to fit initial red cube pose from mask_cube.png")
    red_pose = red_fit[:3]
    blk_pose = detect_black_cube(first_bgr, mask_cube, J_deg[0], grip[0])

    # 2. Build MuJoCo model (identical physics with or without --render!)
    xml = build_mjcf(red_pose, blk_pose, PHYS, include_render_assets=do_render)
    model = mujoco.MjModel.from_xml_string(xml)
    if do_render:
        # Upload procedural table texture (tan desk + 5x9 reference rings)
        tex_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, "table_tex")
        if tex_id >= 0:
            th_t = int(model.tex_height[tex_id])
            tw_t = int(model.tex_width[tex_id])
            nch = int(model.tex_nchannel[tex_id])
            tex_rgb = build_table_texture(th_t)
            if tex_rgb.shape[:2] != (th_t, tw_t):
                tex_rgb = cv2.resize(tex_rgb, (tw_t, th_t))
            if nch == 4:
                tex_img = np.concatenate([tex_rgb, np.full((th_t, tw_t, 1), 255, dtype=np.uint8)], axis=2)
            else:
                tex_img = tex_rgb[:, :, :nch]
            adr = int(model.tex_adr[tex_id])
            model.tex_data[adr:adr + tex_img.size] = tex_img.ravel()

    data = mujoco.MjData(model)

    # 3. Pre-interpolate robot actuator targets (linear interp, constant camera-sync latency tau_cam)
    dt_sim = PHYS["dt"]
    tau = PHYS["tau_cam"]
    Q_arm = np.radians(J_deg)
    Q_grip = np.radians(PHYS["sg_deg"]) * grip

    t_rel = t_arr - float(t_arr[0]) if N > 0 else np.zeros(0, dtype=np.float64)
    t_max = float(t_rel[-1]) if N > 1 else 0.0
    n_tot = int(np.ceil(t_max / dt_sim)) + 5
    ts_all = np.arange(n_tot, dtype=np.float64) * dt_sim
    tq_all = np.clip(ts_all - tau, 0.0, t_max)
    ctrl_all = np.empty((n_tot, 6), dtype=np.float64)
    for k in range(5):
        ctrl_all[:, k] = np.interp(tq_all, t_rel, Q_arm[:, k])
    ctrl_all[:, 5] = np.interp(tq_all, t_rel, Q_grip)

    # Initialize robot & cubes at frame 0
    data.qpos[:5] = Q_arm[0]
    data.qpos[5] = Q_grip[0]
    data.ctrl[:] = ctrl_all[0]
    mujoco.mj_forward(model, data)

    # Setup mask rendering & optional RGB video rendering
    red_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "red_cube_geom")
    occ_names = ["fixed_jaw_pad", "moving_jaw_pad", "fj_base", "wp_vis", "wp_shell_r", "fj_block_red", "mj_outer"]
    if blk_pose is not None:
        occ_names.append("black_cube_geom")
    occ_gids = [
        gid for nm in occ_names
        if (gid := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm)) >= 0
    ]

    renderer = None
    cam_frames = []
    nov_frames = []
    if do_render:
        renderer = create_mujoco_renderer(model)

    masks = np.zeros((N, IMG_H, IMG_W), dtype=bool)

    def capture_frame(idx):
        masks[idx] = render_red_mask_fast(model, data, red_gid, occ_gids)
        if do_render:
            renderer.update_scene(data, camera="main_cam")
            cam_frames.append(renderer.render().copy())
            renderer.update_scene(data, camera="novel_cam")
            nov_frames.append(renderer.render().copy())

    capture_frame(0)
    step = 0
    for i in range(1, N):
        t_target = float(t_rel[i])
        while step * dt_sim < t_target - 1e-9:
            data.ctrl[:] = ctrl_all[min(step, n_tot - 1)]
            mujoco.mj_step(model, data)
            step += 1
        capture_frame(i)

    if renderer is not None:
        renderer.close()

    # 4. Save outputs
    np.savez_compressed(os.path.join(out_dir, "masks.npz"), cube=masks)
    if do_render:
        write_mp4(os.path.join(out_dir, "camera.mp4"), cam_frames, fps=30)
        write_mp4(os.path.join(out_dir, "novel.mp4"), nov_frames, fps=30)


def main():
    parser = argparse.ArgumentParser(description="SO-100 cube-throwing physics simulator")
    parser.add_argument("in_dir", help="Input directory with first.png, mask_cube.png, robot.npz")
    parser.add_argument("out_dir", help="Output directory for masks.npz (and camera.mp4, novel.mp4)")
    parser.add_argument("--render", action="store_true", help="Also render camera.mp4 and novel.mp4")
    args = parser.parse_args()
    run_simulation(args.in_dir, args.out_dir, do_render=args.render)


if __name__ == "__main__":
    main()
