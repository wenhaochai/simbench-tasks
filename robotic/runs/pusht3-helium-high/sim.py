#!/usr/bin/env python3
"""Push-T rigid-body simulator and MuJoCo renderer.

Usage:
    python sim.py IN OUT [--render]

Inputs in IN:
    first.png  - first camera frame (320x240)
    mask_T.png - binary mask of the T-shaped block in the first frame (0 or 255)
    robot.npz  - 't' (N,) timestamps in seconds, 'tip' (N, 2) pusher (x, y) in metres

Outputs in OUT:
    masks.npz  - 'T' bool (N, 240, 320) predicted full silhouette of the T-block
    camera.mp4 - (--render) rendered scene from the calibrated fixed camera (10 fps)
    novel.mp4  - (--render) rendered scene from an elevated side/3-4 viewpoint (10 fps)
"""

import math
import os
import sys
import cv2
import imageio_ffmpeg
import mujoco
import numpy as np
from scipy.optimize import least_squares

# ---------------------------------------------------------------------------
# Calibrated scene constants (fitted from /task/dev/1, 2, 3)
# ---------------------------------------------------------------------------
IMG_W, IMG_H = 320, 240

# Pinhole camera (world frame: table plane z = 0, +x toward camera, +y right, +z up)
CAM_F = 304.6186
CAM_CX = 160.3547
CAM_CY = 108.9329
CAM_R = np.array([
    [-0.014968,  0.999886,  0.002006],
    [ 0.733591,  0.012345, -0.679479],
    [-0.679425, -0.008698, -0.733694],
], dtype=np.float64)
_u, _, _vt = np.linalg.svd(CAM_R)
CAM_R = _u @ _vt
CAM_C = np.array([1.130690, -0.068740, 0.736490], dtype=np.float64)
CAM_T = -CAM_R @ CAM_C

# T-block 3D dimensions (metres): crossbar width W, thickness tb, stem width ws, stem length ls, height h
T_W = 0.15699
T_TB = 0.03888
T_WS = 0.03920
T_LS = 0.11757
T_H = 0.03178
T_YC = (T_W * T_TB * 0.5 * T_TB + T_WS * T_LS * (T_TB + 0.5 * T_LS)) / (T_W * T_TB + T_WS * T_LS)

# Local 2D polygon (CCW, origin at area centroid) and two convex boxes forming the T
T_POLY = np.array([
    [-T_W / 2.0, -T_YC],
    [ T_W / 2.0, -T_YC],
    [ T_W / 2.0,  T_TB - T_YC],
    [ T_WS / 2.0, T_TB - T_YC],
    [ T_WS / 2.0, T_TB + T_LS - T_YC],
    [-T_WS / 2.0, T_TB + T_LS - T_YC],
    [-T_WS / 2.0, T_TB - T_YC],
    [-T_W / 2.0,  T_TB - T_YC],
], dtype=np.float64)

T_BOXES = (
    (-T_W / 2.0,  T_W / 2.0,  -T_YC,        T_TB - T_YC),
    (-T_WS / 2.0, T_WS / 2.0,  T_TB - T_YC, T_TB + T_LS - T_YC),
)

T_QUAD_IDXS = [
    [0, 1, 2, 7], [3, 4, 5, 6],
    [8, 9, 10, 15], [11, 12, 13, 14],
    [0, 1, 9, 8], [1, 2, 10, 9], [2, 3, 11, 10], [3, 4, 12, 11],
    [4, 5, 13, 12], [5, 6, 14, 13], [6, 7, 15, 14], [7, 0, 8, 15],
]

# Pusher stick geometry & fitted planar-pushing physics parameters
Z_TIP = 0.00625          # height of stick bottom above table plane (m)
R_STICK = 0.01420        # cylinder radius measured from video & contact (m)
MU_PB = 0.370            # Coulomb friction coefficient between stick and T-block
C_LS = 0.07400           # ellipsoidal limit-surface effective friction radius tau_max / F_max (m)
CF_X = 0.00610           # center-of-friction offset in T-block local x (m)
CF_Y = 0.00500           # center-of-friction offset in T-block local y (m)

# Table & goal T outline geometry (for rendering only)
TBL_X_BACK = 0.2586
TBL_X_FRONT = 0.8421
TBL_Y_LEFT = -0.6142
TBL_Y_RIGHT = 0.4743
GOAL_POSE = (0.5320, -0.1170, math.radians(-59.97))
TBL_RGB = (0.725, 0.722, 0.733)
RED_RGB = (0.620, 0.145, 0.125)


# ---------------------------------------------------------------------------
# Camera projection & silhouette mask rendering
# ---------------------------------------------------------------------------
def project_t_uv(x: float, y: float, theta: float) -> np.ndarray:
    """Project the 16 3D corners of the T-block (8 bottom at z=0, 8 top at z=T_H)."""
    c, s = math.cos(theta), math.sin(theta)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    xy = T_POLY @ rot.T + np.array([x, y], dtype=np.float64)
    V = np.empty((16, 3), dtype=np.float64)
    V[:8, :2] = xy
    V[:8, 2] = 0.0
    V[8:, :2] = xy
    V[8:, 2] = T_H
    Xc = V @ CAM_R.T + CAM_T
    u = CAM_F * Xc[:, 0] / Xc[:, 2] + CAM_CX
    v = CAM_F * Xc[:, 1] / Xc[:, 2] + CAM_CY
    return np.column_stack([u, v])


def render_t_mask(x: float, y: float, theta: float) -> np.ndarray:
    """Rasterize the full 3D silhouette (bool 240x320) of the T-block."""
    uv = project_t_uv(x, y, theta)
    mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    for idxs in T_QUAD_IDXS:
        pts = np.round(uv[idxs] * 16.0).astype(np.int32)
        cv2.fillConvexPoly(mask, pts, 255, shift=4)
    return mask > 0


# ---------------------------------------------------------------------------
# Initial pose fitting from IN/mask_T.png
# ---------------------------------------------------------------------------
def _sd_quads(pts: np.ndarray, quads_uv: np.ndarray) -> np.ndarray:
    min_sd = np.full(len(pts), 1e9, dtype=np.float64)
    for q in quads_uv:
        qx, qy = q[:, 0], q[:, 1]
        if 0.5 * np.sum(qx * np.roll(qy, -1) - np.roll(qx, -1) * qy) < 0.0:
            q = q[::-1]
        p0 = q
        e = np.roll(q, -1, axis=0) - p0
        el2 = np.sum(e * e, axis=1) + 1e-12
        diff = pts[:, None, :] - p0[None, :, :]
        tp = np.clip(np.sum(diff * e[None, :, :], axis=2) / el2[None, :], 0.0, 1.0)
        cl = p0[None, :, :] + tp[:, :, None] * e[None, :, :]
        dist = np.sqrt(np.min(np.sum((pts[:, None, :] - cl) ** 2, axis=2), axis=1))
        cross = e[None, :, 0] * diff[:, :, 1] - e[None, :, 1] * diff[:, :, 0]
        inside = np.all(cross >= 0.0, axis=1)
        min_sd = np.minimum(min_sd, np.where(inside, -dist, dist))
    return min_sd


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter) / max(1, int(union))


def fit_initial_pose(mask_raw: np.ndarray) -> tuple[float, float, float]:
    """Fit the 3D planar pose (x, y, theta) of the T-block from the first-frame mask."""
    mask = (mask_raw > 127).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if num > 2:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = (labels == largest).astype(np.uint8)
    gt = mask > 0
    if not gt.any():
        return (0.53, -0.12, -math.pi / 3.0)

    ys, xs = np.where(gt)
    ray_c = np.array([(xs.mean() - CAM_CX) / CAM_F, (ys.mean() - CAM_CY) / CAM_F, 1.0])
    ray_w = CAM_R.T @ ray_c
    p_init = CAM_C + ((0.5 * T_H - CAM_C[2]) / ray_w[2]) * ray_w
    x0, y0 = float(p_init[0]), float(p_init[1])

    # Global 72-angle sweep to avoid local minima at any orientation
    scores = []
    for th in np.linspace(-math.pi, math.pi, 72, endpoint=False):
        scores.append((_iou(render_t_mask(x0, y0, th), gt), th))
    scores.sort(reverse=True)

    # Extract contour points for subpixel SDF refinement
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = np.vstack(cnts).reshape(-1, 2).astype(np.float64)
    ps = pts[::max(1, len(pts) // 100)]

    # Refine the top 3 distinct angle candidates and pick the highest IoU
    cands = []
    for _, th in scores:
        if all(abs(math.atan2(math.sin(th - t2), math.cos(th - t2))) > 0.35 for t2 in cands):
            cands.append(th)
        if len(cands) >= 3:
            break

    best_pose, best_iou = (x0, y0, cands[0]), -1.0
    for th in cands:
        sol = least_squares(
            lambda p: _sd_quads(ps, project_t_uv(p[0], p[1], p[2])[T_QUAD_IDXS]),
            np.array([x0, y0, th], dtype=np.float64),
            loss="soft_l1",
            f_scale=0.6,
            max_nfev=50,
        )
        px, py, pth = float(sol.x[0]), float(sol.x[1]), float(sol.x[2])
        sc = _iou(render_t_mask(px, py, pth), gt)
        if sc > best_iou:
            best_iou = sc
            best_pose = (px, py, pth)
    return best_pose


# ---------------------------------------------------------------------------
# Quasi-static planar pushing physics (exact multi-contact + Coulomb friction)
# ---------------------------------------------------------------------------
def _box_circle_contacts(lx: float, ly: float, r_s: float) -> list[tuple[float, float, float, float, float]]:
    """Return all contacts (penetration, n_out_x, n_out_y, c_x, c_y) in T local frame."""
    out = []
    for xmin, xmax, ymin, ymax in T_BOXES:
        cx_ = xmin if lx < xmin else (xmax if lx > xmax else lx)
        cy_ = ymin if ly < ymin else (ymax if ly > ymax else ly)
        dx, dy = lx - cx_, ly - cy_
        d2 = dx * dx + dy * dy
        if d2 > 0.0:
            if d2 < r_s * r_s:
                d = math.sqrt(d2)
                out.append((r_s - d, dx / d, dy / d, cx_, cy_))
        else:
            dl, dr = lx - xmin, xmax - lx
            db, dt = ly - ymin, ymax - ly
            m = min(dl, dr, db, dt)
            if m == dl:
                out.append((r_s + dl, -1.0, 0.0, xmin, ly))
            elif m == dr:
                out.append((r_s + dr,  1.0, 0.0, xmax, ly))
            elif m == db:
                out.append((r_s + db,  0.0, -1.0, lx, ymin))
            else:
                out.append((r_s + dt,  0.0,  1.0, lx, ymax))
    return out


def step_push(
    px: float, py: float, th: float,
    p0x: float, p0y: float, p1x: float, p1y: float,
    r_s: float = R_STICK, mu_pb: float = MU_PB, c_ls: float = C_LS,
    cf_x: float = CF_X, cf_y: float = CF_Y,
) -> tuple[float, float, float]:
    """Advance the T-block by moving the cylindrical pusher stick from (p0x,p0y) to (p1x,p1y).

    At each adaptive substep (~0.5 mm max pusher travel), active contacts between the
    cylinder and the two boxes forming the T are resolved via Gauss-Seidel iterations.
    The contact force F = F_n * (n_in + mu_t * t) obeys the Coulomb cone |mu_t| <= mu_pb
    against an ellipsoidal limit surface for table friction centered at (cf_x, cf_y)
    with effective friction radius c_ls = tau_max / F_max.
    """
    dist_step = math.hypot(p1x - p0x, p1y - p0y)
    if dist_step < 1e-9:
        return px, py, th
    # Adaptive substep count: at least 24 substeps for smooth contact, or ~0.5 mm/substep for fast pushes
    n_sub = max(24, int(math.ceil(dist_step / 0.0005)))
    sx = (p1x - p0x) / n_sub
    sy = (p1y - p0y) / n_sub
    c2 = c_ls * c_ls
    bound2 = (0.145 + r_s + dist_step) ** 2

    for i in range(1, n_sub + 1):
        tx = p0x + i * sx
        ty = p0y + i * sy
        if (tx - px) ** 2 + (ty - py) ** 2 > bound2:
            continue
        for it in range(4):
            cw, sw = math.cos(th), math.sin(th)
            dx, dy = tx - px, ty - py
            lx = cw * dx + sw * dy
            ly = -sw * dx + cw * dy
            contacts = _box_circle_contacts(lx, ly, r_s)
            if not contacts:
                break
            relax = 0.85 if len(contacts) > 1 else 1.0
            any_pen = False
            for pen, nlx, nly, clx, cly in contacts:
                if pen <= 1e-6:
                    continue
                any_pen = True
                nwx = cw * nlx - sw * nly
                nwy = sw * nlx + cw * nly
                pcx = px + cw * clx - sw * cly
                pcy = py + sw * clx + cw * cly
                nix, niy = -nwx, -nwy
                tvx, tvy = -niy, nix
                rx = pcx - (px + cw * cf_x - sw * cf_y)
                ry = pcy - (py + sw * cf_x + cw * cf_y)
                rn = rx * nix + ry * niy
                rt = rx * tvx + ry * tvy
                sn = sx * nix + sy * niy
                st = sx * tvx + sy * tvy

                if sn > 1e-8 and it == 0:
                    num = st * (c2 + rt * rt) + sn * rn * rt
                    den = sn * (c2 + rn * rn) + st * rn * rt
                    mu_stick = num / den if abs(den) > 1e-12 else (mu_pb if st >= 0.0 else -mu_pb)
                    if mu_stick > mu_pb:
                        mu_t = mu_pb
                    elif mu_stick < -mu_pb:
                        mu_t = -mu_pb
                    else:
                        mu_t = mu_stick
                else:
                    mu_t = mu_pb if st > 1e-8 else (-mu_pb if st < -1e-8 else 0.0)

                Fx = nix + mu_t * tvx
                Fy = niy + mu_t * tvy
                tau = rx * Fy - ry * Fx
                v_cn = 1.0 + (tau / c2) * (-rt)
                if v_cn <= 0.05:
                    Fx, Fy = nix, niy
                    tau = rx * Fy - ry * Fx
                    v_cn = 1.0 + (tau / c2) * (-rt)
                fn = (pen * relax) / v_cn
                px += fn * Fx
                py += fn * Fy
                th += fn * tau / c2
            if not any_pen:
                break
    return px, py, th


def simulate_trajectory(init_pose: tuple[float, float, float], tip: np.ndarray) -> np.ndarray:
    """Single forward rollout from the first frame to the last."""
    n = len(tip)
    poses = np.empty((n, 3), dtype=np.float64)
    px, py, th = init_pose
    poses[0] = (px, py, th)
    for i in range(n - 1):
        p0x, p0y = float(tip[i, 0]), float(tip[i, 1])
        p1x, p1y = float(tip[i + 1, 0]), float(tip[i + 1, 1])
        px, py, th = step_push(px, py, th, p0x, p0y, p1x, p1y)
        poses[i + 1] = (px, py, th)
    return poses


# ---------------------------------------------------------------------------
# Offscreen MuJoCo rendering (--render)
# ---------------------------------------------------------------------------
def _build_render_model() -> tuple[mujoco.MjModel, int, int]:
    """Build a visual MuJoCo model matching the real scene geometry and cameras."""
    bar_y = 0.5 * T_TB - T_YC
    stem_y = T_TB + 0.5 * T_LS - T_YC
    tbl_cx = 0.5 * (TBL_X_BACK + TBL_X_FRONT)
    tbl_cy = 0.5 * (TBL_Y_LEFT + TBL_Y_RIGHT)
    tbl_hx = 0.5 * (TBL_X_FRONT - TBL_X_BACK)
    tbl_hy = 0.5 * (TBL_Y_RIGHT - TBL_Y_LEFT)

    # Render exact calibrated camera with centered principal point padding, then crop to 320x240
    # Need >= max(CAM_CY, IMG_H - CAM_CY) above & below center -> pad_h = 264 -> crop [23:263]
    cam_render_h = 264
    cam_fovy = 2.0 * math.degrees(math.atan((cam_render_h / 2.0) / CAM_F))
    R_mj = CAM_R.T @ np.diag([1.0, -1.0, -1.0])
    xax = " ".join(f"{v:.6f}" for v in R_mj[:, 0])
    yax = " ".join(f"{v:.6f}" for v in R_mj[:, 1])
    cpos = " ".join(f"{v:.6f}" for v in CAM_C)

    # Novel clearly different elevated 3/4 side viewpoint looking at the workspace center
    tgt = np.array([0.53, -0.09, 0.02], dtype=np.float64)
    n_pos = np.array([0.78, -0.78, 0.52], dtype=np.float64)
    fwd = tgt - n_pos
    fwd /= np.linalg.norm(fwd)
    z_up = np.array([0.0, 0.0, 1.0])
    n_right = np.cross(fwd, z_up)
    n_right /= np.linalg.norm(n_right)
    n_up = np.cross(n_right, fwd)
    n_xax = " ".join(f"{v:.6f}" for v in n_right)
    n_yax = " ".join(f"{v:.6f}" for v in n_up)
    n_cpos = " ".join(f"{v:.6f}" for v in n_pos)

    # Goal T outline drawn on the table plane (8 thin blue strips slightly above z=0)
    gx, gy, gth = GOAL_POSE
    gc, gs = math.cos(gth), math.sin(gth)
    grot = np.array([[gc, -gs], [gs, gc]])
    gpts = T_POLY @ grot.T + np.array([gx, gy])
    goal_geoms = []
    for k in range(8):
        p0 = gpts[k]
        p1 = gpts[(k + 1) % 8]
        goal_geoms.append(
            f'<geom name="goal_{k}" type="capsule" fromto="{p0[0]:.5f} {p0[1]:.5f} 0.0005 '
            f'{p1[0]:.5f} {p1[1]:.5f} 0.0005" size="0.0016" rgba="0.30 0.45 0.65 0.75" '
            f'contype="0" conaffinity="0"/>'
        )
    goal_xml = "\n    ".join(goal_geoms)

    # Calibrated camera slightly shifted in y? No, cropped precisely to match (CAM_CX, CAM_CY)
    xml = f"""
<mujoco model="pusht_render">
  <visual>
    <global offwidth="320" offheight="{cam_render_h}"/>
    <quality shadowsize="2048" offsamples="4"/>
    <rgba haze="0.16 0.15 0.14 1"/>
    <headlight ambient="0.38 0.38 0.38" diffuse="0.22 0.22 0.22" specular="0.08 0.08 0.08"/>
  </visual>
  <asset>
    <material name="table_mat" rgba="{TBL_RGB[0]:.3f} {TBL_RGB[1]:.3f} {TBL_RGB[2]:.3f} 1" specular="0.05" shininess="0.15" reflectance="0.0"/>
    <material name="t_mat" rgba="{RED_RGB[0]:.3f} {RED_RGB[1]:.3f} {RED_RGB[2]:.3f} 1" specular="0.12" shininess="0.30"/>
    <material name="stick_mat" rgba="0.20 0.21 0.24 1" specular="0.18" shininess="0.35"/>
    <material name="flange_mat" rgba="0.08 0.08 0.09 1" specular="0.30" shininess="0.55"/>
    <material name="ur_grey" rgba="0.40 0.41 0.42 1" specular="0.35" shininess="0.55"/>
    <material name="ur_blue" rgba="0.44 0.65 0.73 1" specular="0.25" shininess="0.45"/>
    <material name="wall_mat" rgba="0.52 0.50 0.46 1" specular="0.02"/>
    <material name="floor_mat" rgba="0.15 0.14 0.13 1" specular="0.02"/>
  </asset>
  <worldbody>
    <light name="key" pos="0.45 -0.15 1.85" dir="0.08 0.05 -1" diffuse="0.36 0.35 0.34" specular="0.12 0.12 0.12" castshadow="true"/>
    <light name="fill" pos="1.25 0.55 1.25" dir="-0.5 -0.3 -0.8" diffuse="0.18 0.18 0.19" specular="0.04 0.04 0.04" castshadow="false"/>

    <camera name="main" pos="{cpos}" xyaxes="{xax} {yax}" fovy="{cam_fovy:.5f}"/>
    <camera name="novel" pos="{n_cpos}" xyaxes="{n_xax} {n_yax}" fovy="45"/>

    <!-- Background room (floor & back wall) -->
    <geom name="floor" type="plane" pos="0 0 -0.75" size="4 4 0.1" material="floor_mat" contype="0" conaffinity="0"/>
    <geom name="back_wall" type="box" pos="-0.65 0 0.25" size="0.02 3.5 1.5" material="wall_mat" contype="0" conaffinity="0"/>
    <geom name="right_wall" type="box" pos="0.8 1.8 0.25" size="2.2 0.02 1.5" material="wall_mat" rgba="0.22 0.21 0.20 1" contype="0" conaffinity="0"/>

    <!-- Table top (exact calibrated edges) and slab thickness -->
    <geom name="table_top" type="box" pos="{tbl_cx:.5f} {tbl_cy:.5f} -0.015" size="{tbl_hx:.5f} {tbl_hy:.5f} 0.015" material="table_mat" contype="0" conaffinity="0"/>
    <geom name="table_base" type="box" pos="{tbl_cx:.5f} {tbl_cy:.5f} -0.39" size="{tbl_hx*0.92:.5f} {tbl_hy*0.92:.5f} 0.36" rgba="0.18 0.18 0.19 1" contype="0" conaffinity="0"/>

    <!-- Drawn goal T outline on table -->
    {goal_xml}

    <!-- Robot base pedestal behind table -->
    <geom name="robot_pedestal" type="cylinder" pos="0.12 0.02 -0.10" size="0.062 0.35" rgba="0.28 0.28 0.27 1" contype="0" conaffinity="0"/>

    <!-- Red T-block -->
    <body name="T" mocap="true" pos="0.53 -0.12 0">
      <geom name="bar" type="box" pos="0 {bar_y:.6f} {0.5*T_H:.6f}" size="{0.5*T_W:.6f} {0.5*T_TB:.6f} {0.5*T_H:.6f}" material="t_mat" contype="0" conaffinity="0"/>
      <geom name="stem" type="box" pos="0 {stem_y:.6f} {0.5*T_H:.6f}" size="{0.5*T_WS:.6f} {0.5*T_LS:.6f} {0.5*T_H:.6f}" material="t_mat" contype="0" conaffinity="0"/>
    </body>

    <!-- Pusher stick + wrist housing -->
    <body name="pusher" mocap="true" pos="0.54 -0.04 0">
      <geom name="stick" type="cylinder" pos="0 0 {Z_TIP + 0.066:.6f}" size="{R_STICK:.6f} 0.066" material="stick_mat" contype="0" conaffinity="0"/>
      <geom name="stick_tip" type="cylinder" pos="0 0 {Z_TIP + 0.002:.6f}" size="{R_STICK*0.96:.6f} 0.002" rgba="0.15 0.16 0.18 1" contype="0" conaffinity="0"/>
      <geom name="flange" type="cylinder" pos="0 0 {Z_TIP + 0.146:.6f}" size="0.035 0.014" material="flange_mat" contype="0" conaffinity="0"/>
      <geom name="wrist_cyl" type="cylinder" pos="0 0 {Z_TIP + 0.188:.6f}" size="0.036 0.028" material="ur_grey" contype="0" conaffinity="0"/>
      <geom name="wrist_cap" type="capsule" fromto="0.002 0 {Z_TIP + 0.222:.6f} 0.032 0 {Z_TIP + 0.222:.6f}" size="0.036" material="ur_blue" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""
    model = mujoco.MjModel.from_xml_string(xml)
    return model, cam_render_h, int(round(cam_render_h / 2.0 - CAM_CY))


def _write_mp4(path: str, frames_rgb: list[np.ndarray], fps: int = 10) -> None:
    writer = imageio_ffmpeg.write_frames(
        path,
        size=(IMG_W, IMG_H),
        fps=fps,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        macro_block_size=None,
    )
    writer.send(None)
    for fr in frames_rgb:
        writer.send(np.ascontiguousarray(fr))
    writer.close()


def render_videos(out_dir: str, poses: np.ndarray, tip: np.ndarray) -> None:
    """Render OUT/camera.mp4 and OUT/novel.mp4 at 10 fps."""
    model, cam_render_h, crop_y0 = _build_render_model()
    data = mujoco.MjData(model)
    r_main = mujoco.Renderer(model, height=cam_render_h, width=IMG_W)
    r_novel = mujoco.Renderer(model, height=IMG_H, width=IMG_W)
    frames_main = []
    frames_novel = []
    for i in range(len(poses)):
        px, py, th = float(poses[i, 0]), float(poses[i, 1]), float(poses[i, 2])
        data.mocap_pos[0] = (px, py, 0.0)
        data.mocap_quat[0] = (math.cos(0.5 * th), 0.0, 0.0, math.sin(0.5 * th))
        data.mocap_pos[1] = (float(tip[i, 0]), float(tip[i, 1]), 0.0)
        data.mocap_quat[1] = (1.0, 0.0, 0.0, 0.0)
        mujoco.mj_forward(model, data)

        r_main.update_scene(data, camera="main")
        img_m = r_main.render()
        frames_main.append(img_m[crop_y0:crop_y0 + IMG_H, :, :].copy())

        r_novel.update_scene(data, camera="novel")
        frames_novel.append(r_novel.render().copy())

    r_main.close()
    r_novel.close()
    _write_mp4(os.path.join(out_dir, "camera.mp4"), frames_main, fps=10)
    _write_mp4(os.path.join(out_dir, "novel.mp4"), frames_novel, fps=10)


def main() -> None:
    args = sys.argv[1:]
    do_render = "--render" in args
    pos_args = [a for a in args if a != "--render"]
    if len(pos_args) != 2:
        raise SystemExit("Usage: python sim.py IN OUT [--render]")
    in_dir, out_dir = pos_args
    os.makedirs(out_dir, exist_ok=True)

    mask_T = cv2.imread(os.path.join(in_dir, "mask_T.png"), cv2.IMREAD_GRAYSCALE)
    if mask_T is None:
        raise FileNotFoundError(f"Could not read {os.path.join(in_dir, 'mask_T.png')}")
    robot = np.load(os.path.join(in_dir, "robot.npz"))
    tip = robot["tip"].astype(np.float64)

    init_pose = fit_initial_pose(mask_T)
    poses = simulate_trajectory(init_pose, tip)

    masks = np.stack([render_t_mask(poses[i, 0], poses[i, 1], poses[i, 2]) for i in range(len(poses))], axis=0)
    np.savez_compressed(os.path.join(out_dir, "masks.npz"), T=masks)

    if do_render:
        render_videos(out_dir, poses, tip)


if __name__ == "__main__":
    main()
