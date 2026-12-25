"""3D MuJoCo physics simulator and renderer for the robot Push-T scene.

Usage:
    python sim.py IN OUT [--render]
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import numpy as np
import cv2
import mujoco
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

cv2.setNumThreads(1)

# ---------------------------------------------------------------------------
# 1. Calibrated 3D Camera, Geometry, and Physical Parameters
#    World frame: origin (0, 0, 0) at UR5e base mounting flange on table plane;
#    +X toward front table edge (camera), +Y right, +Z vertically up (table Z=0).
# ---------------------------------------------------------------------------
IMG_W, IMG_H = 320, 240
F_CAM = 326.0813529172403
CX_CAM, CY_CAM = 160.0, 120.0
RVEC_CW = np.array([-2.4772761570674753, -2.525028767939204, 0.9160917580841637], dtype=np.float64)
R_CW, _ = cv2.Rodrigues(RVEC_CW)
C_BASE = np.array([1.1566295765005936, -0.0874111733774694, 0.7545560866478582], dtype=np.float64)

# Fine camera-to-robot table plane alignment offset (m)
CAM_SHIFT = np.array([0.00544810, -0.00435315], dtype=np.float64)
C_CAM = C_BASE - np.array([CAM_SHIFT[0], CAM_SHIFT[1], 0.0], dtype=np.float64)
TVEC_CAM = -R_CW @ C_CAM

# 3D Red T-block dimensions (m): [L_bar, W_bar, L_stem, W_stem, H_block]
T_DIMS = np.array([
    0.15271014276553957,
    0.040142078353143484,
    0.11217194185702915,
    0.038550068655791817,
    0.03297478805402910,
], dtype=np.float64)

# Drawn target T-outline & home circle on table Z=0 (for 3D visual rendering)
GOAL_POSE = np.array([
    0.5302387222574629 - 0.0068606951014985 - CAM_SHIFT[0],
    -0.11791421268140051 - 0.0050532337436750 - CAM_SHIFT[1],
    0.5223039807271429,
], dtype=np.float64)
GOAL_DIMS = np.array([0.15969724, 0.04280066, 0.11393003, 0.04389072], dtype=np.float64)
HOME_CIRCLE = np.array([
    0.3393 - 0.00686070 - CAM_SHIFT[0],
    0.2054 - 0.00505323 - CAM_SHIFT[1],
    0.0151,
], dtype=np.float64)

# Physical dynamics parameters
DT_SIM = 0.002
R_STICK = 0.01398810      # Pusher stick collision radius (m)
MU_TABLE = 0.44120342     # Table-block sliding Coulomb friction
MU_STICK = 1.24520674     # Rubber/silicone stick-to-PLA block friction
PERIM_WEIGHT = 1.09486754 # Perimeter support contact distribution scale
MU_TORSION = 0.01310266   # Pad torsional friction coefficient (m)
COM_DX = -0.00254913      # T-block COM offset along symmetry axis (m)
LOG10_KP = 2.65109679     # Log10 lateral bending stiffness of pusher rod (N/m)
BLOCK_MASS = 0.180        # T-block mass (kg)

# Standard Universal Robots UR5e DH parameters (m) for 3D visual arm rendering
UR_D1, UR_A2, UR_A3 = 0.1625, -0.4250, -0.3922
UR_D4, UR_D5, UR_D6 = 0.1333, 0.0997, 0.0996
UR_DSH, UR_DEL = 0.1380, 0.1310


# ---------------------------------------------------------------------------
# 2. Pinhole Camera Projection, Exact 3D Silhouette Rasterizer & Pose Fitter
# ---------------------------------------------------------------------------
def project_points(pts_w):
    """Project 3D world points (N, 3) into 2D image coordinates (N, 2)."""
    pts_c = (pts_w @ R_CW.T) + TVEC_CAM
    z_c = np.maximum(pts_c[:, 2], 1e-4)
    u = F_CAM * (pts_c[:, 0] / z_c) + CX_CAM
    v = F_CAM * (pts_c[:, 1] / z_c) + CY_CAM
    return np.column_stack([u, v]), pts_c[:, 2]


def pixel_to_plane(uv, z_plane=0.0):
    """Back-project 2D pixels (N, 2) onto horizontal world plane Z = z_plane."""
    dc = np.column_stack([(uv[:, 0] - CX_CAM) / F_CAM, (uv[:, 1] - CY_CAM) / F_CAM, np.ones(len(uv))])
    dw = dc @ R_CW
    s = (z_plane - C_CAM[2]) / dw[:, 2]
    return C_CAM + s[:, None] * dw


def tblock_boxes_uv(body_pos, body_mat):
    """Project the 8 vertices of each of the two 3D boxes forming the T-block."""
    l_bar, w_bar, l_stem, w_stem, h_blk = T_DIMS
    b1 = np.array([
        [-w_bar, -l_bar * 0.5, 0.0], [-w_bar, l_bar * 0.5, 0.0],
        [0.0, l_bar * 0.5, 0.0], [0.0, -l_bar * 0.5, 0.0],
        [-w_bar, -l_bar * 0.5, h_blk], [-w_bar, l_bar * 0.5, h_blk],
        [0.0, l_bar * 0.5, h_blk], [0.0, -l_bar * 0.5, h_blk],
    ])
    b2 = np.array([
        [0.0, -w_stem * 0.5, 0.0], [0.0, w_stem * 0.5, 0.0],
        [l_stem, w_stem * 0.5, 0.0], [l_stem, -w_stem * 0.5, 0.0],
        [0.0, -w_stem * 0.5, h_blk], [0.0, w_stem * 0.5, h_blk],
        [l_stem, w_stem * 0.5, h_blk], [l_stem, -w_stem * 0.5, h_blk],
    ])
    p1 = b1 @ body_mat.T + body_pos
    p2 = b2 @ body_mat.T + body_pos
    uv1, z1 = project_points(p1)
    uv2, z2 = project_points(p2)
    valid = bool(np.all(z1 > 0.05) and np.all(z2 > 0.05))
    return uv1, uv2, valid


def render_silhouette_3d(body_pos, body_mat, supersample=4):
    """Render full unoccluded 240x320 boolean silhouette of the 3D T-block."""
    out = np.zeros((IMG_H, IMG_W), dtype=bool)
    uv1, uv2, valid = tblock_boxes_uv(body_pos, body_mat)
    if not valid:
        return out
    all_uv = np.vstack([uv1, uv2])
    u0 = max(0, int(np.floor(all_uv[:, 0].min())) - 2)
    u1 = min(IMG_W, int(np.ceil(all_uv[:, 0].max())) + 3)
    v0 = max(0, int(np.floor(all_uv[:, 1].min())) - 2)
    v1 = min(IMG_H, int(np.ceil(all_uv[:, 1].max())) + 3)
    if u1 <= u0 or v1 <= v0:
        return out
    ss = supersample
    roi = np.zeros(((v1 - v0) * ss, (u1 - u0) * ss), dtype=np.uint8)
    off = np.array([u0, v0], dtype=np.float64)
    h1 = cv2.convexHull((((uv1 - off) + 0.5) * ss - 0.5).astype(np.float32)).astype(np.int32)
    h2 = cv2.convexHull((((uv2 - off) + 0.5) * ss - 0.5).astype(np.float32)).astype(np.int32)
    cv2.fillConvexPoly(roi, h1, 1)
    cv2.fillConvexPoly(roi, h2, 1)
    out[v0:v1, u0:u1] = roi.reshape(v1 - v0, ss, u1 - u0, ss).mean(axis=(1, 3)) >= 0.5
    return out


def estimate_initial_pose(mask_bool):
    """Fit initial planar pose (x0, y0, theta0) on Z=0 to first-frame mask_T.png."""
    ys, xs = np.where(mask_bool)
    if len(xs) == 0:
        return np.array([0.53, -0.11, 0.52], dtype=np.float64)

    u0 = max(0, int(xs.min()) - 18)
    v0 = max(0, int(ys.min()) - 18)
    u1 = min(IMG_W, int(xs.max()) + 19)
    v1 = min(IMG_H, int(ys.max()) + 19)
    m_roi = mask_bool[v0:v1, u0:u1].astype(np.float64)
    dt_out = cv2.distanceTransform((~mask_bool).astype(np.uint8), cv2.DIST_L2, 5)[v0:v1, u0:u1]
    dt_in = cv2.distanceTransform(mask_bool.astype(np.uint8), cv2.DIST_L2, 5)[v0:v1, u0:u1]

    l_bar, w_bar, l_stem, w_stem, h_blk = T_DIMS
    ctr_w = pixel_to_plane(np.array([[xs.mean(), ys.mean()]]), h_blk * 0.5)[0, :2]
    xc_loc = (l_stem * w_stem * (l_stem * 0.5) - w_bar * l_bar * (w_bar * 0.5)) / (
        l_bar * w_bar + l_stem * w_stem
    )
    off = np.array([u0, v0], dtype=np.float64)

    def render_roi(pose, ss=4):
        c, s = np.cos(pose[2]), np.sin(pose[2])
        mat = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        uv1, uv2, valid = tblock_boxes_uv(np.array([pose[0], pose[1], 0.0]), mat)
        roi = np.zeros(((v1 - v0) * ss, (u1 - u0) * ss), dtype=np.uint8)
        if not valid:
            return roi.reshape(v1 - v0, ss, u1 - u0, ss).mean(axis=(1, 3))
        h1 = cv2.convexHull((((uv1 - off) + 0.5) * ss - 0.5).astype(np.float32)).astype(np.int32)
        h2 = cv2.convexHull((((uv2 - off) + 0.5) * ss - 0.5).astype(np.float32)).astype(np.int32)
        cv2.fillConvexPoly(roi, h1, 1)
        cv2.fillConvexPoly(roi, h2, 1)
        return roi.reshape(v1 - v0, ss, u1 - u0, ss).mean(axis=(1, 3))

    candidates = []
    for th in np.linspace(-np.pi, np.pi, 72, endpoint=False):
        p_try = [ctr_w[0] - np.cos(th) * xc_loc, ctr_w[1] - np.sin(th) * xc_loc, th]
        loss_coarse = np.abs(render_roi(p_try, ss=1) - m_roi).sum()
        candidates.append((loss_coarse, p_try))
    candidates.sort(key=lambda item: item[0])

    def objective(pose):
        ms = render_roi(pose, ss=4)
        return np.abs(ms - m_roi).sum() + 0.12 * (ms * dt_out + (1.0 - ms) * dt_in).sum()

    best_res = None
    for _, p_init in candidates[:5]:
        simp = np.tile(np.asarray(p_init, dtype=np.float64), (4, 1))
        simp[1, 0] += 0.012
        simp[2, 1] += 0.012
        simp[3, 2] += 0.12
        res = minimize(
            objective,
            p_init,
            method="Nelder-Mead",
            options={"initial_simplex": simp, "maxiter": 220, "xatol": 2e-5, "fatol": 2e-3},
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res
    return best_res.x


# ---------------------------------------------------------------------------
# 3. 3D MuJoCo Rigid-Body Contact & Friction Physics Simulation
# ---------------------------------------------------------------------------
def build_physics_model():
    """Construct the 3D MuJoCo model with table, floor, stick, and 6-DOF T-block."""
    l_bar, w_bar, l_stem, w_stem, h_blk = T_DIMS
    kp = 10.0 ** LOG10_KP
    kv = 2.0 * np.sqrt(0.3 * kp)

    a_bar = l_bar * w_bar
    a_stem = l_stem * w_stem
    x_cm_geom = (a_stem * (l_stem * 0.5) - a_bar * (w_bar * 0.5)) / (a_bar + a_stem)
    x_cm = float(np.clip(x_cm_geom + COM_DX, -w_bar * 0.8, l_stem * 0.8))

    # Perimeter support contact pads on bottom of T-block
    raw_pts = [
        (-w_bar + 0.002, -l_bar * 0.5 + 0.002),
        (-w_bar + 0.002,  l_bar * 0.5 - 0.002),
        (-0.002,         -l_bar * 0.5 + 0.002),
        (-0.002,          l_bar * 0.5 - 0.002),
        (-w_bar + 0.002,  0.0),
        (l_stem - 0.002, -w_stem * 0.5 + 0.002),
        (l_stem - 0.002,  w_stem * 0.5 - 0.002),
        (l_stem * 0.5,   -w_stem * 0.5 + 0.002),
        (l_stem * 0.5,    w_stem * 0.5 - 0.002),
        (0.0,             0.0),
    ]
    r_pad = 0.002
    pads_xml = []
    for k, (px, py) in enumerate(raw_pts):
        sx = x_cm + PERIM_WEIGHT * (px - x_cm)
        sy = PERIM_WEIGHT * py
        pads_xml.append(
            f'<geom name="pad_{k}" type="sphere" pos="{sx:.5f} {sy:.5f} {r_pad:.5f}" size="{r_pad:.5f}" '
            f'contype="2" conaffinity="2" condim="4" friction="{MU_TABLE:.5f} {MU_TORSION:.5f} 0.0001" '
            f'mass="0" solref="0.006 1.0" solimp="0.93 0.98 0.001"/>'
        )
    pads_str = "\n          ".join(pads_xml)

    m_stem = float(np.clip(BLOCK_MASS * (x_cm + w_bar * 0.5) / (l_stem * 0.5 + w_bar * 0.5),
                           0.03 * BLOCK_MASS, 0.97 * BLOCK_MASS))
    m_bar = BLOCK_MASS - m_stem
    z_eps = 0.0004
    hz_box = 0.5 * (h_blk - z_eps)
    cz_box = z_eps + hz_box

    xml = f"""
    <mujoco model="pusht_physics">
      <option timestep="{DT_SIM}" gravity="0 0 -9.81" integrator="implicitfast"
              cone="elliptic" impratio="10" iterations="55" ls_iterations="14"/>
      <worldbody>
        <!-- Finite physical table (Z=0 top surface) and lab floor (Z=-0.745m) -->
        <geom name="table" type="box" pos="0.556 -0.068 -0.025" size="0.305 0.580 0.025" euler="0 0 2.25"
              contype="2" conaffinity="2" condim="4" friction="{MU_TABLE:.5f} {MU_TORSION:.5f} 0.0001"
              solref="0.006 1.0" solimp="0.93 0.98 0.001"/>
        <geom name="floor" type="plane" pos="0 0 -0.745" size="3.0 3.0 0.05"
              contype="2" conaffinity="2" condim="4" friction="{MU_TABLE:.5f} {MU_TORSION:.5f} 0.0001"
              solref="0.006 1.0" solimp="0.93 0.98 0.001"/>

        <!-- Robot pushing stick driven solely by recorded robot trajectory -->
        <body name="stick" pos="0.5 0.0 0.0">
          <joint name="stick_x" type="slide" axis="1 0 0" damping="0"/>
          <joint name="stick_y" type="slide" axis="0 1 0" damping="0"/>
          <inertial pos="0 0 0.08" mass="0.3" diaginertia="0.003 0.003 0.001"/>
          <geom name="stick_col" type="capsule" fromto="0 0 -0.010 0 0 0.155" size="{R_STICK:.6f}"
                contype="1" conaffinity="1" friction="{MU_STICK:.5f} 0.0001 0.0001"
                solref="0.005 1.0" solimp="0.96 0.995 0.0004"/>
        </body>

        <!-- Free 6-DOF 3D T-shaped block -->
        <body name="tblock" pos="0.5 0.0 0.0">
          <freejoint name="tblock_free"/>
          <geom name="t_bar" type="box" pos="{-w_bar * 0.5:.5f} 0 {cz_box:.5f}"
                size="{w_bar * 0.5:.5f} {l_bar * 0.5:.5f} {hz_box:.5f}"
                mass="{m_bar:.5f}" contype="1" conaffinity="3" friction="{MU_STICK:.5f} 0.0001 0.0001"
                solref="0.005 1.0" solimp="0.96 0.995 0.0004"/>
          <geom name="t_stem" type="box" pos="{l_stem * 0.5:.5f} 0 {cz_box:.5f}"
                size="{l_stem * 0.5:.5f} {w_stem * 0.5:.5f} {hz_box:.5f}"
                mass="{m_stem:.5f}" contype="1" conaffinity="3" friction="{MU_STICK:.5f} 0.0001 0.0001"
                solref="0.005 1.0" solimp="0.96 0.995 0.0004"/>
          {pads_str}
        </body>
      </worldbody>
      <actuator>
        <position name="px" joint="stick_x" kp="{kp:.2f}"/>
        <position name="py" joint="stick_y" kp="{kp:.2f}"/>
        <velocity name="vx" joint="stick_x" kv="{kv:.2f}"/>
        <velocity name="vy" joint="stick_y" kv="{kv:.2f}"/>
      </actuator>
    </mujoco>
    """
    return mujoco.MjModel.from_xml_string(xml)


def run_simulation(pose0, t_arr, tip_arr):
    """Run one continuous forward simulation from t_arr[0] to t_arr[-1]."""
    model = build_physics_model()
    data = mujoco.MjData(model)

    data.qpos[0] = tip_arr[0, 0] - 0.5
    data.qpos[1] = tip_arr[0, 1]
    data.ctrl[0:4] = [data.qpos[0], data.qpos[1], 0.0, 0.0]

    x0, y0, th0 = pose0
    data.qpos[2:9] = [x0, y0, 0.0, np.cos(th0 * 0.5), 0.0, 0.0, np.sin(th0 * 0.5)]
    mujoco.mj_forward(model, data)

    # Settle block vertically onto table pads before t=t[0] without pre-t0 stick impulse
    stick_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "stick_col")
    model.geom_contype[stick_gid] = 0
    for _ in range(15):
        mujoco.mj_step(model, data)
    data.qvel[:] = 0.0
    model.geom_contype[stick_gid] = 1
    mujoco.mj_forward(model, data)

    tblock_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tblock")
    stick_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "stick")

    n_frames = len(t_arr)
    block_poses = np.zeros((n_frames, 3, 4), dtype=np.float64)
    stick_xy = np.zeros((n_frames, 2), dtype=np.float64)

    block_poses[0, :, 0] = data.xpos[tblock_bid]
    block_poses[0, :, 1:] = data.xmat[tblock_bid].reshape(3, 3)
    stick_xy[0] = data.xpos[stick_bid, :2]

    if n_frames <= 1:
        return block_poses, stick_xy

    use_spline = (n_frames >= 3) and bool(np.all(np.diff(t_arr) > 1e-6))
    cs = CubicSpline(t_arr, tip_arr, bc_type="clamped") if use_spline else None

    t_sim = float(t_arr[0])
    for i in range(1, n_frames):
        t_target = float(t_arr[i])
        dt_frame = t_target - t_sim
        if dt_frame <= 1e-9:
            block_poses[i] = block_poses[i - 1]
            stick_xy[i] = stick_xy[i - 1]
            continue

        n_steps = max(1, int(round(dt_frame / DT_SIM)))
        if cs is not None:
            ts_sub = np.linspace(t_sim, t_target, n_steps + 1)[1:]
            pos_sub = cs(ts_sub)
            vel_sub = cs(ts_sub, 1)
            for s in range(n_steps):
                data.ctrl[0] = pos_sub[s, 0] - 0.5
                data.ctrl[1] = pos_sub[s, 1]
                data.ctrl[2] = vel_sub[s, 0]
                data.ctrl[3] = vel_sub[s, 1]
                mujoco.mj_step(model, data)
        else:
            p_prev, p_next = tip_arr[i - 1], tip_arr[i]
            vx = (p_next[0] - p_prev[0]) / dt_frame
            vy = (p_next[1] - p_prev[1]) / dt_frame
            for s in range(1, n_steps + 1):
                a = s / n_steps
                data.ctrl[0] = (1.0 - a) * p_prev[0] + a * p_next[0] - 0.5
                data.ctrl[1] = (1.0 - a) * p_prev[1] + a * p_next[1]
                data.ctrl[2] = vx
                data.ctrl[3] = vy
                mujoco.mj_step(model, data)

        t_sim = t_target
        block_poses[i, :, 0] = data.xpos[tblock_bid]
        block_poses[i, :, 1:] = data.xmat[tblock_bid].reshape(3, 3)
        stick_xy[i] = data.xpos[stick_bid, :2]

    return block_poses, stick_xy


# ---------------------------------------------------------------------------
# 4. 3D Visual Scene & Articulated UR5e Renderer (--render)
# ---------------------------------------------------------------------------
def _dh_mat(q, d, a, alpha):
    cq, sq = np.cos(q), np.sin(q)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [cq, -sq * ca,  sq * sa, a * cq],
        [sq,  cq * ca, -cq * sa, a * sq],
        [0.0,      sa,       ca,      d],
        [0.0,     0.0,      0.0,    1.0],
    ], dtype=np.float64)


def _mat_to_quat(mat):
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, np.asarray(mat, dtype=np.float64).ravel())
    return q


def _fromto_pose(p1, p2):
    mid = 0.5 * (p1 + p2)
    v = p2 - p1
    length = float(np.linalg.norm(v))
    z = v / max(length, 1e-9)
    up = np.array([1.0, 0.0, 0.0]) if abs(z[2]) > 0.9 else np.array([0.0, 0.0, 1.0])
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return mid, _mat_to_quat(np.column_stack([x, y, z])), length


def _ur5e_fk_transforms(x_tip, y_tip, z_tip=0.005, l_tool=0.163):
    """Analytical UR5e IK + FK for vertical pushing stick at (x_tip, y_tip)."""
    p5_z = z_tip + l_tool + UR_D6
    r = max(float(np.hypot(x_tip, y_tip)), UR_D4 + 1e-4)
    phi = float(np.arctan2(y_tip, x_tip))
    q1 = phi + float(np.arcsin(np.clip(UR_D4 / r, -1.0, 1.0)))
    q5 = 0.5 * np.pi
    q234 = 0.5 * np.pi
    p4_x1 = (x_tip * np.cos(q1) + y_tip * np.sin(q1)) - UR_D5
    p4_y1 = p5_z - UR_D1

    max_reach = abs(UR_A2) + abs(UR_A3) - 1e-4
    hypot_p4 = float(np.hypot(p4_x1, p4_y1))
    if hypot_p4 > max_reach:
        scale = max_reach / hypot_p4
        p4_x1 *= scale
        p4_y1 *= scale

    cos_q3 = np.clip((p4_x1 ** 2 + p4_y1 ** 2 - UR_A2 ** 2 - UR_A3 ** 2) / (2.0 * UR_A2 * UR_A3), -1.0, 1.0)
    q3 = -float(np.arccos(cos_q3))
    a_k = UR_A2 + UR_A3 * np.cos(q3)
    b_k = UR_A3 * np.sin(q3)
    q2 = float(np.arctan2(a_k * p4_y1 - b_k * p4_x1, a_k * p4_x1 + b_k * p4_y1))
    q4 = q234 - q2 - q3
    q = [q1, q2, q3, q4, q5, 0.0]

    t_cur = np.eye(4, dtype=np.float64)
    ts = [t_cur.copy()]
    dh_table = zip(
        q,
        [UR_D1, 0.0, 0.0, UR_D4, UR_D5, UR_D6],
        [0.0, UR_A2, UR_A3, 0.0, 0.0, 0.0],
        [0.5 * np.pi, 0.0, 0.0, 0.5 * np.pi, -0.5 * np.pi, 0.0],
    )
    for qp, dp, ap, alp in dh_table:
        t_cur = t_cur @ _dh_mat(qp, dp, ap, alp)
        ts.append(t_cur.copy())
    return ts


def build_visual_scene():
    """Build 3D MuJoCo visual model with room, table, decals, T-block, UR5e arm, and 2 cameras."""
    l_bar, w_bar, l_stem, w_stem, h_blk = T_DIMS
    x_ax = R_CW[0, :]
    y_ax = -R_CW[1, :]
    fovy = 2.0 * np.degrees(np.arctan((IMG_H * 0.5) / F_CAM))

    # Novel viewpoint: front-left elevated 3/4 view across table and full UR5e arm
    nov_pos = np.array([0.98, -0.82, 0.60])
    nov_target = np.array([0.46, -0.02, 0.09])
    z_nov = nov_target - nov_pos
    z_nov /= np.linalg.norm(z_nov)
    x_nov = np.cross(z_nov, np.array([0.0, 0.0, 1.0]))
    x_nov /= np.linalg.norm(x_nov)
    y_nov = np.cross(x_nov, z_nov)

    tab_cx, tab_cy, tab_hx, tab_hy, tab_yaw = 0.556, -0.068, 0.285, 0.525, 2.25

    xg, yg, thg = GOAL_POSE
    lbg, wbg, lsg, wsg = GOAL_DIMS
    cg, sg = np.cos(thg), np.sin(thg)
    rg = np.array([[cg, -sg], [sg, cg]])
    verts_t = np.array([
        [-wbg, -lbg * 0.5], [-wbg, lbg * 0.5], [0.0, lbg * 0.5], [0.0, wsg * 0.5],
        [lsg, wsg * 0.5], [lsg, -wsg * 0.5], [0.0, -wsg * 0.5], [0.0, -lbg * 0.5],
    ]) @ rg.T + np.array([xg, yg])

    decal_xml = []
    for k in range(8):
        pa, pb = verts_t[k], verts_t[(k + 1) % 8]
        mid = 0.5 * (pa + pb)
        l_seg = float(np.linalg.norm(pb - pa))
        ang = np.degrees(np.arctan2(pb[1] - pa[1], pb[0] - pa[0]))
        decal_xml.append(
            f'<geom type="box" pos="{mid[0]:.5f} {mid[1]:.5f} 0.0002" '
            f'size="{l_seg * 0.5 + 0.0006:.5f} 0.00075 0.00015" euler="0 0 {ang:.2f}" '
            f'rgba="0.52 0.56 0.62 1" contype="0" conaffinity="0"/>'
        )
    hc_x, hc_y, hc_r = HOME_CIRCLE
    n_circ = 16
    for k in range(n_circ):
        a0, a1 = 2.0 * np.pi * k / n_circ, 2.0 * np.pi * (k + 1) / n_circ
        pa = np.array([hc_x + hc_r * np.cos(a0), hc_y + hc_r * np.sin(a0)])
        pb = np.array([hc_x + hc_r * np.cos(a1), hc_y + hc_r * np.sin(a1)])
        mid = 0.5 * (pa + pb)
        l_seg = float(np.linalg.norm(pb - pa))
        ang = np.degrees(np.arctan2(pb[1] - pa[1], pb[0] - pa[0]))
        decal_xml.append(
            f'<geom type="box" pos="{mid[0]:.5f} {mid[1]:.5f} 0.0002" '
            f'size="{l_seg * 0.5 + 0.0003:.5f} 0.00065 0.00015" euler="0 0 {ang:.2f}" '
            f'rgba="0.54 0.57 0.62 1" contype="0" conaffinity="0"/>'
        )
    decals_str = "\n        ".join(decal_xml)

    cable_xml = "\n        ".join([
        f'<body name="cable_{k}" mocap="true">'
        f'<geom name="gcable_{k}" type="capsule" size="0.0042 0.03" material="mat_black" contype="0" conaffinity="0"/>'
        f'</body>'
        for k in range(6)
    ])

    xml = f"""
    <mujoco model="pusht_visual">
      <visual>
        <global offwidth="640" offheight="480"/>
        <quality shadowsize="2048" offsamples="4"/>
        <headlight ambient="0.46 0.46 0.46" diffuse="0.14 0.14 0.14" specular="0.05 0.05 0.05"/>
      </visual>
      <asset>
        <material name="mat_table" rgba="0.76 0.75 0.77 1" specular="0.08" shininess="0.2" reflectance="0.0"/>
        <material name="mat_table_side" rgba="0.42 0.41 0.42 1" specular="0.05" shininess="0.1"/>
        <material name="mat_wall" rgba="0.34 0.34 0.29 1" specular="0.02" shininess="0.1"/>
        <material name="mat_baseboard" rgba="0.10 0.10 0.06 1" specular="0.03" shininess="0.1"/>
        <material name="mat_floor" rgba="0.14 0.13 0.12 1" specular="0.04" shininess="0.1"/>
        <material name="mat_red" rgba="0.72 0.13 0.10 1" specular="0.16" shininess="0.3"/>
        <material name="mat_silver" rgba="0.82 0.83 0.86 1" specular="0.65" shininess="0.75"/>
        <material name="mat_ur_grey" rgba="0.19 0.20 0.19 1" specular="0.22" shininess="0.4"/>
        <material name="mat_ur_blue" rgba="0.50 0.69 0.78 1" specular="0.28" shininess="0.45"/>
        <material name="mat_black" rgba="0.06 0.06 0.07 1" specular="0.15" shininess="0.3"/>
        <material name="mat_stick" rgba="0.17 0.17 0.19 1" specular="0.12" shininess="0.25"/>
      </asset>
      <worldbody>
        <light name="shadow_light" pos="0.10 0.45 1.95" dir="0.22 -0.24 -0.94" directional="false"
               castshadow="true" diffuse="0.09 0.09 0.09" specular="0.22 0.22 0.22" attenuation="1 0 0.03"/>
        <light name="ceiling_fill1" pos="0.55 -0.25 2.00" dir="0.0 0.1 -0.99" directional="false"
               castshadow="false" diffuse="0.35 0.35 0.35" specular="0.14 0.14 0.14" attenuation="1 0 0.02"/>
        <light name="ceiling_fill2" pos="0.85 0.35 1.70" dir="-0.2 -0.1 -0.97" directional="false"
               castshadow="false" diffuse="0.14 0.14 0.15" specular="0.06 0.06 0.06" attenuation="1 0 0.03"/>

        <camera name="recorded" pos="{C_CAM[0]:.5f} {C_CAM[1]:.5f} {C_CAM[2]:.5f}"
                xyaxes="{x_ax[0]:.6f} {x_ax[1]:.6f} {x_ax[2]:.6f} {y_ax[0]:.6f} {y_ax[1]:.6f} {y_ax[2]:.6f}"
                fovy="{fovy:.4f}"/>
        <camera name="novel" pos="{nov_pos[0]:.5f} {nov_pos[1]:.5f} {nov_pos[2]:.5f}"
                xyaxes="{x_nov[0]:.6f} {x_nov[1]:.6f} {x_nov[2]:.6f} {y_nov[0]:.6f} {y_nov[1]:.6f} {y_nov[2]:.6f}"
                fovy="46.0"/>

        <!-- Room Walls, Baseboards, Outlets & Lab Frame -->
        <geom name="floor" type="box" pos="0.35 0.0 -0.755" size="2.2 2.4 0.01" material="mat_floor" contype="0" conaffinity="0"/>
        <geom name="back_wall" type="box" pos="-0.65 0.2 0.25" size="0.02 2.4 1.05" material="mat_wall" contype="0" conaffinity="0"/>
        <geom name="right_wall" type="box" pos="0.55 1.45 0.25" size="1.4 0.02 1.05" material="mat_wall" contype="0" conaffinity="0"/>
        <geom name="baseboard_back" type="box" pos="-0.635 0.2 -0.692" size="0.008 2.4 0.053" material="mat_baseboard" contype="0" conaffinity="0"/>
        <geom name="baseboard_right" type="box" pos="0.55 1.435 -0.692" size="1.4 0.008 0.053" material="mat_baseboard" contype="0" conaffinity="0"/>

        <geom type="box" pos="-0.629 0.225 -0.353" size="0.005 0.058 0.036" rgba="0.24 0.24 0.22 1" contype="0" conaffinity="0"/>
        <geom type="sphere" pos="-0.624 0.205 -0.353" size="0.013" material="mat_black" contype="0" conaffinity="0"/>
        <geom type="sphere" pos="-0.624 0.245 -0.353" size="0.013" material="mat_black" contype="0" conaffinity="0"/>
        <geom type="box" pos="-0.629 0.630 -0.342" size="0.005 0.058 0.036" rgba="0.24 0.24 0.22 1" contype="0" conaffinity="0"/>
        <geom type="sphere" pos="-0.624 0.610 -0.342" size="0.013" material="mat_black" contype="0" conaffinity="0"/>
        <geom type="sphere" pos="-0.624 0.650 -0.342" size="0.013" material="mat_black" contype="0" conaffinity="0"/>

        <geom type="capsule" fromto="-0.58 -0.56 -0.74 -0.58 -0.68 0.45" size="0.013" material="mat_black" contype="0" conaffinity="0"/>
        <geom type="capsule" fromto="-0.58 -0.38 -0.74 -0.58 -0.49 0.45" size="0.012" material="mat_black" contype="0" conaffinity="0"/>
        <geom type="capsule" fromto="-0.61 -0.02 -0.64 -0.61 -0.31 0.35" size="0.0045" material="mat_black" contype="0" conaffinity="0"/>
        <geom type="box" pos="-0.50 -0.85 -0.10" size="0.35 0.14 0.65" material="mat_black" contype="0" conaffinity="0"/>

        <!-- UR5e Pedestal & Base -->
        <geom name="pedestal" type="cylinder" fromto="0 0 -0.745 0 0 -0.012" size="0.072" rgba="0.11 0.11 0.10 1" contype="0" conaffinity="0"/>
        <geom name="ped_flange" type="cylinder" fromto="0 0 -0.014 0 0 0.004" size="0.092" material="mat_silver" contype="0" conaffinity="0"/>
        <geom name="ur_base_ring" type="cylinder" fromto="0 0 0.004 0 0 0.036" size="0.073" material="mat_silver" contype="0" conaffinity="0"/>
        <geom name="ur_base_turret" type="cylinder" fromto="0 0 0.036 0 0 0.165" size="0.065" material="mat_ur_grey" contype="0" conaffinity="0"/>
        <geom type="box" pos="-0.08 0.11 -0.12" size="0.018 0.018 0.032" rgba="0.62 0.62 0.62 1" contype="0" conaffinity="0"/>

        <!-- Table, Legs, Clamps & Target Outline Decals -->
        <geom name="table_edge" type="box" pos="{tab_cx:.4f} {tab_cy:.4f} -0.019" size="{tab_hx + 0.001:.4f} {tab_hy + 0.001:.4f} 0.018"
              euler="0 0 {tab_yaw:.2f}" material="mat_table_side" contype="0" conaffinity="0"/>
        <geom name="table_vis" type="box" pos="{tab_cx:.4f} {tab_cy:.4f} -0.016" size="{tab_hx:.4f} {tab_hy:.4f} 0.016"
              euler="0 0 {tab_yaw:.2f}" material="mat_table" contype="0" conaffinity="0"/>
        <geom type="cylinder" fromto="0.32 -0.50 -0.745 0.32 -0.50 -0.036" size="0.018" rgba="0.14 0.14 0.14 1" contype="0" conaffinity="0"/>
        <geom type="cylinder" fromto="0.30  0.38 -0.745 0.30  0.38 -0.036" size="0.018" rgba="0.14 0.14 0.14 1" contype="0" conaffinity="0"/>
        <geom type="cylinder" fromto="0.79 -0.48 -0.745 0.79 -0.48 -0.036" size="0.018" rgba="0.14 0.14 0.14 1" contype="0" conaffinity="0"/>
        <geom type="cylinder" fromto="0.77  0.40 -0.745 0.77  0.40 -0.036" size="0.018" rgba="0.14 0.14 0.14 1" contype="0" conaffinity="0"/>
        <geom type="box" pos="0.54 -0.592 0.006" size="0.025 0.016 0.014" material="mat_black" contype="0" conaffinity="0"/>
        <geom type="box" pos="0.265 0.452 0.006" size="0.025 0.022 0.014" material="mat_black" contype="0" conaffinity="0"/>
        {decals_str}

        <!-- 3D Red T-Block -->
        <body name="tblock_vis" mocap="true">
          <geom type="box" pos="{-w_bar * 0.5:.5f} 0 {h_blk * 0.5:.5f}" size="{w_bar * 0.5:.5f} {l_bar * 0.5:.5f} {h_blk * 0.5:.5f}" material="mat_red" contype="0" conaffinity="0"/>
          <geom type="box" pos="{l_stem * 0.5:.5f} 0 {h_blk * 0.5:.5f}" size="{l_stem * 0.5:.5f} {w_stem * 0.5:.5f} {h_blk * 0.5:.5f}" material="mat_red" contype="0" conaffinity="0"/>
        </body>

        <!-- Articulated UR5e Robot Arm & Stick -->
        <body name="ur_shoulder" mocap="true">
          <geom type="cylinder" fromto="0 0 -0.080 0 0 0.048" size="0.065" material="mat_ur_grey" contype="0" conaffinity="0"/>
          <geom type="cylinder" fromto="0 0 0.048 0 0 0.074" size="0.064" material="mat_ur_blue" contype="0" conaffinity="0"/>
          <geom type="sphere" pos="0 0 0.072" size="0.062" material="mat_ur_blue" contype="0" conaffinity="0"/>
        </body>

        <body name="ur_sh_elbow_cap1" mocap="true">
          <geom type="cylinder" fromto="0 0 -0.070 0 0 0.052" size="0.060" material="mat_ur_grey" contype="0" conaffinity="0"/>
          <geom type="cylinder" fromto="0 0 -0.074 0 0 -0.066" size="0.061" material="mat_silver" contype="0" conaffinity="0"/>
          <geom type="cylinder" fromto="0 0 0.052 0 0 0.076" size="0.059" material="mat_ur_blue" contype="0" conaffinity="0"/>
          <geom type="sphere" pos="0 0 0.074" size="0.057" material="mat_ur_blue" contype="0" conaffinity="0"/>
        </body>

        <body name="ur_upper_arm" mocap="true">
          <geom type="cylinder" fromto="0 0 0.055 0 0 0.370" size="0.043" material="mat_silver" contype="0" conaffinity="0"/>
          <geom type="cylinder" fromto="0 0 0.048 0 0 0.062" size="0.047" material="mat_silver" contype="0" conaffinity="0"/>
          <geom type="cylinder" fromto="0 0 0.363 0 0 0.377" size="0.047" material="mat_silver" contype="0" conaffinity="0"/>
        </body>

        <body name="ur_elbow_out" mocap="true">
          <geom type="cylinder" fromto="0 0 -0.068 0 0 0.048" size="0.055" material="mat_ur_grey" contype="0" conaffinity="0"/>
          <geom type="cylinder" fromto="0 0 0.048 0 0 0.070" size="0.054" material="mat_ur_blue" contype="0" conaffinity="0"/>
          <geom type="sphere" pos="0 0 0.068" size="0.052" material="mat_ur_blue" contype="0" conaffinity="0"/>
        </body>

        <body name="ur_elbow_in" mocap="true">
          <geom type="cylinder" fromto="0 0 -0.048 0 0 0.065" size="0.049" material="mat_ur_grey" contype="0" conaffinity="0"/>
          <geom type="cylinder" fromto="0 0 0.061 0 0 0.069" size="0.050" material="mat_silver" contype="0" conaffinity="0"/>
          <geom type="cylinder" fromto="0 0 -0.068 0 0 -0.048" size="0.048" material="mat_ur_blue" contype="0" conaffinity="0"/>
          <geom type="sphere" pos="0 0 -0.066" size="0.046" material="mat_ur_blue" contype="0" conaffinity="0"/>
        </body>

        <body name="ur_forearm" mocap="true">
          <geom type="cylinder" fromto="0 0 0.048 0 0 0.344" size="0.038" material="mat_silver" contype="0" conaffinity="0"/>
          <geom type="cylinder" fromto="0 0 0.042 0 0 0.055" size="0.042" material="mat_silver" contype="0" conaffinity="0"/>
          <geom type="cylinder" fromto="0 0 0.336 0 0 0.350" size="0.042" material="mat_silver" contype="0" conaffinity="0"/>
          <geom type="cylinder" fromto="0 0 0.215 0 0 0.246" size="0.0405" material="mat_black" contype="0" conaffinity="0"/>
          <geom type="box" pos="0.039 0 0.230" size="0.004 0.008 0.014" material="mat_silver" contype="0" conaffinity="0"/>
        </body>

        <body name="ur_wrist1" mocap="true">
          <geom type="cylinder" fromto="0 0 -0.0997 0 0 0.042" size="0.043" material="mat_ur_grey" contype="0" conaffinity="0"/>
          <geom type="cylinder" fromto="0 0 -0.0997 -0.045 0 -0.0997" size="0.043" material="mat_ur_grey" contype="0" conaffinity="0"/>
          <geom type="cylinder" fromto="-0.042 0 -0.0997 -0.046 0 -0.0997" size="0.0438" material="mat_silver" contype="0" conaffinity="0"/>
          <geom type="cylinder" fromto="-0.046 0 -0.0997 -0.066 0 -0.0997" size="0.042" material="mat_ur_blue" contype="0" conaffinity="0"/>
          <geom type="sphere" pos="-0.064 0 -0.0997" size="0.040" material="mat_ur_blue" contype="0" conaffinity="0"/>
          <geom type="cylinder" fromto="0 0 -0.056 0 0 -0.049" size="0.0445" material="mat_silver" contype="0" conaffinity="0"/>
          <geom type="cylinder" fromto="0 0 0.039 0 0 0.043" size="0.0438" material="mat_silver" contype="0" conaffinity="0"/>
          <geom type="cylinder" fromto="0 0 0.042 0 0 0.064" size="0.042" material="mat_ur_blue" contype="0" conaffinity="0"/>
          <geom type="sphere" pos="0 0 0.062" size="0.040" material="mat_ur_blue" contype="0" conaffinity="0"/>
        </body>

        <body name="ur_wrist2" mocap="true">
          <geom type="cylinder" fromto="0 0 0.005 0 0 0.146" size="{R_STICK:.6f}" material="mat_stick" contype="0" conaffinity="0"/>
          <geom type="cylinder" fromto="0 0 0.146 0 0 0.168" size="0.043" material="mat_black" contype="0" conaffinity="0"/>
          <geom type="box" pos="0.012 -0.043 0.160" size="0.012 0.006 0.015" material="mat_silver" contype="0" conaffinity="0"/>
          <geom type="cylinder" fromto="0 0 0.168 0 0 0.194" size="0.0395" material="mat_silver" contype="0" conaffinity="0"/>
          <geom type="cylinder" fromto="0 0 0.194 0 0 0.274" size="0.043" material="mat_ur_grey" contype="0" conaffinity="0"/>
          <geom type="cylinder" fromto="0 0 0.271 0 0 0.275" size="0.0438" material="mat_silver" contype="0" conaffinity="0"/>
          <geom type="cylinder" fromto="0 0 0.275 0 0 0.296" size="0.042" material="mat_ur_blue" contype="0" conaffinity="0"/>
          <geom type="sphere" pos="0 0 0.294" size="0.040" material="mat_ur_blue" contype="0" conaffinity="0"/>
        </body>

        {cable_xml}
      </worldbody>
    </mujoco>
    """
    return mujoco.MjModel.from_xml_string(xml)


def _update_visual_state(vmodel, vdata, mocap_ids, cable_gids, stick_xy, tblock_pos, tblock_mat):
    def set_mc(name, pos, quat):
        mid = mocap_ids[name]
        vdata.mocap_pos[mid] = pos
        vdata.mocap_quat[mid] = quat

    set_mc("tblock_vis", tblock_pos, _mat_to_quat(tblock_mat))

    sx, sy = float(stick_xy[0]), float(stick_xy[1])
    ts = _ur5e_fk_transforms(sx, sy, z_tip=0.005, l_tool=0.163)
    z1 = ts[1][:3, 2]
    x1_arm = ts[1][:3, 0]
    p_sh0 = ts[1][:3, 3]
    p_sh_out = p_sh0 + UR_DSH * z1
    p_el_out = ts[2][:3, 3] + UR_DSH * z1
    p_el_in = p_el_out - UR_DEL * z1
    p_w1_in = ts[3][:3, 3] + (UR_DSH - UR_DEL) * z1

    _, q_lat_pos, _ = _fromto_pose(np.zeros(3), z1)
    _, q_lat_neg, _ = _fromto_pose(np.zeros(3), -z1)
    set_mc("ur_shoulder", p_sh0, q_lat_neg)
    set_mc("ur_sh_elbow_cap1", p_sh_out, q_lat_pos)
    set_mc("ur_elbow_out", p_el_out, q_lat_pos)
    set_mc("ur_elbow_in", p_el_in, q_lat_pos)

    _, q_ua, _ = _fromto_pose(p_sh_out, p_el_out)
    set_mc("ur_upper_arm", p_sh_out, q_ua)

    _, q_fa, _ = _fromto_pose(p_el_in, p_w1_in)
    set_mc("ur_forearm", p_el_in, q_fa)

    z_w1 = -z1
    y_w1 = np.cross(z_w1, x1_arm)
    y_w1 /= np.linalg.norm(y_w1)
    x_w1 = np.cross(y_w1, z_w1)
    set_mc("ur_wrist1", p_w1_in, _mat_to_quat(np.column_stack([x_w1, y_w1, z_w1])))
    set_mc("ur_wrist2", np.array([sx, sy, 0.0]), np.array([1.0, 0.0, 0.0, 0.0]))

    p_c0 = np.array([sx - 0.015, sy + 0.040, 0.192])
    p_c1 = np.array([sx - 0.045, sy + 0.195, 0.210])
    p_strap = p_el_in + 0.59 * (p_w1_in - p_el_in) - 0.039 * z1
    p_c2 = p_strap - 0.095 * z1 + np.array([0.02, 0.0, -0.05])
    ts_b = np.linspace(0.0, 1.0, 7)
    b_pts = np.array([
        ((1.0 - t) ** 3) * p_c0
        + 3.0 * ((1.0 - t) ** 2) * t * p_c1
        + 3.0 * (1.0 - t) * (t ** 2) * p_c2
        + (t ** 3) * p_strap
        for t in ts_b
    ])
    for k in range(6):
        mid, qc, lc = _fromto_pose(b_pts[k], b_pts[k + 1])
        vmodel.geom_size[cable_gids[k], 1] = 0.52 * lc
        set_mc(f"cable_{k}", mid, qc)

    mujoco.mj_forward(vmodel, vdata)


def render_videos(out_dir, block_poses, stick_xy):
    """Render OUT/camera.mp4 and OUT/novel.mp4 at 10 fps from the simulated trajectory."""
    import imageio.v2 as imageio

    vmodel = build_visual_scene()
    vdata = mujoco.MjData(vmodel)

    body_names = [
        "tblock_vis", "ur_shoulder", "ur_sh_elbow_cap1", "ur_upper_arm",
        "ur_elbow_out", "ur_elbow_in", "ur_forearm", "ur_wrist1", "ur_wrist2",
    ] + [f"cable_{k}" for k in range(6)]
    mocap_ids = {
        name: int(vmodel.body_mocapid[mujoco.mj_name2id(vmodel, mujoco.mjtObj.mjOBJ_BODY, name)])
        for name in body_names
    }
    cable_gids = [
        int(mujoco.mj_name2id(vmodel, mujoco.mjtObj.mjOBJ_GEOM, f"gcable_{k}"))
        for k in range(6)
    ]

    renderer = mujoco.Renderer(vmodel, height=IMG_H, width=IMG_W)
    cam_path = os.path.join(out_dir, "camera.mp4")
    nov_path = os.path.join(out_dir, "novel.mp4")

    w_cam = imageio.get_writer(cam_path, fps=10, codec="libx264", pixelformat="yuv420p", macro_block_size=1)
    w_nov = imageio.get_writer(nov_path, fps=10, codec="libx264", pixelformat="yuv420p", macro_block_size=1)
    try:
        for i in range(len(block_poses)):
            _update_visual_state(
                vmodel, vdata, mocap_ids, cable_gids,
                stick_xy[i], block_poses[i, :, 0], block_poses[i, :, 1:],
            )
            renderer.update_scene(vdata, camera="recorded")
            w_cam.append_data(renderer.render().copy())
            renderer.update_scene(vdata, camera="novel")
            w_nov.append_data(renderer.render().copy())
    finally:
        w_cam.close()
        w_nov.close()
        renderer.close()


def main():
    parser = argparse.ArgumentParser(description="Simulate robot pushing T-block scene.")
    parser.add_argument("in_dir", metavar="IN", help="Input directory with first.png, mask_T.png, robot.npz")
    parser.add_argument("out_dir", metavar="OUT", help="Output directory for masks.npz (and mp4 videos)")
    parser.add_argument("--render", action="store_true", help="Also render camera.mp4 and novel.mp4")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    mask_img = cv2.imread(os.path.join(args.in_dir, "mask_T.png"), cv2.IMREAD_UNCHANGED)
    if mask_img is None:
        raise FileNotFoundError(f"Could not read mask_T.png in {args.in_dir}")
    if mask_img.ndim == 3:
        mask_img = mask_img[..., 0]
    mask_bool = mask_img > 127

    rob = np.load(os.path.join(args.in_dir, "robot.npz"))
    t_arr = np.asarray(rob["t"], dtype=np.float64)
    tip_arr = np.asarray(rob["tip"], dtype=np.float64)

    pose0 = estimate_initial_pose(mask_bool)
    block_poses, stick_xy = run_simulation(pose0, t_arr, tip_arr)

    masks = np.array([
        render_silhouette_3d(block_poses[i, :, 0], block_poses[i, :, 1:], supersample=4)
        for i in range(len(t_arr))
    ], dtype=bool)
    np.savez_compressed(os.path.join(args.out_dir, "masks.npz"), T=masks)

    if args.render:
        render_videos(args.out_dir, block_poses, stick_xy)


if __name__ == "__main__":
    main()
