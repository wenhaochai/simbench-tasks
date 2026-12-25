#!/usr/bin/env python3
"""3D contact-physics scene simulator for xArm7 + Right LEAP Hand + cardboard box.

Usage:
    python sim.py IN OUT [--render]
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("LP_NUM_THREADS", "1")

import argparse
import cv2
import imageio
import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R

cv2.setNumThreads(1)

# Static calibrated camera: [f, cx, cy, rx, ry, rz, tx, ty, tz]
CAM = np.array([
    388.94664, 319.5, 239.5,
    1.417224, 1.417243, -1.071876,
    1.090078, -0.024457, 0.584490,
], dtype=np.float64)
R_WC = R.from_rotvec(CAM[3:6]).as_matrix()
P_CAM = CAM[6:9]

# Static calibrated scene & cardboard box dimensions (m)
Z_TABLE = 0.1200
BOX_DIMS_BASE = np.array([0.1320, 0.0899, 0.0840], dtype=np.float64)
BOX_SIGNS = np.array(
    [[sx, sy, sz] for sx in (-0.5, 0.5) for sy in (-0.5, 0.5) for sz in (0.0, 1.0)],
    dtype=np.float64,
)

TABLE_POS_X = 0.380
TABLE_POS_Y = 0.000
TABLE_SX = 0.460
TABLE_SY = 0.380

# Calibrated Right LEAP Hand kinematics & contact dynamics parameters
DY_F = 0.0454
L_PROX = 0.0400
L_MID = 0.0360
L_TIP = 0.0300
THUMB_L1 = 0.0460
THUMB_L2 = 0.0360
THUMB_ROTVEC = np.array([-1.1399, -1.1240, -0.7898], dtype=np.float64)
FINGER_KSPLAY = -0.55
FINGER_S0 = np.array([0.120, 0.280, 0.450], dtype=np.float64)

PHYS_PARAMS = {
    "mcp_xyz": np.array([0.035469, 0.052022, 0.033119], dtype=np.float64),
    "q_mcp0": 0.109971,
    "thumb_xyz": np.array([0.008718, -0.073718, 0.023786], dtype=np.float64),
    "t0_off": -0.293700,
    "t2_off": 1.277098,
    "finger_rz": -0.270526,
    "alpha_pip": 0.500000,
    "kp_finger": 2.811035,
    "kv_finger": 0.276356,
    "fmax_finger": 0.328713,
    "thumb_mult": 1.150000,
    "max_finger_vel": 10.000000,
    "mu_tip": 1.249181,
    "mu_torsion": 0.004141,
    "tip_r": 0.013794,
    "mu_table": 0.757784,
    "box_mass": 0.047071,
    "kp_arm": 1302.128069,
    "kv_arm": 111.591729,
    "solref_d": 1.250000,
}


def mat_to_mj_quat(mat):
    xyzw = R.from_matrix(mat).as_quat()
    return f"{xyzw[3]:.8f} {xyzw[0]:.8f} {xyzw[1]:.8f} {xyzw[2]:.8f}"


def rpy_to_mj_quat(r_ang, p_ang, y_ang):
    return mat_to_mj_quat(R.from_euler("xyz", [r_ang, p_ang, y_ang]).as_matrix())


def project_pts(pts_w):
    pc = (pts_w - P_CAM) @ R_WC.T
    z = np.maximum(pc[:, 2], 1e-4)
    u = CAM[0] * (pc[:, 0] / z) + CAM[1]
    v = CAM[0] * (pc[:, 1] / z) + CAM[2]
    return np.stack([u, v], axis=-1)


def box_mask_analytic(dims, x, y, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    rm = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    world = (BOX_SIGNS * dims) @ rm.T + np.array([x, y, Z_TABLE])
    p2 = project_pts(world)
    hull = cv2.convexHull(p2.round().astype(np.int32))
    img = np.zeros((480, 640), dtype=np.uint8)
    cv2.fillConvexPoly(img, hull, 1)
    return img.astype(bool)


def fit_initial_box(mask_bool):
    """Fit 3D resting box orientation and (x, y, yaw) on Z_TABLE solely from frame-0 mask."""
    if not np.any(mask_bool):
        return BOX_DIMS_BASE.copy(), 0.50, 0.0, 0.0

    dt_out = cv2.distanceTransform((~mask_bool).astype(np.uint8), cv2.DIST_L2, 5)
    dt_in = cv2.distanceTransform(mask_bool.astype(np.uint8), cv2.DIST_L2, 5)
    ys, xs = np.where(mask_bool)
    ray_w = R_WC.T @ np.array([(xs.mean() - CAM[1]) / CAM[0], (ys.mean() - CAM[2]) / CAM[0], 1.0])
    hit = P_CAM + ((Z_TABLE + 0.042 - P_CAM[2]) / ray_w[2]) * ray_w

    # Three distinct vertical resting heights (yaw in [0, pi) covers planar X/Y swap continuously)
    perms = [(0, 1, 2), (0, 2, 1), (2, 1, 0)]
    best_final = (1e15, BOX_DIMS_BASE.copy(), np.array([0.50, 0.0, 0.0]))

    for perm in perms:
        dims = BOX_DIMS_BASE[list(perm)]
        best_p = [hit[0], hit[1], 0.0]
        best_c = 1e15
        for ydeg in range(0, 180, 5):
            yaw = np.deg2rad(ydeg)
            bm = box_mask_analytic(dims, hit[0], hit[1], yaw)
            c = int(np.logical_xor(bm, mask_bool).sum())
            if c < best_c:
                best_c = c
                best_p = [hit[0], hit[1], yaw]

        def obj(p, d_cur=dims):
            bm = box_mask_analytic(d_cur, p[0], p[1], p[2])
            return float(np.logical_xor(bm, mask_bool).sum()) + 0.25 * float(
                dt_out[bm & ~mask_bool].sum() + dt_in[~bm & mask_bool].sum()
            )

        res = minimize(obj, best_p, method="Powell", options={"xtol": 1e-4, "ftol": 1e-2})
        if res.fun < best_final[0]:
            best_final = (res.fun, dims, res.x)

    _, best_dims, pose = best_final
    return best_dims, float(pose[0]), float(pose[1]), float(pose[2])


def sanitize_initial_stale_arm_buffer(arm_q):
    """If the xArm SDK recorded a frozen leftover joint buffer for the first few samples
    (exact zero velocity followed by an unphysical >0.35 rad single-sample jump within 1.2s),
    back-fill that frozen prefix with the actual resting initial pose shown in first.png."""
    q = np.array(arm_q, dtype=np.float64, copy=True)
    if len(q) < 4:
        return q
    diffs = np.linalg.norm(np.diff(q[: min(len(q), 14)], axis=0), axis=1)
    if diffs[0] < 1e-6:
        k = 0
        while k < len(diffs) and diffs[k] < 1e-6:
            k += 1
        if k < min(len(diffs), 12) and diffs[k] > 0.35:
            q[: k + 1] = q[k + 1]
    return q


def decode_leap_targets(fingers_raw, cfg):
    """Gimbal-lock-free decoding of recorded (N, 16) LEAP Hand angles into physical hinge targets."""
    n = len(fingers_raw)
    out = np.zeros((n, 16), dtype=np.float64)
    qmcp0 = cfg["q_mcp0"]
    alpha_pip = cfg["alpha_pip"]
    for fi in range(3):
        v = fingers_raw[:, 4 * fi : 4 * fi + 4]
        m3 = R.from_euler("ZYX", np.stack([v[:, 0], -v[:, 1], v[:, 2]], axis=-1)).as_matrix()
        d_vec = m3[:, :, 0]
        qs_raw = np.arcsin(np.clip(d_vec[:, 1], -1.0, 1.0))
        qm_raw = np.arctan2(d_vec[:, 2], d_vec[:, 0])
        q_side = FINGER_KSPLAY * (qs_raw - FINGER_S0[fi])
        q_mcp = qm_raw + qmcp0
        q_curl = np.clip(v[:, 2] + v[:, 3], -0.2, 3.4)
        out[:, 4 * fi + 0] = q_mcp
        out[:, 4 * fi + 1] = q_side
        out[:, 4 * fi + 2] = alpha_pip * q_curl
        out[:, 4 * fi + 3] = (1.0 - alpha_pip) * q_curl

    t_raw = fingers_raw[:, 12:16]
    out[:, 12] = t_raw[:, 0] + cfg["t0_off"]
    out[:, 13] = 0.0
    out[:, 14] = np.maximum(0.0, t_raw[:, 2] - cfg["t2_off"])
    out[:, 15] = t_raw[:, 3]
    return out


def build_physics_mjcf(box_dims, box_x, box_y, box_yaw, cfg):
    box_mass = cfg["box_mass"]
    mu_tip = cfg["mu_tip"]
    mu_torsion = cfg["mu_torsion"]
    mu_table = cfg["mu_table"]
    kp_finger = cfg["kp_finger"]
    kv_finger = cfg["kv_finger"]
    fmax_finger = cfg["fmax_finger"]
    thumb_mult = cfg["thumb_mult"]
    kp_arm = cfg["kp_arm"]
    kv_arm = cfg["kv_arm"]
    tip_r = cfg["tip_r"]
    solref_d = cfg["solref_d"]
    mcp_xyz = cfg["mcp_xyz"]
    thumb_xyz = cfg["thumb_xyz"]
    finger_rz = cfg["finger_rz"]

    fovy = np.rad2deg(2.0 * np.arctan(240.0 / CAM[0]))
    xyaxes = " ".join(f"{v:.8f}" for v in np.concatenate([R_WC[0], -R_WC[1]]))
    cam_pos = " ".join(f"{v:.8f}" for v in P_CAM)

    lx, ly, lz = box_dims
    box_z = Z_TABLE + lz / 2.0 + 0.0002
    box_quat = f"{np.cos(box_yaw / 2.0):.8f} 0 0 {np.sin(box_yaw / 2.0):.8f}"

    rz_m = R.from_euler("z", finger_rz).as_matrix()
    finger_xml_parts = []
    finger_act_parts = []
    for fi in range(3):
        base_local = rz_m @ np.array([mcp_xyz[0], mcp_xyz[1] + (fi - 1) * DY_F, mcp_xyz[2]])
        bpos = " ".join(f"{v:.6f}" for v in base_local)
        bquat = mat_to_mj_quat(rz_m)
        finger_xml_parts.append(f"""
        <body name="f{fi}_base" pos="{bpos}" quat="{bquat}" gravcomp="1">
          <joint name="f{fi}_mcp_flex" type="hinge" axis="0 -1 0" range="-0.6 2.0" damping="{kv_finger}" armature="0.0008"/>
          <geom type="box" size="0.014 0.013 0.015" rgba="0.12 0.12 0.13 1" mass="0.025" contype="2" conaffinity="1"/>
          <body name="f{fi}_prox" pos="0 0 0" gravcomp="1">
            <joint name="f{fi}_mcp_side" type="hinge" axis="0 0 1" range="-0.7 0.7" damping="{kv_finger}" armature="0.0008"/>
            <geom type="capsule" fromto="0.005 0 0 0.036 0 0" size="0.0115" rgba="0.12 0.12 0.13 1" mass="0.025" contype="2" conaffinity="1" friction="{mu_tip * 0.7:.6f} 0.005 0.001"/>
            <body name="f{fi}_mid" pos="{L_PROX:.6f} 0 0" gravcomp="1">
              <joint name="f{fi}_pip" type="hinge" axis="0 -1 0" range="-0.3 1.9" damping="{kv_finger * 0.8:.6f}" armature="0.0006"/>
              <geom type="capsule" fromto="0.004 0 0 0.032 0 0" size="0.011" rgba="0.13 0.13 0.14 1" mass="0.022" contype="2" conaffinity="1" friction="{mu_tip * 0.8:.6f} 0.008 0.001"/>
              <body name="f{fi}_dist" pos="{L_MID:.6f} 0 0" gravcomp="1">
                <joint name="f{fi}_dip" type="hinge" axis="0 -1 0" range="-0.3 1.9" damping="{kv_finger * 0.7:.6f}" armature="0.0005"/>
                <geom type="box" pos="0.007 0 0" size="0.007 0.010 0.010" rgba="0.12 0.12 0.13 1" mass="0.010" contype="2" conaffinity="1"/>
                <geom name="f{fi}_tip_pad" type="capsule" fromto="0.016 0 0.001 0.034 0 0.001" size="{tip_r:.5f}" rgba="0.93 0.93 0.91 1" mass="0.012" contype="2" conaffinity="1" condim="4" friction="{mu_tip:.6f} {mu_torsion:.6f} 0.002"/>
              </body>
            </body>
          </body>
        </body>""")
        for jn in ("mcp_flex", "mcp_side", "pip", "dip"):
            finger_act_parts.append(
                f'<position name="act_f{fi}_{jn}" joint="f{fi}_{jn}" kp="{kp_finger}" forcerange="{-fmax_finger} {fmax_finger}"/>'
            )

    r_tb = R.from_rotvec(THUMB_ROTVEC).as_matrix()
    tpos = " ".join(f"{v:.6f}" for v in thumb_xyz)
    tquat = mat_to_mj_quat(r_tb)
    thumb_xml = f"""
        <body name="thumb_base" pos="{tpos}" quat="{tquat}" gravcomp="1">
          <joint name="t_cmc_swing" type="hinge" axis="0 -1 0" range="-1.5 1.5" damping="{kv_finger}" armature="0.0008"/>
          <joint name="t_cmc_opp" type="hinge" axis="0 0 1" range="-0.5 0.5" damping="{kv_finger}" armature="0.0008"/>
          <geom type="capsule" fromto="0.005 0 0 {THUMB_L1 - 0.003:.5f} 0 0" size="0.0115" rgba="0.12 0.12 0.13 1" mass="0.028" contype="2" conaffinity="1" condim="4" friction="{mu_tip * 0.9:.6f} {mu_torsion:.6f} 0.001"/>
          <body name="thumb_dist" pos="{THUMB_L1:.6f} 0 0" gravcomp="1">
            <joint name="t_mcp" type="hinge" axis="0 -1 0" range="-0.2 1.5" damping="{kv_finger * 0.8:.6f}" armature="0.0006"/>
            <joint name="t_dip" type="hinge" axis="0 -1 0" range="-0.4 0.4" damping="{kv_finger * 0.7:.6f}" armature="0.0005"/>
            <geom type="box" pos="0.007 0 0" size="0.007 0.010 0.010" rgba="0.12 0.12 0.13 1" mass="0.010" contype="2" conaffinity="1"/>
            <geom name="t_tip_pad" type="capsule" fromto="0.014 0 0 {THUMB_L2 + 0.010:.5f} 0 0" size="{tip_r * 1.05:.5f}" rgba="0.93 0.93 0.91 1" mass="0.014" contype="2" conaffinity="1" condim="4" friction="{mu_tip:.6f} {mu_torsion:.6f} 0.002"/>
          </body>
        </body>"""
    kp_t = kp_finger * thumb_mult
    fm_t = fmax_finger * thumb_mult
    for jn in ("t_cmc_swing", "t_cmc_opp", "t_mcp", "t_dip"):
        finger_act_parts.append(
            f'<position name="act_{jn}" joint="{jn}" kp="{kp_t:.5f}" forcerange="{-fm_t:.5f} {fm_t:.5f}"/>'
        )

    q_m90 = rpy_to_mj_quat(-np.pi / 2.0, 0.0, 0.0)
    q_p90 = rpy_to_mj_quat(np.pi / 2.0, 0.0, 0.0)
    arm_acts = "\n    ".join(
        f'<position name="act_arm_{k}" joint="arm_j{k}" kp="{kp_arm}" forcerange="-120 120"/>'
        for k in range(1, 8)
    )
    finger_acts = "\n    ".join(finger_act_parts)

    return f"""<mujoco model="xarm7_leap_box">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" impratio="10" cone="elliptic"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.6 0.6 0.6" specular="0.15 0.15 0.15"/>
  </visual>
  <default>
    <geom solref="0.008 {solref_d:.3f}" solimp="0.92 0.98 0.002"/>
  </default>
  <worldbody>
    <light pos="0.5 0.0 1.6" dir="-0.1 0 -1" diffuse="0.75 0.75 0.75" specular="0.2 0.2 0.2"/>
    <light pos="1.1 -0.3 0.9" dir="-0.6 0.2 -0.6" diffuse="0.4 0.4 0.4" castshadow="false"/>
    <camera name="main_cam" pos="{cam_pos}" xyaxes="{xyaxes}" fovy="{fovy:.8f}"/>
    <camera name="novel_cam" pos="0.88 -0.78 0.66" xyaxes="0.72 0.69 0 -0.31 0.32 0.895" fovy="46"/>

    <!-- White folding table surface at Z = Z_TABLE -->
    <geom name="table_top" type="box" pos="{TABLE_POS_X:.3f} {TABLE_POS_Y:.3f} {Z_TABLE - 0.025:.6f}" size="{TABLE_SX:.3f} {TABLE_SY:.3f} 0.025"
          rgba="0.88 0.89 0.90 1" contype="4" conaffinity="3" condim="4" friction="{mu_table:.6f} 0.008 0.002"/>

    <!-- Cardboard box: pure 6-DOF Newtonian free rigid body under gravity and contact/friction only -->
    <body name="cardboard_box" pos="{box_x:.6f} {box_y:.6f} {box_z:.6f}" quat="{box_quat}">
      <freejoint name="box_free"/>
      <geom name="target_box_geom" type="box" size="{lx / 2.0:.6f} {ly / 2.0:.6f} {lz / 2.0:.6f}"
            mass="{box_mass:.6f}" rgba="0.64 0.52 0.40 1"
            contype="1" conaffinity="7" condim="4" friction="{mu_tip:.6f} {mu_torsion:.6f} 0.002"/>
    </body>

    <!-- UFACTORY xArm7 mounted at (0, 0, 0.120) -->
    <body name="arm_mount" pos="0 0 0.120">
      <geom type="box" pos="0 0 0.004" size="0.065 0.065 0.004" rgba="0.72 0.73 0.75 1" contype="2" conaffinity="1"/>
      <geom type="cylinder" fromto="0 0 0.008 0 0 0.095" size="0.046" rgba="0.76 0.77 0.79 1" contype="2" conaffinity="1"/>
      <geom type="cylinder" fromto="0 0 0.095 0 0 0.18" size="0.046" rgba="0.93 0.94 0.95 1" contype="2" conaffinity="1"/>
      <body name="link1" pos="0 0 0.267" gravcomp="1">
        <joint name="arm_j1" type="hinge" axis="0 0 1" damping="{kv_arm:.4f}" armature="0.5"/>
        <geom type="capsule" fromto="0 0 -0.09 0 0 0.01" size="0.046" rgba="0.93 0.94 0.95 1" mass="1.5" contype="2" conaffinity="1"/>
        <body name="link2" pos="0 0 0" quat="{q_m90}" gravcomp="1">
          <joint name="arm_j2" type="hinge" axis="0 0 1" damping="{kv_arm:.4f}" armature="0.5"/>
          <geom type="capsule" fromto="0 0 -0.02 0 -0.28 0" size="0.044" rgba="0.93 0.94 0.95 1" mass="1.5" contype="2" conaffinity="1"/>
          <body name="link3" pos="0 -0.293 0" quat="{q_p90}" gravcomp="1">
            <joint name="arm_j3" type="hinge" axis="0 0 1" damping="{kv_arm:.4f}" armature="0.4"/>
            <geom type="capsule" fromto="0 0 -0.04 0.0525 0 0" size="0.042" rgba="0.93 0.94 0.95 1" mass="1.2" contype="2" conaffinity="1"/>
            <body name="link4" pos="0.0525 0 0" quat="{q_p90}" gravcomp="1">
              <joint name="arm_j4" type="hinge" axis="0 0 1" damping="{kv_arm:.4f}" armature="0.4"/>
              <geom type="capsule" fromto="0 0 0 0.0775 -0.32 0" size="0.039" rgba="0.93 0.94 0.95 1" mass="1.2" contype="2" conaffinity="1"/>
              <body name="link5" pos="0.0775 -0.3425 0" quat="{q_p90}" gravcomp="1">
                <joint name="arm_j5" type="hinge" axis="0 0 1" damping="{kv_arm * 0.7:.4f}" armature="0.25"/>
                <geom type="sphere" pos="0 0 0" size="0.039" rgba="0.93 0.94 0.95 1" mass="0.8" contype="2" conaffinity="1"/>
                <body name="link6" pos="0 0 0" quat="{q_p90}" gravcomp="1">
                  <joint name="arm_j6" type="hinge" axis="0 0 1" damping="{kv_arm * 0.6:.4f}" armature="0.2"/>
                  <geom type="capsule" fromto="0 0 0 0.076 0.055 0" size="0.037" rgba="0.93 0.94 0.95 1" mass="0.7" contype="2" conaffinity="1"/>
                  <body name="link7" pos="0.076 0.097 0" quat="{q_m90}" gravcomp="1">
                    <joint name="arm_j7" type="hinge" axis="0 0 1" damping="{kv_arm * 0.5:.4f}" armature="0.15"/>
                    <geom type="cylinder" fromto="0 0 -0.042 0 0 0.0" size="0.0375" rgba="0.75 0.76 0.78 1" mass="0.35" contype="2" conaffinity="1"/>
                    <geom name="leap_palm" type="box" pos="0.025 0.012 0.018" size="0.042 0.056 0.016"
                          rgba="0.10 0.10 0.11 1" mass="0.22" contype="2" conaffinity="1" condim="4" friction="{mu_tip * 0.8:.6f} 0.01 0.001"/>
                    {''.join(finger_xml_parts)}
                    {thumb_xml}
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    {arm_acts}
    {finger_acts}
  </actuator>
</mujoco>"""


# ---------------------------------------------------------------------------
# Visual texture & 3D lab scene synthesis for --render (zero physics impact)
# ---------------------------------------------------------------------------

def _encode_png(bgr):
    return cv2.imencode(".png", np.clip(bgr, 0, 255).astype(np.uint8))[1].tobytes()


def _adjust_light(bgr, gain=1.26):
    return np.clip(bgr.astype(np.float32) / gain, 0, 255).astype(np.uint8)


def _cubemap_front_grid(sx, sy, res):
    cols = np.arange(res, dtype=np.float64)
    rows = np.arange(res, dtype=np.float64)
    xl = -sx + 2.0 * sx * (cols + 0.5) / res
    yl = +sy - 2.0 * sy * (rows + 0.5) / res
    return np.meshgrid(xl, yl)


def build_render_assets(first_bgr, mask_box_bool, robot_occ_bool, box_dims, bx, by, byaw):
    assets = {}
    h_img, w_img = first_bgr.shape[:2]

    # 1. Perspective-unprojected table texture (removing box/hand footprint & completing blue tape square)
    res_t = 512
    box_occ_2d = cv2.dilate(mask_box_bool.astype(np.uint8), np.ones((27, 27), np.uint8)) > 0
    rob_occ_2d = cv2.dilate(robot_occ_bool.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    occ_2d = (box_occ_2d | rob_occ_2d).astype(np.uint8) * 255

    x_loc, y_loc = _cubemap_front_grid(TABLE_SX, TABLE_SY, res_t)
    xw = TABLE_POS_X + x_loc
    yw = TABLE_POS_Y + y_loc
    zw = np.full_like(xw, Z_TABLE)
    uv = project_pts(np.stack([xw, yw, zw], axis=-1).reshape(-1, 3)).reshape(res_t, res_t, 2).astype(np.float32)
    map_u, map_v = uv[:, :, 0], uv[:, :, 1]
    in_bounds = (map_u >= 4) & (map_u <= w_img - 5) & (map_v >= 4) & (map_v <= h_img - 5)

    tex_raw = cv2.remap(first_bgr, map_u, map_v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    occ_tex = cv2.remap(occ_2d, map_u, map_v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=255) > 0
    box_occ_tex = cv2.remap(
        box_occ_2d.astype(np.uint8) * 255, map_u, map_v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    ) > 0

    b_ch = tex_raw[:, :, 0].astype(np.int16)
    g_ch = tex_raw[:, :, 1].astype(np.int16)
    r_ch = tex_raw[:, :, 2].astype(np.int16)
    is_blue_raw = ((b_ch - r_ch) > 28) & (b_ch > 105)
    # Also reject any dark shadow/cable pixels on the white table interior
    is_dark_artifact = (~is_blue_raw) & ((r_ch < 145) | (g_ch < 145) | (b_ch < 145))
    invalid = occ_tex | (~in_bounds) | is_dark_artifact
    is_blue = (~invalid) & is_blue_raw

    clean_white = (~invalid) & (~is_blue) & (r_ch > 150) & (g_ch > 150) & (b_ch > 150)
    med_white = np.median(tex_raw[clean_white], axis=0).astype(np.uint8) if clean_white.sum() > 200 else np.array([226, 223, 220], dtype=np.uint8)

    white_only = tex_raw.copy()
    white_only[invalid | is_blue] = med_white
    smooth_bg = cv2.GaussianBlur(white_only, (65, 65), 22.0)

    tex = tex_raw.copy()
    tex[invalid] = smooth_bg[invalid]

    center_zone = (xw > 0.36) & (xw < 0.65) & (yw > -0.16) & (yw < 0.16)
    blue_center = is_blue & center_zone
    if blue_center.sum() > 80:
        blue_bgr = np.median(tex_raw[blue_center], axis=0).astype(np.uint8)
        xs_b, ys_b = xw[blue_center], yw[blue_center]
        x_lo, x_hi = np.percentile(xs_b, 1.5), np.percentile(xs_b, 98.5)
        y_lo, y_hi = np.percentile(ys_b, 1.5), np.percentile(ys_b, 98.5)
        if (x_hi - x_lo) > 0.13:
            if (y_hi - y_lo) < 0.13:
                span = x_hi - x_lo
                if abs(y_lo) > abs(y_hi):
                    y_hi = y_lo + span
                else:
                    y_lo = y_hi - span
            tw = 0.0085
            on_x = ((np.abs(xw - x_lo) < tw) | (np.abs(xw - x_hi) < tw)) & (yw >= y_lo - tw) & (yw <= y_hi + tw)
            on_y = ((np.abs(yw - y_lo) < tw) | (np.abs(yw - y_hi) < tw)) & (xw >= x_lo - tw) & (xw <= x_hi + tw)
            tex[(on_x | on_y) & box_occ_tex] = blue_bgr

    assets["table_top.png"] = _encode_png(_adjust_light(tex, gain=1.26))
    assets["table_side.png"] = _encode_png(_adjust_light(np.full((res_t, res_t, 3), med_white, dtype=np.uint8), gain=1.26))

    # 2. Cardboard box 6-face cubemap (top face + barcode label unprojected from first.png, folded seam on bottom)
    res_b = 256
    lx, ly, lz = box_dims
    c, s = np.cos(byaw), np.sin(byaw)
    rm = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    center = np.array([bx, by, Z_TABLE + lz / 2.0])
    xb_l, yb_l = _cubemap_front_grid(0.485 * lx, 0.485 * ly, res_b)
    zb_l = np.full_like(xb_l, 0.5 * lz)
    p_top = np.stack([xb_l, yb_l, zb_l], axis=-1).reshape(-1, 3) @ rm.T + center
    uv_top = project_pts(p_top).reshape(res_b, res_b, 2).astype(np.float32)
    top_bgr = cv2.remap(first_bgr, uv_top[:, :, 0], uv_top[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    gray_top = cv2.cvtColor(top_bgr, cv2.COLOR_BGR2GRAY)
    card_mask = (gray_top < 178) & (gray_top > 65)
    card_bgr = np.median(top_bgr[card_mask], axis=0).astype(np.float32) if card_mask.sum() > 100 else np.array([110.0, 140.0, 168.0], dtype=np.float32)

    rng = np.random.default_rng(12345)
    bot = np.clip(card_bgr + rng.normal(0.0, 2.2, size=(res_b, res_b, 1)), 0, 255).astype(np.uint8)
    seam_col = tuple(int(max(0, v * 0.72)) for v in card_bgr)
    crease_col = tuple(int(max(0, v * 0.84)) for v in card_bgr)
    mid = res_b // 2
    if lx >= ly:
        cv2.line(bot, (0, mid), (res_b - 1, mid), seam_col, 2, cv2.LINE_AA)
        d_px = int(0.26 * res_b)
        cv2.line(bot, (0, mid - d_px), (d_px, mid), crease_col, 1, cv2.LINE_AA)
        cv2.line(bot, (0, mid + d_px), (d_px, mid), crease_col, 1, cv2.LINE_AA)
        cv2.line(bot, (res_b - 1, mid - d_px), (res_b - 1 - d_px, mid), crease_col, 1, cv2.LINE_AA)
        cv2.line(bot, (res_b - 1, mid + d_px), (res_b - 1 - d_px, mid), crease_col, 1, cv2.LINE_AA)
    else:
        cv2.line(bot, (mid, 0), (mid, res_b - 1), seam_col, 2, cv2.LINE_AA)

    side = np.clip(card_bgr + rng.normal(0.0, 2.0, size=(res_b, res_b, 1)), 0, 255).astype(np.uint8)
    cv2.rectangle(side, (1, 1), (res_b - 2, res_b - 2), crease_col, 1)

    assets["box_top.png"] = _encode_png(_adjust_light(top_bgr, gain=1.24))
    assets["box_bot.png"] = _encode_png(_adjust_light(bot, gain=1.20))
    assets["box_side.png"] = _encode_png(_adjust_light(side, gain=1.18))

    # 3. Studio pleated curtain & left oak workbench textures
    w_tex = 256
    xs = np.linspace(0, 2.0 * np.pi * 12.0, w_tex, dtype=np.float32)
    pleat = 0.5 + 0.5 * np.sin(xs) + 0.20 * np.sin(2.6 * xs + 0.5)
    curt = np.stack([
        np.tile(18.0 + 34.0 * pleat, (w_tex, 1)),
        np.tile(15.0 + 27.0 * pleat, (w_tex, 1)),
        np.tile(15.0 + 24.0 * pleat, (w_tex, 1)),
    ], axis=-1)
    assets["curtain.png"] = _encode_png(_adjust_light(np.clip(curt, 0, 255).astype(np.uint8), gain=1.15))

    roi = first_bgr[280:410, 15:95]
    wood_mask = (roi[:, :, 2] > 120) & (roi[:, :, 2] > roi[:, :, 0] + 18)
    wbgr = np.median(roi[wood_mask], axis=0).astype(np.float32) if wood_mask.sum() > 100 else np.array([128.0, 166.0, 194.0], dtype=np.float32)
    streaks = cv2.GaussianBlur(rng.normal(0.0, 11.0, size=(w_tex, w_tex)).astype(np.float32), (3, 45), 0)
    fine = cv2.GaussianBlur(rng.normal(0.0, 5.0, size=(w_tex, w_tex)).astype(np.float32), (1, 19), 0)
    wood = np.clip(wbgr + (streaks + fine)[:, :, None] * np.array([0.75, 0.90, 1.05]), 0, 255).astype(np.uint8)
    assets["wood.png"] = _encode_png(_adjust_light(wood, gain=1.24))
    return assets


def enhance_xml_for_render(xml):
    """Add visual-only textures, curved xArm7 L-link housings, and 3D lab surroundings in group 1."""
    import re

    asset_block = """  <asset>
    <texture name="table_cube" type="cube" filefront="table_top.png" fileback="table_side.png"
             fileleft="table_side.png" fileright="table_side.png" fileup="table_side.png" filedown="table_side.png"/>
    <material name="table_mat" texture="table_cube" specular="0.05" shininess="0.12" reflectance="0"/>
    <texture name="box_cube" type="cube" filefront="box_top.png" fileback="box_bot.png"
             fileleft="box_side.png" fileright="box_side.png" fileup="box_side.png" filedown="box_side.png"/>
    <material name="box_mat" texture="box_cube" specular="0.04" shininess="0.08" reflectance="0"/>
    <texture name="curtain_tex" type="2d" file="curtain.png"/>
    <material name="curtain_mat" texture="curtain_tex" texrepeat="3 1" specular="0.12" shininess="0.22"/>
    <texture name="wood_tex" type="2d" file="wood.png"/>
    <material name="wood_mat" texture="wood_tex" texrepeat="2 2" specular="0.08" shininess="0.18"/>
  </asset>
  <worldbody>"""
    xml = xml.replace("  <worldbody>", asset_block, 1)

    xml = xml.replace('name="table_top" type="box"', 'name="table_top" type="box" material="table_mat"')
    xml = re.sub(r'(name="table_top"[^>]*?)\s+rgba="[^"]+"', r"\1", xml)
    xml = xml.replace('name="target_box_geom" type="box"', 'name="target_box_geom" type="box" material="box_mat"')
    xml = re.sub(r'(name="target_box_geom"[^>]*?)\s+rgba="[^"]+"', r"\1", xml)

    env_xml = f"""
    <geom name="bg_curtain" type="box" pos="-0.38 0.0 0.56" size="0.01 1.35 0.72" material="curtain_mat" group="1" contype="0" conaffinity="0"/>
    <geom name="floor_dark" type="box" pos="0.35 0.0 -0.02" size="1.20 1.40 0.01" rgba="0.10 0.10 0.11 1" group="1" contype="0" conaffinity="0"/>
    <geom name="oak_bench" type="box" pos="0.38 -0.68 {Z_TABLE - 0.029:.6f}" size="0.46 0.28 0.024" material="wood_mat" group="1" contype="0" conaffinity="0"/>
    <geom type="cylinder" fromto="0.02 -0.32 0.0 0.02 -0.32 {Z_TABLE - 0.04:.4f}" size="0.016" rgba="0.28 0.29 0.31 1" group="1" contype="0" conaffinity="0"/>
    <geom type="cylinder" fromto="0.02  0.32 0.0 0.02  0.32 {Z_TABLE - 0.04:.4f}" size="0.016" rgba="0.28 0.29 0.31 1" group="1" contype="0" conaffinity="0"/>
    <geom type="cylinder" fromto="0.76 -0.32 0.0 0.76 -0.32 {Z_TABLE - 0.04:.4f}" size="0.016" rgba="0.28 0.29 0.31 1" group="1" contype="0" conaffinity="0"/>
    <geom type="cylinder" fromto="0.76  0.32 0.0 0.76  0.32 {Z_TABLE - 0.04:.4f}" size="0.016" rgba="0.28 0.29 0.31 1" group="1" contype="0" conaffinity="0"/>
    <geom type="box" pos="0.36 0.455 {Z_TABLE - 0.015:.4f}" size="0.52 0.022 0.022" rgba="0.62 0.64 0.67 1" group="1" contype="0" conaffinity="0"/>
    <geom type="box" pos="0.36 0.545 {Z_TABLE - 0.015:.4f}" size="0.52 0.022 0.022" rgba="0.56 0.58 0.61 1" group="1" contype="0" conaffinity="0"/>
    <geom type="box" pos="0.00 0.430 0.52" size="0.022 0.022 0.40" rgba="0.70 0.72 0.75 1" group="1" contype="0" conaffinity="0"/>
    <geom type="box" pos="0.30 0.535 {Z_TABLE + 0.055:.4f}" size="0.135 0.062 0.048" rgba="0.58 0.60 0.63 1" group="1" contype="0" conaffinity="0"/>
    <geom type="box" pos="0.436 0.535 {Z_TABLE + 0.048:.4f}" size="0.003 0.052 0.036" rgba="0.82 0.83 0.85 1" group="1" contype="0" conaffinity="0"/>
    <geom type="cylinder" fromto="0.36 0.565 {Z_TABLE + 0.103:.4f} 0.36 0.565 {Z_TABLE + 0.112:.4f}" size="0.016" rgba="0.88 0.76 0.12 1" group="1" contype="0" conaffinity="0"/>
    <geom type="cylinder" fromto="0.36 0.565 {Z_TABLE + 0.112:.4f} 0.36 0.565 {Z_TABLE + 0.125:.4f}" size="0.014" rgba="0.84 0.14 0.14 1" group="1" contype="0" conaffinity="0"/>"""
    xml = xml.replace("<!-- White folding table surface at Z = Z_TABLE -->", env_xml + "\n    <!-- White folding table surface at Z = Z_TABLE -->", 1)

    pre_l7, post_l7 = xml.split('<body name="link7"', 1)
    arm_start, arm_part = pre_l7.split('<body name="arm_mount"', 1)
    arm_part = arm_part.replace('contype="2" conaffinity="1"/>', 'group="2" contype="2" conaffinity="1"/>')
    xml = arm_start + '<body name="arm_mount"' + arm_part + '<body name="link7"' + post_l7

    g1 = 'group="1" contype="0" conaffinity="0" mass="0"'
    white = 'rgba="0.95 0.96 0.97 1"'
    silver = 'rgba="0.70 0.72 0.75 1"'
    metal = 'rgba="0.75 0.76 0.79 1"'

    xml = xml.replace(
        '<body name="arm_mount" pos="0 0 0.120">',
        f"""<body name="arm_mount" pos="0 0 0.120">
      <geom type="box" pos="0 0 0.004" size="0.066 0.066 0.004" {metal} {g1}/>
      <geom type="cylinder" fromto=" 0.054  0.054 0.006  0.054  0.054 0.012" size="0.0045" rgba="0.25 0.26 0.28 1" {g1}/>
      <geom type="cylinder" fromto=" 0.054 -0.054 0.006  0.054 -0.054 0.012" size="0.0045" rgba="0.25 0.26 0.28 1" {g1}/>
      <geom type="cylinder" fromto="-0.054  0.054 0.006 -0.054  0.054 0.012" size="0.0045" rgba="0.25 0.26 0.28 1" {g1}/>
      <geom type="cylinder" fromto="-0.054 -0.054 0.006 -0.054 -0.054 0.012" size="0.0045" rgba="0.25 0.26 0.28 1" {g1}/>
      <geom type="cylinder" fromto="0 0 0.008 0 0 0.118" size="0.0465" {metal} {g1}/>
      <geom type="cylinder" fromto="0 0 0.118 0 0 0.150" size="0.0472" {silver} {g1}/>
      <geom type="cylinder" fromto="0 0 0.150 0 0 0.205" size="0.0462" {white} {g1}/>""",
        1,
    )
    xml = xml.replace(
        '<joint name="arm_j1"',
        f"""<geom type="cylinder" fromto="0 0 -0.062 0 0 0.005" size="0.0462" {white} {g1}/>
        <geom type="capsule" fromto="0 -0.010 0 0 0.062 0" size="0.0455" {white} {g1}/>
        <geom type="cylinder" fromto="0 0.006 0 0 0.030 0" size="0.0468" {silver} {g1}/>
        <joint name="arm_j1" """,
        1,
    )
    xml = xml.replace(
        '<joint name="arm_j2"',
        f"""<geom type="capsule" fromto="0 0 -0.038 0 -0.105 -0.025" size="0.0445" {white} {g1}/>
          <geom type="capsule" fromto="0 -0.105 -0.025 0 -0.200 0" size="0.0435" {white} {g1}/>
          <geom type="cylinder" fromto="0 -0.200 0 0 -0.232 0" size="0.0442" {silver} {g1}/>
          <geom type="capsule" fromto="0 -0.232 0 0 -0.290 0" size="0.0430" {white} {g1}/>
          <joint name="arm_j2" """,
        1,
    )
    xml = xml.replace(
        '<joint name="arm_j3"',
        f"""<geom type="capsule" fromto="0 0 -0.010 0.0525 0 -0.020" size="0.0425" {white} {g1}/>
            <geom type="capsule" fromto="0.0525 -0.010 0 0.0525 0.058 0" size="0.0425" {white} {g1}/>
            <joint name="arm_j3" """,
        1,
    )
    xml = xml.replace(
        '<joint name="arm_j4"',
        f"""<geom type="cylinder" fromto="0 0 0.005 0 0 0.030" size="0.0430" {silver} {g1}/>
              <geom type="capsule" fromto="0 0 0.030 0.0775 -0.105 0.018" size="0.0405" {white} {g1}/>
              <geom type="capsule" fromto="0.0775 -0.105 0.018 0.0775 -0.185 0" size="0.0395" {white} {g1}/>
              <geom type="cylinder" fromto="0.0775 -0.185 0 0.0775 -0.215 0" size="0.0402" {silver} {g1}/>
              <geom type="capsule" fromto="0.0775 -0.215 0 0.0775 -0.340 0" size="0.0390" {white} {g1}/>
              <joint name="arm_j4" """,
        1,
    )
    xml = xml.replace(
        '<joint name="arm_j5"',
        f"""<geom type="capsule" fromto="0 -0.050 0 0 0.010 0" size="0.0392" {white} {g1}/>
                <joint name="arm_j5" """,
        1,
    )
    xml = xml.replace(
        '<joint name="arm_j6"',
        f"""<geom type="cylinder" fromto="0 0 -0.028 0 0 -0.004" size="0.0395" {silver} {g1}/>
                  <geom type="capsule" fromto="0 0 -0.025 0.076 0.032 0" size="0.0380" {white} {g1}/>
                  <geom type="cylinder" fromto="0.076 0.025 0 0.076 0.056 0" size="0.0378" {white} {g1}/>
                  <joint name="arm_j6" """,
        1,
    )
    xml = xml.replace(
        '<joint name="arm_j7"',
        f"""<geom type="box" pos="-0.018 0.052 -0.024" size="0.016 0.028 0.003" rgba="0.55 0.56 0.58 1" {g1}/>
                    <joint name="arm_j7" """,
        1,
    )
    xml = xml.replace(
        '<headlight ambient="0.45 0.45 0.45" diffuse="0.6 0.6 0.6" specular="0.15 0.15 0.15"/>',
        '<headlight ambient="0.52 0.52 0.52" diffuse="0.30 0.30 0.30" specular="0.08 0.08 0.08"/>',
    )
    xml = xml.replace(
        '<light pos="0.5 0.0 1.6" dir="-0.1 0 -1" diffuse="0.75 0.75 0.75" specular="0.2 0.2 0.2"/>',
        '<light pos="0.5 0.0 1.6" dir="-0.1 0 -1" diffuse="0.48 0.48 0.48" specular="0.12 0.12 0.12"/>',
    )
    return xml


def run_simulation(in_dir, out_dir, do_render=False):
    os.makedirs(out_dir, exist_ok=True)
    mask_path = os.path.join(in_dir, "mask_box.png")
    first_path = os.path.join(in_dir, "first.png")
    robot_path = os.path.join(in_dir, "robot.npz")

    mask0_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask0_img is None:
        raise FileNotFoundError(f"Missing mask_box.png in {in_dir}")
    mask0 = mask0_img > 127

    robot = np.load(robot_path)
    t_arr = np.asarray(robot["t"], dtype=np.float64)
    arm_q = sanitize_initial_stale_arm_buffer(robot["joints"])
    leap_q = decode_leap_targets(np.asarray(robot["fingers"], dtype=np.float64), PHYS_PARAMS)

    box_dims, bx, by, byaw = fit_initial_box(mask0)
    base_xml = build_physics_mjcf(box_dims, bx, by, byaw, PHYS_PARAMS)

    seg_opt = mujoco.MjvOption()
    rgb_opt = mujoco.MjvOption()

    if not do_render:
        model = mujoco.MjModel.from_xml_string(base_xml)
        seg_opt.geomgroup[:] = [1, 0, 1, 0, 0, 0]
    else:
        first_bgr = cv2.imread(first_path, cv2.IMREAD_COLOR)
        if first_bgr is None:
            first_bgr = np.full((480, 640, 3), 210, dtype=np.uint8)
        # Obtain frame-0 robot silhouette for clean shadow/hand-free table unprojection
        m_tmp = mujoco.MjModel.from_xml_string(base_xml)
        d_tmp = mujoco.MjData(m_tmp)
        d_tmp.qpos[7:14] = arm_q[0]
        d_tmp.qpos[14:30] = leap_q[0]
        mujoco.mj_forward(m_tmp, d_tmp)
        r_tmp = mujoco.Renderer(m_tmp, 480, 640)
        r_tmp.enable_segmentation_rendering()
        r_tmp.update_scene(d_tmp, camera="main_cam")
        s0 = r_tmp.render()[:, :, 0]
        r_tmp.close()
        bgid_tmp = mujoco.mj_name2id(m_tmp, mujoco.mjtObj.mjOBJ_GEOM, "target_box_geom")
        tgid_tmp = mujoco.mj_name2id(m_tmp, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
        robot_occ_f0 = (s0 >= 0) & (s0 != tgid_tmp) & (s0 != bgid_tmp)

        assets = build_render_assets(first_bgr, mask0, robot_occ_f0, box_dims, bx, by, byaw)
        ren_xml = enhance_xml_for_render(base_xml)
        model = mujoco.MjModel.from_xml_string(ren_xml, assets=assets)
        seg_opt.geomgroup[:] = [1, 0, 1, 0, 0, 0]
        rgb_opt.geomgroup[:] = [1, 1, 0, 0, 0, 0]

    data = mujoco.MjData(model)
    box_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "target_box_geom")

    n_frames = len(t_arr)
    pred_masks = np.zeros((n_frames, 480, 640), dtype=bool)
    if n_frames == 0:
        np.savez_compressed(os.path.join(out_dir, "masks.npz"), box=pred_masks)
        return

    data.qpos[7:14] = arm_q[0]
    data.qpos[14:30] = leap_q[0]
    ctrl_cur = np.concatenate([arm_q[0], leap_q[0]]).copy()
    data.ctrl[:] = ctrl_cur
    mujoco.mj_forward(model, data)

    seg_renderer = mujoco.Renderer(model, 480, 640)
    seg_renderer.enable_segmentation_rendering()

    rgb_renderer = None
    cam_writer = None
    nov_writer = None
    if do_render:
        rgb_renderer = mujoco.Renderer(model, 480, 640)
        writer_kw = dict(
            fps=10,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=1,
            ffmpeg_params=["-threads", "1", "-preset", "fast", "-crf", "20"],
        )
        cam_writer = imageio.get_writer(os.path.join(out_dir, "camera.mp4"), **writer_kw)
        nov_writer = imageio.get_writer(os.path.join(out_dir, "novel.mp4"), **writer_kw)

    dt_sim = model.opt.timestep
    max_df = PHYS_PARAMS["max_finger_vel"] * dt_sim

    try:
        for idx in range(n_frames):
            if idx > 0:
                dt_frame = float(t_arr[idx] - t_arr[idx - 1])
                if dt_frame > 0.0:
                    n_sub = max(1, int(round(dt_frame / dt_sim)))
                    qp = np.concatenate([arm_q[idx - 1], leap_q[idx - 1]])
                    qc = np.concatenate([arm_q[idx], leap_q[idx]])
                    for s in range(1, n_sub + 1):
                        a = s / n_sub
                        tgt = (1.0 - a) * qp + a * qc
                        ctrl_cur[:7] = tgt[:7]
                        ctrl_cur[7:] += np.clip(tgt[7:] - ctrl_cur[7:], -max_df, max_df)
                        data.ctrl[:] = ctrl_cur
                        mujoco.mj_step(model, data)
                else:
                    ctrl_cur[:7] = arm_q[idx]
                    ctrl_cur[7:] = leap_q[idx]
                    data.ctrl[:] = ctrl_cur
                    mujoco.mj_forward(model, data)

            seg_renderer.update_scene(data, camera="main_cam", scene_option=seg_opt)
            pred_masks[idx] = seg_renderer.render()[:, :, 0] == box_gid

            if do_render:
                rgb_renderer.update_scene(data, camera="main_cam", scene_option=rgb_opt)
                cam_writer.append_data(rgb_renderer.render())
                rgb_renderer.update_scene(data, camera="novel_cam", scene_option=rgb_opt)
                nov_writer.append_data(rgb_renderer.render())
    finally:
        seg_renderer.close()
        if rgb_renderer is not None:
            rgb_renderer.close()
        if cam_writer is not None:
            cam_writer.close()
        if nov_writer is not None:
            nov_writer.close()

    np.savez_compressed(os.path.join(out_dir, "masks.npz"), box=pred_masks)


def main():
    parser = argparse.ArgumentParser(description="Simulate xArm7 + LEAP Hand cardboard box manipulation.")
    parser.add_argument("in_dir", help="Input directory containing first.png, mask_box.png, robot.npz")
    parser.add_argument("out_dir", help="Output directory for masks.npz (and camera.mp4, novel.mp4 with --render)")
    parser.add_argument("--render", action="store_true", help="Also render camera.mp4 and novel.mp4 at 10 FPS")
    args = parser.parse_args()
    run_simulation(args.in_dir, args.out_dir, do_render=args.render)


if __name__ == "__main__":
    main()
