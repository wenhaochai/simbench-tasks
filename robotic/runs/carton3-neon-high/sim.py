#!/usr/bin/env python3
"""Physically-based MuJoCo simulator of the xArm7 + LEAP Hand box-flipping scene.

Usage:
    python sim.py IN OUT [--render]
"""
import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import imageio_ffmpeg
import mujoco
import numpy as np
from scipy.optimize import minimize

# ---------------------------------------------------------------------------
# Calibrated scene, camera, geometry, kinematic, and physical constants
# ---------------------------------------------------------------------------

# Static camera intrinsics and extrinsics (world -> OpenCV camera frame)
F_CAM = 509.7712561919657
CX_CAM = 325.4481969885453
CY_CAM = 263.8255303529063
RVEC_CAM = np.array([1.46466825, 1.54347655, -0.97287442], dtype=float)
TVEC_CAM = np.array([-1.65989416e-04, 1.68627610e-01, 1.60973491e+00], dtype=float)
R_CAM, _ = cv2.Rodrigues(RVEC_CAM)
CAM_POS = -R_CAM.T @ TVEC_CAM

# Cardboard box dimensions (m) and tabletop height (m) in arm base frame (z up)
BOX_L = np.array([0.15865255, 0.10275828, 0.10582763], dtype=float)
Z_TABLE = 0.11926818

# Base LEAP Hand palm-to-flange mount [x, y, z, rx, ry, rz] and thumb CMC mount
P_MOUNT_BASE = np.array(
    [0.02642672, -0.00026119, 0.04000416, -0.00053627, 0.13208217, -0.01129405],
    dtype=float,
)
TH_CMC_BASE = np.array(
    [-0.04377904, -0.05977240, -0.01229934, 0.90205036, -0.23147601, -0.02000632, 1.60414540],
    dtype=float,
)

# Fitted physical & calibration parameters (robust multi-perturbation system ID)
PARAMS = {
    "d_px": +0.0018192933,
    "d_py": -0.0118129168,
    "d_pz": +0.0087444219,
    "d_rrx": +0.0552671204,
    "d_rry": +0.0530169452,
    "d_rrz": -0.0001731368,
    "d_tx": -0.0120000000,
    "d_ty": -0.0077189105,
    "d_tz": +0.0028865147,
    "d_trx": +0.0778440315,
    "d_try": -0.0672201352,
    "d_q2off": +0.0023989058,
    "j1_off": -0.1033469827,
    "j3_pip": +0.5621784519,
    "j3_dip": +0.3620558742,
    "kp_f": +4.9910725754,
    "fr_f": +1.8445779097,
    "damp_f": +0.0775597891,
    "dt_cam": +0.0903712514,
    "dt_fing": +0.1374732622,
    "tau_fing": +0.0102713091,
    "mu_tip": +1.6829147254,
    "mu_palm": +0.2322172088,
    "mu_tab": +0.6840087321,
    "sol_t": +0.0219814189,
    "tip_r": +0.0147796377,
    "box_mass": +0.0800000000,
    "inertia_sc": +1.5961828583,
}


def rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def mat_to_quat_str(R):
    q = np.zeros(4, dtype=float)
    mujoco.mju_mat2Quat(q, R.ravel())
    return f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}"


def fit_init_box_pose(mask_bool, first_bgr=None):
    """Estimate the box's initial 3D resting pose (pos, quat) on the table from frame 0."""
    ys, xs = np.where(mask_bool)
    if len(xs) < 20:
        return np.array([0.55, 0.02, Z_TABLE + BOX_L[2] / 2.0]), np.array([1.0, 0.0, 0.0, 0.0])

    u0 = max(0, int(xs.min()) - 25)
    u1 = min(640, int(xs.max()) + 25)
    v0 = max(0, int(ys.min()) - 25)
    v1 = min(480, int(ys.max()) + 25)
    w, h = u1 - u0, v1 - v0
    gm = mask_bool[v0:v1, u0:u1]
    dt_out = cv2.distanceTransform((~gm).astype(np.uint8), cv2.DIST_L2, 3)
    dt_in = cv2.distanceTransform(gm.astype(np.uint8), cv2.DIST_L2, 3)

    u_c, v_c = float(xs.mean()), float(ys.mean())
    d_w = R_CAM.T @ np.array([(u_c - CX_CAM) / F_CAM, (v_c - CY_CAM) / F_CAM, 1.0])

    best = None
    candidates = [
        ("flat", BOX_L, np.eye(3)),
        ("side", np.array([BOX_L[0], BOX_L[2], BOX_L[1]]), rx(np.pi / 2.0)),
        ("stand", np.array([BOX_L[1], BOX_L[2], BOX_L[0]]), ry(np.pi / 2.0)),
    ]
    for orient, dims, rot_base in candidates:
        s = (Z_TABLE + dims[2] / 2.0 - CAM_POS[2]) / d_w[2]
        p_init = CAM_POS + s * d_w
        hx, hy, hz = dims / 2.0
        corners = np.array(
            [[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
            dtype=float,
        )

        def eval_q(q):
            cc, ss = np.cos(q[2]), np.sin(q[2])
            Rz = np.array([[cc, -ss, 0.0], [ss, cc, 0.0], [0.0, 0.0, 1.0]])
            pts = corners @ Rz.T + np.array([q[0], q[1], Z_TABLE + hz])
            Xc = pts @ R_CAM.T + TVEC_CAM
            uv = np.column_stack(
                [F_CAM * Xc[:, 0] / Xc[:, 2] + CX_CAM - u0, F_CAM * Xc[:, 1] / Xc[:, 2] + CY_CAM - v0]
            )
            hull = cv2.convexHull(uv.astype(np.float32)).astype(np.int32)
            pm = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(pm, hull, 1)
            pm_b = pm.astype(bool)
            inter = int(np.sum(pm_b & gm))
            union = int(np.sum(pm_b | gm))
            fp = pm_b & ~gm
            fn = gm & ~pm_b
            dl = float(dt_out[fp].sum() + dt_in[fn].sum()) / max(1, int(gm.sum()))
            return (1.0 - inter / max(1, union)) + 0.1 * dl

        b0 = (1e9, None)
        for yaw0 in np.linspace(-np.pi / 2.0, np.pi / 2.0, 16, endpoint=False):
            q0 = np.array([p_init[0], p_init[1], yaw0], dtype=float)
            val = eval_q(q0)
            if val < b0[0]:
                b0 = (val, q0)
        res = minimize(eval_q, b0[1], method="Nelder-Mead", options={"maxiter": 200, "xatol": 1e-4})
        if best is None or res.fun < best[0]:
            pos = np.array([res.x[0], res.x[1], Z_TABLE + hz], dtype=float)
            yaw = float(res.x[2])
            # Cosmetics only: pick between symmetric yaw and yaw+pi to align visual label patch
            if first_bgr is not None and orient == "flat":
                gray = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2GRAY)
                scores_lbl = []
                for y_try in (yaw, yaw + np.pi):
                    p_lbl = rz(y_try) @ np.array([0.025, 0.005, hz]) + pos
                    xc = R_CAM @ p_lbl + TVEC_CAM
                    uu = int(round(F_CAM * xc[0] / xc[2] + CX_CAM))
                    vv = int(round(F_CAM * xc[1] / xc[2] + CY_CAM))
                    patch = gray[max(0, vv - 4) : min(480, vv + 5), max(0, uu - 4) : min(640, uu + 5)]
                    scores_lbl.append(float(patch.mean()) if patch.size else 0.0)
                if scores_lbl[1] > scores_lbl[0] + 5.0:
                    yaw += np.pi
            R_box = rz(yaw) @ rot_base
            quat = np.zeros(4, dtype=float)
            mujoco.mju_mat2Quat(quat, R_box.ravel())
            best = (res.fun, pos, quat)

    return best[1], best[2]


def build_xml(p):
    """Construct the complete MuJoCo MJCF model of the xArm7, LEAP Hand, table, and box."""
    hx, hy, hz = BOX_L / 2.0
    box_mass = p["box_mass"]
    I_box = (
        p["inertia_sc"]
        * box_mass
        / 12.0
        * np.array(
            [
                BOX_L[1] ** 2 + BOX_L[2] ** 2,
                BOX_L[0] ** 2 + BOX_L[2] ** 2,
                BOX_L[0] ** 2 + BOX_L[1] ** 2,
            ]
        )
    )

    R_w_mj = np.column_stack([R_CAM[0], -R_CAM[1], -R_CAM[2]])
    cam_q = mat_to_quat_str(R_w_mj)
    px_off = 319.5 - CX_CAM
    py_off = 239.5 - CY_CAM

    # 3/4 elevated novel camera showing the entire arm, LEAP hand, box, and drop zone
    nov_pos = np.array([1.12, -0.96, 0.74], dtype=float)
    nov_tgt = np.array([0.42, -0.04, 0.30], dtype=float)
    fwd = nov_tgt - nov_pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    nov_xy = f"{right[0]:.5f} {right[1]:.5f} {right[2]:.5f} {up[0]:.5f} {up[1]:.5f} {up[2]:.5f}"

    R_pf = (
        rz(P_MOUNT_BASE[5] + p["d_rrz"])
        @ ry(P_MOUNT_BASE[4] + p["d_rry"])
        @ rx(P_MOUNT_BASE[3] + p["d_rrx"])
    )
    palm_q = mat_to_quat_str(R_pf)
    ppx = P_MOUNT_BASE[0] + p["d_px"]
    ppy = P_MOUNT_BASE[1] + p["d_py"]
    ppz = P_MOUNT_BASE[2] + p["d_pz"]

    tx = TH_CMC_BASE[0] + p["d_tx"]
    ty = TH_CMC_BASE[1] + p["d_ty"]
    tz = TH_CMC_BASE[2] + p["d_tz"]
    R_th0 = (
        rz(TH_CMC_BASE[5])
        @ ry(TH_CMC_BASE[4] + p["d_try"])
        @ rx(TH_CMC_BASE[3] + p["d_trx"])
    )
    th0_q = mat_to_quat_str(R_th0)

    kp_f = p["kp_f"]
    kv_f = 0.06 * kp_f
    fr_f = p["fr_f"]
    damp_f = p["damp_f"]
    mu_tip = p["mu_tip"]
    mu_tors = 0.035
    mu_palm = p["mu_palm"]
    mu_tab = p["mu_tab"]
    sol_t = p["sol_t"]
    tip_r = p["tip_r"]

    fingers_xml, act_xml = [], []
    for k in range(3):
        ym = (k - 1) * 0.0454
        fingers_xml.append(
            f"""
          <body name="f{k}_0" pos="0.050 {ym:.5f} 0.0">
            <joint name="f{k}_j0" type="hinge" axis="0 0 1" range="-0.55 0.55" damping="{damp_f:.4f}" armature="0.012"/>
            <geom name="f{k}_g0" type="box" pos="0.0 0 0" size="0.013 0.014 0.014" rgba="0.14 0.14 0.16 1"
                  contype="1" conaffinity="2" condim="4" friction="{mu_palm:.4f} 0.005 0.001" solref="{sol_t:.4f} 1.0"/>
            <body name="f{k}_1" pos="0.012 0 0">
              <joint name="f{k}_j1" type="hinge" axis="0 -1 0" range="-0.35 1.85" damping="{damp_f:.4f}" armature="0.012"/>
              <geom name="f{k}_g1" type="capsule" fromto="0 0 0 0.038 0 0" size="0.012" rgba="0.15 0.15 0.17 1"
                    contype="1" conaffinity="2" condim="4" friction="{mu_palm:.4f} 0.005 0.001" solref="{sol_t:.4f} 1.0"/>
              <body name="f{k}_2" pos="0.038 0 0">
                <joint name="f{k}_j2" type="hinge" axis="0 -1 0" range="-0.35 1.85" damping="{damp_f:.4f}" armature="0.012"/>
                <geom name="f{k}_g2" type="capsule" fromto="0 0 0 0.038 0 0" size="0.0115" rgba="0.15 0.15 0.17 1"
                      contype="1" conaffinity="2" condim="4" friction="{mu_palm:.4f} 0.005 0.001" solref="{sol_t:.4f} 1.0"/>
                <body name="f{k}_3" pos="0.038 0 0">
                  <joint name="f{k}_j3" type="hinge" axis="0 -1 0" range="-0.35 1.85" damping="{damp_f:.4f}" armature="0.012"/>
                  <geom name="f{k}_g3" type="capsule" fromto="0 0 0 0.022 0 0" size="0.011" rgba="0.17 0.17 0.19 1"
                        contype="1" conaffinity="2" condim="4" friction="{mu_tip:.4f} {mu_tors:.4f} 0.002" solref="{sol_t:.4f} 1.0"/>
                  <geom name="f{k}_tip" type="capsule" fromto="0.016 0 0 0.038 0 0" size="{tip_r:.5f}" rgba="0.93 0.92 0.89 1"
                        contype="1" conaffinity="2" condim="4" friction="{mu_tip:.4f} {mu_tors:.4f} 0.002" solref="{sol_t:.4f} 1.0"/>
                </body>
              </body>
            </body>
          </body>
        """
        )
        for j in range(4):
            act_xml.append(
                f'<position name="act_f{k}_{j}" joint="f{k}_j{j}" kp="{kp_f:.4f}" kv="{kv_f:.4f}" forcerange="{-fr_f:.4f} {fr_f:.4f}"/>'
            )

    fingers_xml.append(
        f"""
      <body name="th_0" pos="{tx:.5f} {ty:.5f} {tz:.5f}" quat="{th0_q}">
        <joint name="th_j0" type="hinge" axis="-1 0 0" range="-1.2 1.2" damping="{damp_f:.4f}" armature="0.012"/>
        <geom name="th_g0" type="box" pos="0 0 0" size="0.013 0.013 0.013" rgba="0.14 0.14 0.16 1" contype="0" conaffinity="0"/>
        <body name="th_1" pos="0 0 0">
          <joint name="th_j1" type="hinge" axis="0 1 0" range="-0.5 1.5" damping="{damp_f:.4f}" armature="0.012"/>
          <geom name="th_g1" type="capsule" fromto="0 0 0 0 0 0.030" size="0.0115" rgba="0.15 0.15 0.17 1"
                contype="1" conaffinity="2" condim="4" friction="{mu_palm:.4f} 0.005 0.001" solref="{sol_t:.4f} 1.0"/>
          <body name="th_2" pos="0 0 0.030">
            <joint name="th_j2" type="hinge" axis="0 -1 0" range="-1.5 2.0" damping="{damp_f:.4f}" armature="0.012"/>
            <geom name="th_g2" type="capsule" fromto="0 0 0 0 0 0.036" size="0.0115" rgba="0.15 0.15 0.17 1"
                  contype="1" conaffinity="2" condim="4" friction="{mu_palm:.4f} 0.005 0.001" solref="{sol_t:.4f} 1.0"/>
            <body name="th_3" pos="0 0 0.036">
              <joint name="th_j3" type="hinge" axis="0 -1 0" range="-1.0 1.5" damping="{damp_f:.4f}" armature="0.012"/>
              <geom name="th_g3" type="capsule" fromto="0 0 0 0 0 0.024" size="0.011" rgba="0.17 0.17 0.19 1"
                    contype="1" conaffinity="2" condim="4" friction="{mu_tip:.4f} {mu_tors:.4f} 0.002" solref="{sol_t:.4f} 1.0"/>
              <geom name="th_tip" type="capsule" fromto="0 0 0.018 0 0 0.040" size="{tip_r:.5f}" rgba="0.93 0.92 0.89 1"
                    contype="1" conaffinity="2" condim="4" friction="{mu_tip:.4f} {mu_tors:.4f} 0.002" solref="{sol_t:.4f} 1.0"/>
            </body>
          </body>
        </body>
      </body>
    """
    )
    for j in range(4):
        act_xml.append(
            f'<position name="act_th_{j}" joint="th_j{j}" kp="{kp_f:.4f}" kv="{kv_f:.4f}" forcerange="{-fr_f:.4f} {fr_f:.4f}"/>'
        )

    Z = Z_TABLE
    return f"""
<mujoco model="xarm7_leap_box">
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="3" iterations="60" gravity="0 0 -9.81"/>
  <visual>
    <headlight ambient="0.33 0.33 0.35" diffuse="0.30 0.30 0.30" specular="0.1 0.1 0.1"/>
    <rgba haze="0.06 0.06 0.08 1"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.10 0.10 0.13" rgb2="0.05 0.05 0.07" width="64" height="64"/>
    <texture name="wood_tex" type="2d" builtin="flat" rgb1="0.72 0.59 0.42" width="64" height="64"/>
    <material name="white_table_mat" rgba="0.85 0.86 0.87 1" specular="0.06" shininess="0.18" reflectance="0.02"/>
    <material name="wood_table_mat" texture="wood_tex" specular="0.08" shininess="0.12"/>
    <material name="cardboard_mat" rgba="0.67 0.55 0.41 1" specular="0.05" shininess="0.10"/>
    <material name="arm_white" rgba="0.94 0.94 0.94 1" specular="0.35" shininess="0.45"/>
    <material name="arm_metal" rgba="0.68 0.70 0.72 1" specular="0.55" shininess="0.60"/>
    <material name="leap_black" rgba="0.14 0.14 0.16 1" specular="0.20" shininess="0.25"/>
  </asset>
  <default><joint damping="0.1" armature="0.02"/></default>
  <worldbody>
    <light pos="0.75 -0.1 1.7" dir="-0.25 0.05 -1" diffuse="0.75 0.75 0.73" specular="0.18 0.18 0.18" castshadow="true"/>
    <light pos="1.3 0.5 1.3" dir="-0.6 -0.3 -0.7" diffuse="0.28 0.28 0.30" castshadow="false"/>
    <camera name="cam" pos="{CAM_POS[0]:.6f} {CAM_POS[1]:.6f} {CAM_POS[2]:.6f}" quat="{cam_q}"
            resolution="640 480" focalpixel="{F_CAM:.4f} {F_CAM:.4f}"
            principalpixel="{px_off:.4f} {py_off:.4f}" sensorsize="0.0064 0.0048"/>
    <camera name="novel" pos="{nov_pos[0]:.4f} {nov_pos[1]:.4f} {nov_pos[2]:.4f}" xyaxes="{nov_xy}" fovy="46"/>

    <!-- Seamless tabletop collision slab spanning both white & wooden workbenches -->
    <geom name="table" type="box" pos="0.55 -0.10 {Z - 0.025:.6f}" size="0.90 0.90 0.025"
          rgba="0 0 0 0" contype="1" conaffinity="2" condim="4"
          friction="{mu_tab:.4f} 0.005 0.0005" solref="0.02 1.15" solimp="0.9 0.96 0.001"/>

    <!-- Visual workbenches and blue painter's tape -->
    <geom name="vis_white_table" type="box" pos="0.50 0.015 {Z - 0.025:.6f}" size="0.55 0.405 0.025" material="white_table_mat" contype="0" conaffinity="0"/>
    <geom name="vis_wood_table" type="box" pos="0.50 -0.68 {Z - 0.025:.6f}" size="0.55 0.28 0.025" material="wood_table_mat" contype="0" conaffinity="0"/>
    <geom name="vis_table_gap" type="box" pos="0.50 -0.395 {Z - 0.024:.6f}" size="0.55 0.008 0.024" rgba="0.08 0.08 0.09 1" contype="0" conaffinity="0"/>
    <geom name="tape_b" type="box" pos="0.451 0.024 {Z+0.0005:.6f}" size="0.008 0.100 0.0005" rgba="0.22 0.47 0.84 1" contype="0" conaffinity="0"/>
    <geom name="tape_f" type="box" pos="0.659 0.024 {Z+0.0005:.6f}" size="0.008 0.100 0.0005" rgba="0.22 0.47 0.84 1" contype="0" conaffinity="0"/>
    <geom name="tape_l" type="box" pos="0.555 -0.070 {Z+0.0005:.6f}" size="0.110 0.008 0.0005" rgba="0.22 0.47 0.84 1" contype="0" conaffinity="0"/>
    <geom name="tape_r" type="box" pos="0.555 0.118 {Z+0.0005:.6f}" size="0.110 0.008 0.0005" rgba="0.22 0.47 0.84 1" contype="0" conaffinity="0"/>
    <geom name="tape_edge_l" type="box" pos="0.50 -0.352 {Z+0.0005:.6f}" size="0.175 0.009 0.0005" rgba="0.22 0.47 0.84 1" contype="0" conaffinity="0"/>

    <!-- Cardboard box: moves exclusively through MuJoCo physics -->
    <body name="box" pos="0.55 0.02 {Z + hz:.6f}">
      <freejoint name="box_free"/>
      <inertial pos="0 0 0" mass="{box_mass:.5f}" diaginertia="{I_box[0]:.6e} {I_box[1]:.6e} {I_box[2]:.6e}"/>
      <geom name="box_geom" type="box" size="{hx:.6f} {hy:.6f} {hz:.6f}"
            material="cardboard_mat" contype="2" conaffinity="1" condim="4"
            friction="0.8 0.01 0.001" solref="0.015 1.05" solimp="0.9 0.96 0.001"/>
      <geom name="box_label" type="box" pos="0.025 0.005 {hz+0.0004:.6f}" size="0.024 0.013 0.0004" rgba="0.95 0.95 0.94 1" contype="0" conaffinity="0"/>
      <geom name="box_bar1" type="box" pos="0.025 0.005 {hz+0.0007:.6f}" size="0.016 0.004 0.0002" rgba="0.18 0.18 0.18 1" contype="0" conaffinity="0"/>
      <geom name="box_bot_seam" type="box" pos="0 0 {-hz-0.0003:.6f}" size="{hx*0.92:.5f} 0.0025 0.0003" rgba="0.44 0.35 0.25 1" contype="0" conaffinity="0"/>
      <geom name="box_top_seam" type="box" pos="0 0 {hz+0.0002:.6f}" size="{hx*0.95:.5f} 0.0020 0.0002" rgba="0.48 0.39 0.28 1" contype="0" conaffinity="0"/>
    </body>

    <!-- UFactory xArm7 kinematic chain + right LEAP Hand -->
    <body name="link_base" pos="0 0 0.120">
      <geom name="base_plate" type="box" pos="0 0 0.006" size="0.075 0.075 0.006" material="arm_metal" contype="0" conaffinity="0"/>
      <geom name="base_cyl" type="cylinder" fromto="0 0 0.012 0 0 0.145" size="0.054" material="arm_metal" contype="0" conaffinity="0"/>
      <body name="link1" pos="0 0 0.267"><inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/><joint name="j1" type="hinge" axis="0 0 1" damping="2.0" armature="0.5"/>
        <geom name="l1_ring" type="cylinder" fromto="0 0 -0.125 0 0 -0.105" size="0.049" material="arm_metal" contype="0" conaffinity="0"/>
        <geom name="l1_cyl" type="cylinder" fromto="0 0 -0.105 0 0 0.005" size="0.047" material="arm_white" contype="0" conaffinity="0"/>
        <geom name="l1_sph" type="sphere" pos="0 0 0" size="0.047" material="arm_white" contype="0" conaffinity="0"/>
        <body name="link2" pos="0 0 0" euler="-1.5707963267948966 0 0"><inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/><joint name="j2" type="hinge" axis="0 0 1" damping="2.0" armature="0.5"/>
          <geom name="l2_j" type="cylinder" fromto="0 0 -0.042 0 0 0.095" size="0.046" material="arm_white" contype="0" conaffinity="0"/>
          <geom name="l2_bar" type="capsule" fromto="0 0 0.060 0 -0.15 0.060" size="0.041" material="arm_white" contype="0" conaffinity="0"/>
          <geom name="l2_end" type="capsule" fromto="0 -0.15 0.060 0 -0.293 0" size="0.041" material="arm_white" contype="0" conaffinity="0"/>
          <body name="link3" pos="0 -0.293 0" euler="1.5707963267948966 0 0"><inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/><joint name="j3" type="hinge" axis="0 0 1" damping="2.0" armature="0.5"/>
            <geom name="l3_ring" type="cylinder" fromto="0 0 -0.046 0 0 -0.030" size="0.045" material="arm_metal" contype="0" conaffinity="0"/>
            <geom name="l3_cyl" type="cylinder" fromto="0 0 -0.030 0 0 0.050" size="0.043" material="arm_white" contype="0" conaffinity="0"/>
            <geom name="l3_off" type="capsule" fromto="0 0 0.0 0.0525 0 0.0" size="0.042" material="arm_white" contype="0" conaffinity="0"/>
            <body name="link4" pos="0.0525 0 0" euler="1.5707963267948966 0 0"><inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/><joint name="j4" type="hinge" axis="0 0 1" damping="2.0" armature="0.5"/>
              <geom name="l4_j" type="cylinder" fromto="0 0 -0.040 0 0 0.088" size="0.042" material="arm_white" contype="0" conaffinity="0"/>
              <geom name="l4_b1" type="capsule" fromto="0 0 0.048 0.0775 -0.09 0.048" size="0.040" material="arm_white" contype="0" conaffinity="0"/>
              <geom name="l4_b2" type="capsule" fromto="0.0775 -0.09 0.048 0.0775 -0.20 0.005" size="0.040" material="arm_white" contype="0" conaffinity="0"/>
              <geom name="l4_b3" type="capsule" fromto="0.0775 -0.20 0.005 0.0775 -0.3425 0" size="0.040" material="arm_white" contype="0" conaffinity="0"/>
              <body name="link5" pos="0.0775 -0.3425 0" euler="1.5707963267948966 0 0"><inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/><joint name="j5" type="hinge" axis="0 0 1" damping="2.0" armature="0.5"/>
                <geom name="l5_ring" type="cylinder" fromto="0 0 -0.055 0 0 -0.038" size="0.042" material="arm_metal" contype="0" conaffinity="0"/>
                <geom name="l5_cyl" type="cylinder" fromto="0 0 -0.038 0 0 0.045" size="0.040" material="arm_white" contype="0" conaffinity="0"/>
                <body name="link6" pos="0 0 0" euler="1.5707963267948966 0 0"><inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/><joint name="j6" type="hinge" axis="0 0 1" damping="2.0" armature="0.5"/>
                  <geom name="l6_j" type="cylinder" fromto="0 0 -0.038 0 0 0.068" size="0.040" material="arm_white" contype="0" conaffinity="0"/>
                  <geom name="l6_b" type="capsule" fromto="0 0 0.040 0.076 0.040 0.040" size="0.037" material="arm_white" contype="0" conaffinity="0"/>
                  <geom name="l6_e" type="capsule" fromto="0.076 0.040 0.040 0.076 0.097 0" size="0.037" material="arm_white" contype="0" conaffinity="0"/>
                  <body name="link7" pos="0.076 0.097 0" euler="-1.5707963267948966 0 0"><inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/><joint name="j7" type="hinge" axis="0 0 1" damping="2.0" armature="0.5"/>
                    <geom name="l7_flange" type="cylinder" fromto="0 0 -0.035 0 0 0.0" size="0.037" material="arm_metal" contype="0" conaffinity="0"/>
                    <body name="palm" pos="{ppx:.5f} {ppy:.5f} {ppz:.5f}" quat="{palm_q}">
                      <geom name="palm_box" type="box" pos="0.002 0.002 0.0" size="0.048 0.058 0.014" material="leap_black"
                            contype="1" conaffinity="2" condim="4" friction="{mu_palm:.4f} 0.005 0.001" solref="{sol_t:.4f} 1.0"/>
                      {"".join(fingers_xml)}
                    </body>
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
    <position name="act_j1" joint="j1" kp="4000" kv="200" forcerange="-500 500"/>
    <position name="act_j2" joint="j2" kp="4000" kv="200" forcerange="-500 500"/>
    <position name="act_j3" joint="j3" kp="4000" kv="200" forcerange="-500 500"/>
    <position name="act_j4" joint="j4" kp="4000" kv="200" forcerange="-500 500"/>
    <position name="act_j5" joint="j5" kp="3000" kv="150" forcerange="-300 300"/>
    <position name="act_j6" joint="j6" kp="3000" kv="150" forcerange="-300 300"/>
    <position name="act_j7" joint="j7" kp="3000" kv="150" forcerange="-300 300"/>
    {"".join(act_xml)}
  </actuator>
</mujoco>
"""


def map_fingers(fing, p):
    """Map recorded 16-DOF LEAP Hand command vector to joint actuator targets."""
    q2_off = float(TH_CMC_BASE[6]) + p["d_q2off"]
    j1_off = p["j1_off"]
    j3_pip = p["j3_pip"]
    j3_dip = p["j3_dip"]
    out = np.zeros(16, dtype=float)
    for k in range(3):
        j0, j1, j2, j3 = fing[k * 4 : (k + 1) * 4]
        out[k * 4 + 0] = np.clip(j0, -0.5, 0.5)
        out[k * 4 + 1] = np.clip(j1 + j1_off, -0.3, 1.8)
        out[k * 4 + 2] = np.clip(j2 + j3_pip * j3, -0.25, 1.8)
        out[k * 4 + 3] = np.clip(j3_dip * j3, -0.25, 1.8)
    out[12] = fing[12]
    out[13] = fing[13]
    out[14] = fing[14] - q2_off
    out[15] = fing[15]
    return out


def sample_traj(ts, arr, t_q):
    """Piecewise-linear interpolation of recorded robot targets at continuous time t_q."""
    if t_q <= ts[0]:
        return arr[0]
    if t_q >= ts[-1]:
        return arr[-1]
    i = int(np.searchsorted(ts, t_q)) - 1
    a = (t_q - ts[i]) / max(1e-9, ts[i + 1] - ts[i])
    return (1.0 - a) * arr[i] + a * arr[i + 1]


def run_sim(in_dir, out_dir, render=False):
    os.makedirs(out_dir, exist_ok=True)
    rob = np.load(os.path.join(in_dir, "robot.npz"))
    mask0_img = cv2.imread(os.path.join(in_dir, "mask_box.png"), cv2.IMREAD_GRAYSCALE)
    if mask0_img is None:
        raise FileNotFoundError(f"Could not read {os.path.join(in_dir, 'mask_box.png')}")
    mask0 = mask0_img > 127
    first_path = os.path.join(in_dir, "first.png")
    first_bgr = cv2.imread(first_path) if os.path.exists(first_path) else None

    bpos, bquat = fit_init_box_pose(mask0, first_bgr)

    p = PARAMS
    xml = build_xml(p)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    box_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "box")
    geom_bodyid = model.geom_bodyid

    ts = np.asarray(rob["t"], dtype=float)
    joints = np.asarray(rob["joints"], dtype=float)
    fingers = np.asarray(rob["fingers"], dtype=float)
    N = len(ts)
    f_mapped = np.array([map_fingers(fingers[k], p) for k in range(N)], dtype=float)

    # Initialize box on table and robot at frame 0
    data.qpos[0:3] = bpos
    data.qpos[3:7] = bquat
    data.qpos[7:14] = joints[0]
    data.qpos[14:30] = f_mapped[0]
    data.ctrl[0:7] = joints[0]
    data.ctrl[7:23] = f_mapped[0]
    mujoco.mj_forward(model, data)

    ren = mujoco.Renderer(model, 480, 640)
    masks = np.zeros((N, 480, 640), dtype=bool)

    w_cam = w_nov = None
    if render:
        enc_kw = dict(
            fps=10,
            codec="libx264",
            pix_fmt_out="yuv420p",
            quality=7,
            macro_block_size=16,
            output_params=["-threads", "1", "-preset", "veryfast"],
        )
        w_cam = imageio_ffmpeg.write_frames(os.path.join(out_dir, "camera.mp4"), (640, 480), **enc_kw)
        w_cam.send(None)
        w_nov = imageio_ffmpeg.write_frames(os.path.join(out_dir, "novel.mp4"), (640, 480), **enc_kw)
        w_nov.send(None)

    def capture(k):
        ren.enable_segmentation_rendering()
        ren.update_scene(data, camera="cam")
        seg = ren.render()[:, :, 0]
        masks[k] = (seg >= 0) & (geom_bodyid[np.maximum(seg, 0)] == box_bid)
        if render:
            ren.disable_segmentation_rendering()
            ren.update_scene(data, camera="cam")
            w_cam.send(np.ascontiguousarray(ren.render()))
            ren.update_scene(data, camera="novel")
            w_nov.send(np.ascontiguousarray(ren.render()))

    dt = model.opt.timestep
    dt_cam = p["dt_cam"]
    dt_fing = p["dt_fing"]
    tau_fing = p["tau_fing"]
    alpha = dt / (tau_fing + dt) if tau_fing > 1e-6 else 1.0
    f_state = f_mapped[0].copy()

    capture(0)
    for k in range(1, N):
        t0, t1 = ts[k - 1], ts[k]
        n_sub = max(1, int(round((t1 - t0) / dt)))
        for s in range(1, n_sub + 1):
            t_cur = t0 + (t1 - t0) * (s / n_sub) - dt_cam
            q_c = sample_traj(ts, joints, t_cur)
            f_tgt = sample_traj(ts, f_mapped, t_cur - dt_fing)
            if alpha < 1.0:
                f_state = (1.0 - alpha) * f_state + alpha * f_tgt
            else:
                f_state = f_tgt
            data.ctrl[0:7] = q_c
            data.ctrl[7:23] = f_state
            mujoco.mj_step(model, data)
        capture(k)

    ren.close()
    if render:
        w_cam.close()
        w_nov.close()

    np.savez_compressed(os.path.join(out_dir, "masks.npz"), box=masks)


def main():
    parser = argparse.ArgumentParser(description="Simulate xArm7 + LEAP Hand box manipulation.")
    parser.add_argument("in_dir", help="Input directory with first.png, mask_box.png, robot.npz")
    parser.add_argument("out_dir", help="Output directory for masks.npz (and mp4s if --render)")
    parser.add_argument("--render", action="store_true", help="Also render camera.mp4 and novel.mp4")
    args = parser.parse_args()
    run_sim(args.in_dir, args.out_dir, render=args.render)


if __name__ == "__main__":
    main()
