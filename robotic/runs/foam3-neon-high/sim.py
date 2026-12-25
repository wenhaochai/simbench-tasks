#!/usr/bin/env python3
"""
Physics simulator for the dual-arm WidowX AI foam-box tipping scene.

Usage:
    python sim.py IN OUT [--render]

Inputs in IN/:
    first.png      - 640x480 initial RGB frame
    mask_foam.png  - 640x480 binary mask (0 or 255) of the visible foam box at t=0
    robot.npz      - recorded robot trajectory (t, joints_*, gripper_*, hand_*, hand_rot_*)

Outputs in OUT/:
    masks.npz      - foam: bool array (len(t), 480, 640), visible silhouette of foam box
    camera.mp4     - (--render) 640x480 @ 10 fps recorded-camera view
    novel.mp4      - (--render) 640x480 @ 10 fps oblique 3/4 novel viewpoint
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import cv2
import imageio_ffmpeg
import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation


# ---------------------------------------------------------------------------
# Calibrated scene, robot, and physical parameters (fitted on /task/dev)
# ---------------------------------------------------------------------------

# Exact 6-DOF WidowX AI forward kinematics recovered from robot.npz (err < 1.2e-15 m)
# Joint axes: J0=+Z, J1=+Y, J2=-Y, J3=-Y, J4=-Z, J5=+X
# Link translations (m):
#   base->J0/J1_z: [0, 0, 0.1035], J0->J1: [0.020, 0, 0], J1->J2: [-0.264, 0, 0],
#   J2->J3: [0.245, 0, 0.060], J3->J4: [0.06775, 0, 0], J4/J5->tip: [0.185012, 0, 0]

CALIB = {
    "f": 488.2311220210,
    "cx": 322.7205994660,
    "cy": 206.6042137221,
    "k1": -0.0477532518,
    "R_cw": np.array([[0.9996134680819424, -0.0275619039365404, -0.0036408626154561976], [-0.025997994202882416, -0.8803244222273758, -0.47365917696954163], [0.009849808455934566, 0.4735707477045321, -0.880700702958702]], dtype=np.float64),
    "t_cw": np.array([-0.0006545099692423197, 0.24526817334095313, 1.2558514274563193], dtype=np.float64),
    "RL": np.array([[0.9989169190807485, 0.046012607362956315, 0.006915832407425618], [-0.04603844201958117, 0.9989330954206276, 0.003623910839550374], [-0.006741708287581371, -0.003938380000173393, 0.9999695188016179]], dtype=np.float64),
    "tL": np.array([-0.44934077271971107, -0.0007918987553666507, 0.0], dtype=np.float64),
    "RR": np.array([[-0.9997898817356332, 0.019871903782212475, 0.005029892555387888], [-0.01988060664790073, -0.9998009393264391, -0.001686179492558059], [0.004995383704952221, -0.0017858225108245427, 0.9999859283907949]], dtype=np.float64),
    "tR": np.array([0.44934077271971107, 0.0007918987553666507, -0.011353744911346223], dtype=np.float64),
    "gparams": np.array([0.06954414195248224, 0.009416506653485585, -0.0020674321839798055, 0.02851218426096853, 0.0021212123754096187, -0.09936806853421014, 0.030254131051790978, 0.0328490478326623, 0.04604614699799527, -0.09099562756640298, 0.0739830219628984, 0.015914053545950914, 0.018916259543747278, 0.020508693684763546], dtype=np.float64),
}

PHYS = {
    "z_table": -0.012214422441971143,
    "W": 0.3098,
    "L": 0.30100000000000005,
    "H": 0.1261,
    "h_trench": 0.33340846863512064,
    "h_notch": 0.5593690196482883,
    "wt_L": 0.1336700672990046,
    "wt_R": 0.1234051452368056,
    "wt_F": 0.13,
    "lny0": 0.07698672652666956,
    "lny1": 0.14139841537163134,
    "rny0": -0.07481182661287655,
    "rny1": 0.2056642379075694,
    "fnx0": -0.111549238205039,
    "fnx1": 0.24252497561271802,
    "back_cut": 0.04287938789564996,
    "plat_h": 0.933000137571563,
    "plat_xmax": 0.23603288055488628,
    "mu_table": 0.4948303061097342,
    "tor_table": 0.007948773377583238,
    "roll_fric": 0.014471247934563674,
    "mu_robot": 2.3045457503334728,
    "tor_robot": 0.04998374605009548,
    "solref_t": 0.0052221864493303665,
    "solref_d": 1.90011389817108,
    "fz_scale": 1.0962556202905118,
    "kp": 449.6482530553777,
    "kv": 14.604632961477227,
    "fr": 53.30632472133905,
    "jdamp": 1.0721496995853674,
    "gravcomp": False,
    "dx_L": -0.0009132588777024933,
    "dx_R": 0.0033465504234514816,
    "dy_B": -0.004965016920384413,
    "foam_density": 25.0,
}


# ---------------------------------------------------------------------------
# Procedural assets and geometry builders
# ---------------------------------------------------------------------------

def make_butcher_block_png(size=512, seed=7):
    """Generate a procedural warm butcher-block wooden tabletop texture."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), dtype=np.float32)
    n_rows = 14
    row_h = size // n_rows
    for r in range(n_rows):
        y0 = r * row_h
        y1 = size if r == n_rows - 1 else (r + 1) * row_h
        n_planks = int(rng.integers(2, 4))
        margin = max(2, size // 12)
        splits = sorted(rng.integers(margin, size - margin, size=n_planks - 1).tolist())
        xs = [0] + splits + [size]
        for x0, x1 in zip(xs[:-1], xs[1:]):
            tone = rng.uniform(0.70, 0.98)
            base = np.array([0.84, 0.67, 0.50], dtype=np.float32) * tone
            yy = np.linspace(0.0, 1.0, y1 - y0, dtype=np.float32)[:, None]
            xx = np.linspace(0.0, 1.0, x1 - x0, dtype=np.float32)[None, :]
            freq = rng.uniform(8.0, 22.0)
            phase = rng.uniform(0.0, 6.28)
            grain = (
                0.04 * np.sin(yy * freq * np.pi + 0.6 * np.sin(xx * 6.0 + phase))
                + 0.02 * np.sin(yy * freq * 2.3 * np.pi + phase)
            )
            patch = np.clip(base[None, None, :] * (1.0 + grain[:, :, None]), 0.0, 1.0)
            patch[0, :, :] *= 0.82
            patch[:, 0, :] *= 0.85
            img[y0:y1, x0:x1] = patch
    bgr = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode procedural wood texture")
    return buf.tobytes()


def build_foam_specs(phys):
    """Non-overlapping box decomposition of the molded white packaging foam block."""
    W, L, H = phys["W"], phys["L"], phys["H"]
    ht = H * phys["h_trench"]
    hn = H * phys["h_notch"]
    back_cut = phys["back_cut"]
    y_back_slab = 0.5 * L - back_cut * L
    wL = phys["wt_L"] * W
    wR = phys["wt_R"] * W
    wF = phys["wt_F"] * L

    def bx(cx, cy, cz, hx, hy, hz):
        return (np.array([cx, cy, cz], dtype=np.float64),
                np.array([hx, hy, hz], dtype=np.float64))

    specs = []
    # 1. Bottom solid slab
    specs.append(bx(0.0, 0.5 * (-0.5 * L + y_back_slab), 0.5 * ht,
                    0.5 * W, 0.5 * (y_back_slab + 0.5 * L), 0.5 * ht))
    if back_cut > 0.005:
        specs.append(bx(-0.5 * W + 0.5 * wL, 0.5 * (y_back_slab + 0.5 * L), 0.5 * ht,
                        0.5 * wL, 0.5 * (0.5 * L - y_back_slab), 0.5 * ht))
        specs.append(bx(+0.5 * W - 0.5 * wR, 0.5 * (y_back_slab + 0.5 * L), 0.5 * ht,
                        0.5 * wR, 0.5 * (0.5 * L - y_back_slab), 0.5 * ht))

    # 2. Lower perimeter wall layer (solid below side/front notches)
    if hn > ht + 0.002:
        hl = hn - ht
        zcl = ht + 0.5 * hl
        specs.append(bx(-0.5 * W + 0.5 * wL, 0.0, zcl, 0.5 * wL, 0.5 * L, 0.5 * hl))
        specs.append(bx(+0.5 * W - 0.5 * wR, 0.0, zcl, 0.5 * wR, 0.5 * L, 0.5 * hl))
        xa, xb = -0.5 * W + wL, +0.5 * W - wR
        specs.append(bx(0.5 * (xa + xb), -0.5 * L + 0.5 * wF, zcl,
                        0.5 * (xb - xa), 0.5 * wF, 0.5 * hl))

    # 3. Upper perimeter wall segments around notches
    hu = H - hn
    zcu = hn + 0.5 * hu
    for xp, ws, ny0, ny1 in [
        (-0.5 * W + 0.5 * wL, wL, phys["lny0"], phys["lny1"]),
        (+0.5 * W - 0.5 * wR, wR, phys["rny0"], phys["rny1"]),
    ]:
        ya, yb = ny1 * L, 0.5 * L
        if yb > ya + 0.003:
            specs.append(bx(xp, 0.5 * (ya + yb), zcu, 0.5 * ws, 0.5 * (yb - ya), 0.5 * hu))
        ya, yb = -0.5 * L, ny0 * L
        if yb > ya + 0.003:
            specs.append(bx(xp, 0.5 * (ya + yb), zcu, 0.5 * ws, 0.5 * (yb - ya), 0.5 * hu))

    xa, xb = -0.5 * W + wL, phys["fnx0"] * W
    if xb > xa + 0.003:
        specs.append(bx(0.5 * (xa + xb), -0.5 * L + 0.5 * wF, zcu,
                        0.5 * (xb - xa), 0.5 * wF, 0.5 * hu))
    xa, xb = phys["fnx1"] * W, +0.5 * W - wR
    if xb > xa + 0.003:
        specs.append(bx(0.5 * (xa + xb), -0.5 * L + 0.5 * wF, zcu,
                        0.5 * (xb - xa), 0.5 * wF, 0.5 * hu))

    # 4. Central raised plateau
    z_pl_top = phys["plat_h"] * H
    if z_pl_top > ht + 0.003:
        xa, xb = -0.30 * W, phys["plat_xmax"] * W
        ya, yb = -0.28 * L, y_back_slab
        specs.append(bx(0.5 * (xa + xb), 0.5 * (ya + yb), 0.5 * (ht + z_pl_top),
                        0.5 * (xb - xa), 0.5 * (yb - ya), 0.5 * (z_pl_top - ht)))
    return specs


def _rot_to_mj_quat(R):
    q = Rotation.from_matrix(R).as_quat()  # xyzw
    return f"{q[3]:.8f} {q[0]:.8f} {q[1]:.8f} {q[2]:.8f}"


def _lookat_xyaxes(pos, target, up=np.array([0.0, 0.0, 1.0])):
    fwd = target - pos
    fwd /= np.linalg.norm(fwd)
    x = np.cross(fwd, up)
    x /= np.linalg.norm(x)
    y = np.cross(x, fwd)
    y /= np.linalg.norm(y)
    return x, y


def build_mj_xml(phys, calib):
    f_cam, cx_cam, cy_cam = calib["f"], calib["cx"], calib["cy"]
    R_cw, t_cw = calib["R_cw"], calib["t_cw"]
    RL = calib["RL"]
    RR = calib["RR"]
    tL = calib["tL"] + np.array([phys["dx_L"], phys["dy_B"], 0.0])
    tR = calib["tR"] + np.array([phys["dx_R"], phys["dy_B"], 0.0])

    flen, fby, fty, fbw, fz, cx_, chx, chy, chz, kx, ky, khx, khy, khz = calib["gparams"]
    fz_use = fz * phys["fz_scale"]
    z_t = phys["z_table"]
    mu_t, tor_t, roll_f = phys["mu_table"], phys["tor_table"], phys["roll_fric"]
    mu_r, tor_r = phys["mu_robot"], phys["tor_robot"]
    solref = f"{phys['solref_t']:.4f} {phys['solref_d']:.3f}"
    kp, kv, fr = phys["kp"], phys["kv"], phys["fr"]
    jd = phys["jdamp"]
    gc = 'gravcomp="1"' if phys["gravcomp"] else ""

    cam_pos = -R_cw.T @ t_cw
    cam_x = R_cw[0]
    cam_y = -R_cw[1]
    px_off = 320.0 - cx_cam
    py_off = 240.0 - cy_cam

    nov_pos = np.array([-0.26, -0.92, 0.50])
    nov_tgt = np.array([0.00, 0.02, 0.11])
    nov_x, nov_y = _lookat_xyaxes(nov_pos, nov_tgt)

    def finger_verts_str(sign):
        pts = []
        for z in (-fz_use, +fz_use):
            pts.extend([
                [0.0, sign * fty, z],
                [0.0, sign * (fty + 0.004), z],
                [-flen, sign * (fby + fbw), z],
                [-flen, sign * fby, z],
            ])
        return " ".join(f"{v:.5f}" for p_ in pts for v in p_)

    foam_specs = build_foam_specs(phys)
    foam_geoms_xml = ""
    for i, (pos, half) in enumerate(foam_specs):
        foam_geoms_xml += (
            f'      <geom name="foam_{i}" type="box" '
            f'pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}" '
            f'size="{half[0]:.5f} {half[1]:.5f} {half[2]:.5f}" '
            f'density="{phys["foam_density"]:.1f}" contype="4" conaffinity="1" condim="4" '
            f'friction="{mu_t:.4f} {tor_t:.4f} {roll_f:.4f}" solref="{solref}" material="foam_m"/>\n'
        )

    def arm_xml(prefix, Rb, tb):
        q_base = _rot_to_mj_quat(Rb)
        rf = f'contype="2" conaffinity="4" priority="1" condim="4" friction="{mu_r:.4f} {tor_r:.4f} 0.002" solref="{solref}"'
        nc = 'contype="0" conaffinity="0"'
        return f'''
    <body name="{prefix}_base" pos="{tb[0]:.5f} {tb[1]:.5f} {tb[2]:.5f}" quat="{q_base}">
      <geom name="{prefix}_base_plate" type="box" pos="0 0 0.014" size="0.044 0.044 0.014" {nc} rgba="0.13 0.13 0.15 1"/>
      <geom name="{prefix}_base_cyl" type="cylinder" pos="0 0 0.055" size="0.036 0.042" {nc} rgba="0.15 0.15 0.17 1"/>
      <body name="{prefix}_l0" pos="0 0 0.1035" {gc}>
        <joint name="{prefix}_j0" type="hinge" axis="0 0 1" damping="{jd:.3f}"/>
        <inertial pos="0 0 0" mass="0.3" diaginertia="0.001 0.001 0.001"/>
        <geom name="{prefix}_j0_cap" type="cylinder" pos="0 0 0" size="0.034 0.018" {nc} rgba="0.21 0.21 0.23 1"/>
        <body name="{prefix}_l1" pos="0.02 0 0" {gc}>
          <joint name="{prefix}_j1" type="hinge" axis="0 1 0" damping="{jd:.3f}"/>
          <inertial pos="-0.13 0 0" mass="0.4" diaginertia="0.002 0.002 0.002"/>
          <geom name="{prefix}_j1_cap" type="cylinder" pos="0 0 0" euler="90 0 0" size="0.032 0.034" {nc} rgba="0.19 0.19 0.21 1"/>
          <geom name="{prefix}_uarm" type="box" pos="-0.132 0 0" size="0.135 0.026 0.026" {rf} rgba="0.15 0.15 0.17 1"/>
          <body name="{prefix}_l2" pos="-0.264 0 0" {gc}>
            <joint name="{prefix}_j2" type="hinge" axis="0 -1 0" damping="{jd:.3f}"/>
            <inertial pos="0.12 0 0.05" mass="0.4" diaginertia="0.002 0.002 0.002"/>
            <geom name="{prefix}_j2_cap" type="cylinder" pos="0 0 0" euler="90 0 0" size="0.033 0.036" {nc} rgba="0.20 0.20 0.22 1"/>
            <geom name="{prefix}_elbow" type="box" pos="0 0 0.025" size="0.032 0.034 0.038" {rf} rgba="0.15 0.15 0.17 1"/>
            <geom name="{prefix}_farm" type="box" pos="0.115 0 0.052" size="0.125 0.025 0.026" {rf} rgba="0.15 0.15 0.17 1"/>
            <body name="{prefix}_l3" pos="0.245 0 0.060" {gc}>
              <joint name="{prefix}_j3" type="hinge" axis="0 -1 0" damping="{jd*0.5:.3f}"/>
              <inertial pos="0.034 0 0" mass="0.2" diaginertia="0.0005 0.0005 0.0005"/>
              <geom name="{prefix}_j3_cap" type="cylinder" pos="0 0 0" euler="90 0 0" size="0.025 0.031" {nc} rgba="0.24 0.24 0.27 1"/>
              <geom name="{prefix}_wp" type="box" pos="0.034 0 0" size="0.040 0.028 0.030" {rf} rgba="0.16 0.16 0.18 1"/>
              <body name="{prefix}_l4" pos="0.06775 0 0" {gc}>
                <joint name="{prefix}_j4" type="hinge" axis="0 0 -1" damping="{jd*0.5:.3f}"/>
                <inertial pos="0.04 0 0" mass="0.15" diaginertia="0.0004 0.0004 0.0004"/>
                <geom name="{prefix}_j4_cap" type="cylinder" pos="0 0 0" size="0.023 0.026" {nc} rgba="0.22 0.22 0.25 1"/>
                <body name="{prefix}_hand" pos="0.185012 0 0" {gc}>
                  <joint name="{prefix}_j5" type="hinge" pos="-0.185012 0 0" axis="1 0 0" damping="{jd*0.3:.3f}"/>
                  <inertial pos="-0.10 0 0" mass="0.2" diaginertia="0.0005 0.0005 0.0005"/>
                  <geom name="{prefix}_wroll" type="box" pos="-0.145 0 0" size="0.040 0.028 0.028" {rf} rgba="0.15 0.15 0.17 1"/>
                  <geom name="{prefix}_carr" type="box" pos="{cx_:.5f} 0 0" size="{chx:.5f} {chy:.5f} {chz:.5f}" {rf} rgba="0.13 0.13 0.15 1"/>
                  <body name="{prefix}_fp" pos="0 0 0" {gc}>
                    <joint name="{prefix}_g_p" type="slide" axis="0 1 0" range="0 0.06" damping="0.5"/>
                    <inertial pos="-0.05 0.03 0" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
                    <geom name="{prefix}_finger_p" type="mesh" mesh="finger_p" {rf} rgba="0.11 0.11 0.13 1"/>
                    <geom name="{prefix}_stalk_p" type="box" pos="{kx:.5f} {ky*0.65:.5f} 0" size="0.010 {ky*0.35:.5f} 0.010" {rf} rgba="0.21 0.21 0.23 1"/>
                    <geom name="{prefix}_knob_p" type="box" pos="{kx:.5f} {ky:.5f} 0" size="{khx:.5f} {khy:.5f} {khz:.5f}" {rf} rgba="0.11 0.11 0.13 1"/>
                  </body>
                  <body name="{prefix}_fm" pos="0 0 0" {gc}>
                    <joint name="{prefix}_g_m" type="slide" axis="0 -1 0" range="0 0.06" damping="0.5"/>
                    <inertial pos="-0.05 -0.03 0" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
                    <geom name="{prefix}_finger_m" type="mesh" mesh="finger_m" {rf} rgba="0.11 0.11 0.13 1"/>
                    <geom name="{prefix}_stalk_m" type="box" pos="{kx:.5f} {-ky*0.65:.5f} 0" size="0.010 {ky*0.35:.5f} 0.010" {rf} rgba="0.21 0.21 0.23 1"/>
                    <geom name="{prefix}_knob_m" type="box" pos="{kx:.5f} {-ky:.5f} 0" size="{khx:.5f} {khy:.5f} {khz:.5f}" {rf} rgba="0.11 0.11 0.13 1"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>'''

    def act_xml(prefix):
        s = ""
        for k in range(6):
            s += f'    <position name="{prefix}_a{k}" joint="{prefix}_j{k}" kp="{kp:.2f}" kv="{kv:.2f}" forcerange="-{fr:.1f} {fr:.1f}"/>\n'
        s += f'    <position name="{prefix}_agp" joint="{prefix}_g_p" kp="500" kv="20" forcerange="-20 20"/>\n'
        s += f'    <position name="{prefix}_agm" joint="{prefix}_g_m" kp="500" kv="20" forcerange="-20 20"/>\n'
        return s

    return f'''<mujoco model="widowx_foam_tip">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" iterations="50"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <quality shadowsize="2048"/>
    <map shadowclip="2.0" znear="0.05"/>
    <headlight ambient="0.28 0.28 0.30" diffuse="0.20 0.20 0.22" specular="0.06 0.06 0.06"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.22 0.26 0.32" rgb2="0.08 0.09 0.11" width="256" height="256"/>
    <texture name="wood_t" type="2d" file="wood.png"/>
    <material name="wood_m" texture="wood_t" texrepeat="1.4 1.2" specular="0.25" shininess="0.35" reflectance="0.04"/>
    <material name="foam_m" rgba="0.91 0.93 0.96 1" specular="0.06" shininess="0.08"/>
    <material name="frame_m" rgba="0.06 0.06 0.07 1" specular="0.25" shininess="0.4"/>
    <mesh name="finger_p" vertex="{finger_verts_str(+1)}"/>
    <mesh name="finger_m" vertex="{finger_verts_str(-1)}"/>
  </asset>
  <worldbody>
    <light pos="0.42 -0.30 1.25" dir="-0.28 0.22 -1" diffuse="0.82 0.81 0.79" specular="0.28 0.28 0.28" castshadow="true"/>
    <light pos="-0.45 -0.60 0.95" dir="0.35 0.45 -0.80" diffuse="0.32 0.35 0.40" castshadow="false"/>
    <light pos="-0.40 0.35 1.10" dir="0.30 -0.25 -1" diffuse="0.22 0.24 0.28" castshadow="false"/>
    <camera name="cam" pos="{cam_pos[0]:.6f} {cam_pos[1]:.6f} {cam_pos[2]:.6f}"
            xyaxes="{cam_x[0]:.6f} {cam_x[1]:.6f} {cam_x[2]:.6f} {cam_y[0]:.6f} {cam_y[1]:.6f} {cam_y[2]:.6f}"
            sensorsize="0.0064 0.0048" resolution="640 480"
            focalpixel="{f_cam:.4f} {f_cam:.4f}" principalpixel="{px_off:.4f} {py_off:.4f}"/>
    <camera name="novel" pos="{nov_pos[0]:.6f} {nov_pos[1]:.6f} {nov_pos[2]:.6f}"
            xyaxes="{nov_x[0]:.6f} {nov_x[1]:.6f} {nov_x[2]:.6f} {nov_y[0]:.6f} {nov_y[1]:.6f} {nov_y[2]:.6f}"
            fovy="48"/>
    <!-- Studio floor below table (visual only) -->
    <geom name="floor_vis" type="plane" pos="0 0 {z_t-0.18:.4f}" size="4 4 0.05" contype="0" conaffinity="0" rgba="0.10 0.11 0.13 1"/>
    <!-- Table collision plane (invisible) + textured butcher-block tabletop (visual) -->
    <geom name="table" type="plane" pos="0 0 {z_t:.5f}" size="1.5 1.5 0.05"
          contype="1" conaffinity="4" condim="4" friction="{mu_t:.4f} {tor_t:.4f} {roll_f:.4f}" solref="{solref}" rgba="0 0 0 0"/>
    <geom name="table_vis" type="box" pos="0 0 {z_t-0.020:.5f}" size="0.58 0.42 0.020" contype="0" conaffinity="0" material="wood_m"/>
    <!-- Aluminum extrusion frame -->
    <geom name="rail_back" type="box" pos="0 0.355 {z_t+0.010:.5f}" size="0.46 0.015 0.010" contype="1" conaffinity="4" material="frame_m"/>
    <geom name="rail_front" type="box" pos="0 -0.365 {z_t+0.010:.5f}" size="0.46 0.015 0.010" contype="1" conaffinity="4" material="frame_m"/>
    <geom name="rail_left" type="box" pos="-0.45 0 {z_t+0.010:.5f}" size="0.022 0.375 0.010" contype="0" conaffinity="0" material="frame_m"/>
    <geom name="rail_right" type="box" pos="0.45 0 {z_t+0.010:.5f}" size="0.022 0.375 0.010" contype="0" conaffinity="0" material="frame_m"/>
    <geom name="hook_l" type="box" pos="-0.15 0.38 {z_t+0.020:.5f}" size="0.008 0.025 0.012" contype="0" conaffinity="0" material="frame_m"/>
    <geom name="hook_r" type="box" pos="0.15 0.38 {z_t+0.020:.5f}" size="0.008 0.025 0.012" contype="0" conaffinity="0" material="frame_m"/>
    <geom name="upright_l" type="box" pos="-0.45 -0.365 {z_t+0.25:.5f}" size="0.014 0.014 0.25" contype="0" conaffinity="0" material="frame_m"/>
    <geom name="upright_r" type="box" pos="0.45 -0.365 {z_t+0.25:.5f}" size="0.014 0.014 0.25" contype="0" conaffinity="0" material="frame_m"/>
    {arm_xml('L', RL, tL)}
    {arm_xml('R', RR, tR)}
    <body name="foam" pos="0 0 {z_t:.5f}">
      <freejoint name="foam_free"/>
{foam_geoms_xml}
    </body>
  </worldbody>
  <actuator>
{act_xml('L')}
{act_xml('R')}
  </actuator>
</mujoco>'''


def make_distortion_maps(calib):
    f_cam, cx_cam, cy_cam, k1_cam = calib["f"], calib["cx"], calib["cy"], calib["k1"]
    uu, vv = np.meshgrid(np.arange(640, dtype=np.float32), np.arange(480, dtype=np.float32))
    xd = (uu - cx_cam) / f_cam
    yd = (vv - cy_cam) / f_cam
    x = xd.copy()
    y = yd.copy()
    for _ in range(5):
        fac = 1.0 + k1_cam * (x * x + y * y)
        x = xd / fac
        y = yd / fac
    return (f_cam * x + cx_cam).astype(np.float32), (f_cam * y + cy_cam).astype(np.float32)


def fit_initial_pose(m, d, r_seg, q_addrs, foam_qadr, foam_gids, map_x, map_y, mask0, rob, phys, calib):
    """Fit the initial flat resting pose (x, y, yaw) on the table to frame 0 mask_foam.png."""
    mujoco.mj_resetData(m, d)
    gl0 = max(0.0, float(rob["gripper_left"][0])) * 0.5
    gr0 = max(0.0, float(rob["gripper_right"][0])) * 0.5
    vals0 = list(rob["joints_left"][0]) + [gl0, gl0] + list(rob["joints_right"][0]) + [gr0, gr0]
    for adr, v in zip(q_addrs, vals0):
        d.qpos[adr] = v
    d.ctrl[:] = vals0

    def render_mask():
        r_seg.update_scene(d, camera="cam")
        seg = r_seg.render()
        is_foam = np.isin(seg[:, :, 0], foam_gids) & (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
        return cv2.remap(is_foam.astype(np.uint8), map_x, map_y, cv2.INTER_NEAREST) > 0

    z_t = phys["z_table"]
    if not mask0.any():
        return np.array([0.0, 0.0, 0.0])

    # Unproject mask centroid to approximate mid-height of flat box
    ys, xs = np.where(mask0)
    uc, vc = float(xs.mean()), float(ys.mean())
    f_c, cx_c, cy_c, k1_c = calib["f"], calib["cx"], calib["cy"], calib["k1"]
    R_cw, t_cw = calib["R_cw"], calib["t_cw"]
    cam_pos = -R_cw.T @ t_cw
    xd0 = (uc - cx_c) / f_c
    yd0 = (vc - cy_c) / f_c
    xc0, yc0 = xd0, yd0
    for _ in range(5):
        fc = 1.0 + k1_c * (xc0 * xc0 + yc0 * yc0)
        xc0, yc0 = xd0 / fc, yd0 / fc
    ray_w = R_cw.T @ np.array([xc0, yc0, 1.0])
    s_hit = (z_t + 0.5 * phys["H"] - cam_pos[2]) / ray_w[2]
    p_est = cam_pos + s_hit * ray_w

    # Coarse yaw sweep across [-80, +80] deg using MuJoCo's exact z-buffered segmentation.
    best_iou = -1.0
    best_p = np.array([p_est[0], p_est[1], 0.0])
    for yaw_deg in range(-80, 85, 10):
        yaw = np.radians(yaw_deg)
        q = Rotation.from_euler("z", yaw).as_quat()
        d.qpos[foam_qadr:foam_qadr + 3] = [p_est[0], p_est[1], z_t]
        d.qpos[foam_qadr + 3:foam_qadr + 7] = [q[3], q[0], q[1], q[2]]
        mujoco.mj_forward(m, d)
        pred = render_mask()
        iou = np.logical_and(pred, mask0).sum() / max(np.logical_or(pred, mask0).sum(), 1)
        if iou > best_iou:
            best_iou = iou
            best_p = np.array([p_est[0], p_est[1], yaw])

    def obj(xyy):
        q = Rotation.from_euler("z", xyy[2]).as_quat()
        d.qpos[foam_qadr:foam_qadr + 3] = [xyy[0], xyy[1], z_t]
        d.qpos[foam_qadr + 3:foam_qadr + 7] = [q[3], q[0], q[1], q[2]]
        mujoco.mj_forward(m, d)
        pred = render_mask()
        return 1.0 - np.logical_and(pred, mask0).sum() / max(np.logical_or(pred, mask0).sum(), 1)

    simplex = np.array([
        best_p,
        best_p + [0.022, 0.0, 0.0],
        best_p + [0.0, 0.022, 0.0],
        best_p + [0.0, 0.0, 0.11],
    ])
    sol = minimize(
        obj,
        best_p,
        method="Nelder-Mead",
        options={"initial_simplex": simplex, "maxfev": 80, "xatol": 1e-3, "fatol": 1e-4},
    )

    # Fallback: if refined IoU is poor (< 0.85), search the remaining yaw angles
    if 1.0 - sol.fun < 0.85:
        alt_iou = -1.0
        alt_p = best_p
        for yaw_deg in range(-180, 180, 15):
            if -80 <= yaw_deg <= 80:
                continue
            yaw = np.radians(yaw_deg)
            q = Rotation.from_euler("z", yaw).as_quat()
            d.qpos[foam_qadr:foam_qadr + 3] = [p_est[0], p_est[1], z_t]
            d.qpos[foam_qadr + 3:foam_qadr + 7] = [q[3], q[0], q[1], q[2]]
            mujoco.mj_forward(m, d)
            pred = render_mask()
            iou = np.logical_and(pred, mask0).sum() / max(np.logical_or(pred, mask0).sum(), 1)
            if iou > alt_iou:
                alt_iou = iou
                alt_p = np.array([p_est[0], p_est[1], yaw])
        alt_simplex = np.array([
            alt_p,
            alt_p + [0.022, 0.0, 0.0],
            alt_p + [0.0, 0.022, 0.0],
            alt_p + [0.0, 0.0, 0.11],
        ])
        alt_sol = minimize(
            obj,
            alt_p,
            method="Nelder-Mead",
            options={"initial_simplex": alt_simplex, "maxfev": 80, "xatol": 1e-3, "fatol": 1e-4},
        )
        if alt_sol.fun < sol.fun:
            sol = alt_sol
    return sol.x


def run_simulation(in_dir, out_dir, render=False):
    os.makedirs(out_dir, exist_ok=True)
    mask0_img = cv2.imread(os.path.join(in_dir, "mask_foam.png"), cv2.IMREAD_GRAYSCALE)
    if mask0_img is None:
        raise FileNotFoundError(f"Could not read {os.path.join(in_dir, 'mask_foam.png')}")
    mask0 = mask0_img > 127
    rob = np.load(os.path.join(in_dir, "robot.npz"))
    t_arr = np.asarray(rob["t"], dtype=np.float64)
    T = len(t_arr)

    xml = build_mj_xml(PHYS, CALIB)
    assets = {"wood.png": make_butcher_block_png(512)}
    m = mujoco.MjModel.from_xml_string(xml, assets=assets)
    d = mujoco.MjData(m)
    map_x, map_y = make_distortion_maps(CALIB)

    q_names = (
        [f"L_j{k}" for k in range(6)] + ["L_g_p", "L_g_m"]
        + [f"R_j{k}" for k in range(6)] + ["R_g_p", "R_g_m"]
    )
    q_addrs = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nm)] for nm in q_names]
    foam_qadr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "foam_free")]
    foam_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "foam")
    foam_gids = [i for i in range(m.ngeom) if m.geom_bodyid[i] == foam_bid]

    r_seg = mujoco.Renderer(m, 480, 640)
    r_seg.enable_segmentation_rendering()

    # 1. Fit initial foam pose to frame 0
    x0, y0, yaw0 = fit_initial_pose(
        m, d, r_seg, q_addrs, foam_qadr, foam_gids, map_x, map_y, mask0, rob, PHYS, CALIB
    )

    # 2. Reset cleanly and run ONE deterministic physics simulation from frame 0 to T-1
    mujoco.mj_resetData(m, d)
    gl_all = np.maximum(0.0, np.asarray(rob["gripper_left"], dtype=np.float64)) * 0.5
    gr_all = np.maximum(0.0, np.asarray(rob["gripper_right"], dtype=np.float64)) * 0.5
    jl_all = np.asarray(rob["joints_left"], dtype=np.float64)
    jr_all = np.asarray(rob["joints_right"], dtype=np.float64)

    vals0 = list(jl_all[0]) + [gl_all[0], gl_all[0]] + list(jr_all[0]) + [gr_all[0], gr_all[0]]
    for adr, v in zip(q_addrs, vals0):
        d.qpos[adr] = v
    d.ctrl[:] = vals0
    q0 = Rotation.from_euler("z", yaw0).as_quat()
    d.qpos[foam_qadr:foam_qadr + 3] = [x0, y0, PHYS["z_table"]]
    d.qpos[foam_qadr + 3:foam_qadr + 7] = [q0[3], q0[0], q0[1], q0[2]]
    mujoco.mj_forward(m, d)

    masks = np.zeros((T, 480, 640), dtype=bool)
    r_rgb = None
    w_cam = None
    w_nov = None
    if render:
        r_rgb = mujoco.Renderer(m, 480, 640)
        w_cam = imageio_ffmpeg.write_frames(
            os.path.join(out_dir, "camera.mp4"), (640, 480), fps=10, macro_block_size=1
        )
        w_cam.send(None)
        w_nov = imageio_ffmpeg.write_frames(
            os.path.join(out_dir, "novel.mp4"), (640, 480), fps=10, macro_block_size=1
        )
        w_nov.send(None)

    def capture_frame(idx):
        r_seg.update_scene(d, camera="cam")
        seg = r_seg.render()
        is_foam = np.isin(seg[:, :, 0], foam_gids) & (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
        masks[idx] = cv2.remap(is_foam.astype(np.uint8), map_x, map_y, cv2.INTER_NEAREST) > 0
        if render:
            r_rgb.update_scene(d, camera="cam")
            cam_rgb = cv2.remap(r_rgb.render(), map_x, map_y, cv2.INTER_LINEAR)
            w_cam.send(np.ascontiguousarray(cam_rgb))
            r_rgb.update_scene(d, camera="novel")
            nov_rgb = r_rgb.render()
            w_nov.send(np.ascontiguousarray(nov_rgb))

    capture_frame(0)
    base_dt = 0.002
    for f_i in range(T - 1):
        dt_frame = max(1e-4, float(t_arr[f_i + 1] - t_arr[f_i]))
        n_sub = max(1, int(round(dt_frame / base_dt)))
        m.opt.timestep = dt_frame / n_sub
        jl0, jl1 = jl_all[f_i], jl_all[f_i + 1]
        jr0, jr1 = jr_all[f_i], jr_all[f_i + 1]
        gl0, gl1 = gl_all[f_i], gl_all[f_i + 1]
        gr0, gr1 = gr_all[f_i], gr_all[f_i + 1]
        for s in range(1, n_sub + 1):
            a = s / n_sub
            jl = (1.0 - a) * jl0 + a * jl1
            jr = (1.0 - a) * jr0 + a * jr1
            gl = (1.0 - a) * gl0 + a * gl1
            gr = (1.0 - a) * gr0 + a * gr1
            d.ctrl[:] = [
                jl[0], jl[1], jl[2], jl[3], jl[4], jl[5], gl, gl,
                jr[0], jr[1], jr[2], jr[3], jr[4], jr[5], gr, gr,
            ]
            mujoco.mj_step(m, d)
        capture_frame(f_i + 1)

    m.opt.timestep = base_dt
    r_seg.close()
    if render:
        r_rgb.close()
        w_cam.close()
        w_nov.close()

    np.savez_compressed(os.path.join(out_dir, "masks.npz"), foam=masks)


def main():
    parser = argparse.ArgumentParser(description="WidowX AI foam-box physics simulator")
    parser.add_argument("in_dir", help="Input directory containing first.png, mask_foam.png, robot.npz")
    parser.add_argument("out_dir", help="Output directory for masks.npz (and camera.mp4, novel.mp4)")
    parser.add_argument("--render", action="store_true", help="Also render camera.mp4 and novel.mp4")
    args = parser.parse_args()
    run_simulation(args.in_dir, args.out_dir, render=args.render)


if __name__ == "__main__":
    main()
