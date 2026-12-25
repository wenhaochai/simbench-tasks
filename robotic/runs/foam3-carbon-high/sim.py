import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cv2
import imageio_ffmpeg
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

cv2.setNumThreads(1)

# ==============================================================================
# 1. CALIBRATED SCENE, CAMERA, ROBOT & MOLDED EPS FOAM PARAMETERS
#    World frame: Z_W = 0 is the wooden tabletop surface (+X right, +Y away, +Z up)
# ==============================================================================
H_BASE = 0.0060
HDX = 0.45202
DYLR = 0.01227
YAW_L = np.radians(-2.443)
YAW_R = np.radians(183.904)
DTIP = 0.00332
Y_GAP_L = 0.0042
Y_GAP_R = 0.0012

F_PX = 480.269
CAM_POS = np.array([-0.01080, -0.41778, 1.17093 + H_BASE], dtype=np.float64)
CAM_EULER = np.radians([-27.792, -0.642, -0.299])
R_CW_CV = R.from_euler("xyz", CAM_EULER).as_matrix() @ np.diag([1.0, -1.0, -1.0])
R_WC_MJ = R_CW_CV.T @ np.diag([1.0, -1.0, -1.0])
CAM_QUAT = np.roll(R.from_matrix(R_WC_MJ).as_quat(), 1)  # (w, x, y, z)
FOVY_DEG = float(2.0 * np.degrees(np.arctan(240.0 / F_PX)))

DT_NOM = 0.002
MU_TABLE = 0.57
MU_GRIP = 0.98
R_EDGE = 0.0130

FOAM_PARAMS = dict(
    W=0.3055,
    L=0.2990,
    H=0.1160,
    t_side=0.0380,
    t_ear=0.0360,
    l_ear=0.0410,
    w_notch=0.0620,
    h_notch_floor=0.0240,
    t_bot=0.0380,
    h_bot=0.0720,
    t_top=0.0350,
    w_pad=0.1660,
    h_top=0.0820,
    h_pad_mid=0.0450,
    h_chan=0.0120,
    top_cut_y=0.0230,
)


# ==============================================================================
# 2. PROCEDURAL TEXTURES & MJCF SCENE CONSTRUCTION (ZERO EXTERNAL ASSETS)
# ==============================================================================
def generate_butcher_block_texture(h=512, w=512):
    """Procedural warm maple butcher-block wood plank texture."""
    rng = np.random.default_rng(42)
    img = np.zeros((h, w, 3), dtype=np.float32)
    n_planks = 9
    plank_h = h // n_planks
    x = np.linspace(0.0, 1.0, w)[None, :]
    y = np.linspace(0.0, 1.0, h)[:, None]

    for p in range(n_planks):
        y0 = p * plank_h
        y1 = h if p == n_planks - 1 else (p + 1) * plank_h
        splits = [0] + sorted(rng.integers(90, w - 90, size=2).tolist()) + [w]
        for s_i in range(len(splits) - 1):
            x0, x1 = splits[s_i], splits[s_i + 1]
            tone = rng.uniform(-16.0, 16.0)
            base_rgb = np.array([196.0 + tone, 164.0 + 0.85 * tone, 128.0 + 0.70 * tone])
            ph, pw = y1 - y0, x1 - x0
            yy = np.linspace(0.0, 1.0, ph)[:, None]
            xx = np.linspace(0.0, 1.0, pw)[None, :]
            freq1 = rng.uniform(10.0, 22.0)
            freq2 = rng.uniform(28.0, 55.0)
            phase = rng.uniform(0.0, 6.28)
            grain = (
                5.5 * np.sin(freq1 * yy + 1.8 * np.sin(3.1 * xx + phase))
                + 2.8 * np.sin(freq2 * yy + 2.5 * xx)
                + rng.normal(0.0, 1.8, (ph, pw))
            )
            patch = base_rgb[None, None, :] + grain[:, :, None] * np.array([1.0, 0.85, 0.68])
            patch[0, :, :] *= 0.82
            if x0 > 0:
                patch[:, 0:2, :] *= 0.80
            img[y0:y1, x0:x1] = patch

    r2 = ((x - 0.58) ** 2) * 0.9 + ((y - 0.52) ** 2) * 1.1
    img *= (1.10 - 0.32 * r2)[:, :, None]
    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def make_finger_verts(side_sign, y_inner):
    x_tip = 0.123762 + DTIP
    x_mid = 0.123762 - 0.0480
    yi = side_sign * y_inner
    yo_tip = side_sign * (y_inner + 0.0025)
    yo_mid = side_sign * (y_inner + 0.0170)
    verts = [
        [x_tip, yi, -0.0045],
        [x_tip, yi, +0.0045],
        [x_tip, yo_tip, -0.0040],
        [x_tip, yo_tip, +0.0040],
        [x_mid, yi, -0.0100],
        [x_mid, yi, +0.0100],
        [x_mid, yo_mid, -0.0095],
        [x_mid, yo_mid, +0.0095],
    ]
    return " ".join(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}" for v in verts)


def make_arm_xml(prefix, pos_str, yaw_rad, y_gap_half, friction_str):
    """Exact 6-DOF WidowX AI kinematic chain + parallel jaw gripper & D405 wrist pods."""
    qw = [np.cos(yaw_rad / 2.0), 0.0, 0.0, np.sin(yaw_rad / 2.0)]
    q_str = " ".join(f"{v:.7f}" for v in qw)
    return f"""
    <body name="{prefix}_base" pos="{pos_str}" quat="{q_str}">
      <geom group="0" material="arm_mat" type="cylinder" fromto="0 0 0 0 0 0.065" size="0.044" rgba="0.12 0.13 0.14 1" contype="0" conaffinity="0"/>
      <body name="{prefix}_link1" pos="0 0 0">
        <joint name="{prefix}_j1" type="hinge" axis="0 0 1" armature="0.05" damping="2.0"/>
        <geom group="0" material="arm_mat" type="cylinder" fromto="0 -0.036 0.1035 0 0.036 0.1035" size="0.040" rgba="0.13 0.14 0.15 1" contype="0" conaffinity="0"/>
        <geom group="0" material="arm_mat" type="box" pos="0.010 0 0.082" size="0.032 0.032 0.025" rgba="0.12 0.13 0.14 1" contype="0" conaffinity="0"/>
        <body name="{prefix}_link2" pos="0.020 0 0.1035">
          <joint name="{prefix}_j2" type="hinge" axis="0 1 0" armature="0.05" damping="2.0"/>
          <geom group="0" material="arm_mat" type="box" pos="-0.132 0 0" size="0.135 0.024 0.022" rgba="0.13 0.14 0.16 1" contype="0" conaffinity="0"/>
          <geom group="0" material="arm_mat" type="cylinder" fromto="-0.264 -0.034 0 -0.264 0.034 0" size="0.035" rgba="0.12 0.13 0.14 1" contype="0" conaffinity="0"/>
          <body name="{prefix}_link3" pos="-0.264 0 0">
            <joint name="{prefix}_j3" type="hinge" axis="0 -1 0" armature="0.05" damping="2.0"/>
            <geom group="0" material="arm_mat" type="box" pos="0.025 0 0.032" size="0.032 0.023 0.036" rgba="0.13 0.14 0.15 1" contype="0" conaffinity="0"/>
            <geom group="0" material="arm_mat" type="box" pos="0.132 0 0.060" size="0.115 0.022 0.019" rgba="0.14 0.15 0.17 1" contype="2" conaffinity="1" priority="1" friction="{friction_str}"/>
            <body name="{prefix}_link4" pos="0.245 0 0.060">
              <joint name="{prefix}_j4" type="hinge" axis="0 -1 0" armature="0.03" damping="1.0"/>
              <geom group="0" material="arm_mat" type="cylinder" fromto="0 -0.026 0 0 0.026 0" size="0.026" rgba="0.13 0.14 0.15 1" contype="2" conaffinity="1" priority="1" friction="{friction_str}"/>
              <geom group="0" material="arm_mat" type="box" pos="0.034 0 0" size="0.034 0.025 0.022" rgba="0.15 0.16 0.18 1" contype="2" conaffinity="1" priority="1" friction="{friction_str}"/>
              <body name="{prefix}_link5" pos="0.06775 0 0">
                <joint name="{prefix}_j5" type="hinge" axis="0 0 -1" armature="0.02" damping="0.8"/>
                <geom group="0" material="arm_mat" type="cylinder" fromto="0 0 -0.026 0 0 0.026" size="0.027" rgba="0.13 0.14 0.15 1" contype="2" conaffinity="1" priority="1" friction="{friction_str}"/>
                <geom group="0" material="arm_mat" type="cylinder" fromto="-0.005 0 0.025 -0.005 0 0.030" size="0.034" rgba="0.32 0.34 0.36 1" contype="0" conaffinity="0"/>
                <body name="{prefix}_link6" pos="0.06125 0 0">
                  <joint name="{prefix}_j6" type="hinge" axis="1 0 0" armature="0.02" damping="0.5"/>
                  <site name="{prefix}_hand" pos="0.123762 0 0"/>
                  <geom group="4" type="sphere" pos="0.026 0.014 0.025" size="0.0022" material="led_mat" mass="0" contype="0" conaffinity="0"/>
                  <geom group="4" type="sphere" pos="0.046 0.000 0.025" size="0.0018" material="led_mat" mass="0" contype="0" conaffinity="0"/>
                  <geom group="4" type="capsule" fromto="0.010 0.022 0.022 0.048 0.062 0.036" size="0.0028" rgba="0.08 0.08 0.09 1" mass="0" contype="0" conaffinity="0"/>
                  <geom group="4" type="capsule" fromto="0.048 0.062 0.036 0.068 0.076 0.010" size="0.0028" rgba="0.08 0.08 0.09 1" mass="0" contype="0" conaffinity="0"/>
                  <geom group="4" type="capsule" fromto="0.010 -0.022 0.022 0.048 -0.062 0.036" size="0.0028" rgba="0.08 0.08 0.09 1" mass="0" contype="0" conaffinity="0"/>
                  <geom group="4" type="capsule" fromto="0.048 -0.062 0.036 0.068 -0.076 0.010" size="0.0028" rgba="0.08 0.08 0.09 1" mass="0" contype="0" conaffinity="0"/>
                  <geom group="0" material="arm_mat" type="box" pos="0.032 0 0" size="0.032 0.026 0.024" rgba="0.12 0.13 0.14 1" contype="2" conaffinity="1" priority="1" friction="{friction_str}"/>
                  <geom group="0" material="arm_mat" type="box" pos="0.060 0 0" size="0.010 0.048 0.011" rgba="0.20 0.21 0.23 1" contype="2" conaffinity="1" priority="1" friction="{friction_str}"/>
                  <geom group="0" material="arm_mat" type="capsule" fromto="0.048 0.024 0 0.068 0.068 -0.003" size="0.005" rgba="0.12 0.12 0.13 1" contype="0" conaffinity="0"/>
                  <geom group="0" material="arm_mat" type="capsule" fromto="0.048 -0.024 0 0.068 -0.068 -0.003" size="0.005" rgba="0.12 0.12 0.13 1" contype="0" conaffinity="0"/>
                  <geom name="{prefix}_pod_p" group="0" material="arm_mat" type="box" pos="0.070 0.080 -0.003" size="0.020 0.018 0.015" rgba="0.11 0.12 0.13 1" contype="0" conaffinity="0"/>
                  <geom name="{prefix}_pod_n" group="0" material="arm_mat" type="box" pos="0.070 -0.080 -0.003" size="0.020 0.018 0.015" rgba="0.11 0.12 0.13 1" contype="0" conaffinity="0"/>
                  <body name="{prefix}_finger_p" pos="0 0 0">
                    <joint name="{prefix}_g_p" type="slide" axis="0 1 0" armature="0.01" damping="5.0"/>
                    <geom group="0" material="arm_mat" type="box" pos="0.068 {y_gap_half + 0.010:.5f} 0" size="0.010 0.010 0.014" rgba="0.12 0.13 0.14 1" contype="2" conaffinity="1" priority="1" friction="{friction_str}"/>
                    <geom group="0" material="arm_mat" type="mesh" mesh="{prefix}_finger_p_mesh" rgba="0.13 0.14 0.15 1" contype="2" conaffinity="1" priority="1" friction="{friction_str}"/>
                  </body>
                  <body name="{prefix}_finger_n" pos="0 0 0">
                    <joint name="{prefix}_g_n" type="slide" axis="0 -1 0" armature="0.01" damping="5.0"/>
                    <geom group="0" material="arm_mat" type="box" pos="0.068 {-y_gap_half - 0.010:.5f} 0" size="0.010 0.010 0.014" rgba="0.12 0.13 0.14 1" contype="2" conaffinity="1" priority="1" friction="{friction_str}"/>
                    <geom group="0" material="arm_mat" type="mesh" mesh="{prefix}_finger_n_mesh" rgba="0.13 0.14 0.15 1" contype="2" conaffinity="1" priority="1" friction="{friction_str}"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
    """


def make_actuators_xml():
    acts = []
    for prefix in ["left", "right"]:
        for j in range(1, 7):
            kp = 1200.0 if j <= 3 else 600.0
            kv = 40.0 if j <= 3 else 18.0
            acts.append(f'<position name="{prefix}_act_j{j}" joint="{prefix}_j{j}" kp="{kp}" kv="{kv}"/>')
        acts.append(f'<position name="{prefix}_act_gp" joint="{prefix}_g_p" kp="800" kv="25"/>')
        acts.append(f'<position name="{prefix}_act_gn" joint="{prefix}_g_n" kp="800" kv="25"/>')
    return "\n    ".join(acts)


def make_foam_xml(p, r_edge=R_EDGE, foam_fric="0.8 0.005 0.0005", density=22.0):
    """
    Composite 3D molded EPS foam box:
    - group 0 & group 2: physical collision & segmentation primitives (rounded longitudinal outer edges,
      central side notches, bottom cross-wall, central raised pad, top lip, and side trenches).
    - group 1: flush visual-only outer wall boxes + trench slot accents (`mass="0" contype="0" conaffinity="0"`)
      for clean RGB rendering without capsule end-cap bumps.
    """
    W, L, H = p["W"], p["L"], p["H"]
    ts, wn, hnf = p["t_side"], p["w_notch"], p["h_notch_floor"]
    t_ear, l_ear = p["t_ear"], p["l_ear"]
    tb, hb_w = p["t_bot"], p["h_bot"]
    tt, wp_full, ht = p["t_top"], p["w_pad"], p["h_top"]
    h_pad_mid, hc, top_cut = p["h_pad_mid"], p["h_chan"], p["top_cut_y"]
    r = r_edge
    geoms = []

    def add_phys_box(name, x0, x1, y0, y1, z0, z1, grp=0, dens=density):
        if x1 - x0 < 1e-4 or y1 - y0 < 1e-4 or z1 - z0 < 1e-4:
            return
        cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
        sx, sy, sz = 0.5 * (x1 - x0), 0.5 * (y1 - y0), 0.5 * (z1 - z0)
        geoms.append(
            f'<geom name="foam_{name}" group="{grp}" type="box" '
            f'pos="{cx:.5f} {cy:.5f} {cz:.5f}" size="{sx:.5f} {sy:.5f} {sz:.5f}" '
            f'material="foam_mat" density="{dens}" friction="{foam_fric}" contype="1" conaffinity="3"/>'
        )

    def add_vis_box(name, x0, x1, y0, y1, z0, z1):
        cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
        sx, sy, sz = 0.5 * (x1 - x0), 0.5 * (y1 - y0), 0.5 * (z1 - z0)
        geoms.append(
            f'<geom name="vfoam_{name}" group="1" type="box" '
            f'pos="{cx:.5f} {cy:.5f} {cz:.5f}" size="{sx:.5f} {sy:.5f} {sz:.5f}" '
            f'material="foam_mat" mass="0" contype="0" conaffinity="0"/>'
        )

    y_ear_start = L / 2.0 - l_ear
    for s_tag, sgn in [("L", -1), ("R", +1)]:
        x_in0, x_in1 = (-W / 2.0 + r, -W / 2.0 + ts) if sgn == -1 else (W / 2.0 - ts, W / 2.0 - r)
        ear_w = max(r + 0.002, t_ear)
        x_ear_in0, x_ear_in1 = (-W / 2.0 + r, -W / 2.0 + ear_w) if sgn == -1 else (W / 2.0 - ear_w, W / 2.0 - r)
        x_out0, x_out1 = (-W / 2.0, -W / 2.0 + r) if sgn == -1 else (W / 2.0 - r, W / 2.0)
        xc_cap = -W / 2.0 + r if sgn == -1 else W / 2.0 - r

        add_phys_box(f"{s_tag}_bot_in", x_in0, x_in1, -L / 2.0 + r, -wn / 2.0, 0.0, H, grp=2)
        add_phys_box(f"{s_tag}_bot_out", x_out0, x_out1, -L / 2.0 + r, -wn / 2.0, r, H - r, grp=2)
        add_phys_box(f"{s_tag}_top_in", x_in0, x_in1, +wn / 2.0, y_ear_start, 0.0, H, grp=2)
        add_phys_box(f"{s_tag}_ear_in", x_ear_in0, x_ear_in1, y_ear_start, +L / 2.0 - r, 0.0, H, grp=2)
        add_phys_box(f"{s_tag}_top_out", x_out0, x_out1, +wn / 2.0, +L / 2.0 - r, r, H - r, grp=2)
        add_phys_box(f"{s_tag}_mid_in", x_in0, x_in1, -wn / 2.0, +wn / 2.0, 0.0, hnf, grp=2)
        if hnf > r:
            add_phys_box(f"{s_tag}_mid_out", x_out0, x_out1, -wn / 2.0, +wn / 2.0, r, hnf, grp=2)

        geoms.append(
            f'<geom name="foam_{s_tag}_cap_b" group="2" type="capsule" '
            f'fromto="{xc_cap:.5f} {-L/2.0+r:.5f} {r:.5f} {xc_cap:.5f} {L/2.0-r:.5f} {r:.5f}" '
            f'size="{r:.5f}" material="foam_mat" density="1" friction="{foam_fric}" contype="1" conaffinity="3"/>'
        )
        geoms.append(
            f'<geom name="foam_{s_tag}_cap_tb" group="2" type="capsule" '
            f'fromto="{xc_cap:.5f} {-L/2.0+r:.5f} {H-r:.5f} {xc_cap:.5f} {-wn/2.0:.5f} {H-r:.5f}" '
            f'size="{r:.5f}" material="foam_mat" density="1" friction="{foam_fric}" contype="1" conaffinity="3"/>'
        )
        geoms.append(
            f'<geom name="foam_{s_tag}_cap_tt" group="2" type="capsule" '
            f'fromto="{xc_cap:.5f} {wn/2.0:.5f} {H-r:.5f} {xc_cap:.5f} {L/2.0-r:.5f} {H-r:.5f}" '
            f'size="{r:.5f}" material="foam_mat" density="1" friction="{foam_fric}" contype="1" conaffinity="3"/>'
        )

        xw0, xw1 = (-W / 2.0, -W / 2.0 + ts) if sgn == -1 else (W / 2.0 - ts, W / 2.0)
        xe0, xe1 = (-W / 2.0, -W / 2.0 + t_ear) if sgn == -1 else (W / 2.0 - t_ear, W / 2.0)
        add_vis_box(f"{s_tag}_vbot", xw0, xw1, -L / 2.0, -wn / 2.0, 0.0, H)
        add_vis_box(f"{s_tag}_vtop", xw0, xw1, +wn / 2.0, y_ear_start, 0.0, H)
        add_vis_box(f"{s_tag}_vear", xe0, xe1, y_ear_start, +L / 2.0, 0.0, H)
        add_vis_box(f"{s_tag}_vmid", xw0, xw1, -wn / 2.0, +wn / 2.0, 0.0, hnf)

    wi = W / 2.0 - ts
    wp = wp_full / 2.0
    add_phys_box("bot_wall", -wi, +wi, -L / 2.0, -L / 2.0 + tb, 0.0, hb_w, grp=0)
    add_phys_box("top_lip", -wp, +wp, +L / 2.0 - tt, +L / 2.0, 0.0, ht, grp=0)
    add_phys_box("chan_L", -wi, -wp, -L / 2.0 + tb, +L / 2.0 - top_cut, 0.0, hc, grp=0)
    add_phys_box("chan_R", +wp, +wi, -L / 2.0 + tb, +L / 2.0 - top_cut, 0.0, hc, grp=0)
    add_phys_box("mid_pad", -wp, +wp, -L / 2.0 + tb, +L / 2.0 - tt, 0.0, h_pad_mid, grp=0)

    for sx in [-0.098, +0.098]:
        for sy in [-0.062, +0.048]:
            geoms.append(
                f'<geom group="1" type="box" pos="{sx:.4f} {sy:.4f} {hc + 0.0003:.5f}" '
                f'size="0.0085 0.021 0.0003" rgba="0.73 0.75 0.78 1" mass="0" contype="0" conaffinity="0"/>'
            )
    return "\n      ".join(geoms)


def make_scene_decor_xml():
    """Visual-only 3D workstation decor (group 4: wood tabletop, 2020 gantry rails, curtains, lab floor)."""
    hooks = "\n    ".join(
        f'<geom group="4" type="capsule" fromto="{hx} 0.352 0.020 {hx} 0.364 0.066" '
        f'size="0.0055" rgba="0.07 0.08 0.09 1" contype="0" conaffinity="0"/>'
        for hx in [-0.39, -0.13, 0.08, 0.36]
    )
    return f"""
    <geom name="lab_floor" group="4" type="box" pos="0 0.12 -0.68" size="1.8 1.4 0.02" rgba="0.72 0.93 0.98 1" contype="0" conaffinity="0"/>
    <geom name="curtain_valance" group="4" type="box" pos="0 0.32 0.88" size="0.95 0.06 0.22" quat="0.940 0.342 0 0" rgba="0.02 0.025 0.03 1" contype="0" conaffinity="0"/>
    <geom name="curtain_back" group="4" type="box" pos="0 0.58 0.45" size="1.30 0.04 0.55" quat="0.976 0.216 0 0" rgba="0.02 0.025 0.03 1" contype="0" conaffinity="0"/>
    <geom name="curtain_left" group="4" type="box" pos="-0.68 0.05 0.52" size="0.07 0.78 0.58" quat="0.976 0 0.216 0" rgba="0.02 0.025 0.03 1" contype="0" conaffinity="0"/>
    <geom name="curtain_right" group="4" type="box" pos="0.68 0.05 0.52" size="0.07 0.78 0.58" quat="0.976 0 -0.216 0" rgba="0.02 0.025 0.03 1" contype="0" conaffinity="0"/>
    <geom name="wood_slab" group="4" type="box" pos="0 0.005 -0.0182" size="0.578 0.366 0.018" material="wood_mat" contype="0" conaffinity="0"/>
    <geom group="4" type="box" pos="0 0.348 0.010" size="0.490 0.012 0.010" material="arm_mat" rgba="0.08 0.09 0.10 1" contype="0" conaffinity="0"/>
    <geom group="4" type="box" pos="0 -0.352 0.010" size="0.530 0.012 0.010" material="arm_mat" rgba="0.08 0.09 0.10 1" contype="0" conaffinity="0"/>
    <geom group="4" type="box" pos="-0.452 0.0 0.010" size="0.012 0.355 0.010" material="arm_mat" rgba="0.08 0.09 0.10 1" contype="0" conaffinity="0"/>
    <geom group="4" type="box" pos="-0.486 0.0 0.010" size="0.010 0.355 0.010" material="arm_mat" rgba="0.08 0.09 0.10 1" contype="0" conaffinity="0"/>
    <geom group="4" type="box" pos="0.452 0.0 0.010" size="0.012 0.355 0.010" material="arm_mat" rgba="0.08 0.09 0.10 1" contype="0" conaffinity="0"/>
    <geom group="4" type="box" pos="0.486 0.0 0.010" size="0.010 0.355 0.010" material="arm_mat" rgba="0.08 0.09 0.10 1" contype="0" conaffinity="0"/>
    <geom group="4" type="capsule" fromto="-0.468 -0.05 0.020 -0.520 -0.35 0.35" size="0.010" material="arm_mat" rgba="0.07 0.08 0.09 1" contype="0" conaffinity="0"/>
    <geom group="4" type="capsule" fromto="0.468 -0.05 0.020 0.520 -0.35 0.35" size="0.010" material="arm_mat" rgba="0.07 0.08 0.09 1" contype="0" conaffinity="0"/>
    <geom group="4" type="cylinder" fromto="0 -0.365 0.015 0 -0.340 0.025" size="0.018" material="arm_mat" rgba="0.20 0.22 0.24 1" contype="0" conaffinity="0"/>
    {hooks}
    """


def build_mujoco_model(upload_texture=False):
    grip_fric = f"{MU_GRIP} 0.015 0.002"
    xml = f"""
    <mujoco>
      <option timestep="{DT_NOM}" integrator="implicitfast" cone="elliptic" impratio="10"/>
      <default><geom condim="4" solref="0.010 1.0" solimp="0.85 0.97 0.004 0.5 2"/></default>
      <visual>
        <global offwidth="640" offheight="480"/>
        <quality shadowsize="2048"/>
        <headlight ambient="0.30 0.30 0.31" diffuse="0.18 0.18 0.18" specular="0.06 0.06 0.06"/>
      </visual>
      <asset>
        <texture name="wood_tex" type="2d" builtin="flat" width="512" height="512" rgb1="0.72 0.56 0.40"/>
        <material name="wood_mat" texture="wood_tex" specular="0.28" shininess="0.20"/>
        <material name="foam_mat" rgba="0.91 0.93 0.95 1" specular="0.04" shininess="0.08" reflectance="0"/>
        <material name="arm_mat" specular="0.42" shininess="0.32"/>
        <material name="led_mat" rgba="0.20 1.0 0.45 1" emission="0.95"/>
        <mesh name="left_finger_p_mesh" vertex="{make_finger_verts(+1, Y_GAP_L)}"/>
        <mesh name="left_finger_n_mesh" vertex="{make_finger_verts(-1, Y_GAP_L)}"/>
        <mesh name="right_finger_p_mesh" vertex="{make_finger_verts(+1, Y_GAP_R)}"/>
        <mesh name="right_finger_n_mesh" vertex="{make_finger_verts(-1, Y_GAP_R)}"/>
      </asset>
      <worldbody>
        <light name="key_light" pos="0.18 -0.10 1.25" dir="-0.14 0.09 -1.0" diffuse="0.74 0.73 0.70" specular="0.30 0.30 0.30" castshadow="true"/>
        <light name="fill_light" pos="-0.26 0.14 1.28" dir="0.18 -0.08 -1.0" diffuse="0.23 0.25 0.28" specular="0.08 0.08 0.08" castshadow="false"/>
        <light name="novel_rim" pos="-0.48 -0.82 0.70" dir="0.45 0.75 -0.32" diffuse="0.20 0.21 0.24" specular="0.18 0.18 0.20" castshadow="false"/>
        <camera name="cam" pos="{CAM_POS[0]} {CAM_POS[1]} {CAM_POS[2]}" quat="{CAM_QUAT[0]} {CAM_QUAT[1]} {CAM_QUAT[2]} {CAM_QUAT[3]}" fovy="{FOVY_DEG}"/>
        <camera name="novel_cam" pos="-0.38 -0.68 0.48" xyaxes="0.87 -0.49 0.0  0.24 0.43 0.87" fovy="47"/>
        <geom name="table" group="3" type="plane" pos="0 0 0" size="1.5 1.5 0.05" rgba="0 0 0 0" friction="{MU_TABLE} 0.005 0.0005" priority="2" contype="1" conaffinity="1"/>
        {make_scene_decor_xml()}
        {make_arm_xml("left", f"{-HDX} {-DYLR} {H_BASE}", YAW_L, Y_GAP_L, grip_fric)}
        {make_arm_xml("right", f"{+HDX} {+DYLR} {H_BASE}", YAW_R, Y_GAP_R, grip_fric)}
        <body name="foam" pos="0 0 0">
          <freejoint name="foam_free"/>
          {make_foam_xml(FOAM_PARAMS, R_EDGE)}
        </body>
      </worldbody>
      <actuator>{make_actuators_xml()}</actuator>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    if upload_texture:
        tex = generate_butcher_block_texture(512, 512)
        nch = int(m.tex_nchannel[0])
        m.tex_data[: 512 * 512 * nch] = tex.ravel()
    return m


# ==============================================================================
# 3. FRAME-0 START POSE ESTIMATOR (FITTED ONLY TO mask_foam.png & robot.npz[0])
# ==============================================================================
def get_foam_box_corners_local(fp):
    W, L, H = fp["W"], fp["L"], fp["H"]
    ts, wn, hnf = fp["t_side"], fp["w_notch"], fp["h_notch_floor"]
    tb, hb = fp["t_bot"], fp["h_bot"]
    tt, wp_full, ht = fp["t_top"], fp["w_pad"], fp["h_top"]
    hf, hc = fp["h_pad_mid"], fp["h_chan"]
    wi = W / 2.0 - ts
    wp = wp_full / 2.0
    specs = []
    for x0, x1 in [(-W / 2.0, -W / 2.0 + ts), (W / 2.0 - ts, W / 2.0)]:
        specs.append((x0, x1, -L / 2.0, -wn / 2.0, 0.0, H))
        specs.append((x0, x1, -wn / 2.0, +wn / 2.0, 0.0, hnf))
        specs.append((x0, x1, +wn / 2.0, +L / 2.0, 0.0, H))
    specs.append((-wi, +wi, -L / 2.0, -L / 2.0 + tb, 0.0, hb))
    specs.append((-wp, +wp, +L / 2.0 - tt, +L / 2.0, 0.0, ht))
    specs.append((-wi, -wp, -L / 2.0 + tb, +L / 2.0, 0.0, hc))
    specs.append((+wp, +wi, -L / 2.0 + tb, +L / 2.0, 0.0, hc))
    specs.append((-wp, +wp, -L / 2.0 + tb, +L / 2.0 - tt, 0.0, hf))
    boxes = []
    for x0, x1, y0, y1, z0, z1 in specs:
        boxes.append(
            np.array(
                [
                    [x0, y0, z0],
                    [x1, y0, z0],
                    [x1, y1, z0],
                    [x0, y1, z0],
                    [x0, y0, z1],
                    [x1, y0, z1],
                    [x1, y1, z1],
                    [x0, y1, z1],
                ],
                dtype=np.float64,
            )
        )
    return np.stack(boxes, axis=0)


def gripper_to_slide(g_val):
    return float(np.clip(0.5 * float(g_val), 0.0, 0.050))


def fit_initial_pose(m, d, rend_seg, seg_opt, foam_gids, mask0, rob):
    """Fit 3D resting pose of the foam box at t[0] against mask_foam.png with robot occlusion."""
    if not mask0.any():
        return np.array([0.0, 0.0, 0.0002]), np.array([1.0, 0.0, 0.0, 0.0])

    mujoco.mj_resetData(m, d)
    d.qpos[0:6] = rob["joints_left"][0]
    d.qpos[6:8] = gripper_to_slide(rob["gripper_left"][0])
    d.qpos[8:14] = rob["joints_right"][0]
    d.qpos[14:16] = gripper_to_slide(rob["gripper_right"][0])
    d.qpos[16:19] = [0.0, 0.0, 5.0]
    d.qpos[19:23] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(m, d)

    rend_seg.update_scene(d, camera="cam", scene_option=seg_opt)
    seg0 = rend_seg.render()[:, :, 0]
    table_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
    rob_occ_half = ((seg0 >= 0) & (seg0 != table_gid) & (~np.isin(seg0, foam_gids)))[::2, ::2]
    mask0_half = mask0[::2, ::2]

    ys, xs = np.where(mask0)
    u0, v0 = float(xs.mean()), float(ys.mean())
    ray_w = R_CW_CV.T @ np.array([(u0 - 319.5) / F_PX, (v0 - 239.5) / F_PX, 1.0])
    p_init = CAM_POS + ((0.055 - CAM_POS[2]) / ray_w[2]) * ray_w

    boxes_loc = get_foam_box_corners_local(FOAM_PARAMS)
    canvas = np.zeros((240, 320), dtype=np.uint8)

    def fast_eval_half(bx, by, yaw):
        cy, sy = np.cos(yaw), np.sin(yaw)
        RzT = np.array([[cy, sy, 0.0], [-sy, cy, 0.0], [0.0, 0.0, 1.0]])
        pw = boxes_loc @ RzT + np.array([bx, by, 0.0])
        pc = (pw.reshape(-1, 3) - CAM_POS) @ R_CW_CV.T
        inv_z = (0.5 * F_PX) / pc[:, 2]
        uv = np.empty((len(pc), 2), dtype=np.float32)
        uv[:, 0] = 159.75 + pc[:, 0] * inv_z
        uv[:, 1] = 119.75 + pc[:, 1] * inv_z
        uv_boxes = uv.reshape(len(boxes_loc), 8, 2).astype(np.int32)
        canvas.fill(0)
        for b_idx in range(len(boxes_loc)):
            cv2.fillConvexPoly(canvas, cv2.convexHull(uv_boxes[b_idx]), 1)
        return int(np.logical_xor((canvas > 0) & (~rob_occ_half), mask0_half).sum())

    yaws_grid = np.linspace(-np.pi, np.pi, 72, endpoint=False)
    best_base_yaw = yaws_grid[int(np.argmin([fast_eval_half(p_init[0], p_init[1], yw) for yw in yaws_grid]))]

    def mj_eval_pose(pos3, quat_wxyz):
        d.qpos[16:19] = pos3
        d.qpos[19:23] = quat_wxyz
        mujoco.mj_forward(m, d)
        rend_seg.update_scene(d, camera="cam", scene_option=seg_opt)
        seg = rend_seg.render()[:, :, 0]
        return int(np.logical_xor(np.isin(seg, foam_gids), mask0).sum())

    def flat_quat(yaw):
        q = R.from_euler("z", yaw).as_quat()
        return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)

    def mj_eval_flat(bx, by, yaw):
        return mj_eval_pose([bx, by, 0.0002], flat_quat(yaw))

    best_full_l = 10**9
    best_full_p = [float(p_init[0]), float(p_init[1]), float(best_base_yaw)]

    # Polish all 4 +-90 deg quadrants on exact MuJoCo depth buffer to resolve 90/180 asymmetry globally
    for kq in range(4):
        cp = [float(p_init[0]), float(p_init[1]), float(best_base_yaw + kq * (0.5 * np.pi))]
        cl = fast_eval_half(*cp)
        for step in [0.018, 0.006]:
            imp = True
            while imp:
                imp = False
                for dim, dl in [(0, step), (1, step), (2, step * 2.5)]:
                    for sgn in [-1, +1]:
                        tp = cp.copy()
                        tp[dim] += sgn * dl
                        tl = fast_eval_half(*tp)
                        if tl < cl:
                            cl, cp, imp = tl, tp, True
        ml = mj_eval_flat(*cp)
        for step in [0.005, 0.0015]:
            imp = True
            while imp:
                imp = False
                for dim, dl in [(0, step), (1, step), (2, step * 2.5)]:
                    for sgn in [-1, +1]:
                        tp = cp.copy()
                        tp[dim] += sgn * dl
                        tl = mj_eval_flat(*tp)
                        if tl < ml:
                            ml, cp, imp = tl, tp, True
        if ml < best_full_l:
            best_full_l, best_full_p = ml, cp

    for step in [0.0005]:
        imp = True
        while imp:
            imp = False
            for dim, dl in [(0, step), (1, step), (2, step * 2.5)]:
                for sgn in [-1, +1]:
                    tp = best_full_p.copy()
                    tp[dim] += sgn * dl
                    tl = mj_eval_flat(*tp)
                    if tl < best_full_l:
                        best_full_l, best_full_p, imp = tl, tp, True

    best_pos = np.array([best_full_p[0], best_full_p[1], 0.0002], dtype=np.float64)
    best_quat = flat_quat(best_full_p[2])

    # Fallback check for upright start states (if flat silhouette mismatch exceeds 1200 px)
    if best_full_l > 1200:
        z_up = 0.5 * FOAM_PARAMS["W"] + 0.0002
        p_up = CAM_POS + ((0.5 * FOAM_PARAMS["W"] - CAM_POS[2]) / ray_w[2]) * ray_w
        for side_tilt in [+0.5 * np.pi, -0.5 * np.pi]:
            def up_quat(yaw):
                q = (R.from_euler("z", yaw) * R.from_euler("y", side_tilt)).as_quat()
                return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)

            yaws_u = np.linspace(-np.pi, np.pi, 24, endpoint=False)
            uy0 = float(yaws_u[int(np.argmin([mj_eval_pose([p_up[0], p_up[1], z_up], up_quat(yw)) for yw in yaws_u]))])
            ucp = [float(p_up[0]), float(p_up[1]), uy0]
            uml = mj_eval_pose([ucp[0], ucp[1], z_up], up_quat(ucp[2]))
            for step in [0.012, 0.003, 0.0008]:
                imp = True
                while imp:
                    imp = False
                    for dim, dl in [(0, step), (1, step), (2, step * 2.5)]:
                        for sgn in [-1, +1]:
                            tp = ucp.copy()
                            tp[dim] += sgn * dl
                            tl = mj_eval_pose([tp[0], tp[1], z_up], up_quat(tp[2]))
                            if tl < uml:
                                uml, ucp, imp = tl, tp, True
            if uml < best_full_l:
                best_full_l = uml
                best_pos = np.array([ucp[0], ucp[1], z_up], dtype=np.float64)
                best_quat = up_quat(ucp[2])

    return best_pos, best_quat


# ==============================================================================
# 4. SINGLE-RUN FORWARD PHYSICS SIMULATION & OUTPUT GENERATION
# ==============================================================================
def run_simulation(in_dir, out_dir, do_render=False):
    os.makedirs(out_dir, exist_ok=True)

    mask_path = os.path.join(in_dir, "mask_foam.png")
    robot_path = os.path.join(in_dir, "robot.npz")
    mask_raw = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask_raw is None:
        raise FileNotFoundError(f"Could not read {mask_path}")
    mask0 = mask_raw > 127
    rob = np.load(robot_path)

    T_arr = np.asarray(rob["t"], dtype=np.float64)
    n_frames = len(T_arr)
    joints_l = np.asarray(rob["joints_left"], dtype=np.float64)
    joints_r = np.asarray(rob["joints_right"], dtype=np.float64)
    grip_l = np.asarray(rob["gripper_left"], dtype=np.float64)
    grip_r = np.asarray(rob["gripper_right"], dtype=np.float64)

    m = build_mujoco_model(upload_texture=do_render)
    d = mujoco.MjData(m)
    foam_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "foam")
    foam_gids = np.array([gid for gid in range(m.ngeom) if m.geom_bodyid[gid] == foam_bid], dtype=np.int32)

    seg_opt = mujoco.MjvOption()
    seg_opt.geomgroup[:] = [1, 0, 1, 1, 0, 0]
    rend_seg = mujoco.Renderer(m, 480, 640)
    rend_seg.enable_segmentation_rendering()

    # 1. Fit initial 3D foam box resting pose at frame 0
    start_pos, start_quat = fit_initial_pose(m, d, rend_seg, seg_opt, foam_gids, mask0, rob)

    # 2. Precompute linearly interpolated robot actuator targets across all physics substeps
    sub_counts = []
    sub_dt = []
    t_sub_chunks = []
    for fi in range(1, n_frames):
        dt_f = float(T_arr[fi] - T_arr[fi - 1])
        if dt_f <= 1e-9:
            sub_counts.append(0)
            sub_dt.append(DT_NOM)
        else:
            ns = max(1, int(round(dt_f / DT_NOM)))
            sub_counts.append(ns)
            sub_dt.append(dt_f / ns)
            t_sub_chunks.append(np.linspace(T_arr[fi - 1], T_arr[fi], ns + 1)[1:])

    if t_sub_chunks:
        t_sub_all = np.concatenate(t_sub_chunks)
        ctrl_all = np.zeros((len(t_sub_all), 16), dtype=np.float64)
        for j in range(6):
            ctrl_all[:, j] = np.interp(t_sub_all, T_arr, joints_l[:, j])
            ctrl_all[:, 8 + j] = np.interp(t_sub_all, T_arr, joints_r[:, j])
        gl_sub = np.clip(0.5 * np.interp(t_sub_all, T_arr, grip_l), 0.0, 0.050)
        gr_sub = np.clip(0.5 * np.interp(t_sub_all, T_arr, grip_r), 0.0, 0.050)
        ctrl_all[:, 6] = gl_sub
        ctrl_all[:, 7] = gl_sub
        ctrl_all[:, 14] = gr_sub
        ctrl_all[:, 15] = gr_sub
    else:
        ctrl_all = np.zeros((0, 16), dtype=np.float64)

    # 3. Initialize single forward physics run at frame 0
    mujoco.mj_resetData(m, d)
    gl0 = gripper_to_slide(grip_l[0])
    gr0 = gripper_to_slide(grip_r[0])
    d.qpos[0:6] = joints_l[0]
    d.qpos[6:8] = gl0
    d.qpos[8:14] = joints_r[0]
    d.qpos[14:16] = gr0
    d.qpos[16:19] = start_pos
    d.qpos[19:23] = start_quat
    d.qvel[:] = 0.0
    d.ctrl[:] = np.concatenate([joints_l[0], [gl0, gl0], joints_r[0], [gr0, gr0]])
    mujoco.mj_forward(m, d)

    rend_rgb = None
    rgb_opt = None
    cam_writer = None
    nov_writer = None
    if do_render:
        rgb_opt = mujoco.MjvOption()
        rgb_opt.geomgroup[:] = [1, 1, 0, 0, 1, 0]
        rend_rgb = mujoco.Renderer(m, 480, 640)
        cam_writer = imageio_ffmpeg.write_frames(
            os.path.join(out_dir, "camera.mp4"),
            size=(640, 480),
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            fps=10,
            codec="libx264",
            quality=7,
            macro_block_size=16,
            ffmpeg_log_level="error",
            output_params=["-threads", "1"],
        )
        nov_writer = imageio_ffmpeg.write_frames(
            os.path.join(out_dir, "novel.mp4"),
            size=(640, 480),
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            fps=10,
            codec="libx264",
            quality=7,
            macro_block_size=16,
            ffmpeg_log_level="error",
            output_params=["-threads", "1"],
        )
        cam_writer.send(None)
        nov_writer.send(None)

    pred_masks = np.zeros((n_frames, 480, 640), dtype=bool)
    sub_cursor = 0

    try:
        for fi in range(n_frames):
            if fi > 0:
                ns = sub_counts[fi - 1]
                if ns > 0:
                    m.opt.timestep = sub_dt[fi - 1]
                    for s_i in range(ns):
                        d.ctrl[:] = ctrl_all[sub_cursor + s_i]
                        # Gravity/Coriolis compensation on robot arm joints only (DOFs 0..15)
                        d.qfrc_applied[:16] = d.qfrc_bias[:16]
                        mujoco.mj_step(m, d)
                    sub_cursor += ns
                else:
                    gl_f = gripper_to_slide(grip_l[fi])
                    gr_f = gripper_to_slide(grip_r[fi])
                    d.ctrl[:] = np.concatenate([joints_l[fi], [gl_f, gl_f], joints_r[fi], [gr_f, gr_f]])
                    mujoco.mj_forward(m, d)

            rend_seg.update_scene(d, camera="cam", scene_option=seg_opt)
            seg_frame = rend_seg.render()[:, :, 0]
            pred_masks[fi] = np.isin(seg_frame, foam_gids)

            if do_render:
                rend_rgb.update_scene(d, camera="cam", scene_option=rgb_opt)
                cam_writer.send(np.ascontiguousarray(rend_rgb.render(), dtype=np.uint8))
                rend_rgb.update_scene(d, camera="novel_cam", scene_option=rgb_opt)
                nov_writer.send(np.ascontiguousarray(rend_rgb.render(), dtype=np.uint8))
    finally:
        if cam_writer is not None:
            cam_writer.close()
        if nov_writer is not None:
            nov_writer.close()
        rend_seg.close()
        if rend_rgb is not None:
            rend_rgb.close()

    np.savez_compressed(os.path.join(out_dir, "masks.npz"), foam=pred_masks)


def main():
    parser = argparse.ArgumentParser(description="Bimanual WidowX AI foam-box physics simulator.")
    parser.add_argument("in_dir", help="Input folder containing first.png, mask_foam.png, and robot.npz")
    parser.add_argument("out_dir", help="Output folder for masks.npz (and camera.mp4, novel.mp4 with --render)")
    parser.add_argument("--render", action="store_true", help="Also render camera.mp4 and novel.mp4 at 10 FPS")
    args = parser.parse_args()
    run_simulation(args.in_dir, args.out_dir, do_render=args.render)


if __name__ == "__main__":
    main()
