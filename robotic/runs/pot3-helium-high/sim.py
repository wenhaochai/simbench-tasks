"""Physics-based MuJoCo simulator for the toy kitchen pot-pick-and-place scene.

Usage:
    python sim.py IN OUT [--render]

Reads IN/first.png, IN/mask_pot.png, and IN/robot.npz.
Writes OUT/masks.npz with boolean array `pot` of shape (len(t), 224, 224).
With --render, also writes OUT/camera.mp4 and OUT/novel.mp4 (5 fps, H.264).

All pot motion arises solely from MuJoCo rigid-body physics (gravity, contact
normal forces, and Coulomb + torsional/rolling friction). The recorded robot
state drives only the robot carriage and gripper jaw position actuators.
"""
import argparse
import os
import subprocess
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cv2
import imageio_ffmpeg
import mujoco
import numpy as np

# ---- Calibrated camera & scene constants (1 robot unit = 0.1 m) ----
SCALE = 0.1
IMG_SIZE = 224
FOCAL_PX = 360.90
FOVY_DEG = float(2.0 * np.degrees(np.arctan((IMG_SIZE / 2.0) / FOCAL_PX)))

# Camera rotation (OpenCV convention: X_cam = R_CV @ X_pot_units + T_POT)
# Fitted jointly to kitchen vanishing points and grasped-pot trajectory.
R_CV = np.array([
    [ 0.95676,  0.29005,  0.02196],
    [ 0.12787, -0.35159, -0.92738],
    [-0.26127,  0.89009, -0.37348],
], dtype=float)
T_POT = np.array([-3.4127, 0.8239, 10.1923], dtype=float)
CAM_POS = (-R_CV.T @ T_POT) * SCALE

# Fitted physical & geometric parameters (in robot units unless noted)
PARAMS = dict(
    z_cnt=1.05,            # countertop height (10.5 cm)
    h_stove=0.02,          # raised stove plate height (2 mm)
    sink_depth=0.70,       # recessed sink depth (7.0 cm)
    sink_x0=3.42, sink_x1=5.72,
    sink_y0=1.65, sink_y1=3.30,
    stove_x0=0.01, stove_x1=2.20,
    stove_y0=1.45, stove_y1=4.35,
    cnt_x0=-0.20, cnt_x1=6.50,
    cnt_y0=0.72,  cnt_y1=4.68,
    # Toy pot dimensions (hollow cylinder + bottom + 2 wooden tab handles)
    pot_r=0.59,            # outer radius (5.9 cm)
    pot_h=0.56,            # height (5.6 cm)
    pot_wall=0.045,        # wall thickness (4.5 mm)
    pot_bot_t=0.04,        # bottom thickness (4.0 mm)
    pot_mass=0.04,         # kg (empty plastic toy pot)
    handle_len=0.14,       # radial protrusion (1.4 cm)
    handle_w=0.30,         # width (3.0 cm)
    handle_h=0.10,         # height (1.0 cm)
    handle_z_frac=0.78,    # vertical fraction from bottom
    n_seg=24,              # hollow wall collision segments
    # Parallel-jaw gripper calibration relative to robot.npz[:, :3]
    tip_dx=-0.55,
    tip_dy=0.0,
    tip_dz=-0.08,
    grip_yaw=0.0,
    finger_len=0.46,       # 4.6 cm
    finger_w=0.22,         # 2.2 cm
    finger_t=0.07,         # 0.7 cm
    grip_half_gap_open=0.22,   # half inner gap at state[6]=4 (4.4 cm total)
    grip_half_gap_closed=0.00, # half inner gap at state[6]=0
    # Contact & friction parameters
    mu_pot_table=0.25,     # pot vs stove/counter/sink
    mu_pot_grip=1.25,      # pot wall vs rubber finger pads
    mu_spin=0.05,          # torsional friction (prevents cantilever droop)
    mu_roll=0.01,          # rolling friction
    grip_force=50.0,       # N per finger actuator
    dt=0.0025,             # s (80 substeps per 0.2 s frame)
)


def proj_world(P):
    Xc = (np.asarray(P, dtype=float) / SCALE) @ R_CV.T + T_POT
    return np.c_[
        FOCAL_PX * Xc[..., 0] / Xc[..., 2] + IMG_SIZE * 0.5,
        FOCAL_PX * Xc[..., 1] / Xc[..., 2] + IMG_SIZE * 0.5,
    ]


def cam_mj_xyaxes():
    return np.concatenate([R_CV[0, :], -R_CV[1, :]])


def make_hollow_cyl_mesh(r_in, r_out, z0, z1, n=48):
    """Build a watertight hollow cylindrical tube mesh (vertices, faces)."""
    th = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    ct, st = np.cos(th), np.sin(th)
    verts = []
    # Rings: 0=outer_bot, 1=outer_top, 2=inner_top, 3=inner_bot
    for r, z in [(r_out, z0), (r_out, z1), (r_in, z1), (r_in, z0)]:
        verts.append(np.c_[r * ct, r * st, np.full(n, z)])
    V = np.vstack(verts)
    F = []
    for i in range(n):
        j = (i + 1) % n
        # Outer wall (outward normal +r)
        a, b, c, d = i, j, n + j, n + i
        F.append([a, b, c]); F.append([a, c, d])
        # Top rim (upward normal +Z)
        a, b, c, d = n + i, n + j, 2 * n + j, 2 * n + i
        F.append([a, b, c]); F.append([a, c, d])
        # Inner wall (inward normal -r)
        a, b, c, d = 2 * n + i, 2 * n + j, 3 * n + j, 3 * n + i
        F.append([a, b, c]); F.append([a, c, d])
        # Bottom face (downward normal -Z)
        a, b, c, d = 3 * n + i, 3 * n + j, j, i
        F.append([a, b, c]); F.append([a, c, d])
    return V, np.array(F, dtype=np.int32)


def make_disc_mesh(r, z0, z1, n=48):
    """Closed solid cylinder mesh for the pot bottom."""
    th = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    ct, st = np.cos(th), np.sin(th)
    verts = np.vstack([
        np.c_[r * ct, r * st, np.full(n, z0)],
        np.c_[r * ct, r * st, np.full(n, z1)],
        np.array([[0.0, 0.0, z0], [0.0, 0.0, z1]]),
    ])
    cb, ct_i = 2 * n, 2 * n + 1
    F = []
    for i in range(n):
        j = (i + 1) % n
        F.append([i, j, n + j]); F.append([i, n + j, n + i])
        F.append([ct_i, n + i, n + j])
        F.append([cb, j, i])
    return verts, np.array(F, dtype=np.int32)


def mesh_xml_attrs(V, F):
    v_str = " ".join(f"{x:.5f}" for x in V.ravel())
    f_str = " ".join(str(int(x)) for x in F.ravel())
    return f'vertex="{v_str}" face="{f_str}"'


def build_xml(p=PARAMS):
    z_cnt = p["z_cnt"] * SCALE
    z_stove = (p["z_cnt"] + p["h_stove"]) * SCALE
    z_sink = (p["z_cnt"] - p["sink_depth"]) * SCALE

    sx0, sx1 = p["sink_x0"] * SCALE, p["sink_x1"] * SCALE
    sy0, sy1 = p["sink_y0"] * SCALE, p["sink_y1"] * SCALE
    cx0, cx1 = p["cnt_x0"] * SCALE, p["cnt_x1"] * SCALE
    cy0, cy1 = p["cnt_y0"] * SCALE, p["cnt_y1"] * SCALE
    stx0, stx1 = p["stove_x0"] * SCALE, p["stove_x1"] * SCALE
    sty0, sty1 = p["stove_y0"] * SCALE, p["stove_y1"] * SCALE
    wt = 0.014  # sink wall thickness
    slab_bot = z_cnt - 0.022  # thin countertop slab (no z-fighting with sink walls)
    cnt_top_lip = z_cnt

    fr_t = f"{p['mu_pot_table']:.3f} 0.005 0.001"
    fr_g = f"{p['mu_pot_grip']:.3f} {p['mu_spin']:.4f} {p['mu_roll']:.4f}"

    def box_geom(name, x0, x1, y0, y1, z0, z1, rgba, group=0, contype=1, conaffinity=1, friction=None, condim=6):
        px, py, pz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
        sx, sy, sz = 0.5 * (x1 - x0), 0.5 * (y1 - y0), 0.5 * (z1 - z0)
        fr = f' friction="{friction}"' if friction else ""
        return (
            f'<geom name="{name}" type="box" pos="{px:.5f} {py:.5f} {pz:.5f}" '
            f'size="{sx:.5f} {sy:.5f} {sz:.5f}" rgba="{rgba}" group="{group}" '
            f'contype="{contype}" conaffinity="{conaffinity}" condim="{condim}"{fr}/>'
        )

    # ---- Countertop slabs (exact non-overlapping cutout around sink + walls) ----
    wood_rgba = "0.89 0.78 0.66 1"
    wood_edge_rgba = "0.78 0.66 0.54 1"
    sink_in_rgba = "0.34 0.36 0.38 1"
    sink_rim_rgba = "0.48 0.50 0.52 1"
    static_geoms = [
        # Outer counter slabs (stop flush at outer faces of sink walls: ZERO overlap!)
        box_geom("cnt_l", cx0, sx0 - wt, cy0, cy1, slab_bot, cnt_top_lip, wood_rgba, friction=fr_t),
        box_geom("cnt_r", sx1 + wt, cx1, cy0, cy1, slab_bot, cnt_top_lip, wood_rgba, friction=fr_t),
        box_geom("cnt_f", sx0 - wt, sx1 + wt, cy0, sy0 - wt, slab_bot, cnt_top_lip, wood_rgba, friction=fr_t),
        box_geom("cnt_b", sx0 - wt, sx1 + wt, sy1 + wt, cy1, slab_bot, cnt_top_lip, wood_rgba, friction=fr_t),
        # Lower counter apron filler behind sink edge (front trim strip for clean edge)
        box_geom("cnt_trim_l", cx0, sx0 - wt, cy0 - 0.002, cy0, slab_bot, cnt_top_lip, wood_edge_rgba, contype=0, conaffinity=0, group=2),
        box_geom("cnt_trim_r", sx1 + wt, cx1, cy0 - 0.002, cy0, slab_bot, cnt_top_lip, wood_edge_rgba, contype=0, conaffinity=0, group=2),
        box_geom("cnt_trim_f", sx0 - wt, sx1 + wt, cy0 - 0.002, cy0, slab_bot, cnt_top_lip, wood_edge_rgba, contype=0, conaffinity=0, group=2),
        # Sink basin (flush non-overlapping walls extending from z_sink to z_cnt)
        box_geom("sink_bot", sx0, sx1, sy0, sy1, z_sink - 0.02, z_sink, sink_in_rgba, friction=fr_t),
        box_geom("sink_wl", sx0 - wt, sx0, sy0, sy1, z_sink - 0.02, z_cnt, sink_in_rgba, friction=fr_t),
        box_geom("sink_wr", sx1, sx1 + wt, sy0, sy1, z_sink - 0.02, z_cnt, sink_in_rgba, friction=fr_t),
        box_geom("sink_wf", sx0 - wt, sx1 + wt, sy0 - wt, sy0, z_sink - 0.02, z_cnt, sink_in_rgba, friction=fr_t),
        box_geom("sink_wb", sx0 - wt, sx1 + wt, sy1, sy1 + wt, z_sink - 0.02, z_cnt, sink_in_rgba, friction=fr_t),
        # Subtle stainless steel sink rim bevel (visual only)
        box_geom("srim_l", sx0 - 0.011, sx0, sy0, sy1, z_cnt, z_cnt + 0.0012, sink_rim_rgba, contype=0, conaffinity=0, group=2),
        box_geom("srim_r", sx1, sx1 + 0.011, sy0, sy1, z_cnt, z_cnt + 0.0012, sink_rim_rgba, contype=0, conaffinity=0, group=2),
        box_geom("srim_f", sx0 - 0.011, sx1 + 0.011, sy0 - 0.011, sy0, z_cnt, z_cnt + 0.0012, sink_rim_rgba, contype=0, conaffinity=0, group=2),
        box_geom("srim_b", sx0 - 0.011, sx1 + 0.011, sy1, sy1 + 0.011, z_cnt, z_cnt + 0.0012, sink_rim_rgba, contype=0, conaffinity=0, group=2),
        # Stove cooktop panel (collision + visual)
        box_geom("stove", stx0, stx1, sty0, sty1, z_cnt, z_stove, "0.13 0.14 0.15 1", friction=fr_t),
        # Subtle metallic stove border (visual)
        box_geom("stv_bl", stx0 - 0.005, stx0, sty0, sty1, z_cnt, z_stove + 0.0006, "0.48 0.50 0.52 1", contype=0, conaffinity=0, group=2),
        box_geom("stv_br", stx1, stx1 + 0.005, sty0, sty1, z_cnt, z_stove + 0.0006, "0.48 0.50 0.52 1", contype=0, conaffinity=0, group=2),
        box_geom("stv_bf", stx0 - 0.005, stx1 + 0.005, sty0 - 0.005, sty0, z_cnt, z_stove + 0.0006, "0.48 0.50 0.52 1", contype=0, conaffinity=0, group=2),
        box_geom("stv_bb", stx0 - 0.005, stx1 + 0.005, sty1, sty1 + 0.005, z_cnt, z_stove + 0.0006, "0.48 0.50 0.52 1", contype=0, conaffinity=0, group=2),
    ]

    # Decorative burner rings + buttons on stove (visual only)
    st_cx = 0.5 * (stx0 + stx1) - 0.02
    for by in (sty0 + 0.085, sty1 - 0.085):
        static_geoms.append(
            f'<geom type="cylinder" pos="{st_cx:.5f} {by:.5f} {z_stove + 0.0005:.5f}" '
            f'size="0.064 0.0004" rgba="0.58 0.16 0.16 1" contype="0" conaffinity="0" group="2"/>'
        )
        static_geoms.append(
            f'<geom type="cylinder" pos="{st_cx:.5f} {by:.5f} {z_stove + 0.0007:.5f}" '
            f'size="0.056 0.0004" rgba="0.14 0.15 0.16 1" contype="0" conaffinity="0" group="2"/>'
        )
        static_geoms.append(
            f'<geom type="cylinder" pos="{st_cx:.5f} {by:.5f} {z_stove + 0.0009:.5f}" '
            f'size="0.032 0.0004" rgba="0.72 0.20 0.18 1" contype="0" conaffinity="0" group="2"/>'
        )
        static_geoms.append(
            f'<geom type="cylinder" pos="{st_cx:.5f} {by:.5f} {z_stove + 0.0011:.5f}" '
            f'size="0.018 0.0004" rgba="0.18 0.15 0.16 1" contype="0" conaffinity="0" group="2"/>'
        )
    # Small red stove indicator buttons
    for bx, by in [(stx1 - 0.032, sty0 + 0.075), (stx1 - 0.032, sty0 + 0.105)]:
        static_geoms.append(
            f'<geom type="cylinder" pos="{bx:.5f} {by:.5f} {z_stove + 0.0006:.5f}" '
            f'size="0.007 0.0004" rgba="0.78 0.22 0.20 1" contype="0" conaffinity="0" group="2"/>'
        )

    # Sink drain hole (visual)
    static_geoms.append(
        f'<geom type="cylinder" pos="{0.5*(sx0+sx1)+0.03:.5f} {0.5*(sy0+sy1)+0.02:.5f} {z_sink + 0.0006:.5f}" '
        f'size="0.016 0.0005" rgba="0.20 0.21 0.22 1" contype="0" conaffinity="0" group="2"/>'
    )

    # Faucet behind sink (visual only)
    fx, fy = 0.5 * (sx0 + sx1) + 0.055, sy1 + 0.068
    static_geoms += [
        f'<geom type="cylinder" pos="{fx:.5f} {fy:.5f} {z_cnt + 0.006:.5f}" size="0.028 0.006" rgba="0.46 0.48 0.50 1" contype="0" conaffinity="0" group="2"/>',
        f'<geom type="cylinder" pos="{fx:.5f} {fy:.5f} {z_cnt + 0.065:.5f}" size="0.018 0.060" rgba="0.46 0.48 0.50 1" contype="0" conaffinity="0" group="2"/>',
        f'<geom type="capsule" fromto="{fx:.5f} {fy:.5f} {z_cnt + 0.125:.5f} {fx:.5f} {fy - 0.020:.5f} {z_cnt + 0.165:.5f}" size="0.011" rgba="0.46 0.48 0.50 1" contype="0" conaffinity="0" group="2"/>',
        f'<geom type="capsule" fromto="{fx:.5f} {fy - 0.020:.5f} {z_cnt + 0.165:.5f} {fx:.5f} {fy - 0.048:.5f} {z_cnt + 0.155:.5f}" size="0.011" rgba="0.46 0.48 0.50 1" contype="0" conaffinity="0" group="2"/>',
        f'<geom type="capsule" fromto="{fx:.5f} {fy - 0.048:.5f} {z_cnt + 0.155:.5f} {fx:.5f} {fy - 0.052:.5f} {z_cnt + 0.115:.5f}" size="0.010" rgba="0.46 0.48 0.50 1" contype="0" conaffinity="0" group="2"/>',
        # Faucet side knob
        f'<geom type="cylinder" pos="{fx + 0.028:.5f} {fy:.5f} {z_cnt + 0.055:.5f}" euler="0 1.5708 0" size="0.013 0.016" rgba="0.50 0.52 0.54 1" contype="0" conaffinity="0" group="2"/>',
        f'<geom type="capsule" fromto="{fx + 0.042:.5f} {fy:.5f} {z_cnt + 0.036:.5f} {fx + 0.042:.5f} {fy:.5f} {z_cnt + 0.074:.5f}" size="0.005" rgba="0.50 0.52 0.54 1" contype="0" conaffinity="0" group="2"/>',
    ]

    # Cabinet front (white IKEA Duktig facade with left oven window + shelf + 2 grey handles)
    cab_bot = z_cnt - 0.42
    static_geoms += [
        # Recessed cabinet interior behind LEFT oven window only (do NOT intersect the sink!)
        box_geom("cab_bg", cx0, 0.30, cy0 + 0.04, cy0 + 0.22, cab_bot, slab_bot, "0.26 0.24 0.22 1", contype=0, conaffinity=0, group=2),
        # Lower cabinet back/bottom below the sink (stops well below z_sink!)
        box_geom("cab_bg_low", 0.30, cx1, cy0 + 0.04, cy1, cab_bot, z_sink - 0.025, "0.26 0.24 0.22 1", contype=0, conaffinity=0, group=2),
        # White top fascia bar
        box_geom("cab_top", cx0, cx1, cy0 + 0.005, cy0 + 0.025, slab_bot - 0.048, slab_bot, "0.95 0.95 0.95 1", contype=0, conaffinity=0, group=2),
        # White right door
        box_geom("cab_rdoor", 0.295, cx1 - 0.02, cy0 + 0.008, cy0 + 0.026, cab_bot + 0.02, slab_bot - 0.055, "0.95 0.95 0.95 1", contype=0, conaffinity=0, group=2),
        # White left oven door frame (around window)
        box_geom("cab_l_t", cx0 + 0.01, 0.285, cy0 + 0.008, cy0 + 0.026, slab_bot - 0.11, slab_bot - 0.055, "0.95 0.95 0.95 1", contype=0, conaffinity=0, group=2),
        box_geom("cab_l_b", cx0 + 0.01, 0.285, cy0 + 0.008, cy0 + 0.026, cab_bot + 0.02, cab_bot + 0.085, "0.95 0.95 0.95 1", contype=0, conaffinity=0, group=2),
        box_geom("cab_l_l", cx0 + 0.01, 0.055, cy0 + 0.008, cy0 + 0.026, cab_bot + 0.085, slab_bot - 0.11, "0.95 0.95 0.95 1", contype=0, conaffinity=0, group=2),
        box_geom("cab_l_r", 0.235, 0.285, cy0 + 0.008, cy0 + 0.026, cab_bot + 0.085, slab_bot - 0.11, "0.95 0.95 0.95 1", contype=0, conaffinity=0, group=2),
        # Interior shelf visible through left door
        box_geom("cab_shelf", 0.05, 0.24, cy0 + 0.03, cy0 + 0.18, cab_bot + 0.18, cab_bot + 0.195, "0.86 0.84 0.82 1", contype=0, conaffinity=0, group=2),
        # Side wooden uprights + backboard
        box_geom("post_l", -0.04, 0.00, cy1 - 0.08, cy1, z_cnt, z_cnt + 0.36, "0.78 0.68 0.56 1", contype=0, conaffinity=0, group=2),
        box_geom("leg_r", cx1 - 0.025, cx1 + 0.005, cy0, cy0 + 0.035, cab_bot, slab_bot, "0.78 0.68 0.56 1", contype=0, conaffinity=0, group=2),
        box_geom("back_wall", -0.60, 1.10, cy1, cy1 + 0.03, cab_bot, 0.70, "0.14 0.16 0.17 1", contype=1, conaffinity=1, group=2),
        # Floor below kitchen (for novel view aesthetics)
        box_geom("floor", -0.8, 1.2, -0.8, 1.0, cab_bot - 0.02, cab_bot, "0.42 0.40 0.38 1", contype=0, conaffinity=0, group=2),
    ]
    # Grey door handles
    for hx0, hx1, hz in [(0.085, 0.205, slab_bot - 0.085), (0.370, 0.505, slab_bot - 0.085)]:
        hy = cy0 - 0.015
        static_geoms += [
            f'<geom type="capsule" fromto="{hx0:.5f} {hy:.5f} {hz:.5f} {hx1:.5f} {hy:.5f} {hz:.5f}" size="0.009" rgba="0.46 0.48 0.50 1" contype="0" conaffinity="0" group="2"/>',
            f'<geom type="capsule" fromto="{hx0:.5f} {hy:.5f} {hz:.5f} {hx0:.5f} {cy0 + 0.010:.5f} {hz:.5f}" size="0.008" rgba="0.46 0.48 0.50 1" contype="0" conaffinity="0" group="2"/>',
            f'<geom type="capsule" fromto="{hx1:.5f} {hy:.5f} {hz:.5f} {hx1:.5f} {cy0 + 0.010:.5f} {hz:.5f}" size="0.008" rgba="0.46 0.48 0.50 1" contype="0" conaffinity="0" group="2"/>',
        ]

    # ---- Pot geometry: smooth watertight visual meshes + 24-segment collision ring ----
    n_seg = p["n_seg"]
    r_out = p["pot_r"] * SCALE
    h_pot = p["pot_h"] * SCALE
    wall_t = p["pot_wall"] * SCALE
    r_in = r_out - wall_t
    r_mid = r_out - 0.5 * wall_t
    bot_t = p["pot_bot_t"] * SCALE
    seg_hw = r_mid * np.sin(np.pi / n_seg) * 1.08
    seg_ht = 0.5 * wall_t
    seg_hh = 0.5 * h_pot
    pot_mass = p["pot_mass"]
    bot_mass = pot_mass * 0.45
    seg_mass = pot_mass * 0.55 / n_seg

    # Smooth watertight visual meshes (group 2 -> rendered in BOTH RGB & seg masks, zero stripes!)
    V_body, F_body = make_hollow_cyl_mesh(r_in, r_out, 0.0, h_pot, n=48)
    V_band, F_band = make_hollow_cyl_mesh(r_out + 0.0001, r_out + 0.0014, h_pot * 0.68, h_pot * 0.89, n=48)
    V_bot, F_bot = make_disc_mesh(r_out - 0.0002, 0.0, bot_t, n=48)

    pot_geoms = [
        # Visual-only smooth watertight pot meshes (group 2)
        f'<geom name="pot_vis_body" type="mesh" mesh="pot_body_m" rgba="0.46 0.63 0.67 1" contype="0" conaffinity="0" mass="0" group="2"/>',
        f'<geom name="pot_vis_band" type="mesh" mesh="pot_band_m" rgba="0.80 0.70 0.60 1" contype="0" conaffinity="0" mass="0" group="2"/>',
        f'<geom name="pot_vis_bot"  type="mesh" mesh="pot_bot_m"  rgba="0.42 0.57 0.61 1" contype="0" conaffinity="0" mass="0" group="2"/>',
        # Physics-only bottom collision disc (group 3 -> hidden in RGB & seg masks)
        f'<geom name="pot_bot" type="cylinder" pos="0 0 {0.5*bot_t:.5f}" '
        f'size="{r_out - 0.0005:.5f} {0.5*bot_t:.5f}" mass="{bot_mass:.5f}" '
        f'rgba="0.45 0.62 0.66 0.4" friction="{fr_t}" condim="6" group="3"/>',
    ]
    for i in range(n_seg):
        ang = 2.0 * np.pi * i / n_seg
        px = r_mid * np.cos(ang)
        py = r_mid * np.sin(ang)
        pot_geoms.append(
            f'<geom name="pw_{i}" type="box" pos="{px:.5f} {py:.5f} {seg_hh:.5f}" '
            f'euler="0 0 {ang:.5f}" size="{seg_ht:.5f} {seg_hw:.5f} {seg_hh:.5f}" '
            f'mass="{seg_mass:.5f}" rgba="0.45 0.62 0.66 0.4" '
            f'friction="{fr_g}" condim="6" group="3"/>'
        )
    # Two wooden tab handles (both visual and collision, group 0)
    hl = p["handle_len"] * SCALE
    hw = p["handle_w"] * SCALE
    hh = p["handle_h"] * SCALE
    hz = p["handle_z_frac"] * h_pot
    for sgn, nm in [(1, "p"), (-1, "n")]:
        hx = sgn * (r_out + 0.5 * hl)
        pot_geoms.append(
            f'<geom name="pot_h_{nm}" type="box" pos="{hx:.5f} 0 {hz:.5f}" '
            f'size="{0.5*hl:.5f} {0.5*hw:.5f} {0.5*hh:.5f}" mass="0.003" '
            f'rgba="0.82 0.72 0.62 1" friction="{fr_t}" condim="6" group="0"/>'
        )

    # ---- Robot gripper (Franka-style parallel jaw) ----
    flen = p["finger_len"] * SCALE
    fw = p["finger_w"] * SCALE
    ft = p["finger_t"] * SCALE
    grip_yaw = p["grip_yaw"]
    grip_force = p["grip_force"]

    cam_pos_s = " ".join(f"{v:.5f}" for v in CAM_POS)
    cam_xy_s = " ".join(f"{v:.5f}" for v in cam_mj_xyaxes())

    # Novel camera: clearly different elevated front-left three-quarter angle
    nov_pos = np.array([-0.22, -0.32, 0.44])
    nov_target = np.array([0.27, 0.25, 0.11])
    fwd = nov_target - nov_pos; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0])); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    nov_pos_s = " ".join(f"{v:.5f}" for v in nov_pos)
    nov_xy_s = " ".join(f"{v:.5f}" for v in np.concatenate([right, up]))

    xml = f"""<mujoco model="toy_kitchen_pot">
  <option timestep="{p['dt']:.5f}" integrator="implicitfast" gravity="0 0 -9.81"
          impratio="5" cone="elliptic" iterations="40" noslip_iterations="0"/>
  <default>
    <geom solref="0.005 1" solimp="0.95 0.99 0.001" condim="6"/>
  </default>
  <asset>
    <mesh name="pot_body_m" {mesh_xml_attrs(V_body, F_body)}/>
    <mesh name="pot_band_m" {mesh_xml_attrs(V_band, F_band)}/>
    <mesh name="pot_bot_m"  {mesh_xml_attrs(V_bot, F_bot)}/>
  </asset>
  <visual>
    <global offwidth="{IMG_SIZE}" offheight="{IMG_SIZE}"/>
    <headlight ambient="0.52 0.52 0.52" diffuse="0.55 0.55 0.54" specular="0.18 0.18 0.18"/>
  </visual>
  <worldbody>
    <light pos="0.30 -0.25 0.95" dir="0 0.45 -1" diffuse="0.62 0.61 0.59" castshadow="true"/>
    <light pos="0.05 0.10 0.70" dir="0.2 0.2 -1" diffuse="0.20 0.20 0.22" castshadow="false"/>
    <light pos="0.46 0.25 0.55" dir="0 0 -1" diffuse="0.25 0.26 0.28" castshadow="false"/>
    <camera name="cam" pos="{cam_pos_s}" xyaxes="{cam_xy_s}" fovy="{FOVY_DEG:.4f}"/>
    <camera name="novel" pos="{nov_pos_s}" xyaxes="{nov_xy_s}" fovy="46"/>

    {''.join(static_geoms)}

    <body name="pot" pos="0.2 0.25 {z_cnt + 0.01:.5f}">
      <freejoint name="pot_j"/>
      {''.join(pot_geoms)}
    </body>

    <body name="ee" pos="0 0 0" gravcomp="1">
      <joint name="ee_x" type="slide" axis="1 0 0" damping="12"/>
      <joint name="ee_y" type="slide" axis="0 1 0" damping="12"/>
      <joint name="ee_z" type="slide" axis="0 0 1" damping="12"/>
      <joint name="ee_rx" type="hinge" axis="1 0 0" damping="10"/>
      <joint name="ee_ry" type="hinge" axis="0 1 0" damping="10"/>
      <joint name="ee_rz" type="hinge" axis="0 0 1" damping="10"/>
      <inertial pos="0 0 0.08" mass="1.0" diaginertia="0.05 0.05 0.05"/>
      <body name="gripper" euler="0 0 {grip_yaw:.5f}" gravcomp="1">
        <!-- Franka-style rounded white housing & dark side rails -->
        <geom name="hand_body" type="box" pos="0 0 {flen + 0.044:.5f}" size="0.043 0.030 0.038"
              rgba="0.93 0.94 0.96 1" contype="1" conaffinity="1" mass="0.35"/>
        <geom name="hand_top" type="capsule" fromto="-0.014 0 {flen + 0.080:.5f} 0.014 0 {flen + 0.080:.5f}"
              size="0.030" rgba="0.92 0.93 0.95 1" contype="0" conaffinity="0" mass="0" group="2"/>
        <geom name="hand_base" type="box" pos="0 0 {flen + 0.006:.5f}" size="0.045 0.022 0.006"
              rgba="0.24 0.25 0.27 1" contype="0" conaffinity="0" mass="0" group="2"/>
        <!-- Subtle side mounting screws matching the real gripper -->
        <geom type="sphere" pos="-0.028 -0.030 {flen + 0.024:.5f}" size="0.003" rgba="0.18 0.19 0.21 1" contype="0" conaffinity="0" mass="0" group="2"/>
        <geom type="sphere" pos="0.028 -0.030 {flen + 0.024:.5f}" size="0.003" rgba="0.18 0.19 0.21 1" contype="0" conaffinity="0" mass="0" group="2"/>
        <geom type="sphere" pos="-0.028 -0.030 {flen + 0.056:.5f}" size="0.003" rgba="0.18 0.19 0.21 1" contype="0" conaffinity="0" mass="0" group="2"/>
        <geom type="sphere" pos="0.028 -0.030 {flen + 0.056:.5f}" size="0.003" rgba="0.18 0.19 0.21 1" contype="0" conaffinity="0" mass="0" group="2"/>
        <!-- Silver wrist ring and white forearm stub -->
        <geom name="wrist_cyl" type="cylinder" pos="0 0 {flen + 0.120:.5f}" size="0.033 0.032"
              rgba="0.62 0.63 0.65 1" contype="0" conaffinity="0" mass="0" group="2"/>
        <geom name="forearm" type="capsule" fromto="0 0 {flen + 0.155:.5f} -0.055 0.015 {flen + 0.210:.5f}"
              size="0.035" rgba="0.92 0.93 0.95 1" contype="0" conaffinity="0" mass="0" group="2"/>
        <geom name="upper_arm" type="capsule" fromto="-0.055 0.015 {flen + 0.210:.5f} -0.145 0.045 {flen + 0.265:.5f}"
              size="0.038" rgba="0.90 0.91 0.93 1" contype="0" conaffinity="0" mass="0" group="2"/>
        <!-- Parallel-jaw fingers -->
        <body name="finger_l" pos="0 0 0">
          <joint name="j_fl" type="slide" axis="-1 0 0" range="0 0.055" damping="4"/>
          <inertial pos="{-0.5*ft:.5f} 0 {0.5*flen:.5f}" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
          <geom name="g_fl" type="box" pos="{-0.5*ft:.5f} 0 {0.5*flen:.5f}"
                size="{0.5*ft:.5f} {0.5*fw:.5f} {0.5*flen:.5f}"
                rgba="0.17 0.18 0.20 1" friction="{fr_g}" condim="6"/>
        </body>
        <body name="finger_r" pos="0 0 0">
          <joint name="j_fr" type="slide" axis="1 0 0" range="0 0.055" damping="4"/>
          <inertial pos="{0.5*ft:.5f} 0 {0.5*flen:.5f}" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
          <geom name="g_fr" type="box" pos="{0.5*ft:.5f} 0 {0.5*flen:.5f}"
                size="{0.5*ft:.5f} {0.5*fw:.5f} {0.5*flen:.5f}"
                rgba="0.17 0.18 0.20 1" friction="{fr_g}" condim="6"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="a_x" joint="ee_x" kp="800" kv="60" forcerange="-100 100"/>
    <position name="a_y" joint="ee_y" kp="800" kv="60" forcerange="-100 100"/>
    <position name="a_z" joint="ee_z" kp="800" kv="60" forcerange="-100 100"/>
    <position name="a_rx" joint="ee_rx" kp="200" kv="25" forcerange="-40 40"/>
    <position name="a_ry" joint="ee_ry" kp="200" kv="25" forcerange="-40 40"/>
    <position name="a_rz" joint="ee_rz" kp="200" kv="25" forcerange="-40 40"/>
    <position name="a_fl" joint="j_fl" kp="400" kv="20" forcerange="{-grip_force:.2f} {grip_force:.2f}"/>
    <position name="a_fr" joint="j_fr" kp="400" kv="20" forcerange="{-grip_force:.2f} {grip_force:.2f}"/>
  </actuator>
</mujoco>"""
    return xml


def fit_pot_init_pose(mask0, p=PARAMS):
    """Fit initial pot (x, y, z, yaw) from the frame-0 silhouette mask."""
    m_bool = mask0.astype(bool)
    ys, xs = np.where(m_bool)
    if len(xs) == 0:
        return 0.0, 0.20, 0.25, (p["z_cnt"] * SCALE), 0.0
    cx_px, cy_px = xs.mean(), ys.mean()
    ray_c = np.array([(cx_px - 112.0) / FOCAL_PX, (cy_px - 112.0) / FOCAL_PX, 1.0])
    ray_w = R_CV.T @ ray_c

    r_out = p["pot_r"] * SCALE
    h_pot = p["pot_h"] * SCALE
    hl = p["handle_len"] * SCALE
    hw = p["handle_w"] * SCALE
    hh = p["handle_h"] * SCALE
    hz = p["handle_z_frac"] * h_pot
    th = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)
    cos_t, sin_t = np.cos(th), np.sin(th)
    stx0, stx1 = p["stove_x0"] * SCALE, p["stove_x1"] * SCALE
    sty0, sty1 = p["stove_y0"] * SCALE, p["stove_y1"] * SCALE
    sx0, sx1 = p["sink_x0"] * SCALE, p["sink_x1"] * SCALE
    sy0, sy1 = p["sink_y0"] * SCALE, p["sink_y1"] * SCALE

    def surface_z(x, y, allow_sink=False):
        if allow_sink and (sx0 <= x <= sx1) and (sy0 <= y <= sy1):
            return (p["z_cnt"] - p["sink_depth"]) * SCALE
        if (stx0 <= x <= stx1) and (sty0 <= y <= sty1):
            return (p["z_cnt"] + p["h_stove"]) * SCALE
        return p["z_cnt"] * SCALE

    def render_mask(x, y, zb, yaw, with_handles):
        bot = np.c_[x + r_out * cos_t, y + r_out * sin_t, np.full_like(th, zb)]
        top = np.c_[x + r_out * cos_t, y + r_out * sin_t, np.full_like(th, zb + h_pot)]
        uv = proj_world(np.vstack([bot, top])).astype(np.float32)
        hull = cv2.convexHull(uv)
        out = np.zeros((IMG_SIZE, IMG_SIZE), np.uint8)
        cv2.fillConvexPoly(out, np.round(hull).astype(np.int32), 1)
        if with_handles:
            ca, sa = np.cos(yaw), np.sin(yaw)
            Rm = np.array([[ca, -sa], [sa, ca]])
            for sgn in (1.0, -1.0):
                lx = np.array([r_out * 0.95, r_out + hl]) * sgn
                ly = np.array([-0.5 * hw, 0.5 * hw])
                lz = np.array([zb + hz - 0.5 * hh, zb + hz + 0.5 * hh])
                hc = np.array([[a, b, c] for a in lx for b in ly for c in lz])
                hc[:, :2] = hc[:, :2] @ Rm.T + np.array([x, y])
                hhull = cv2.convexHull(proj_world(hc).astype(np.float32))
                cv2.fillConvexPoly(out, np.round(hhull).astype(np.int32), 1)
        return out.astype(bool)

    def iou(x, y, zb, yaw=0.0, wh=False):
        pm = render_mask(x, y, zb, yaw, wh)
        return (pm & m_bool).sum() / max(1, (pm | m_bool).sum())

    def fit_at_surface(allow_sink):
        z_guess = ((p["z_cnt"] - p["sink_depth"]) if allow_sink else (p["z_cnt"] + 0.5 * p["h_stove"])) * SCALE
        s = (z_guess + 0.5 * h_pot - CAM_POS[2]) / ray_w[2]
        p0 = (CAM_POS + s * ray_w)[:2]
        best = (-1.0, p0[0], p0[1])
        for step in (0.012, 0.004, 0.0015):
            bx, by = best[1], best[2]
            for dx in np.linspace(-step * 2, step * 2, 5):
                for dy in np.linspace(-step * 2, step * 2, 5):
                    x, y = bx + dx, by + dy
                    sc = iou(x, y, surface_z(x, y, allow_sink), 0.0, False)
                    if sc > best[0]:
                        best = (sc, x, y)
        bx, by = best[1], best[2]
        zb = surface_z(bx, by, allow_sink)
        best_y = (-1.0, 0.0)
        for yaw in np.linspace(0.0, np.pi, 18, endpoint=False):
            sc = iou(bx, by, zb, yaw, True)
            if sc > best_y[0]:
                best_y = (sc, yaw)
        byaw = best_y[1]
        best_f = (best_y[0], bx, by, zb, byaw)
        for dx in (-0.002, 0.0, 0.002):
            for dy in (-0.002, 0.0, 0.002):
                x, y = bx + dx, by + dy
                zb2 = surface_z(x, y, allow_sink)
                for dyaw in (-0.12, 0.0, 0.12):
                    sc = iou(x, y, zb2, byaw + dyaw, True)
                    if sc > best_f[0]:
                        best_f = (sc, x, y, zb2, byaw + dyaw)
        return best_f

    res = fit_at_surface(allow_sink=False)
    # If the frame-0 mask centroid sits low enough that the pot might be inside the sink, check sink floor too.
    if cy_px > 92 and cx_px > 125 and res[0] < 0.85:
        res_s = fit_at_surface(allow_sink=True)
        if res_s[0] > res[0]:
            res = res_s
    return res  # (iou, x, y, z, yaw)


def clean_delta_euler(euler_seq):
    """Return smooth delta orientation relative to frame 0, rejecting single-frame sign-flip glitches."""
    e = np.array(euler_seq, dtype=float).copy()
    T = len(e)
    for k in range(1, T - 1):
        for j in range(3):
            if abs(e[k, j] - e[k - 1, j]) > 1.5 and abs(e[k + 1, j] - e[k - 1, j]) < 0.25:
                e[k, j] = 0.5 * (e[k - 1, j] + e[k + 1, j])
    return e - e[0]


def write_mp4(path, frames_rgb, fps=5):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    h, w = frames_rgb[0].shape[:2]
    cmd = [
        ffmpeg, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "20", "-preset", "fast",
        path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for fr in frames_rgb:
        proc.stdin.write(np.ascontiguousarray(fr).tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {rc} writing {path}")


def simulate(in_dir, out_dir, render=False, p=PARAMS):
    os.makedirs(out_dir, exist_ok=True)
    mask0 = cv2.imread(os.path.join(in_dir, "mask_pot.png"), cv2.IMREAD_GRAYSCALE)
    if mask0 is None:
        raise FileNotFoundError(f"Missing mask_pot.png in {in_dir}")
    mask0 = mask0 > 127
    rob = np.load(os.path.join(in_dir, "robot.npz"))
    ts = np.asarray(rob["t"], dtype=float)
    st = np.asarray(rob["state"], dtype=float)
    T = len(ts)
    if st.shape != (T, 7):
        raise ValueError(f"Expected robot state shape ({T}, 7), got {st.shape}")

    _, px0, py0, pz0, pyaw0 = fit_pot_init_pose(mask0, p)
    d_euler = clean_delta_euler(st[:, 3:6])

    m = mujoco.MjModel.from_xml_string(build_xml(p))
    d = mujoco.MjData(m)
    renderer = mujoco.Renderer(m, height=IMG_SIZE, width=IMG_SIZE)
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = 0  # hide physics-only proxy collision boxes; show smooth visual pot & scene

    pot_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pot")
    pot_qadr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "pot_j")]
    ee_adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nm)]
              for nm in ("ee_x", "ee_y", "ee_z", "ee_rx", "ee_ry", "ee_rz")]
    jfl_adr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "j_fl")]
    jfr_adr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "j_fr")]

    tip_off = np.array([p["tip_dx"], p["tip_dy"], p["tip_dz"]], dtype=float)
    dt = m.opt.timestep

    def grip_half(g):
        frac = np.clip(g / 4.0, 0.0, 1.0)
        return (p["grip_half_gap_closed"] + frac * (p["grip_half_gap_open"] - p["grip_half_gap_closed"])) * SCALE

    def ee_target(k):
        pos = (st[k, :3] + tip_off) * SCALE
        return np.concatenate([pos, d_euler[k]])

    # Initialize simulation state
    mujoco.mj_resetData(m, d)
    d.qpos[pot_qadr:pot_qadr + 3] = [px0, py0, pz0]
    d.qpos[pot_qadr + 3:pot_qadr + 7] = [np.cos(0.5 * pyaw0), 0.0, 0.0, np.sin(0.5 * pyaw0)]
    t0_ee = ee_target(0)
    hg0 = grip_half(st[0, 6])
    for i, adr in enumerate(ee_adr):
        d.qpos[adr] = t0_ee[i]
    d.qpos[jfl_adr] = hg0
    d.qpos[jfr_adr] = hg0
    d.ctrl[0:6] = t0_ee
    d.ctrl[6:8] = [hg0, hg0]
    mujoco.mj_forward(m, d)

    masks = np.zeros((T, IMG_SIZE, IMG_SIZE), dtype=bool)
    cam_frames = [] if render else None
    nov_frames = [] if render else None

    for k in range(T):
        # Segmentation mask of visible pot pixels (naturally occluded by gripper, counter, sink)
        renderer.enable_segmentation_rendering()
        renderer.update_scene(d, camera="cam", scene_option=opt)
        seg = renderer.render()
        renderer.disable_segmentation_rendering()
        gids = seg[:, :, 0]
        valid = (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (gids >= 0) & (gids < m.ngeom)
        masks[k, valid] = (m.geom_bodyid[gids[valid]] == pot_bid)

        if render:
            renderer.update_scene(d, camera="cam", scene_option=opt)
            cam_frames.append(renderer.render().copy())
            renderer.update_scene(d, camera="novel", scene_option=opt)
            nov_frames.append(renderer.render().copy())

        if k + 1 < T:
            t_a, t_b = float(ts[k]), float(ts[k + 1])
            n_sub = max(1, int(round((t_b - t_a) / dt)))
            ea, eb = ee_target(k), ee_target(k + 1)
            ha, hb = grip_half(st[k, 6]), grip_half(st[k + 1, 6])
            for s in range(1, n_sub + 1):
                a = s / n_sub
                d.ctrl[0:6] = (1.0 - a) * ea + a * eb
                hg = (1.0 - a) * ha + a * hb
                d.ctrl[6:8] = [hg, hg]
                mujoco.mj_step(m, d)

    renderer.close()
    np.savez_compressed(os.path.join(out_dir, "masks.npz"), pot=masks)
    if render:
        write_mp4(os.path.join(out_dir, "camera.mp4"), cam_frames, fps=5)
        write_mp4(os.path.join(out_dir, "novel.mp4"), nov_frames, fps=5)


def main():
    parser = argparse.ArgumentParser(description="Toy kitchen pot simulator")
    parser.add_argument("in_dir", help="Input folder (first.png, mask_pot.png, robot.npz)")
    parser.add_argument("out_dir", help="Output folder")
    parser.add_argument("--render", action="store_true", help="Also write camera.mp4 and novel.mp4")
    args = parser.parse_args()
    simulate(args.in_dir, args.out_dir, render=args.render)


if __name__ == "__main__":
    main()
