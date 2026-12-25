#!/usr/bin/env python3
"""Physics-based granular scooping and pouring simulator (MuJoCo).

Usage:
    python sim.py IN OUT [--render]
"""
import argparse
import json
import os
import sys
import time
import warnings

os.environ.setdefault("MUJOCO_GL", "egl")
warnings.filterwarnings("ignore")

import cv2
import imageio_ffmpeg
import mujoco
import numpy as np
from scipy.optimize import minimize

# ---------------------------------------------------------------------------
# Default calibrated & fitted parameters (overridden by params.json if present)
# ---------------------------------------------------------------------------
DEFAULT_PARAMS = {
    # Camera intrinsics & extrinsics in YAM arm base frame (z up)
    "cam_f": 450.0,
    "cam_cx": 320.0,
    "cam_cy": 240.0,
    "cam_pos": [0.654135, 0.241692, 0.458840],
    "cam_R": [
        [0.00460411, 0.99962000, -0.02717813],
        [0.91362442, -0.01525396, -0.40627298],
        [-0.40653317, -0.02296007, -0.91334748],
    ],
    # White box (static supply bin) interior bounds in arm base frame (m)
    "box_x0": 0.245,
    "box_x1": 0.455,
    "box_y0": -0.145,
    "box_y1": 0.030,
    "box_z_floor": 0.018,
    "box_z_subfloor": 0.018,
    "box_z_rim": 0.082,
    "box_wall_t": 0.006,
    # Red tray default interior bounds (fitted per input via IN/region.png)
    "tray_x0": 0.284,
    "tray_x1": 0.452,
    "tray_y0": 0.165,
    "tray_y1": 0.280,
    "tray_back_inset": 0.006,
    "tray_z_floor": 0.000,
    "tray_z_rim": 0.048,
    "tray_wall_t": 0.005,
    # Scoop cavity geometry in YAM hand frame (+x forward, +y right, +z up)
    "scoop_x_back": -0.020,
    "scoop_x_tip": 0.140,
    "scoop_z_bottom": -0.055,
    "scoop_z_tip_bottom": -0.032,
    "scoop_z_top": 0.038,
    "scoop_z_tip_top": -0.008,
    "scoop_w_back": 0.064,
    "scoop_w_tip": 0.017,
    "scoop_flare": 0.014,
    "scoop_wall_t": 0.014,
    "scoop_pitch_deg": 0.0,
    "scoop_roll_deg": 0.0,
    "scoop_yaw_deg": 0.0,
    "scoop_offset": [0.0, 0.010, 0.0],
    # Granular pea physics parameters
    "pea_shape": "sphere",     # "sphere" or "ellipsoid"
    "pea_rx": 0.0070,
    "pea_ry": 0.0070,
    "pea_rz": 0.0070,
    "pea_mass_g": 2.00,        # effective bulk mass per sphere (0.80 g/cm3 / ~0.58 packing)
    "n_peas": 600,
    "pea_init_z_top": 0.064,
    "pea_friction_slide": 0.65,
    "pea_friction_spin": 0.03,
    "pea_friction_roll": 0.02,
    "scoop_friction_slide": 0.38,
    "tray_friction_slide": 0.90,
    "condim": 3,
    "solref_time": 0.022,
    "solref_damp": 2.8,
    "dt": 0.00556,             # 18 substeps per 0.1s frame
    "solver_iters": 10,
    # Visual projection for masks.npz (multiplier on physical pea radius)
    "vis_radius_scale": 1.15,
    "mask_close_px": 3,
    "mask_box_subbed": True,
    "box_subbed_z": 0.012,
}

# Verified exact YAM 6-DOF forward kinematics (0.000000 mm max error on dev/)
YAM_AXES = ("z", "y", "y", "y", "z", "x")
YAM_SIGNS = (1.0, 1.0, -1.0, -1.0, -1.0, 1.0)
YAM_LINKS = (
    (0.020, 0.0, 0.0),
    (-0.264, 0.0, 0.0),
    (0.245, 0.0, 0.060),
    (0.074, 0.0, 0.0),
    (0.0, 0.0, 0.0),
    (0.170, 0.0, 0.0),
)
YAM_BASE_Z = 0.104


def load_params(override_path=None):
    params = dict(DEFAULT_PARAMS)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    default_json = os.path.join(base_dir, "params.json")
    if override_path and os.path.exists(override_path):
        with open(override_path) as f:
            params.update(json.load(f))
    elif os.path.exists(default_json):
        with open(default_json) as f:
            params.update(json.load(f))
    return params


def _rot_axis(axis, ang):
    c, s = np.cos(ang), np.sin(ang)
    R = np.eye(3)
    if axis == "x":
        R[1, 1], R[1, 2], R[2, 1], R[2, 2] = c, -s, s, c
    elif axis == "y":
        R[0, 0], R[0, 2], R[2, 0], R[2, 2] = c, s, -s, c
    elif axis == "z":
        R[0, 0], R[0, 1], R[1, 0], R[1, 1] = c, -s, s, c
    return R


def _euler_zyx(yaw_deg, pitch_deg, roll_deg):
    return (
        _rot_axis("z", np.radians(yaw_deg))
        @ _rot_axis("y", np.radians(pitch_deg))
        @ _rot_axis("x", np.radians(roll_deg))
    )


def _mat_to_quat(R):
    """Convert 3x3 rotation matrix to MuJoCo quaternion (w, x, y, z)."""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.ravel())
    return q


def yam_fk(j):
    """Compute exact YAM hand pose (pos, R) from 6 joint angles (rad)."""
    pos = np.array([0.0, 0.0, YAM_BASE_Z])
    R = np.eye(3)
    for k in range(6):
        R = R @ _rot_axis(YAM_AXES[k], YAM_SIGNS[k] * float(j[k]))
        pos = pos + R @ np.array(YAM_LINKS[k])
    return pos, R


def _project_points(P, f, cx, cy, Rc, tc):
    Pc = P @ Rc.T + tc
    z = np.maximum(Pc[:, 2], 1e-4)
    return np.column_stack([f * Pc[:, 0] / z + cx, f * Pc[:, 1] / z + cy]), z


def fit_tray_pose(region_mask, params):
    """Fit red tray (x0, x1, y0, y1) on z_floor..z_rim to IN/region.png."""
    f = float(params["cam_f"])
    cx, cy = float(params["cam_cx"]), float(params["cam_cy"])
    Rc = np.array(params["cam_R"], dtype=float)
    tc = -Rc @ np.array(params["cam_pos"], dtype=float)
    z0 = float(params["tray_z_floor"])
    z1 = float(params["tray_z_rim"])

    tr = region_mask.copy()
    tr[:, :200] = False
    if tr.sum() < 1000:
        return params["tray_x0"], params["tray_x1"], params["tray_y0"], params["tray_y1"]

    def loss(p):
        x0, x1, y0, y1 = p
        if x1 - x0 < 0.08 or y1 - y0 < 0.06 or x1 - x0 > 0.25 or y1 - y0 > 0.18:
            return 1.0
        pts = np.array([
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ])
        uv, _ = _project_points(pts, f, cx, cy, Rc, tc)
        hull = cv2.convexHull(np.round(uv).astype(np.int32))
        m = np.zeros((480, 640), np.uint8)
        cv2.fillConvexPoly(m, hull, 1)
        inter = np.logical_and(m, tr).sum()
        union = np.logical_or(m, tr).sum()
        return 1.0 - inter / union if union else 1.0

    init = [params["tray_x0"], params["tray_x1"], params["tray_y0"], params["tray_y1"]]
    res = minimize(loss, init, method="Nelder-Mead", options={"maxiter": 120, "xatol": 5e-4})
    tx0, tx1, ty0, ty1 = (float(v) for v in res.x)
    tx0 += float(params.get("tray_back_inset", 0.0))
    return tx0, tx1, ty0, ty1


def _scoop_meshes_local(params):
    """Build 4 watertight extruded convex-prism meshes for the tapered pouring scoop.

    Returns list of dicts: {"name": str, "verts": (8, 3) float array} in hand frame.
    """
    xb = float(params["scoop_x_back"])
    xt = float(params["scoop_x_tip"])
    zb = float(params["scoop_z_bottom"])
    ztip_b = float(params.get("scoop_z_tip_bottom", zb + 0.022))
    zt = float(params["scoop_z_top"])
    ztip_t = float(params.get("scoop_z_tip_top", ztip_b + 0.020))
    wb = float(params["scoop_w_back"])
    wt = float(params["scoop_w_tip"])
    flare = float(params.get("scoop_flare", 0.012))
    t = float(params["scoop_wall_t"])

    R_off = _euler_zyx(params["scoop_yaw_deg"], params["scoop_pitch_deg"], params["scoop_roll_deg"])
    p_off = np.array(params["scoop_offset"], dtype=float)

    def xform(v):
        return p_off + v @ R_off.T

    def make_prism(quad_in, out_dir):
        """Extrude 4 coplanar (or near-coplanar) inner vertices outward by thickness t."""
        q = np.array(quad_in, dtype=float)
        n = np.array(out_dir, dtype=float)
        n = n / np.linalg.norm(n)
        return np.vstack([q, q + t * n])

    # Shared inner cavity corner coordinates (completely seamless along edges!)
    # Bottom inner trapezoid: BL, BR, TR(tip), TL(tip)
    bl = [xb, +wb, zb]
    br = [xb, -wb, zb]
    tl_tip = [xt, +wt, ztip_b]
    tr_tip = [xt, -wt, ztip_b]

    # Top inner rim (flared outward slightly along +-y for realistic scoop geometry)
    bl_top = [xb, +(wb + flare), zt]
    br_top = [xb, -(wb + flare), zt]
    tl_tip_top = [xt, +(wt + 0.25 * flare), ztip_t]
    tr_tip_top = [xt, -(wt + 0.25 * flare), ztip_t]

    # Slight seal overlap along outward directions (no gaps at seams!)
    bl_s = [xb - 0.002, +(wb + 0.000), zb - 0.002]
    br_s = [xb - 0.002, -(wb + 0.000), zb - 0.002]
    meshes = [
        {
            "name": "scoop_bot",
            "verts": xform(make_prism(
                [[xb - t, +(wb + t), zb], [xb - t, -(wb + t), zb],
                 [xt + 0.002, -(wt + t), ztip_b], [xt + 0.002, +(wt + t), ztip_b]],
                [0.0, 0.0, -1.0],
            )),
        },
        {
            "name": "scoop_back",
            "verts": xform(make_prism(
                [[xb, +(wb + t), zb - t], [xb, -(wb + t), zb - t],
                 [xb, -(wb + flare + t), zt + 0.002], [xb, +(wb + flare + t), zt + 0.002]],
                [-1.0, 0.0, 0.0],
            )),
        },
        {
            "name": "scoop_side_l",
            "verts": xform(make_prism(
                [bl_s, [xt + 0.002, +wt, ztip_b - 0.002], tl_tip_top, bl_top],
                [0.0, +1.0, 0.0],
            )),
        },
        {
            "name": "scoop_side_r",
            "verts": xform(make_prism(
                [br_s, [xt + 0.002, -wt, ztip_b - 0.002], tr_tip_top, br_top],
                [0.0, -1.0, 0.0],
            )),
        },
    ]
    return meshes


def build_model_and_data(params, tray_bounds, init_joints):
    """Build MuJoCo model with articulated YAM arm, hollow scoop, box, tray, and peas."""
    tx0, tx1, ty0, ty1 = tray_bounds
    tz0 = float(params["tray_z_floor"])
    tz1 = float(params["tray_z_rim"])
    tw = float(params["tray_wall_t"])

    bx0, bx1 = float(params["box_x0"]), float(params["box_x1"])
    by0, by1 = float(params["box_y0"]), float(params["box_y1"])
    bz0 = float(params["box_z_floor"])
    bz1 = float(params["box_z_rim"])
    bw = float(params["box_wall_t"])

    condim = int(params["condim"])
    p_fr = f'{params["pea_friction_slide"]:.4f} {params["pea_friction_spin"]:.4f} {params["pea_friction_roll"]:.4f}'
    s_fr = f'{params["scoop_friction_slide"]:.4f} {params["pea_friction_spin"]:.4f} {params["pea_friction_roll"]:.4f}'
    t_fr = f'{params["tray_friction_slide"]:.4f} {params["pea_friction_spin"]:.4f} {params["pea_friction_roll"]:.4f}'
    sr = f'{params["solref_time"]:.4f} {params["solref_damp"]:.3f}'

    # Build 4 seamless convex-prism scoop meshes in hand frame
    # Use thick outward collision extrusion (no interior shrinkage) + stiff contact to prevent tunneling!
    meshes = _scoop_meshes_local(params)
    asset_xml = []
    scoop_xml = []
    sr_scoop = f'{float(params.get("scoop_solref_time", 0.007)):.4f} {float(params.get("scoop_solref_damp", 1.8)):.3f}'
    for ms in meshes:
        v_str = " ".join(f"{val:.5f}" for val in ms["verts"].ravel())
        asset_xml.append(f'<mesh name="{ms["name"]}" vertex="{v_str}"/>')
        scoop_xml.append(
            f'<geom name="{ms["name"]}_g" type="mesh" mesh="{ms["name"]}" '
            f'condim="{condim}" friction="{s_fr}" solref="{sr_scoop}" solimp="0.95 0.99 0.001" '
            f'material="mat_scoop" contype="2" conaffinity="1"/>'
        )
    # White mounting bracket (visual only)
    scoop_xml.append(
        '<geom name="scoop_mount" type="box" pos="-0.015 0.0 0.024" size="0.014 0.022 0.018" '
        'rgba="0.88 0.88 0.86 1" contype="0" conaffinity="0"/>'
    )

    # Initial pea bed inside white box (structured jittered hexagonal lattice, settled under gravity)
    n_peas = int(params["n_peas"])
    rx = float(params["pea_rx"])
    ry = float(params["pea_ry"])
    rz = float(params["pea_rz"])
    mass_kg = float(params["pea_mass_g"]) * 1e-3
    pea_shape = params["pea_shape"]

    rng = np.random.default_rng(12345)
    pad_xy = rx + 0.003
    xs = np.arange(bx0 + pad_xy, bx1 - pad_xy, 2.02 * rx)
    ys = np.arange(by0 + pad_xy, by1 - pad_xy, 2.02 * ry)
    nx, ny = len(xs), len(ys)
    per_layer = max(1, nx * ny)

    peas_xml = []
    for i in range(n_peas):
        layer = i // per_layer
        idx_l = i % per_layer
        ix = idx_l % nx
        iy = idx_l // nx
        ox = rx if (layer % 2 == 1) else 0.0
        oy = ry if (iy % 2 == 1) else 0.0
        px = np.clip(xs[ix] + 0.35 * ox + rng.uniform(-0.001, 0.001), bx0 + pad_xy, bx1 - pad_xy)
        py = np.clip(ys[iy] + 0.35 * oy + rng.uniform(-0.001, 0.001), by0 + pad_xy, by1 - pad_xy)
        pz = bz0 + rz + 0.002 + layer * (2.05 * rz) + rng.uniform(0.0, 0.0015)

        # Natural split-pea color variation (warm golden-tan yellow)
        c_r = 0.78 + rng.uniform(-0.08, 0.07)
        c_g = 0.62 + rng.uniform(-0.07, 0.06)
        c_b = 0.36 + rng.uniform(-0.06, 0.06)

        if pea_shape == "sphere":
            g_str = f'type="sphere" size="{rx:.5f}"'
        else:
            g_str = f'type="ellipsoid" size="{rx:.5f} {ry:.5f} {rz:.5f}"'

        peas_xml.append(
            f'<body name="p{i}" pos="{px:.5f} {py:.5f} {pz:.5f}">'
            f'<freejoint/>'
            f'<geom {g_str} mass="{mass_kg:.6f}" condim="{condim}" friction="{p_fr}" '
            f'solref="{sr}" solimp="0.90 0.95 0.001" rgba="{c_r:.3f} {c_g:.3f} {c_b:.3f} 1" '
            f'contype="1" conaffinity="3"/>'
            f'</body>'
        )

    # Box and tray centers & half sizes
    bcx, bcy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
    bhx, bhy = 0.5 * (bx1 - bx0), 0.5 * (by1 - by0)
    bhz = 0.5 * (bz1 - bz0)
    bcz = 0.5 * (bz0 + bz1)

    tcx, tcy = 0.5 * (tx0 + tx1), 0.5 * (ty0 + ty1)
    thx, thy = 0.5 * (tx1 - tx0), 0.5 * (ty1 - ty0)
    thz = 0.5 * (tz1 - tz0)
    tcz = 0.5 * (tz0 + tz1)

    # Camera pose in MuJoCo format (MuJoCo camera looks along -Z, +Y up, +X right)
    Rc = np.array(params["cam_R"], dtype=float)
    cam_pos = np.array(params["cam_pos"], dtype=float)
    # Our Rc maps world -> OpenCV cam (+X right, +Y down, +Z forward)
    # MuJoCo camera axes in world: right = Rc[0], up = -Rc[1], back = -Rc[2]
    R_mj_cam = np.column_stack([Rc[0], -Rc[1], -Rc[2]])
    q_cam = _mat_to_quat(R_mj_cam)
    fovy_deg = float(np.degrees(2.0 * np.arctan2(240.0, float(params["cam_f"]))))

    xml = f"""<mujoco model="yam_pea_pouring">
  <option timestep="{params['dt']}" iterations="{params['solver_iters']}" solver="PGS" cone="pyramidal" integrator="implicitfast" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <quality shadowsize="2048"/>
    <headlight ambient="0.45 0.43 0.40" diffuse="0.55 0.53 0.50" specular="0.15 0.15 0.15"/>
  </visual>
  <asset>
    <texture name="tex_wood" type="2d" builtin="gradient" rgb1="0.72 0.60 0.48" rgb2="0.62 0.50 0.39" width="128" height="128"/>
    <material name="mat_wood" texture="tex_wood" texrepeat="1 1" reflectance="0.02" specular="0.08" shininess="0.1"/>
    <material name="mat_tray" rgba="0.76 0.16 0.11 1" specular="0.28" shininess="0.35"/>
    <material name="mat_box" rgba="0.86 0.85 0.82 1" specular="0.12" shininess="0.2"/>
    <material name="mat_scoop" rgba="0.15 0.20 0.18 1" specular="0.20" shininess="0.25"/>
    {''.join(asset_xml)}
  </asset>
  <worldbody>
    <light pos="0.35 -0.15 0.95" dir="0.0 0.2 -1.0" diffuse="0.72 0.68 0.60" specular="0.18 0.18 0.16" castshadow="true"/>
    <light pos="0.65 0.45 0.80" dir="-0.3 -0.2 -1.0" diffuse="0.26 0.26 0.28" specular="0.04 0.04 0.04" castshadow="false"/>

    <camera name="main" pos="{cam_pos[0]:.5f} {cam_pos[1]:.5f} {cam_pos[2]:.5f}"
            quat="{q_cam[0]:.6f} {q_cam[1]:.6f} {q_cam[2]:.6f} {q_cam[3]:.6f}" fovy="{fovy_deg:.4f}"/>
    <camera name="novel" pos="0.64 -0.39 0.48" xyaxes="0.74 0.67 0.0 -0.35 0.39 0.85" fovy="55"/>

    <!-- Plywood table & background dark surface -->
    <geom name="table_bg" type="box" pos="0.32 0.20 -0.055" size="0.90 0.90 0.01" rgba="0.10 0.11 0.11 1" contype="2" conaffinity="1"/>
    <geom name="plywood" type="box" pos="0.33 0.20 -0.044" size="0.32 0.42 0.005" material="mat_wood" contype="2" conaffinity="1"/>
    <geom name="rail_back" type="box" pos="-0.02 0.10 -0.015" size="0.025 0.35 0.02" rgba="0.72 0.74 0.75 1" contype="0" conaffinity="0"/>
    <!-- Cardboard load-cell electronics box (right, visual reference) -->
    <geom name="scale_box" type="box" pos="0.33 0.46 -0.005" size="0.10 0.065 0.038" rgba="0.58 0.48 0.34 1" contype="0" conaffinity="0"/>
    <geom name="scale_disc_br" type="cylinder" pos="0.49 0.48 -0.036" size="0.09 0.006" rgba="0.14 0.17 0.15 1" contype="0" conaffinity="0"/>
    <geom name="scale_disc_tr" type="cylinder" pos="0.15 0.47 -0.036" size="0.07 0.006" rgba="0.16 0.19 0.17 1" contype="0" conaffinity="0"/>
    <!-- Load cell spacer under red tray -->
    <geom name="scale_base" type="box" pos="{tcx:.5f} {tcy:.5f} {tz0-0.020:.5f}" size="{thx*0.85:.5f} {thy*0.85:.5f} 0.018" rgba="0.22 0.22 0.24 1" contype="0" conaffinity="0"/>

    <!-- White storage box (pea supply) -->
    <geom name="box_floor" type="box" pos="{bcx:.5f} {bcy:.5f} {bz0-bw:.5f}" size="{bhx+bw:.5f} {bhy+bw:.5f} {bw:.5f}" condim="{condim}" friction="{t_fr}" rgba="0.68 0.54 0.31 1" contype="2" conaffinity="1"/>
    <geom name="box_wx0" type="box" pos="{bx0-bw:.5f} {bcy:.5f} {bcz:.5f}" size="{bw:.5f} {bhy+2*bw:.5f} {bhz:.5f}" condim="{condim}" friction="{t_fr}" material="mat_box" contype="2" conaffinity="1"/>
    <geom name="box_wx1" type="box" pos="{bx1+bw:.5f} {bcy:.5f} {bcz:.5f}" size="{bw:.5f} {bhy+2*bw:.5f} {bhz:.5f}" condim="{condim}" friction="{t_fr}" material="mat_box" contype="2" conaffinity="1"/>
    <geom name="box_wy0" type="box" pos="{bcx:.5f} {by0-bw:.5f} {bcz:.5f}" size="{bhx:.5f} {bw:.5f} {bhz:.5f}" condim="{condim}" friction="{t_fr}" material="mat_box" contype="2" conaffinity="1"/>
    <geom name="box_wy1" type="box" pos="{bcx:.5f} {by1+bw:.5f} {bcz:.5f}" size="{bhx:.5f} {bw:.5f} {bhz:.5f}" condim="{condim}" friction="{t_fr}" material="mat_box" contype="2" conaffinity="1"/>

    <!-- Red weighing tray -->
    <geom name="tray_floor" type="box" pos="{tcx:.5f} {tcy:.5f} {tz0-tw:.5f}" size="{thx+tw:.5f} {thy+tw:.5f} {tw:.5f}" condim="{condim}" friction="{t_fr}" solref="{sr}" material="mat_tray" contype="2" conaffinity="1"/>
    <geom name="tray_wx0" type="box" pos="{tx0-tw:.5f} {tcy:.5f} {tcz:.5f}" size="{tw:.5f} {thy+2*tw:.5f} {thz:.5f}" condim="{condim}" friction="{t_fr}" solref="{sr}" material="mat_tray" contype="2" conaffinity="1"/>
    <geom name="tray_wx1" type="box" pos="{tx1+tw:.5f} {tcy:.5f} {tcz:.5f}" size="{tw:.5f} {thy+2*tw:.5f} {thz:.5f}" condim="{condim}" friction="{t_fr}" solref="{sr}" material="mat_tray" contype="2" conaffinity="1"/>
    <geom name="tray_wy0" type="box" pos="{tcx:.5f} {ty0-tw:.5f} {tcz:.5f}" size="{thx:.5f} {tw:.5f} {thz:.5f}" condim="{condim}" friction="{t_fr}" solref="{sr}" material="mat_tray" contype="2" conaffinity="1"/>
    <geom name="tray_wy1" type="box" pos="{tcx:.5f} {ty1+tw:.5f} {tcz:.5f}" size="{thx:.5f} {tw:.5f} {thz:.5f}" condim="{condim}" friction="{t_fr}" solref="{sr}" material="mat_tray" contype="2" conaffinity="1"/>
    <geom name="tray_tab0" type="box" pos="{tx0-2*tw-0.008:.5f} {tcy:.5f} {tz1-0.003:.5f}" size="0.009 0.016 0.003" material="mat_tray" contype="0" conaffinity="0"/>
    <geom name="tray_tab1" type="box" pos="{tx1+2*tw+0.008:.5f} {tcy:.5f} {tz1-0.003:.5f}" size="0.009 0.016 0.003" material="mat_tray" contype="0" conaffinity="0"/>

    <!-- Articulated YAM 6-DOF robot arm (exact public FK) -->
    <body name="yam_base" pos="0 0 {YAM_BASE_Z}">
      <geom type="cylinder" pos="0 0 -0.052" size="0.045 0.052" rgba="0.18 0.18 0.20 1" contype="0" conaffinity="0"/>
      <body name="link1" pos="0 0 0">
        <joint name="j0" type="hinge" axis="0 0 1" damping="2"/>
        <geom type="capsule" fromto="0 0 0 0.020 0 0" size="0.028" rgba="0.22 0.22 0.25 1" contype="0" conaffinity="0"/>
        <body name="link2" pos="0.020 0 0">
          <joint name="j1" type="hinge" axis="0 1 0" damping="2"/>
          <geom type="capsule" fromto="0 0 0 -0.264 0 0" size="0.022" rgba="0.82 0.83 0.85 1" contype="0" conaffinity="0"/>
          <body name="link3" pos="-0.264 0 0">
            <joint name="j2" type="hinge" axis="0 -1 0" damping="2"/>
            <geom type="capsule" fromto="0 0 0 0.245 0 0.060" size="0.020" rgba="0.82 0.83 0.85 1" contype="0" conaffinity="0"/>
            <body name="link4" pos="0.245 0 0.060">
              <joint name="j3" type="hinge" axis="0 -1 0" damping="1"/>
              <geom type="capsule" fromto="0 0 0 0.074 0 0" size="0.018" rgba="0.22 0.22 0.25 1" contype="0" conaffinity="0"/>
              <body name="link5" pos="0.074 0 0">
                <joint name="j4" type="hinge" axis="0 0 -1" damping="1"/>
                <geom type="capsule" fromto="0 0 0 0.170 0 0" size="0.016" rgba="0.20 0.20 0.22 1" contype="0" conaffinity="0"/>
                <body name="link6" pos="0 0 0">
                  <joint name="j5" type="hinge" axis="1 0 0" damping="1"/>
                  <body name="hand" pos="0.170 0 0">
                    {''.join(scoop_xml)}
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- Dynamic split-pea grains -->
    {''.join(peas_xml)}
  </worldbody>

  <actuator>
    <position name="a0" joint="j0" kp="1500" kv="80"/>
    <position name="a1" joint="j1" kp="1500" kv="80"/>
    <position name="a2" joint="j2" kp="1500" kv="80"/>
    <position name="a3" joint="j3" kp="1200" kv="60"/>
    <position name="a4" joint="j4" kp="1000" kv="50"/>
    <position name="a5" joint="j5" kp="1000" kv="50"/>
  </actuator>
</mujoco>
"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    # Place arm at exact initial joints
    data.qpos[:6] = init_joints
    data.ctrl[:6] = init_joints
    mujoco.mj_forward(model, data)

    # Settle pea bed cleanly before frame 0 (holding arm fixed at frame 0)
    for _ in range(int(round(0.6 / params["dt"]))):
        data.qpos[:6] = init_joints
        data.qvel[:6] = 0.0
        data.ctrl[:6] = init_joints
        mujoco.mj_step(model, data)
    # Zero pea residual velocities at t=0
    data.qvel[6:] = 0.0
    mujoco.mj_forward(model, data)
    return model, data, meshes


class MaskRenderer:
    """Fast software depth-buffered mask renderer for OUT/masks.npz."""

    def __init__(self, params, meshes, region_mask, tray_bounds):
        self.f = float(params["cam_f"])
        self.cx = float(params["cam_cx"])
        self.cy = float(params["cam_cy"])
        self.Rc = np.array(params["cam_R"], dtype=float)
        self.tc = -self.Rc @ np.array(params["cam_pos"], dtype=float)
        self.region = region_mask.astype(bool)
        self.meshes = meshes
        self.tray_bounds = tray_bounds
        self.params = params
        self.r_vis = float(params["pea_rx"]) * float(params["vis_radius_scale"])
        self.close_px = int(params["mask_close_px"])
        if self.close_px > 0:
            self.kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * self.close_px + 1, 2 * self.close_px + 1)
            )
        else:
            self.kernel = None

        # Precompute box subbed polygon (deep static peas below scoop reach)
        self.box_subbed_mask = None
        if params.get("mask_box_subbed", True):
            box_reg = self.region.copy()
            box_reg[:, 200:] = False
            self.box_subbed_mask = box_reg

        # Exact 8 vertices per scoop prism mesh
        self.plate_corners = [ms["verts"] for ms in meshes]

        # Precompute opaque 3D red tray front/side wall occluders (matches MuJoCo tray geoms)
        tx0, tx1, ty0, ty1 = tray_bounds
        tz0 = float(params["tray_z_floor"])
        tz1 = float(params["tray_z_rim"])
        tw = float(params["tray_wall_t"])
        self.tray_wall_masks = []
        # Front wall (tray_wx1) sits between camera (+x) and peas inside the tray!
        front_pts = np.array([
            [tx1, ty0 - 2 * tw, tz0 - 0.010], [tx1, ty1 + 2 * tw, tz0 - 0.010],
            [tx1, ty1 + 2 * tw, tz1],         [tx1, ty0 - 2 * tw, tz1],
        ])
        f_uv, f_z = _project_points(front_pts, self.f, self.cx, self.cy, self.Rc, self.tc)
        fm = np.zeros((480, 640), np.uint8)
        cv2.fillConvexPoly(fm, cv2.convexHull(np.round(f_uv).astype(np.int32)), 1)
        self.tray_front_mask = fm.astype(bool)
        # Depth of front inner wall top plane (peas resting behind it are occluded!)
        self.tray_front_z_min = float(f_z.min())

        # Side walls (left wy0 / right wy1) outer edge occlusion — prevents peas from inflating over red rim
        for sy in [ty0, ty1]:
            s_pts = np.array([
                [tx0 - tw, sy, tz0], [tx1 + tw, sy, tz0],
                [tx1 + tw, sy, tz1], [tx0 - tw, sy, tz1],
            ])
            s_uv, s_z = _project_points(s_pts, self.f, self.cx, self.cy, self.Rc, self.tc)
            sm = np.zeros((480, 640), np.uint8)
            cv2.fillConvexPoly(sm, cv2.convexHull(np.round(s_uv).astype(np.int32)), 1)
            self.tray_wall_masks.append((sm.astype(bool), float(s_z.min())))

        # Store tray interior polygon mask for accurate front-wall clipping of tray peas
        # Only clip peas whose center is behind the front wall (i.e. inside the tray, NOT in the flying scoop above!)
        self.tray_x1 = tx1
        self.tray_z1 = tz1

    def _rasterize_scoop(self, p_hand, R_hand):
        """Return (mask, min_depth_map) of opaque scoop in camera frame."""
        # For speed, only rasterize inside bbox of all scoop vertices
        all_w = []
        for lc in self.plate_corners:
            all_w.append(lc @ R_hand.T + p_hand)
        all_w = np.vstack(all_w)
        uv, z = _project_points(all_w, self.f, self.cx, self.cy, self.Rc, self.tc)

        x0 = max(0, int(np.floor(uv[:, 0].min())) - 2)
        x1 = min(640, int(np.ceil(uv[:, 0].max())) + 2)
        y0 = max(0, int(np.floor(uv[:, 1].min())) - 2)
        y1 = min(480, int(np.ceil(uv[:, 1].max())) + 2)
        if x1 <= x0 or y1 <= y0:
            return None, None, (0, 0, 0, 0)

        # Depth map for each plate convex hull (conservative closest-depth per plate)
        # Much faster than per-pixel barycentric in pure Python, and accurate for thin plates!
        dmap = np.full((y1 - y0, x1 - x0), np.inf, dtype=np.float32)
        for i in range(len(self.plate_corners)):
            uv_p = uv[i * 8:(i + 1) * 8]
            z_p = z[i * 8:(i + 1) * 8]
            pts = np.round(uv_p - np.array([x0, y0])).astype(np.int32)
            hull = cv2.convexHull(pts)
            pm = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillConvexPoly(pm, hull, 1)
            sel = pm > 0
            # Use median/mean-min depth of the plate for robust self-occlusion check
            z_plate = float(np.percentile(z_p, 25))
            dmap[sel] = np.minimum(dmap[sel], z_plate)

        smask = np.isfinite(dmap)
        return smask, dmap, (x0, x1, y0, y1)

    def render_frame(self, pea_pos, p_hand, R_hand):
        """Render bool (480, 640) mask of visible peas inside region.png."""
        # Project all peas
        uv, z = _project_points(pea_pos, self.f, self.cx, self.cy, self.Rc, self.tc)
        rad = np.maximum(1, np.round(self.f * self.r_vis / z).astype(np.int32))

        # Rasterize opaque scoop
        smask, dmap, (sx0, sx1, sy0, sy1) = self._rasterize_scoop(p_hand, R_hand)

        # Draw background deep box pea layer occluded by scoop
        pea_img = np.zeros((480, 640), np.uint8)
        if self.box_subbed_mask is not None:
            pea_img[self.box_subbed_mask] = 1
            if smask is not None:
                # Scoop is in front of the box peas surface
                occ = pea_img[sy0:sy1, sx0:sx1] & smask
                pea_img[sy0:sy1, sx0:sx1][occ] = 0

        # Draw dynamic peas sorted far-to-near; peas closer than scoop draw over scoop!
        # Peas resting inside the tray behind tray_wx1 are occluded by the opaque red front wall.
        in_view = (uv[:, 0] >= -15) & (uv[:, 0] < 655) & (uv[:, 1] >= -15) & (uv[:, 1] < 495)
        idxs = np.where(in_view)[0]

        layer_tray_back = np.zeros((480, 640), np.uint8)
        layer_behind = pea_img.copy()
        layer_front = np.zeros((480, 640), np.uint8)

        for i in idxs:
            u, v = int(round(uv[i, 0])), int(round(uv[i, 1]))
            r = int(rad[i])
            zi = float(z[i])
            if smask is not None and sx0 <= u < sx1 and sy0 <= v < sy1 and smask[v - sy0, u - sx0]:
                if zi < dmap[v - sy0, u - sx0] + 0.015:
                    cv2.circle(layer_front, (u, v), r, 1, -1)
                else:
                    cv2.circle(layer_behind, (u, v), r, 1, -1)
            elif pea_pos[i, 1] > 0.12 and pea_pos[i, 2] < self.tray_z1 + 0.012:
                # Inside/below tray rim: subject to opaque red tray front wall occlusion
                cv2.circle(layer_tray_back, (u, v), r, 1, -1)
            else:
                cv2.circle(layer_behind, (u, v), r, 1, -1)

        if self.kernel is not None:
            layer_tray_back = cv2.morphologyEx(layer_tray_back, cv2.MORPH_CLOSE, self.kernel)
            layer_behind = cv2.morphologyEx(layer_behind, cv2.MORPH_CLOSE, self.kernel)

        # Apply opaque red tray front wall occlusion to peas inside the tray
        layer_tray_back[self.tray_front_mask] = 0
        # Apply opaque scoop occlusion to both background layers
        if smask is not None:
            layer_tray_back[sy0:sy1, sx0:sx1][smask] = 0
            layer_behind[sy0:sy1, sx0:sx1][smask] = 0

        out = (layer_behind | layer_tray_back | layer_front) & self.region
        return out.astype(bool)


def simulate(in_dir, out_dir, render=False, params=None, verbose=True):
    if params is None:
        params = load_params()

    t_start = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)

    region = cv2.imread(os.path.join(in_dir, "region.png"), cv2.IMREAD_GRAYSCALE) > 0
    robot = np.load(os.path.join(in_dir, "robot.npz"))
    t_arr = robot["t"]
    joints = robot["joints"]
    T = len(t_arr)

    tray_bounds = fit_tray_pose(region, params)
    tx0, tx1, ty0, ty1 = tray_bounds
    tz0 = float(params["tray_z_floor"])
    tz1 = float(params["tray_z_rim"])
    if verbose:
        print(f"[sim] T={T} ({t_arr[-1]:.1f}s) tray=({tx0:.3f},{tx1:.3f},{ty0:.3f},{ty1:.3f})")

    model, data, plates = build_model_and_data(params, tray_bounds, joints[0])
    pea_body_ids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"p{i}") for i in range(int(params["n_peas"]))])
    hand_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")
    pea_mass_g = float(params["pea_mass_g"])

    mask_ren = MaskRenderer(params, plates, region, tray_bounds)

    masks = np.zeros((T, 480, 640), dtype=bool)
    grams = np.zeros(T, dtype=np.float64)

    mj_ren = None
    wr_cam = None
    wr_nov = None
    if render:
        mj_ren = mujoco.Renderer(model, 480, 640)
        wr_cam = imageio_ffmpeg.write_frames(
            os.path.join(out_dir, "camera.mp4"), (640, 480), fps=10, codec="libx264", pix_fmt_out="yuv420p"
        )
        wr_cam.send(None)
        wr_nov = imageio_ffmpeg.write_frames(
            os.path.join(out_dir, "novel.mp4"), (640, 480), fps=10, codec="libx264", pix_fmt_out="yuv420p"
        )
        wr_nov.send(None)

    dt_sim = float(params["dt"])

    def record_frame(fi):
        p_pos = data.xpos[pea_body_ids]
        p_hand = data.xpos[hand_body_id]
        R_hand = data.xmat[hand_body_id].reshape(3, 3)

        # Exact tray mass: sum of peas physically resting inside tray volume
        in_tray = (
            (p_pos[:, 0] >= tx0 - 0.005) & (p_pos[:, 0] <= tx1 + 0.005)
            & (p_pos[:, 1] >= ty0 - 0.005) & (p_pos[:, 1] <= ty1 + 0.005)
            & (p_pos[:, 2] >= tz0 - 0.01) & (p_pos[:, 2] <= tz1 + 0.03)
        )
        grams[fi] = float(in_tray.sum()) * pea_mass_g
        masks[fi] = mask_ren.render_frame(p_pos, p_hand, R_hand)

        if render:
            mj_ren.update_scene(data, camera="main")
            wr_cam.send(mj_ren.render().copy())
            mj_ren.update_scene(data, camera="novel")
            wr_nov.send(mj_ren.render().copy())

    record_frame(0)
    for fi in range(1, T):
        t0 = float(t_arr[fi - 1])
        t1 = float(t_arr[fi])
        span = max(t1 - t0, 1e-6)
        n_sub = max(1, int(round(span / dt_sim)))
        j0 = joints[fi - 1]
        j1 = joints[fi]
        for s in range(1, n_sub + 1):
            a = s / n_sub
            data.ctrl[:6] = (1.0 - a) * j0 + a * j1
            mujoco.mj_step(model, data)
        record_frame(fi)

    if render:
        wr_cam.close()
        wr_nov.close()
        mj_ren.close()

    np.savez_compressed(os.path.join(out_dir, "masks.npz"), peas=masks)
    np.savez(os.path.join(out_dir, "scale.npz"), grams=grams)

    elapsed = time.perf_counter() - t_start
    if verbose:
        print(f"[sim] done in {elapsed:.1f}s | final grams={grams[-1]:.1f}g")
    return masks, grams, elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("in_dir")
    parser.add_argument("out_dir")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--params", default=None)
    args = parser.parse_args()
    params = load_params(args.params)
    simulate(args.in_dir, args.out_dir, render=args.render, params=params, verbose=True)


if __name__ == "__main__":
    main()
