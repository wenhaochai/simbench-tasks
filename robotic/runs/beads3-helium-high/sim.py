#!/usr/bin/env python3
"""Physics simulator for the dual-brush granular bead sweeping scene.

Usage:
    python sim.py IN OUT [--render]

Reads IN/first.png, IN/mask_beads.png, and IN/robot.npz.
Writes OUT/masks.npz with key 'beads' (bool, shape (len(t), 224, 224)).
With --render, also writes OUT/camera.mp4 and OUT/novel.mp4 (224x224, 10 fps).

Physics:
  Each bead is a rigid sphere moving only under gravity, bead-table normal
  contact + Coulomb friction, bead-bead non-penetration + Coulomb friction, and
  swept brush-bead contact + Coulomb friction.  robot.npz drives only the two
  brush poses (plus their visual wrist/gripper bodies).  The simulation is
  solved by Gauss-Seidel position-based granular dynamics (sim_core.c/.so).
"""

import ctypes
import os
import sys
import numpy as np
import cv2
import imageio_ffmpeg

# ---------------------------------------------------------------------------
# Calibrated scene, camera, and fitted physical parameters
# (fitted on dev/1, dev/2, dev/3; see NOTES.md)
# ---------------------------------------------------------------------------

CALIB = {
    # Camera intrinsics for 224x224 (4:3 webcam resized to square: fx/fy = 0.75)
    "fx": 136.05863793641763,
    "fy": 181.41151724855683,
    "cx": 112.0,
    "cy": 112.0,
    # Camera extrinsics in the right-arm world frame (OpenCV convention)
    "rvec": [1.9165608415593307, -1.9592537501140699, 0.4890132679644939],
    "tvec": [0.31082378390951126, 0.19471377055674297, 0.3610423627502856],
    # Left-arm base frame offset relative to right-arm frame
    "t_LR": [0.010193070495374053, 0.5805749158919433, -0.00631109014083293],
    # Brush mount rotation relative to hand frame
    "r_loc": [0.01588197073086387, 0.016356585629351904, 0.046405676152897236],
    # Brush geometry along tool +z axis (m)
    "z_hs": 0.14383119612902368,
    "z_fs": 0.2314034472607902,
    "hw_h": 0.008164360057804746,
    # Visual brush/gripper origin offset in hand frame (aligned to video)
    "occ_off_r": [0.002030779273057491, 0.005016065843913123, 0.0],
    "occ_off_l": [0.002030779273057491, 0.005016065843913123, 0.0],
    # Fitted contact brush blade offset in hand frame (m)
    "off_r": [0.002030779273057491 - 0.010, 0.005016065843913123 - 0.025, 0.0],
    "off_l": [0.002030779273057491 - 0.010, 0.005016065843913123 + 0.015, 0.0],
}

PHYS = {
    "z_table": -0.012,     # table surface z (m) in right-arm frame
    "L_bristle": 0.058,    # bristle blade length from ferrule (m)
    "hw": 0.054,           # brush half-width (m), total width ~10.8 cm
    "ht": 0.008,           # brush blade thickness (m)
    "r_bead": 0.0028,      # bead collision radius (m)
    "spacing_fac": 0.98,   # initial hex packing spacing factor * (2*r_bead)
    "r_render": 0.0023,    # bead rendered silhouette radius (m)
    "mu_bb": 0.80,         # bead-bead Coulomb friction
    "mu_tbl": 0.90,        # bead-table Coulomb friction
    "mu_br": 0.80,         # bead-brush Coulomb friction
    "bb_relax": 0.95,      # Gauss-Seidel SOR relaxation
    "bb_iters": 75,        # Gauss-Seidel constraint solver iterations/substep
    "vel_damp": 0.30,      # quasi-static inelastic rolling/internal damping
    "substeps": 10,        # physics substeps per 0.1 s video frame
}

# Static scene markings back-projected onto z = z_table from dev/1
SCENE_FRAME_CORNERS = np.array([
    [0.5098, 0.4688, PHYS["z_table"]],  # TL
    [0.5095, 0.1461, PHYS["z_table"]],  # TR
    [0.1724, 0.1533, PHYS["z_table"]],  # BR
    [0.1734, 0.4749, PHYS["z_table"]],  # BL
], dtype=np.float64)

SCENE_YELLOW_MARKERS = np.array([
    [0.6534, 0.6056],
    [0.6532, 0.0195],
    [0.0676, 0.6239],
    [0.0615, 0.0444],
], dtype=np.float64)

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_core():
    so_path = os.path.join(HERE, "sim_core.so")
    lib = ctypes.CDLL(so_path)
    lib.step_beads.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int,
        ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.c_double,
    ]
    return lib


def _rodrigues(rv):
    return cv2.Rodrigues(np.asarray(rv, dtype=np.float64))[0]


def _fast_rod(rv):
    rv = np.ravel(rv)
    ang = float(np.linalg.norm(rv))
    if ang < 1e-10:
        return np.eye(3)
    k = rv / ang
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(ang) * K + (1.0 - np.cos(ang)) * (K @ K)


def _make_camera():
    Rm = _rodrigues(CALIB["rvec"])
    tvec = np.asarray(CALIB["tvec"], dtype=np.float64)
    cam_pos = -Rm.T @ tvec
    fx, fy, cx, cy = CALIB["fx"], CALIB["fy"], CALIB["cx"], CALIB["cy"]
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    Kinv = np.linalg.inv(K)
    return Rm, tvec, cam_pos, Kinv, fx, fy, cx, cy


def _project_pts(X, Rm, tvec, fx, fy, cx, cy):
    Xc = X @ Rm.T + tvec
    z = np.maximum(Xc[:, 2], 1e-4)
    return np.column_stack([fx * Xc[:, 0] / z + cx, fy * Xc[:, 1] / z + cy]), Xc[:, 2]


def init_beads_from_mask(mask_bool, r_bead, spacing_fac, z_table, Rm, tvec, cam_pos, Kinv, fx, fy, cx, cy):
    """Initialize a tightly packed monolayer of beads on the table inside mask_beads.png."""
    # Remove tiny disconnected false-positive red reflections floating outside the bed (e.g. on brush ferrule).
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask_bool.astype(np.uint8))
    clean_mask = np.zeros_like(mask_bool)
    if num > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        ys_m, xs_m = np.where(labels == largest)
        rw_m = (np.column_stack([xs_m, ys_m, np.ones(len(xs_m))]) @ Kinv.T) @ Rm
        Wm = cam_pos + ((z_table - cam_pos[2]) / rw_m[:, 2])[:, None] * rw_m
        x0, x1 = Wm[:, 0].min() - 0.03, Wm[:, 0].max() + 0.03
        y0, y1 = Wm[:, 1].min() - 0.03, Wm[:, 1].max() + 0.03
        for k in range(1, num):
            if stats[k, cv2.CC_STAT_AREA] >= 60:
                clean_mask |= (labels == k)
            else:
                ys_k, xs_k = np.where(labels == k)
                rw_k = (np.column_stack([xs_k, ys_k, np.ones(len(xs_k))]) @ Kinv.T) @ Rm
                Wk = cam_pos + ((z_table - cam_pos[2]) / rw_k[:, 2])[:, None] * rw_k
                if np.all((Wk[:, 0] >= x0) & (Wk[:, 0] <= x1) & (Wk[:, 1] >= y0) & (Wk[:, 1] <= y1)):
                    clean_mask |= (labels == k)
    else:
        clean_mask = mask_bool

    ys, xs = np.where(clean_mask)
    if len(xs) == 0:
        return np.zeros((0, 3), dtype=np.float64)

    rw = (np.column_stack([xs, ys, np.ones(len(xs))]) @ Kinv.T) @ Rm
    W = cam_pos + ((z_table + r_bead - cam_pos[2]) / rw[:, 2])[:, None] * rw
    xmin, xmax = W[:, 0].min() - r_bead, W[:, 0].max() + r_bead
    ymin, ymax = W[:, 1].min() - r_bead, W[:, 1].max() + r_bead

    spacing = spacing_fac * 2.0 * r_bead
    dx = spacing * np.sqrt(3.0) * 0.5
    dy = spacing
    rng = np.random.default_rng(42)
    pts_list = []
    for i, x in enumerate(np.arange(xmin, xmax, dx)):
        y_off = 0.5 * dy if (i % 2 == 1) else 0.0
        ys_g = np.arange(ymin + y_off, ymax, dy)
        pts_list.append(np.column_stack([
            np.full(len(ys_g), x), ys_g, np.full(len(ys_g), z_table + r_bead)
        ]))
    cand = np.vstack(pts_list)
    cand[:, :2] += rng.uniform(-0.15 * r_bead, 0.15 * r_bead, size=(len(cand), 2))
    uv, _ = _project_pts(cand, Rm, tvec, fx, fy, cx, cy)
    ui = np.round(uv[:, 0]).astype(int)
    vi = np.round(uv[:, 1]).astype(int)
    valid = (ui >= 0) & (ui < 224) & (vi >= 0) & (vi < 224)
    inside = np.zeros(len(cand), dtype=bool)
    inside[valid] = clean_mask[vi[valid], ui[valid]]
    return np.ascontiguousarray(cand[inside], dtype=np.float64)


def render_bead_mask(pos, r_render, hands_R, R_loc, t_LR, occ_off_r, occ_off_l, Rm, tvec, cam_pos, Kinv, fx, fy, cx, cy):
    """Render visible bead silhouette occluded by both robot wrists/brushes."""
    bm = np.zeros((224, 224), dtype=np.uint8)
    if len(pos) > 0:
        uv, zc = _project_pts(pos, Rm, tvec, fx, fy, cx, cy)
        rf = 0.5 * (fx + fy) * r_render / np.maximum(zc, 0.1)
        ui = np.round(uv[:, 0] * 4).astype(np.int32)
        vi = np.round(uv[:, 1] * 4).astype(np.int32)
        ri = np.maximum(1, np.round(rf * 4).astype(np.int32))
        for x, y, rad in zip(ui.tolist(), vi.tolist(), ri.tolist()):
            if -16 <= x < 912 and -16 <= y < 912:
                cv2.circle(bm, (x, y), rad, 1, -1, shift=2)

    if not np.any(bm):
        return bm.astype(bool)

    z_occ = np.full((224, 224), 1e9, dtype=np.float32)
    tmp = np.zeros((224, 224), dtype=np.uint8)
    z_hs = CALIB["z_hs"]
    z_fs = CALIB["z_fs"]
    L_b = min(PHYS["L_bristle"], 0.055)
    hw = PHYS["hw"]
    ht_v = 0.008
    hw_h = CALIB["hw_h"]
    z_table = PHYS["z_table"]

    def paint(W):
        Xc = W @ Rm.T + tvec
        if np.any(Xc[:, 2] < 0.05):
            return
        zm = float(Xc[:, 2].mean())
        uv_p = np.column_stack([fx * Xc[:, 0] / Xc[:, 2] + cx, fy * Xc[:, 1] / Xc[:, 2] + cy])
        hull = cv2.convexHull(uv_p.astype(np.float32)).astype(np.int32)
        tmp.fill(0)
        cv2.fillConvexPoly(tmp, hull, 1)
        m = (tmp > 0) & (zm < z_occ)
        z_occ[m] = zm

    for si, (h, R) in enumerate(hands_R):
        off = np.zeros(3) if si == 0 else t_LR
        ol = occ_off_r if si == 0 else occ_off_l
        g_pts = np.array([
            [-0.032, -0.032, -0.08], [0.032, -0.032, -0.08], [0.032, 0.032, -0.08], [-0.032, 0.032, -0.08],
            [-0.024, -0.024, z_hs - 0.01], [0.024, -0.024, z_hs - 0.01],
            [0.024, 0.024, z_hs - 0.01], [-0.024, 0.024, z_hs - 0.01],
        ])
        paint(g_pts @ R.T + h + off)
        hd = np.array([
            [-hw_h, -ht_v * 0.5, z_hs - 0.02], [hw_h, -ht_v * 0.5, z_hs - 0.02],
            [hw_h, ht_v * 0.5, z_hs - 0.02], [-hw_h, ht_v * 0.5, z_hs - 0.02],
            [-hw, -ht_v, z_fs], [hw, -ht_v, z_fs], [hw, ht_v, z_fs], [-hw, ht_v, z_fs],
        ]) @ R_loc.T + ol
        paint(hd @ R.T + h + off)
        bp = np.array([
            [-hw, -ht_v * 0.5, z_fs], [hw, -ht_v * 0.5, z_fs],
            [hw, ht_v * 0.5, z_fs], [-hw, ht_v * 0.5, z_fs],
            [-hw, -ht_v * 0.35, z_fs + L_b], [hw, -ht_v * 0.35, z_fs + L_b],
            [hw, ht_v * 0.35, z_fs + L_b], [-hw, ht_v * 0.35, z_fs + L_b],
        ]) @ R_loc.T + ol
        paint(bp @ R.T + h + off)

    chk = (bm > 0) & (z_occ < 1e8)
    if np.any(chk):
        yc, xc = np.where(chk)
        rw = (np.column_stack([xc, yc, np.ones(len(xc))]) @ Kinv.T) @ Rm
        W_h = cam_pos + ((z_table + r_render - cam_pos[2]) / rw[:, 2])[:, None] * rw
        zb = (W_h @ Rm.T + tvec)[:, 2]
        occ = z_occ[yc, xc] < zb - 0.004
        bm[yc[occ], xc[occ]] = 0
    return bm.astype(bool)


def _mat_to_quat_wxyz(R):
    """Convert 3x3 rotation matrix to unit quaternion (w, x, y, z) for MuJoCo."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        return np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        return np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        return np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])


def _build_mujoco_xml(N, table_rgb, bead_rgb, Rm, cam_pos):
    z_t = PHYS["z_table"]
    z_hs = CALIB["z_hs"]
    z_fs = CALIB["z_fs"]
    r_vis = PHYS["r_render"] * 1.12
    # Camera axes in world frame (MuJoCo: +x right, +y up, -z forward)
    mj_x = Rm[0]
    mj_y = -Rm[1]
    xyaxes = f"{mj_x[0]:.6f} {mj_x[1]:.6f} {mj_x[2]:.6f} {mj_y[0]:.6f} {mj_y[1]:.6f} {mj_y[2]:.6f}"
    fovy_cam = 2.0 * np.rad2deg(np.arctan(112.0 / CALIB["fy"]))

    # Frame edge segments on table
    frame_geoms = []
    for i in range(4):
        p0 = SCENE_FRAME_CORNERS[i]
        p1 = SCENE_FRAME_CORNERS[(i + 1) % 4]
        frame_geoms.append(
            f'<geom type="capsule" fromto="{p0[0]:.4f} {p0[1]:.4f} {z_t+0.0005:.4f} '
            f'{p1[0]:.4f} {p1[1]:.4f} {z_t+0.0005:.4f}" size="0.0016" rgba="0.06 0.06 0.07 1" contype="0" conaffinity="0"/>'
        )
    # Yellow fiducial squares
    marker_geoms = []
    for i, (mx, my) in enumerate(SCENE_YELLOW_MARKERS):
        marker_geoms.append(
            f'<geom type="box" pos="{mx:.4f} {my:.4f} {z_t+0.0004:.4f}" size="0.011 0.011 0.0004" '
            f'rgba="0.96 0.94 0.45 1" contype="0" conaffinity="0"/>'
        )

    def arm_body_xml(name, is_right):
        bristle_col = "0.94 0.95 0.96 1" if is_right else "0.97 0.94 0.80 1"
        ferrule_stripe = (
            f'<geom type="box" pos="-0.022 0 {z_fs-0.011:.4f}" size="0.022 0.0086 0.0115" rgba="0.80 0.23 0.26 0.92" contype="0" conaffinity="0"/>'
            if is_right else ""
        )
        return f"""
        <body name="{name}" mocap="true" pos="0 0 0.5">
          <!-- Dark wrist/gripper housing -->
          <geom type="cylinder" pos="0 0 -0.055" size="0.026 0.095" rgba="0.09 0.10 0.12 1" contype="0" conaffinity="0"/>
          <geom type="box" pos="0 0 0.032" size="0.058 0.015 0.011" rgba="0.10 0.11 0.13 1" contype="0" conaffinity="0"/>
          <geom type="box" pos="-0.040 0 0.054" size="0.010 0.013 0.022" rgba="0.12 0.13 0.15 1" contype="0" conaffinity="0"/>
          <geom type="box" pos="0.040 0 0.054" size="0.010 0.013 0.022" rgba="0.12 0.13 0.15 1" contype="0" conaffinity="0"/>
          <!-- Yellow taped grip -->
          <geom type="cylinder" pos="0 0 0.110" size="0.0165 0.032" rgba="0.95 0.83 0.16 1" contype="0" conaffinity="0"/>
          <!-- Smooth tapered wooden handle mesh -->
          <geom type="mesh" mesh="brush_handle" rgba="0.94 0.90 0.82 1" contype="0" conaffinity="0"/>
          <!-- Silver metallic ferrule -->
          <geom type="box" pos="0 0 {z_fs-0.011:.4f}" size="0.048 0.0082 0.012" material="mat_ferrule" contype="0" conaffinity="0"/>
          {ferrule_stripe}
          <!-- Flat bristles -->
          <geom type="box" pos="0 0 {z_fs+0.025:.4f}" size="0.049 0.0050 0.026" rgba="{bristle_col}" contype="0" conaffinity="0"/>
        </body>"""

    # Inline convex prism vertices for smooth tapered brush handle (z_hs-0.006 -> z_fs-0.020)
    z0_h = z_hs - 0.006
    z1_h = z_fs - 0.020
    hv = [
        (-0.015, -0.0065, z0_h), (0.015, -0.0065, z0_h), (0.015, 0.0065, z0_h), (-0.015, 0.0065, z0_h),
        (-0.048, -0.0082, z1_h), (0.048, -0.0082, z1_h), (0.048, 0.0082, z1_h), (-0.048, 0.0082, z1_h),
    ]
    hv_str = " ".join(f"{vx:.4f} {vy:.4f} {vz:.4f}" for vx, vy, vz in hv)

    # Compute exact oblique novel viewpoint looking directly at table center [0.34, 0.31, 0.01]
    nov_pos = np.array([0.04, -0.18, 0.33], dtype=np.float64)
    nov_target = np.array([0.34, 0.31, 0.01], dtype=np.float64)
    fwd = nov_target - nov_pos
    fwd /= np.linalg.norm(fwd)
    up_w = np.array([0.0, 0.0, 1.0])
    nov_x = np.cross(fwd, up_w)
    nov_x /= np.linalg.norm(nov_x)
    nov_y = np.cross(nov_x, fwd)
    nov_y /= np.linalg.norm(nov_y)
    nov_xyaxes = f"{nov_x[0]:.6f} {nov_x[1]:.6f} {nov_x[2]:.6f} {nov_y[0]:.6f} {nov_y[1]:.6f} {nov_y[2]:.6f}"

    # Build N bead geoms in worldbody
    bead_lines = [
        f'<geom name="b{i}" type="sphere" pos="0 0 -1" size="{r_vis:.5f}" material="mat_bead" contype="0" conaffinity="0"/>'
        for i in range(N)
    ]

    xml = f"""
    <mujoco model="bead_sweep">
      <asset>
        <texture name="sky" type="skybox" builtin="flat" rgb1="0.86 0.89 0.91" rgb2="0.86 0.89 0.91" width="64" height="64"/>
        <mesh name="brush_handle" vertex="{hv_str}"/>
        <material name="mat_ferrule" rgba="0.72 0.78 0.84 1" specular="0.65" shininess="0.5"/>
        <material name="mat_bead" rgba="{bead_rgb[0]:.3f} {bead_rgb[1]:.3f} {bead_rgb[2]:.3f} 1" specular="0.35" shininess="0.45"/>
        <material name="mat_table" rgba="{table_rgb[0]:.3f} {table_rgb[1]:.3f} {table_rgb[2]:.3f} 1" specular="0.08" shininess="0.15"/>
      </asset>
      <visual>
        <global offwidth="320" offheight="240"/>
        <headlight ambient="0.62 0.62 0.62" diffuse="0.50 0.50 0.50" specular="0.18 0.18 0.18"/>
        <rgba haze="0.86 0.89 0.91 1"/>
        <quality shadowsize="512"/>
      </visual>
      <worldbody>
        <light pos="0.30 0.30 1.3" dir="0 0 -1" diffuse="0.55 0.55 0.55" specular="0.2 0.2 0.2" castshadow="false"/>
        <light pos="-0.20 0.50 0.9" dir="0.4 -0.2 -0.8" diffuse="0.25 0.25 0.25" castshadow="false"/>
        <!-- Recorded camera -->
        <camera name="rec" pos="{cam_pos[0]:.5f} {cam_pos[1]:.5f} {cam_pos[2]:.5f}" xyaxes="{xyaxes}" fovy="{fovy_cam:.3f}"/>
        <!-- Clearly different oblique novel viewpoint -->
        <camera name="novel" pos="{nov_pos[0]:.5f} {nov_pos[1]:.5f} {nov_pos[2]:.5f}" xyaxes="{nov_xyaxes}" fovy="52"/>
        <!-- Light room floor/backdrop -->
        <geom type="plane" pos="0.34 0.31 {z_t-0.06:.4f}" size="3 3 0.1" rgba="0.84 0.87 0.89 1" contype="0" conaffinity="0"/>
        <!-- Turquoise table surface -->
        <geom type="box" pos="0.34 0.31 {z_t-0.015:.4f}" size="0.62 0.62 0.015" material="mat_table" contype="0" conaffinity="0"/>
        <!-- Back wall behind table -->
        <geom type="box" pos="0.96 0.31 0.22" size="0.01 1.10 0.45" rgba="0.86 0.89 0.91 1" contype="0" conaffinity="0"/>
        <!-- Robot base mounting brackets -->
        <geom type="box" pos="0.01 0.56 {z_t+0.004:.4f}" size="0.036 0.075 0.004" rgba="0.16 0.18 0.20 1" contype="0" conaffinity="0"/>
        <geom type="box" pos="0.01 0.06 {z_t+0.004:.4f}" size="0.036 0.075 0.004" rgba="0.16 0.18 0.20 1" contype="0" conaffinity="0"/>
        {''.join(frame_geoms)}
        {''.join(marker_geoms)}
        {arm_body_xml('arm_right', True)}
        {arm_body_xml('arm_left', False)}
        {''.join(bead_lines)}
      </worldbody>
    </mujoco>
    """
    return xml


def _render_videos(out_dir, frames_pos, hr, Rr, hl, Rl, first_bgr, Rm, cam_pos, t_LR, R_loc, occ_off_r, occ_off_l):
    import mujoco

    first_rgb = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
    table_rgb = np.median(first_rgb[155:175, 80:140].reshape(-1, 3), axis=0)
    bead_rgb = np.array([0.93, 0.05, 0.11])

    T, N, _ = frames_pos.shape
    xml = _build_mujoco_xml(N, table_rgb, bead_rgb, Rm, cam_pos)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    # Resolve geom IDs for all beads and mocap IDs for both arms
    bead_gids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"b{i}") for i in range(N)], dtype=np.int32)
    mocap_r = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "arm_right")]
    mocap_l = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "arm_left")]

    ren_cam = mujoco.Renderer(model, height=224, width=299)
    ren_nov = mujoco.Renderer(model, height=224, width=224)

    cam_path = os.path.join(out_dir, "camera.mp4")
    nov_path = os.path.join(out_dir, "novel.mp4")
    w_cam = imageio_ffmpeg.write_frames(cam_path, (224, 224), fps=10, codec="libx264", pix_fmt_out="yuv420p", macro_block_size=1)
    w_nov = imageio_ffmpeg.write_frames(nov_path, (224, 224), fps=10, codec="libx264", pix_fmt_out="yuv420p", macro_block_size=1)
    w_cam.send(None)
    w_nov.send(None)

    for f in range(T):
        if N > 0:
            model.geom_pos[bead_gids] = frames_pos[f]
        # Place right and left brushes at their visual calibrated poses
        Rr_w = Rr[f] @ R_loc
        pr_w = hr[f] + Rr_w @ occ_off_r
        Rl_w = Rl[f] @ R_loc
        pl_w = hl[f] + t_LR + Rl_w @ occ_off_l
        data.mocap_pos[mocap_r] = pr_w
        data.mocap_quat[mocap_r] = _mat_to_quat_wxyz(Rr_w)
        data.mocap_pos[mocap_l] = pl_w
        data.mocap_quat[mocap_l] = _mat_to_quat_wxyz(Rl_w)
        mujoco.mj_forward(model, data)

        ren_cam.update_scene(data, camera="rec")
        im_c = ren_cam.render()
        im_c = cv2.resize(im_c, (224, 224), interpolation=cv2.INTER_AREA)
        w_cam.send(np.ascontiguousarray(im_c))

        ren_nov.update_scene(data, camera="novel")
        im_n = ren_nov.render()
        w_nov.send(np.ascontiguousarray(im_n))

    w_cam.close()
    w_nov.close()
    ren_cam.close()
    ren_nov.close()


def run(in_dir, out_dir, do_render=False):
    os.makedirs(out_dir, exist_ok=True)
    lib = _load_core()
    Rm, tvec, cam_pos, Kinv, fx, fy, cx, cy = _make_camera()
    t_LR = np.asarray(CALIB["t_LR"], dtype=np.float64)
    R_loc = _rodrigues(CALIB["r_loc"])
    off_r = np.asarray(CALIB["off_r"], dtype=np.float64)
    off_l = np.asarray(CALIB["off_l"], dtype=np.float64)
    occ_off_r = np.asarray(CALIB["occ_off_r"], dtype=np.float64)
    occ_off_l = np.asarray(CALIB["occ_off_l"], dtype=np.float64)

    robot = np.load(os.path.join(in_dir, "robot.npz"))
    t = robot["t"]
    T = len(t)
    hl, Rl = robot["hand_left"].astype(np.float64), robot["hand_rot_left"].astype(np.float64)
    hr, Rr = robot["hand_right"].astype(np.float64), robot["hand_rot_right"].astype(np.float64)

    mask0 = cv2.imread(os.path.join(in_dir, "mask_beads.png"), cv2.IMREAD_GRAYSCALE) > 0
    z_table = PHYS["z_table"]
    r_bead = PHYS["r_bead"]
    pos = init_beads_from_mask(mask0, r_bead, PHYS["spacing_fac"], z_table, Rm, tvec, cam_pos, Kinv, fx, fy, cx, cy)
    N = len(pos)
    vel = np.zeros_like(pos)
    pos_prev = np.zeros_like(pos)
    s_prev = np.zeros((N, 2), dtype=np.float64)
    lxp_prev = np.zeros((N, 2), dtype=np.float64)

    z_fs = CALIB["z_fs"]
    L_b = PHYS["L_bristle"]
    substeps = PHYS["substeps"]
    br_data = np.zeros((substeps, 2, 26), dtype=np.float64)

    masks = np.zeros((T, 224, 224), dtype=bool)
    frames_pos = np.zeros((T, N, 3), dtype=np.float32) if do_render else None

    masks[0] = render_bead_mask(
        pos, PHYS["r_render"], [(hr[0], Rr[0]), (hl[0], Rl[0])],
        R_loc, t_LR, occ_off_r, occ_off_l, Rm, tvec, cam_pos, Kinv, fx, fy, cx, cy,
    )
    if do_render:
        frames_pos[0] = pos.astype(np.float32)

    p_ptr = pos.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    v_ptr = vel.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    pp_ptr = pos_prev.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    sp_ptr = s_prev.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    lx_ptr = lxp_prev.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    br_ptr = br_data.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    for f in range(T - 1):
        dt_frame = float(t[f + 1] - t[f])
        if dt_frame <= 0.0:
            dt_frame = 0.1
        dt = dt_frame / substeps
        h0_r, R0_r = hr[f], Rr[f]
        h1_r, R1_r = hr[f + 1], Rr[f + 1]
        h0_l, R0_l = hl[f], Rl[f]
        h1_l, R1_l = hl[f + 1], Rl[f + 1]

        max_reach = L_b + r_bead + 0.04
        r_near = (
            float(h0_r[2] + R0_r[2, 2] * z_fs) - max_reach < z_table + 0.025
            or float(h1_r[2] + R1_r[2, 2] * z_fs) - max_reach < z_table + 0.025
        )
        l_near = (
            float(h0_l[2] + t_LR[2] + R0_l[2, 2] * z_fs) - max_reach < z_table + 0.025
            or float(h1_l[2] + t_LR[2] + R1_l[2, 2] * z_fs) - max_reach < z_table + 0.025
        )
        any_vel = bool(N > 0 and np.max(np.abs(vel)) > 5e-4)

        if (r_near or l_near or any_vel) and N > 0:
            rv_r = cv2.Rodrigues(R0_r.T @ R1_r)[0]
            rv_l = cv2.Rodrigues(R0_l.T @ R1_l)[0]
            br_data.fill(0.0)
            for sub in range(substeps):
                a1 = (sub + 1) / substeps
                a0 = sub / substeps
                for b, (ha, Ra, hb, Rb, rv_d, is_near, ol) in enumerate([
                    (h0_r, R0_r, h1_r, R1_r, rv_r, r_near, off_r),
                    (h0_l + t_LR, R0_l, h1_l + t_LR, R1_l, rv_l, l_near, off_l),
                ]):
                    if not is_near:
                        continue
                    R_cur = (Ra @ _fast_rod(rv_d * a1)) @ R_loc
                    h_cur = (1.0 - a1) * ha + a1 * hb
                    R_prv = (Ra @ _fast_rod(rv_d * a0)) @ R_loc
                    h_prv = (1.0 - a0) * ha + a0 * hb
                    pf = h_cur + R_cur @ (ol + np.array([0.0, 0.0, z_fs]))
                    pp = h_prv + R_prv @ (ol + np.array([0.0, 0.0, z_fs]))
                    vf = (pf - pp) / dt
                    bx, by, bz = R_cur[:, 0], R_cur[:, 1], R_cur[:, 2]
                    byp = R_prv[:, 1]
                    bxh = bx[:2]
                    bxh = bxh / max(np.linalg.norm(bxh), 1e-8)
                    byh = np.array([-bxh[1], bxh[0]])
                    if np.dot(byh, by[:2]) < 0.0:
                        byh = -byh
                    cos_t = max(0.55, abs(float(by[0] * byh[0] + by[1] * byh[1])))
                    bd = br_data[sub, b]
                    bd[0:3] = pf
                    bd[3:6] = pp
                    bd[6:9] = bx
                    bd[9:12] = by
                    bd[12:15] = bz
                    bd[15:18] = byp
                    bd[18:20] = byh
                    bd[20:22] = bxh
                    bd[22:24] = vf[:2]
                    bd[24] = cos_t
                    bd[25] = 1.0

            lib.step_beads(
                N, p_ptr, v_ptr, pp_ptr, sp_ptr, lx_ptr,
                2, br_ptr, substeps, dt_frame,
                r_bead, z_table, PHYS["hw"], PHYS["ht"], L_b,
                PHYS["mu_bb"], PHYS["mu_tbl"], PHYS["mu_br"], PHYS["bb_relax"],
                PHYS["bb_iters"], PHYS["vel_damp"], 0, 0.015, 0.0,
            )

        masks[f + 1] = render_bead_mask(
            pos, PHYS["r_render"], [(h1_r, R1_r), (h1_l, R1_l)],
            R_loc, t_LR, occ_off_r, occ_off_l, Rm, tvec, cam_pos, Kinv, fx, fy, cx, cy,
        )
        if do_render:
            frames_pos[f + 1] = pos.astype(np.float32)

    np.savez_compressed(os.path.join(out_dir, "masks.npz"), beads=masks)

    if do_render:
        first_bgr = cv2.imread(os.path.join(in_dir, "first.png"))
        _render_videos(out_dir, frames_pos, hr, Rr, hl, Rl, first_bgr, Rm, cam_pos, t_LR, R_loc, occ_off_r, occ_off_l)


def main():
    args = [a for a in sys.argv[1:] if a != "--render"]
    do_render = "--render" in sys.argv[1:]
    if len(args) != 2:
        print("Usage: python sim.py IN OUT [--render]", file=sys.stderr)
        sys.exit(2)
    run(args[0], args[1], do_render=do_render)


if __name__ == "__main__":
    main()
