#!/usr/bin/env python3
"""Physics simulator for the SO-100 robot arm manipulating a knotted rope with a sliding black bead.

Usage:
    python sim.py IN OUT [--render]

Physics compliance:
- robot.npz moves only the robot's joints (5 arm joints + 1 gripper jaw joint) via position actuators.
- The rope and sliding black hex bead are free physics bodies moved solely by gravity, internal
  bending/torsion elasticity & yarn-on-yarn frictionloss, and MuJoCo contact/friction forces.
- No grasp detection, weld/attachment constraints, path corrections, or replay of recorded videos.
"""

import argparse
import os
import sys
import tempfile

# Restrict threading for deterministic single-thread execution and clean software GL
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LP_NUM_THREADS", "1")

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path


# ==============================================================================
# Calibrated Scene, Camera, and SO-100 Kinematic Constants (arm base frame, meters)
# Fitted jointly from the static letter paper edges and robot gripper observations.
# ==============================================================================
CAM_F = 510.47704275275055
CAM_CX = 320.0
CAM_CY = 240.0
CAM_RVEC = np.array([1.8251897827741197, -1.0087764860261184, 0.6911294630938905], dtype=np.float64)
CAM_TVEC = np.array([-0.21011027260537832, -0.06662397303806744, 0.4275475167768214], dtype=np.float64)
CAM_R, _ = cv2.Rodrigues(CAM_RVEC)
CAM_POS = -CAM_R.T @ CAM_TVEC
R_CAM_MJ = CAM_R.T @ np.diag([1.0, -1.0, -1.0])
CAM_XYAXES = np.concatenate([R_CAM_MJ[:, 0], R_CAM_MJ[:, 1]])
CAM_FOVY = float(2.0 * np.rad2deg(np.arctan2(240.0, CAM_F)))

# Calibrated small servo zero-offsets (rad) for joints [0..3] and wrist_roll offset o4 (rad)
DQ = np.array([3.2997175116348152e-06, -0.0483745641342557, -0.015425268005924272, -0.03975717017805005], dtype=np.float64)
O4 = 0.03188398282198843
# Moving jaw pivot in wrist_roll frame (origin at wrist_flex, -Y toward fingertips, Z centered at 0)
PIV_XY = np.array([0.020966347626061543, -0.09072593358847349], dtype=np.float64)

# Calibrated letter paper sheet pose on z = 0 plane (center x, y, yaw rad, width m, height m)
PAPER_CX = 0.009282150792849239
PAPER_CY = -0.2640597796337735
PAPER_YAW = -1.5574649366604572
PAPER_W = 0.1939680456029198
PAPER_H = 0.2649074191908513

# Physical parameters (fitted via system identification on dev/1, dev/2, dev/3)
DEFAULT_PARAMS = {
    "dt": 0.001,
    "dt_cam": 0.032,        # Calibrated camera-to-encoder capture latency (s)
    "L": 0.168,             # Physical rope length between outer knot tips (m)
    "n_links": 16,          # Articulated rigid-capsule chain links
    "r_rope": 0.0032,       # Braided cotton cord radius (m)
    "r_knot": 0.0085,       # Overhand knot bulge radius (m)
    "d_inner": 0.032,       # Distance from rope ends to inner stopper knots K1, K2 (m)
    "r_bead": 0.0102,       # Black hex nut outer radius (m)
    "t_bead": 0.0085,       # Black hex nut axial thickness (m)
    "r_hole": 0.0052,       # Inner bore radius (> r_rope, < r_knot)
    "m_rope": 0.010,        # Total rope mass (kg)
    "m_bead": 0.018,        # Hex nut mass (kg)
    "k_bend": 0.00008,      # Elastic bending stiffness per joint (N*m/rad)
    "d_bend": 0.00035,      # Viscous bending damping per joint (N*m*s/rad)
    "fl_bend": 0.00060,     # Yarn-on-yarn dry internal bending frictionloss (N*m)
    "k_twist": 0.00010,     # Torsional stiffness per joint (N*m/rad)
    "d_twist": 0.00025,     # Torsional damping per joint (N*m*s/rad)
    "fl_twist": 0.00040,    # Internal torsional frictionloss (N*m)
    "armature": 1.0e-6,     # Tiny numerical inertia regularizer on rope links
    "arm_grip": 0.004,      # Reflected geared-servo rotor inertia on gripper joint
    "arm_joint": 0.020,     # Reflected geared-servo rotor inertia on arm joints
    "mu_table_rope": 0.75,  # Cotton cord sliding friction on paper/countertop
    "mu_table_bead": 0.35,  # Hex nut sliding friction on paper/countertop
    "mu_grip_rope": 3.5,    # High-friction rubberized gripper pad vs cotton rope/knots
    "mu_tors_grip": 0.08,   # Torsional friction coefficient (m) for pinched knots
    "mu_roll_grip": 0.06,   # Rolling resistance (m) for soft compressed knots
    "mu_bead_rope": 0.015,  # Smooth bore sliding friction of bead along cord
    "solref_t": 0.018,      # Compressible cotton rope/knot contact time constant (s)
    "solref_d": 1.2,        # Rope contact damping ratio
    "solimp_d0": 0.65,      # Soft initial contact impedance for fluffy cotton knots
    "solimp_w": 0.0080,     # Cotton knot compression width (m)
    "jaw_solref_t": 0.014,  # Compliant jaw-pad contact time constant (s)
    "jaw_solref_d": 1.0,    # Jaw-pad contact damping ratio
    "jaw_solimp_d0": 0.72,  # Soft initial jaw-knot contact impedance
    "jaw_solimp_w": 0.0050, # Jaw-knot compression width (m)
    "y_tip": -0.167,        # Fingertip Y coordinate in wrist_roll frame (m)
    "hx_tip": 0.0018,       # Realistic slim SO-100 fingertip half-thickness (m)
    "hx_mid": 0.0045,       # Mid-finger half-thickness (m)
    "tip_half_z": 0.0105,   # Finger half-width in Z at gripping tip (m)
    "recess_deg": 3.5,      # Per-jaw inner pad convergence angle when closed (deg)
    "a_g": 0.50,            # Gripper encoder-to-jaw angle gain
    "g_closed": 5.5,        # Zero-gap gripper encoder offset (deg)
    "kp_grip": 30.0,        # Gripper position actuator stiffness
    "kv_grip": 0.7,         # Gripper position actuator damping
    "f_grip": 2.5,          # Gripper servo torque limit (N*m)
    "cone": "elliptic",
    "noslip": 6,
    "impratio": 4,
}


def init_gl_renderer(model, height=480, width=640):
    """Create a MuJoCo Renderer, auto-falling back across available headless GL backends."""
    candidates = []
    if "MUJOCO_GL" in os.environ:
        candidates.append(os.environ["MUJOCO_GL"])
    for b in ("egl", "osmesa", "glfw"):
        if b not in candidates:
            candidates.append(b)
    last_err = None
    for backend in candidates:
        os.environ["MUJOCO_GL"] = backend
        try:
            r = mujoco.Renderer(model, height, width)
            return r
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to initialize MuJoCo Renderer with backends {candidates}: {last_err}")


# ==============================================================================
# Procedural Scene Textures (zero video/image replay)
# ==============================================================================
def make_granite_texture(size=512, seed=42):
    rng = np.random.default_rng(seed)
    base = np.zeros((size, size), dtype=np.float32)
    for scale, weight in [(4, 0.30), (10, 0.25), (24, 0.25), (64, 0.20)]:
        small = rng.normal(0.0, 1.0, (scale, scale)).astype(np.float32)
        base += weight * cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC)
    base = (base - base.mean()) / (base.std() + 1e-6)
    fine = cv2.GaussianBlur(rng.normal(0.0, 1.0, (size, size)).astype(np.float32), (3, 3), 0.7)
    fine = (fine - fine.mean()) / (fine.std() + 1e-6)
    v = 0.38 * base + 0.62 * fine
    r = np.clip(114 + 34 * v + 13 * rng.normal(0, 1, (size, size)), 26, 222)
    g = np.clip(110 + 32 * v + 11 * rng.normal(0, 1, (size, size)), 24, 218)
    b = np.clip(104 + 30 * v + 11 * rng.normal(0, 1, (size, size)), 22, 210)
    dark = (base + 0.7 * fine) < -1.35
    r[dark] *= 0.42; g[dark] *= 0.42; b[dark] *= 0.43
    light = (base + 0.6 * fine) > 1.40
    r[light] = np.clip(r[light] * 1.20 + 18, 0, 236)
    g[light] = np.clip(g[light] * 1.19 + 16, 0, 234)
    b[light] = np.clip(b[light] * 1.16 + 15, 0, 228)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def make_paper_texture(w_px=512, h_px=640):
    img = np.full((h_px, w_px, 3), [180, 181, 186], dtype=np.uint8)
    rng = np.random.default_rng(7)
    img = np.clip(img.astype(np.float32) + rng.normal(0, 2.0, (h_px, w_px, 1)), 0, 255).astype(np.uint8)
    for y in np.linspace(int(0.08 * h_px), int(0.96 * h_px), 29).astype(int):
        cv2.line(img, (0, y), (w_px - 1, y), (138, 150, 170), 2)
    cv2.line(img, (int(0.86 * w_px), 0), (int(0.86 * w_px), h_px - 1), (186, 150, 156), 2)
    hx = int(0.935 * w_px); hr = int(0.020 * w_px)
    for fy in (0.10, 0.50, 0.90):
        hy = int(fy * h_px)
        cv2.circle(img, (hx, hy), hr, (68, 70, 72), -1)
        cv2.circle(img, (hx, hy), hr, (125, 125, 130), 1)
    tape_rgb = (38, 68, 168)
    cv2.rectangle(img, (0, 0), (int(0.07 * w_px), int(0.025 * h_px)), tape_rgb, -1)
    cv2.rectangle(img, (int(0.92 * w_px), int(0.945 * h_px)), (w_px - 1, h_px - 1), tape_rgb, -1)
    return img


def make_wall_texture(size=256, seed=13):
    rng = np.random.default_rng(seed)
    n = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (5, 5), 1.2)
    r = np.clip(226 + 6 * n, 190, 248)
    g = np.clip(226 + 6 * n, 190, 248)
    b = np.clip(232 + 6 * n, 195, 252)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def save_procedural_textures(tex_dir):
    cv2.imwrite(os.path.join(tex_dir, "granite.png"), cv2.cvtColor(make_granite_texture(), cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(tex_dir, "paper.png"), cv2.cvtColor(make_paper_texture(), cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(tex_dir, "wall.png"), cv2.cvtColor(make_wall_texture(), cv2.COLOR_RGB2BGR))


# ==============================================================================
# Initial Rope + Sliding Bead State Estimator (fitted strictly to frame 0)
# ==============================================================================
def proj_pt_rad(pts3d, radii):
    Xc = pts3d @ CAM_R.T + CAM_TVEC
    z = np.maximum(0.05, Xc[:, 2])
    return CAM_F * Xc[:, 0] / z + CAM_CX, CAM_F * Xc[:, 1] / z + CAM_CY, CAM_F * radii / z


def fit_initial_rope(img_bgr, mask_bool, params):
    L = params["L"]
    r_rope = params["r_rope"]
    r_knot = params["r_knot"]
    d_inner = params["d_inner"]
    r_bead = params["r_bead"]
    t_bead = params["t_bead"]
    n_links = params["n_links"]
    knot_s = [0.006, d_inner, L - d_inner, L - 0.006]

    # Clean tiny disconnected noise components while keeping split pieces if occluded
    nl, lbl, st, _ = cv2.connectedComponentsWithStats(mask_bool.astype(np.uint8))
    if nl > 2:
        max_a = st[1:, cv2.CC_STAT_AREA].max()
        clean_m = np.zeros_like(mask_bool)
        for i in range(1, nl):
            if st[i, cv2.CC_STAT_AREA] >= 0.15 * max_a:
                clean_m |= (lbl == i)
        mask_bool = clean_m

    dt_out = cv2.distanceTransform((~mask_bool).astype(np.uint8), cv2.DIST_L2, 5)
    tys, txs = np.where(mask_bool)
    if len(tys) == 0:
        # Fallback if empty mask
        xs = np.linspace(0.0, L, n_links + 1)
        return np.column_stack([xs - 0.5 * L, np.full_like(xs, -0.26)]), 0.5 * L

    step = max(1, len(tys) // 250)
    targ_uv = np.stack([txs[::step], tys[::step]], axis=1).astype(np.float64)

    # Detect dark black hex bead inside frame 0 mask
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    vals = gray[mask_bool]
    thr = min(80, np.percentile(vals, 20) * 0.6 + 25)
    bm = mask_bool & (gray < thr)
    bm = cv2.morphologyEx(bm.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    nl_b, lbl_b, st_b, cen_b = cv2.connectedComponentsWithStats(bm.astype(np.uint8))
    if nl_b > 1 and st_b[1:, cv2.CC_STAT_AREA].max() >= 25:
        bead_uv_obs = cen_b[1 + np.argmax(st_b[1:, cv2.CC_STAT_AREA])]
    else:
        bead_uv_obs = None

    # Unproject mask pixels to z = r_rope
    rays_cam = np.stack([(txs - CAM_CX) / CAM_F, (tys - CAM_CY) / CAM_F, np.ones(len(txs))], axis=1)
    rays_w = rays_cam @ CAM_R
    t_hit = (r_rope - CAM_POS[2]) / rays_w[:, 2]
    xy_m = (CAM_POS[None, :] + t_hit[:, None] * rays_w)[:, :2]

    # Candidate init 1: straight PCA centerline
    ctr_pca = xy_m.mean(axis=0)
    _, _, vt = np.linalg.svd(xy_m - ctr_pca)
    th_pca = float(np.arctan2(vt[0, 1], vt[0, 0]))
    if bead_uv_obs is not None:
        rb = np.array([(bead_uv_obs[0] - CAM_CX) / CAM_F, (bead_uv_obs[1] - CAM_CY) / CAM_F, 1.0]) @ CAM_R
        b3 = CAM_POS + ((r_bead - CAM_POS[2]) / rb[2]) * rb
        sb_pca = float(np.clip(0.5 * L + np.dot(b3[:2] - ctr_pca, vt[0]), d_inner + 0.011, L - d_inner - 0.011))
    else:
        b3 = None
        sb_pca = 0.5 * L
    init_list = [np.array([ctr_pca[0], ctr_pca[1], th_pca, 0, 0, 0, 0, 0, 0, sb_pca], dtype=np.float64)]

    # Candidate init 2: geodesic medial-axis centerline on metric BEV grid (handles sharp U/S/L curves!)
    try:
        x_min, y_min = xy_m.min(0) - 0.015
        x_max, y_max = xy_m.max(0) + 0.015
        res_g = 0.0025
        gw = int(np.ceil((x_max - x_min) / res_g)) + 2
        gh = int(np.ceil((y_max - y_min) / res_g)) + 2
        if gw * gh < 90000:
            grid = np.zeros((gh, gw), dtype=np.uint8)
            gx = np.clip(np.round((xy_m[:, 0] - x_min) / res_g).astype(int), 0, gw - 1)
            gy = np.clip(np.round((xy_m[:, 1] - y_min) / res_g).astype(int), 0, gh - 1)
            grid[gy, gx] = 255
            grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            nl_g, lbl_g, st_g, _ = cv2.connectedComponentsWithStats(grid)
            gmask = lbl_g == (1 + np.argmax(st_g[1:, cv2.CC_STAT_AREA]))
            gdt = cv2.distanceTransform(gmask.astype(np.uint8), cv2.DIST_L2, 5)
            gys, gxs = np.where(gmask)
            Ng = len(gys)
            if 10 < Ng < 15000:
                idx_map = np.full(gmask.shape, -1, dtype=np.int32)
                idx_map[gys, gxs] = np.arange(Ng)
                rows, cols, we, wm = [], [], [], []
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dy == 0 and dx == 0:
                            continue
                        ny, nx = gys + dy, gxs + dx
                        ok = (ny >= 0) & (ny < gh) & (nx >= 0) & (nx < gw)
                        ni = np.full(Ng, -1, dtype=np.int32)
                        ni[ok] = idx_map[ny[ok], nx[ok]]
                        v = ni >= 0
                        u_i = np.arange(Ng)[v]; v_i = ni[v]
                        sd = np.hypot(dx, dy)
                        r_avg = 0.5 * (gdt[gys[u_i], gxs[u_i]] + gdt[gys[v_i], gxs[v_i]])
                        rows.append(u_i); cols.append(v_i); we.append(np.full(len(u_i), sd))
                        wm.append(sd * (1.0 + 3.5 * np.exp(-r_avg / 1.5)))
                Ge = csr_matrix((np.concatenate(we), (np.concatenate(rows), np.concatenate(cols))), shape=(Ng, Ng))
                endA = int(np.argmax(shortest_path(Ge, directed=False, indices=0)))
                endB = int(np.argmax(shortest_path(Ge, directed=False, indices=endA)))
                Gm = csr_matrix((np.concatenate(wm), (np.concatenate(rows), np.concatenate(cols))), shape=(Ng, Ng))
                _, pred = shortest_path(Gm, directed=False, indices=endA, return_predecessors=True)
                path = []
                cur = endB
                while cur != -9999 and cur != endA:
                    path.append(cur); cur = pred[cur]
                path.append(endA); path = path[::-1]
                px = x_min + gxs[path] * res_g
                py = y_min + gys[path] * res_g
                ds = np.hypot(np.diff(px), np.diff(py))
                s_p = np.concatenate([[0.0], np.cumsum(ds)])
                if s_p[-1] > 0.04:
                    s_7 = np.linspace(0.0, s_p[-1], 8)
                    p7x = np.interp(s_7, s_p, px); p7y = np.interp(s_7, s_p, py)
                    angs0 = np.unwrap(np.arctan2(np.diff(p7y), np.diff(p7x)))
                    bends0 = np.clip(np.diff(angs0), -1.8, 1.8)
                    if b3 is not None:
                        frac_b = s_p[np.argmin(np.hypot(px - b3[0], py - b3[1]))] / s_p[-1]
                        sb_g = float(np.clip(frac_b * L, d_inner + 0.011, L - d_inner - 0.011))
                    else:
                        sb_g = 0.5 * L
                    init_list.append(np.concatenate([[p7x.mean(), p7y.mean(), float(angs0.mean())], bends0, [sb_g]]))
    except Exception:
        pass

    n_seg = 7

    def build_chain(p_vec, n_pts=36):
        x0, y0, th_base = p_vec[0], p_vec[1], p_vec[2]
        bends = np.clip(p_vec[3:9], -2.2, 2.2)
        angs = np.concatenate([[0.0], np.cumsum(bends)])
        angs = angs - angs.mean() + th_base
        seg_L = L / n_seg
        vx = np.concatenate([[0.0], np.cumsum(np.cos(angs) * seg_L)])
        vy = np.concatenate([[0.0], np.cumsum(np.sin(angs) * seg_L)])
        vx = vx - vx.mean() + x0
        vy = vy - vy.mean() + y0
        s_nodes = np.linspace(0.0, L, n_seg + 1)
        s_arc = np.linspace(0.0, L, n_pts)
        return np.column_stack([np.interp(s_arc, s_nodes, vx), np.interp(s_arc, s_nodes, vy)]), s_arc

    def render_2d(pts_xy, s_arc, sb):
        N = len(pts_xy)
        rad = np.full(N, r_rope)
        for ks in knot_s:
            d = np.abs(s_arc - ks)
            m = d < r_knot * 1.1
            rad = np.maximum(rad, np.where(m, r_knot * np.sqrt(np.maximum(0.0, 1.0 - (d / (r_knot * 1.15)) ** 2)), r_rope))
        z = np.maximum(rad, r_rope + (r_bead - r_rope) * np.exp(-(np.abs(s_arc - sb) / 0.020) ** 2))
        pts3d = np.column_stack([pts_xy, z])
        u, v, r_px = proj_pt_rad(pts3d, rad)
        m_img = np.zeros((480, 640), dtype=np.uint8)
        for i in range(N):
            ri = max(1, int(round(r_px[i])))
            ui, vi = int(round(u[i])), int(round(v[i]))
            if -20 <= ui < 660 and -20 <= vi < 500:
                cv2.circle(m_img, (ui, vi), ri, 255, -1)
        ib = int(np.argmin(np.abs(s_arc - sb)))
        i0 = max(0, ib - 2); i1 = min(N - 1, ib + 2)
        tang = pts3d[i1] - pts3d[i0]
        tn = np.linalg.norm(tang)
        tang = tang / tn if tn > 1e-9 else np.array([1.0, 0.0, 0.0])
        up = np.array([0.0, 0.0, 1.0]) if abs(tang[2]) <= 0.9 else np.array([1.0, 0.0, 0.0])
        e1 = np.cross(tang, up); e1 /= np.linalg.norm(e1)
        e2 = np.cross(tang, e1)
        b_ctr = np.array([pts_xy[ib, 0], pts_xy[ib, 1], r_bead])
        ang = np.linspace(0, 2 * np.pi, 7)[:-1]
        ring = (np.cos(ang)[:, None] * e1[None, :] + np.sin(ang)[:, None] * e2[None, :]) * r_bead
        b_pts = np.vstack([b_ctr + ring - 0.5 * t_bead * tang, b_ctr + ring + 0.5 * t_bead * tang])
        bu, bv, _ = proj_pt_rad(b_pts, np.ones(len(b_pts)) * 0.001)
        hull = cv2.convexHull(np.stack([bu, bv], axis=1).astype(np.float32)).astype(np.int32)
        cv2.fillConvexPoly(m_img, hull, 255)
        return m_img > 0, (float(bu.mean()), float(bv.mean())), np.stack([u, v], axis=1)

    scales = np.array([0.02, 0.02, 0.20, 0.40, 0.40, 0.40, 0.40, 0.40, 0.40, 0.02])

    def eval_x(x):
        sb = np.clip(x[9], d_inner + 0.011, L - d_inner - 0.011)
        pts_xy, s_arc = build_chain(x[:9], n_pts=36)
        pred_m, b_uv, p_uv = render_2d(pts_xy, s_arc, sb)
        inter = np.logical_and(pred_m, mask_bool).sum()
        union = np.logical_or(pred_m, mask_bool).sum()
        iou_loss = 1.0 - inter / max(1, union)
        d_fp = dt_out[pred_m].mean() if pred_m.any() else 50.0
        d_fn = np.sqrt(np.min(np.sum((targ_uv[:, None, :] - p_uv[None, :, :]) ** 2, axis=2), axis=1)).mean()
        b_loss = 0.25 * np.linalg.norm(np.array(b_uv) - bead_uv_obs) if bead_uv_obs is not None else 0.0
        reg = 0.08 * np.sum(x[3:9] ** 2)
        return 14.0 * iou_loss + 0.40 * d_fp + 0.20 * d_fn + b_loss + reg

    best_loss = 1e9
    best_x = init_list[0]
    for x_init in init_list:
        simplex = np.zeros((11, 10))
        for i in range(10):
            simplex[i + 1, i] = 0.75
        res = minimize(
            lambda z: eval_x(x_init + z * scales),
            np.zeros(10),
            method="Nelder-Mead",
            options={"initial_simplex": simplex, "maxfev": 750, "xatol": 1e-3, "fatol": 1e-3},
        )
        if res.fun < best_loss:
            best_loss = res.fun
            best_x = x_init + res.x * scales

    sb = float(np.clip(best_x[9], d_inner + 0.011, L - d_inner - 0.011))
    pts_dense, _ = build_chain(best_x[:9], n_pts=200)
    ds = np.hypot(np.diff(pts_dense[:, 0]), np.diff(pts_dense[:, 1]))
    s_true = np.concatenate([[0.0], np.cumsum(ds)])
    s_nodes = np.linspace(0.0, s_true[-1], n_links + 1)
    nodes_xy = np.column_stack([
        np.interp(s_nodes, s_true, pts_dense[:, 0]),
        np.interp(s_nodes, s_true, pts_dense[:, 1]),
    ])
    return nodes_xy, sb


# ==============================================================================
# MuJoCo Scene Builder (Robot + Knotted Rope + Physically Threaded Hex Bead)
# ==============================================================================
def build_mjcf(params, tex_dir=None):
    L = params["L"]
    n_links = params["n_links"]
    seg_L = L / n_links
    r_rope = params["r_rope"]
    r_knot = params["r_knot"]
    d_inner = params["d_inner"]
    knot_s = [0.006, d_inner, L - d_inner, L - 0.006]
    r_bead_out = params["r_bead"]
    t_bead = params["t_bead"]
    r_hole = params["r_hole"]

    m_link = params["m_rope"] / n_links
    m_bead = params["m_bead"]
    k_bend, d_bend, fl_bend = params["k_bend"], params["d_bend"], params["fl_bend"]
    k_twist, d_twist, fl_twist = params["k_twist"], params["d_twist"], params["fl_twist"]
    arm = params["armature"]
    mu_tr, mu_tb, mu_gr = params["mu_table_rope"], params["mu_table_bead"], params["mu_grip_rope"]
    mu_tg, mu_rg, mu_br = params["mu_tors_grip"], params["mu_roll_grip"], params["mu_bead_rope"]
    solref_rope = f"{params['solref_t']:.4f} {params['solref_d']:.2f}"
    solimp_rope = f"{params.get('solimp_d0', 0.85):.2f} 0.96 {params['solimp_w']:.4f}"
    self_col = bool(params.get("self_collide", False))
    rope_aff = 15 if self_col else 11

    def rope_body_xml(i):
        knot_geom = ""
        for ki, ks in enumerate(knot_s):
            if i * seg_L <= ks <= (i + 1) * seg_L + 1e-9:
                kx = ks - i * seg_L
                knot_geom += (
                    f'<geom name="knot_{ki}" type="capsule" '
                    f'fromto="{kx - 0.0024:.5f} 0 0 {kx + 0.0024:.5f} 0 0" '
                    f'size="{r_knot:.5f}" mass="{m_link * 1.8:.6f}" '
                    f'contype="4" conaffinity="{rope_aff}" condim="6" '
                    f'friction="{mu_tr:.3f} 0.02 0.008" '
                    f'solref="{solref_rope}" solimp="{solimp_rope}" '
                    f'rgba="0.86 0.82 0.56 1"/>\n'
                )
        child = rope_body_xml(i + 1) if i + 1 < n_links else ""
        if i == 0:
            joint_xml = '<freejoint name="rope_root"/>'
            pos_str = "0 0 0.01"
        else:
            joint_xml = (
                f'<joint name="rj_{i}_x" type="hinge" axis="1 0 0" armature="{arm:.1e}" stiffness="{k_twist:.6f}" damping="{d_twist:.6f}" frictionloss="{fl_twist:.6f}"/>\n'
                f'<joint name="rj_{i}_y" type="hinge" axis="0 1 0" armature="{arm:.1e}" stiffness="{k_bend:.6f}" damping="{d_bend:.6f}" frictionloss="{fl_bend:.6f}"/>\n'
                f'<joint name="rj_{i}_z" type="hinge" axis="0 0 1" armature="{arm:.1e}" stiffness="{k_bend:.6f}" damping="{d_bend:.6f}" frictionloss="{fl_bend:.6f}"/>'
            )
            pos_str = f"{seg_L:.5f} 0 0"
        return f"""
        <body name="rope_{i}" pos="{pos_str}">
          {joint_xml}
          <geom name="rope_g_{i}" type="capsule" fromto="0 0 0 {seg_L:.5f} 0 0"
                size="{r_rope:.5f}" mass="{m_link:.6f}"
                contype="4" conaffinity="{rope_aff}" condim="6"
                friction="{mu_tr:.3f} 0.02 0.006"
                solref="{solref_rope}" solimp="{solimp_rope}"
                rgba="0.88 0.84 0.58 1"/>
          {knot_geom}
          {child}
        </body>"""

    # Physically threaded hollow hex nut:
    # - 6 inner rounded capsules (conaffinity=4 -> rope & knots) for smooth sliding without jamming
    # - 6 outer flat hex walls (conaffinity=3 -> table & gripper) for realistic hex shape & rolling
    r_cap = 0.0028
    apothem = r_hole + r_cap
    R_v = apothem / np.cos(np.deg2rad(30.0))
    bead_geoms = ""
    verts = [(R_v * np.cos(k * np.pi / 3.0), R_v * np.sin(k * np.pi / 3.0)) for k in range(6)]
    for side in range(6):
        y0, z0 = verts[side]
        y1, z1 = verts[(side + 1) % 6]
        bead_geoms += (
            f'<geom name="bead_ring_{side}" type="capsule" '
            f'fromto="0 {y0:.5f} {z0:.5f} 0 {y1:.5f} {z1:.5f}" '
            f'size="{r_cap:.5f}" mass="{m_bead * 0.5 / 6.0:.6f}" '
            f'contype="8" conaffinity="4" condim="3" '
            f'friction="{mu_br:.3f} 0.001 0.0001" '
            f'solref="0.003 1" solimp="0.95 0.99 0.0005" rgba="0.11 0.11 0.12 1"/>\n'
        )
    r_outer_flat = r_bead_out * 0.92
    w_rad = 0.0038
    r_mid = r_outer_flat - 0.5 * w_rad
    side_half = r_outer_flat * np.tan(np.deg2rad(30.0)) * 1.03
    for side in range(6):
        ang = side * np.pi / 3.0
        cy = r_mid * np.cos(ang)
        cz = r_mid * np.sin(ang)
        c2, s2 = np.cos(ang / 2), np.sin(ang / 2)
        bead_geoms += (
            f'<geom name="bead_w_{side}" type="box" '
            f'pos="0 {cy:.5f} {cz:.5f}" quat="{c2:.5f} {s2:.5f} 0 0" '
            f'size="{0.5 * t_bead:.5f} {0.5 * w_rad:.5f} {side_half:.5f}" '
            f'mass="{m_bead * 0.5 / 6.0:.6f}" '
            f'contype="8" conaffinity="3" condim="4" '
            f'friction="{mu_tb:.3f} 0.005 0.001" '
            f'solref="0.008 1.5" solimp="0.92 0.97 0.001" rgba="0.12 0.12 0.13 1"/>\n'
        )

    # Centered SO-100 jaws with realistic inner convergence recess
    y_tip = params["y_tip"]
    x_tip = -0.0097
    y_base = -0.100
    x_base = -0.0060
    L_j = np.hypot(x_tip - x_base, y_tip - y_base)
    th_center = np.arctan2(x_tip - x_base, -(y_tip - y_base))
    recess = np.deg2rad(params["recess_deg"])

    def make_jaw(is_moving):
        xml_parts = ""
        sgn = +1.0 if is_moving else -1.0
        ox = PIV_XY[0] if is_moving else 0.0
        oy = PIV_XY[1] if is_moving else 0.0
        pfx = "mov" if is_moving else "fix"
        th = th_center - recess if is_moving else th_center + recess
        tx, ty = np.sin(th), -np.cos(th)
        nx, ny = np.cos(th), np.sin(th)
        qw, qz = np.cos(th / 2), np.sin(th / 2)
        hx_tip = params.get("hx_tip", 0.0032)
        hx_mid = params.get("hx_mid", 0.0045)
        jaw_sr = f"{params.get('jaw_solref_t', 0.006):.4f} {params.get('jaw_solref_d', 1.0):.2f}"
        jaw_si = f"{params.get('jaw_solimp_d0', 0.90):.2f} 0.97 {params.get('jaw_solimp_w', 0.001):.4f}"
        for name, d0, d1, hx, hz in [
            ("tip", 0.000, 0.032, hx_tip, params["tip_half_z"]),
            ("mid", 0.030, L_j,   hx_mid, 0.0100),
        ]:
            dm = 0.5 * (d0 + d1)
            hy = 0.5 * (d1 - d0)
            ix = x_tip - dm * tx
            iy = y_tip - dm * ty
            px = ix - ox + sgn * hx * nx
            py = iy - oy + sgn * hx * ny
            xml_parts += (
                f'<geom name="{pfx}_jaw_{name}" type="box" '
                f'pos="{px:.5f} {py:.5f} 0.00000" quat="{qw:.5f} 0 0 {qz:.5f}" '
                f'size="{hx:.5f} {hy:.5f} {hz:.5f}" '
                f'contype="2" conaffinity="12" condim="6" '
                f'friction="{mu_gr:.3f} {mu_tg:.4f} {mu_rg:.4f}" '
                f'solref="{jaw_sr}" solimp="{jaw_si}" rgba="0.90 0.89 0.85 1"/>\n'
            )
        # Visual lime-green outer finger grip triangles (mass=0 so visuals never alter dynamics)
        for seg_idx, (dm, hy, hx_g, hz_g) in enumerate([(0.014, 0.012, 0.0016, 0.0045), (0.036, 0.014, 0.0022, 0.0070)]):
            ix = x_tip - dm * tx
            iy = y_tip - dm * ty
            off = (2.0 * hx_tip + hx_g * 0.5) if seg_idx == 0 else (2.0 * hx_mid + hx_g * 0.3)
            px = ix - ox + sgn * off * nx
            py = iy - oy + sgn * off * ny
            xml_parts += (
                f'<geom name="{pfx}_grn_{seg_idx}" type="box" mass="0" '
                f'pos="{px:.5f} {py:.5f} 0.00000" quat="{qw:.5f} 0 0 {qz:.5f}" '
                f'size="{hx_g:.5f} {hy:.5f} {hz_g:.5f}" contype="0" conaffinity="0" rgba="0.34 0.56 0.16 1"/>\n'
            )
        return xml_parts

    fix_jaw_xml = make_jaw(False)
    mov_jaw_xml = make_jaw(True)
    qp_w, qp_z = np.cos(PAPER_YAW / 2), np.sin(PAPER_YAW / 2)

    pairs_xml = ""
    if self_col:
        for i in range(n_links):
            for j in range(i + 1, min(n_links, i + 3)):
                pairs_xml += f'<exclude body1="rope_{i}" body2="rope_{j}"/>\n'
    for side in range(6):
        for seg in range(n_links):
            pairs_xml += (
                f'<pair geom1="bead_ring_{side}" geom2="rope_g_{seg}" condim="3" '
                f'friction="{mu_br:.3f} {mu_br:.3f} 0.0005 0.0001 0.0001" '
                f'solref="0.004 1" solimp="0.92 0.98 0.0005"/>\n'
            )
        for ki in range(4):
            pairs_xml += (
                f'<pair geom1="bead_ring_{side}" geom2="knot_{ki}" condim="3" '
                f'friction="0.3 0.3 0.005 0.001 0.001" '
                f'solref="0.0025 1.0" solimp="0.96 0.995 0.0003"/>\n'
            )

    # Novel viewpoint: elevated 3/4 view from opposite right-front side framing robot, paper, and rope
    cam_n_pos = np.array([0.35, -0.57, 0.42])
    cam_n_targ = np.array([0.04, -0.26, 0.06])
    fwd = cam_n_targ - cam_n_pos; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0])); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    novel_xy = np.concatenate([right, up])

    if tex_dir is not None:
        assets_xml = f"""
  <asset>
    <texture name="tex_granite" type="2d" file="{tex_dir}/granite.png"/>
    <material name="mat_granite" texture="tex_granite" texrepeat="8 8" specular="0.18" shininess="0.28" reflectance="0.03"/>
    <material name="mat_backsplash" texture="tex_granite" texuniform="true" texrepeat="4 4" specular="0.18" shininess="0.25"/>
    <texture name="tex_paper" type="2d" file="{tex_dir}/paper.png"/>
    <material name="mat_paper" texture="tex_paper" texrepeat="1 1" specular="0.03" shininess="0.05"/>
    <texture name="tex_wall" type="2d" file="{tex_dir}/wall.png"/>
    <material name="mat_wall" texture="tex_wall" texrepeat="3 3" specular="0.02" shininess="0.05"/>
  </asset>"""
        table_mat = 'material="mat_granite"'
        paper_mat = 'material="mat_paper"'
        bs_xml = (
            '<geom name="backsplash" type="box" pos="0.52 -0.22 0.052" quat="0.7071 0 -0.7071 0" '
            'size="0.052 0.85 0.012" contype="0" conaffinity="0" material="mat_backsplash"/>\n'
            '<geom name="back_wall" type="box" pos="0.54 -0.22 0.40" size="0.01 1.2 0.40" '
            'contype="0" conaffinity="0" material="mat_wall"/>\n'
            '<geom name="left_wall" type="box" pos="0.0 0.22 0.40" size="0.8 0.01 0.40" '
            'contype="0" conaffinity="0" material="mat_wall"/>'
        )
    else:
        assets_xml = ""
        table_mat = 'rgba="0.50 0.48 0.45 1"'
        paper_mat = 'rgba="0.90 0.90 0.92 1"'
        bs_xml = ""

    arm_g = params["arm_grip"]
    arm_j = params["arm_joint"]
    table_mu = params.get("table_base_mu", mu_tr)

    xml = f"""<mujoco model="so100_rope_sim">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{params['dt']:.6f}" gravity="0 0 -9.81" integrator="implicitfast"
          iterations="60" noslip_iterations="{params['noslip']}" impratio="{params['impratio']}"
          solver="Newton" cone="{params['cone']}"/>

  <visual>
    <headlight ambient="0.32 0.32 0.33" diffuse="0.55 0.55 0.55" specular="0.15 0.15 0.15"/>
    <rgba haze="0.88 0.88 0.90 1"/>
    <quality shadowsize="2048"/>
  </visual>
  {assets_xml}

  <worldbody>
    <light pos="-0.1 -0.5 0.9" dir="0.1 0.2 -1" diffuse="0.58 0.58 0.56" specular="0.15 0.15 0.15" castshadow="true"/>
    <light pos="0.4 -0.1 0.7" dir="-0.3 -0.2 -1" diffuse="0.28 0.28 0.29" castshadow="false"/>
    <camera name="main" pos="{CAM_POS[0]:.6f} {CAM_POS[1]:.6f} {CAM_POS[2]:.6f}"
            xyaxes="{' '.join(f'{v:.6f}' for v in CAM_XYAXES)}" fovy="{CAM_FOVY:.4f}"/>
    <camera name="novel" pos="{' '.join(f'{v:.6f}' for v in cam_n_pos)}"
            xyaxes="{' '.join(f'{v:.6f}' for v in novel_xy)}" fovy="46"/>

    <geom name="table" type="plane" pos="0 0 0" size="1.5 1.5 0.05"
          contype="1" conaffinity="12" condim="4"
          friction="{table_mu:.3f} 0.015 0.005" solref="0.012 1.8" solimp="0.9 0.96 0.001"
          {table_mat}/>
    {bs_xml}

    <geom name="paper" type="box" pos="{PAPER_CX:.5f} {PAPER_CY:.5f} 0.00015"
          quat="{qp_w:.5f} 0 0 {qp_z:.5f}" size="{0.5 * PAPER_W:.5f} {0.5 * PAPER_H:.5f} 0.00015"
          contype="0" conaffinity="0" {paper_mat}/>

    <body name="robot_base" pos="0 -0.0452 0">
      <geom name="base_plate" type="box" pos="0 0.005 0.012" size="0.048 0.052 0.012" contype="0" conaffinity="0" rgba="0.93 0.92 0.89 1"/>
      <geom name="base_tower" type="box" pos="0 0.005 0.036" size="0.034 0.036 0.022" contype="0" conaffinity="0" rgba="0.93 0.92 0.89 1"/>
      <geom name="base_clamp_l" type="box" pos="-0.045 -0.022 0.010" size="0.014 0.020 0.010" contype="0" conaffinity="0" rgba="0.12 0.46 0.22 1"/>
      <geom name="base_clamp_r" type="box" pos="0.045 -0.022 0.010" size="0.014 0.020 0.010" contype="0" conaffinity="0" rgba="0.12 0.46 0.22 1"/>
      <geom name="base_servo" type="box" pos="0 -0.002 0.038" size="0.020 0.020 0.018" contype="0" conaffinity="0" rgba="0.12 0.12 0.13 1"/>
      <body name="shoulder_pan_body" pos="0 0 0">
        <inertial pos="0 0 0.06" mass="0.02" diaginertia="1e-4 1e-4 1e-4"/>
        <joint name="j0" type="hinge" axis="0 0 -1" armature="{arm_j:.4f}" damping="1.0"/>
        <geom name="pan_cyl" type="cylinder" mass="0" pos="0 0 0.062" size="0.029 0.014" contype="0" conaffinity="0" rgba="0.90 0.89 0.85 1"/>
        <geom name="pan_bracket" type="box" mass="0" pos="0 -0.018 0.095" size="0.026 0.026 0.026" contype="0" conaffinity="0" rgba="0.90 0.89 0.85 1"/>
        <geom name="sh_servo" type="box" mass="0" pos="0 -0.030 0.119" size="0.022 0.018 0.018" contype="0" conaffinity="0" rgba="0.12 0.12 0.13 1"/>
        <body name="shoulder_lift_body" pos="0 -0.0306 0.1190">
          <inertial pos="0 -0.05 0" mass="0.02" diaginertia="1e-4 1e-4 1e-4"/>
          <joint name="j1" type="hinge" axis="-1 0 0" armature="{arm_j:.4f}" damping="1.0"/>
          <geom name="upper_arm_vis" type="capsule" mass="0" fromto="0 0 0 0 -0.11257 -0.0280" size="0.017" contype="0" conaffinity="0" rgba="0.90 0.89 0.85 1"/>
          <geom name="upper_servo" type="box" mass="0" pos="0 -0.105 -0.026" size="0.019 0.018 0.018" contype="0" conaffinity="0" rgba="0.12 0.12 0.13 1"/>
          <body name="elbow_flex_body" pos="0 -0.11257 -0.0280">
            <inertial pos="0 -0.06 0" mass="0.02" diaginertia="1e-4 1e-4 1e-4"/>
            <joint name="j2" type="hinge" axis="1 0 0" armature="{arm_j:.4f}" damping="1.0"/>
            <geom name="forearm_vis" type="capsule" mass="0" fromto="0 0 0 0 -0.13490 0.0052" size="0.015" contype="0" conaffinity="0" rgba="0.90 0.89 0.85 1"/>
            <geom name="elbow_servo" type="box" mass="0" pos="0 -0.128 0.004" size="0.017 0.017 0.016" contype="0" conaffinity="0" rgba="0.12 0.12 0.13 1"/>
            <body name="wrist_flex_body" pos="0 -0.13490 0.0052">
              <inertial pos="0 -0.03 0" mass="0.02" diaginertia="1e-4 1e-4 1e-4"/>
              <joint name="j3" type="hinge" axis="1 0 0" armature="{arm_j:.4f}" damping="1.0"/>
              <geom name="wrist_shell" type="box" mass="0" pos="0 -0.034 0" size="0.019 0.026 0.017" contype="0" conaffinity="0" rgba="0.90 0.89 0.85 1"/>
              <geom name="wrist_servo" type="box" mass="0" pos="0 -0.030 0" size="0.020 0.018 0.014" contype="0" conaffinity="0" rgba="0.11 0.11 0.12 1"/>
              <body name="wrist_roll_body" pos="0 0 0">
                <inertial pos="0 -0.09 0" mass="0.02" diaginertia="1e-4 1e-4 1e-4"/>
                <joint name="j4" type="hinge" axis="0 1 0" armature="{arm_j:.4f}" damping="0.5"/>
                <geom name="gripper_housing" type="box" mass="0" pos="0.002 -0.082 0.000" size="0.025 0.022 0.015" contype="0" conaffinity="0" rgba="0.90 0.89 0.85 1"/>
                <geom name="gripper_servo" type="box" mass="0" pos="0.016 -0.086 0.000" size="0.013 0.018 0.016" contype="0" conaffinity="0" rgba="0.11 0.11 0.12 1"/>
                {fix_jaw_xml}
                <body name="moving_jaw_body" pos="{PIV_XY[0]:.5f} {PIV_XY[1]:.5f} 0.00000">
                  <joint name="j_grip" type="hinge" axis="0 0 1" armature="{arm_g:.4f}" damping="0.10"/>
                  <geom name="servo_horn" type="cylinder" mass="0" pos="0 0 0" size="0.010 0.016" contype="0" conaffinity="0" rgba="0.22 0.22 0.24 1"/>
                  {mov_jaw_xml}
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    {rope_body_xml(0)}

    <body name="bead" pos="0 0 0.05">
      <freejoint name="bead_free"/>
      {bead_geoms}
    </body>
  </worldbody>

  <contact>
    {pairs_xml}
  </contact>

  <actuator>
    <position name="a0" joint="j0" kp="800" kv="9"/>
    <position name="a1" joint="j1" kp="800" kv="9"/>
    <position name="a2" joint="j2" kp="800" kv="9"/>
    <position name="a3" joint="j3" kp="700" kv="8"/>
    <position name="a4" joint="j4" kp="500" kv="6"/>
    <position name="a_grip" joint="j_grip" kp="{params['kp_grip']:.2f}" kv="{params['kv_grip']:.3f}" forcerange="-{params['f_grip']:.2f} {params['f_grip']:.2f}"/>
  </actuator>
</mujoco>"""
    return xml


# ==============================================================================
# Main Simulation Loop
# ==============================================================================
def simulate(in_dir, out_dir, render=False, params=None):
    if params is None:
        params = DEFAULT_PARAMS
    os.makedirs(out_dir, exist_ok=True)

    img0 = cv2.imread(os.path.join(in_dir, "first.png"))
    mask0 = cv2.imread(os.path.join(in_dir, "mask_rope.png"), cv2.IMREAD_GRAYSCALE) > 127
    rob = np.load(os.path.join(in_dir, "robot.npz"))
    t_arr = np.asarray(rob["t"], dtype=np.float64)
    joints_deg = np.asarray(rob["joints"], dtype=np.float64)
    grip_deg = np.asarray(rob["gripper"], dtype=np.float64)
    n_frames = len(t_arr)

    # 1. Fit initial rope centerline & bead position strictly from frame 0
    nodes_xy, s_bead = fit_initial_rope(img0, mask0, params)

    # 2. Build MuJoCo model (use temporary dir for procedural textures if --render)
    tmp_ctx = tempfile.TemporaryDirectory() if render else None
    try:
        tex_dir = tmp_ctx.name if tmp_ctx is not None else None
        if tex_dir is not None:
            save_procedural_textures(tex_dir)
        xml = build_mjcf(params, tex_dir=tex_dir)
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)

        def robot_targets(t_sec):
            t_q = np.clip(t_sec - params["dt_cam"], t_arr[0], t_arr[-1])
            idx = int(np.searchsorted(t_arr, t_q))
            if idx <= 0:
                j = joints_deg[0]
                g = grip_deg[0]
            elif idx >= n_frames:
                j = joints_deg[-1]
                g = grip_deg[-1]
            else:
                a = (t_q - t_arr[idx - 1]) / max(1e-9, t_arr[idx] - t_arr[idx - 1])
                j = (1.0 - a) * joints_deg[idx - 1] + a * joints_deg[idx]
                g = (1.0 - a) * grip_deg[idx - 1] + a * grip_deg[idx]
            qg = params["a_g"] * np.deg2rad(g - params["g_closed"])
            return np.array([
                np.deg2rad(j[0]) + DQ[0],
                np.deg2rad(j[1]) + DQ[1],
                np.deg2rad(j[2]) + DQ[2],
                np.deg2rad(j[3]) + DQ[3],
                np.deg2rad(j[4]) + O4,
                qg,
            ], dtype=np.float64)

        # Initialize robot at t[0]
        q0 = robot_targets(t_arr[0])
        for i, jn in enumerate(("j0", "j1", "j2", "j3", "j4", "j_grip")):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            data.qpos[model.jnt_qposadr[jid]] = q0[i]
        data.ctrl[:] = q0

        # Initialize rope chain along fitted nodes_xy
        n_links = params["n_links"]
        seg_L = params["L"] / n_links
        seg_vecs = np.diff(nodes_xy, axis=0)
        seg_angs = np.arctan2(seg_vecs[:, 1], seg_vecs[:, 0])
        r_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "rope_root")
        qadr = model.jnt_qposadr[r_jid]
        z_init = params["r_bead"] + 0.001
        data.qpos[qadr : qadr + 3] = [nodes_xy[0, 0], nodes_xy[0, 1], z_init]
        data.qpos[qadr + 3 : qadr + 7] = [np.cos(seg_angs[0] / 2.0), 0.0, 0.0, np.sin(seg_angs[0] / 2.0)]
        for i in range(1, n_links):
            dth = (seg_angs[i] - seg_angs[i - 1] + np.pi) % (2.0 * np.pi) - np.pi
            jz = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"rj_{i}_z")
            data.qpos[model.jnt_qposadr[jz]] = dth

        # Initialize black hex bead threaded onto rope (16mm clearance from inner knots avoids settle impulse)
        s_bead_mj = float(np.clip(s_bead, params["d_inner"] + 0.016, params["L"] - params["d_inner"] - 0.016))
        s_nodes = np.linspace(0.0, params["L"], n_links + 1)
        bx = float(np.interp(s_bead_mj, s_nodes, nodes_xy[:, 0]))
        by = float(np.interp(s_bead_mj, s_nodes, nodes_xy[:, 1]))
        b_th = seg_angs[int(np.clip(np.floor(s_bead_mj / seg_L), 0, n_links - 1))]
        b_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "bead_free")
        badr = model.jnt_qposadr[b_jid]
        data.qpos[badr : badr + 3] = [bx, by, z_init]
        data.qpos[badr + 3 : badr + 7] = [np.cos(b_th / 2.0), 0.0, 0.0, np.sin(b_th / 2.0)]

        mujoco.mj_forward(model, data)

        # Settle rope & bead gently onto countertop before t[0] with robot held at frame 0
        n_settle = int(round(0.15 / params["dt"]))
        for _ in range(n_settle):
            data.ctrl[:] = q0
            mujoco.mj_step(model, data)
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)

        # Rope + bead geom IDs for visibility/occlusion mask extraction
        rope_gids = np.array([
            gid for gid in range(model.ngeom)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").startswith(("rope_g_", "knot_", "bead_w_", "bead_ring_"))
        ], dtype=np.int32)

        seg_renderer = init_gl_renderer(model, 480, 640)
        seg_renderer.enable_segmentation_rendering()

        rgb_renderer = None
        w_cam = None
        w_nov = None
        if render:
            rgb_renderer = init_gl_renderer(model, 480, 640)
            w_cam = imageio.get_writer(
                os.path.join(out_dir, "camera.mp4"),
                fps=10, codec="libx264", macro_block_size=1, quality=8,
            )
            w_nov = imageio.get_writer(
                os.path.join(out_dir, "novel.mp4"),
                fps=10, codec="libx264", macro_block_size=1, quality=8,
            )

        masks = np.zeros((n_frames, 480, 640), dtype=bool)

        for fi in range(n_frames):
            if fi > 0:
                t0_f = t_arr[fi - 1]
                t1_f = t_arr[fi]
                dt_frame = max(0.0, t1_f - t0_f)
                if dt_frame > 0.0:
                    n_sub = max(1, int(round(dt_frame / params["dt"])))
                    dt_sub = dt_frame / n_sub
                    model.opt.timestep = float(np.clip(dt_sub, 0.0005, 0.002))
                    for s in range(n_sub):
                        data.ctrl[:] = robot_targets(t0_f + (s + 0.5) * dt_sub)
                        mujoco.mj_step(model, data)

            seg_renderer.update_scene(data, camera="main")
            seg = seg_renderer.render()
            masks[fi] = (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[:, :, 0], rope_gids)

            if render:
                rgb_renderer.update_scene(data, camera="main")
                w_cam.append_data(rgb_renderer.render())
                rgb_renderer.update_scene(data, camera="novel")
                w_nov.append_data(rgb_renderer.render())

        seg_renderer.close()
        if render:
            rgb_renderer.close()
            w_cam.close()
            w_nov.close()

        np.savez_compressed(os.path.join(out_dir, "masks.npz"), rope=masks)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main():
    parser = argparse.ArgumentParser(description="SO-100 knotted-rope physics simulator")
    parser.add_argument("in_dir", help="Input directory containing first.png, mask_rope.png, robot.npz")
    parser.add_argument("out_dir", help="Output directory for masks.npz (and camera.mp4, novel.mp4 with --render)")
    parser.add_argument("--render", action="store_true", help="Also render camera.mp4 and novel.mp4")
    args = parser.parse_args()
    simulate(args.in_dir, args.out_dir, render=args.render)


if __name__ == "__main__":
    main()
