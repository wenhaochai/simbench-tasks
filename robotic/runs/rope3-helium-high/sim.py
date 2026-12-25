"""Physical simulator of an SO-100 robot arm manipulating a knotted rope with a sliding hex nut.

Usage:
    python sim.py IN OUT [--render]

IN must contain:
    first.png      (640x480 BGR image of frame 0)
    mask_rope.png  (640x480 binary mask of rope+bead in frame 0)
    robot.npz      (t, joints (T,5) deg, gripper (T,) deg, hand (T,3) m)

OUT will receive:
    masks.npz      (rope: bool (T,480,640))
    and with --render:
    camera.mp4     (640x480, 10 fps, recorded camera view)
    novel.mp4      (640x480, 10 fps, elevated novel viewpoint)
"""
import argparse
import os
import sys
import time
import json

import cv2
import imageio_ffmpeg
import mujoco
import numpy as np


# ---------------------------------------------------------------------------
# Calibrated static scene & robot constants (from dev camera/arm calibration)
# ---------------------------------------------------------------------------
DEFAULT_PARAMS = {
    # Camera intrinsics & extrinsics (SO-100 base frame, z up, 0 = table plane)
    "fx": 494.47,
    "fy": 494.47,
    "cx": 314.7,
    "cy": 251.9,
    "k1": -0.08,
    "rvec": [-1.2535, 1.9845, -1.5290],  # overwritten from calib_final.npz below
    "tvec": [0.0, 0.0, 0.0],
    # Paper (8" x 10.5" loose-leaf filler paper on z=0)
    "paper_bl": [-0.1271, -0.1611],
    "paper_ang_deg": -89.83,
    "paper_W": 0.2032,
    "paper_L": 0.2667,
    # SO-100 servo zero offsets (deg) relative to public FK model
    "dj": [0.42, -4.06, -2.90, -0.34],
    "wr_off_deg": 87.50,
    # Jaw kinematics: moving jaw angle = a_deg * (gripper - g_closed)
    "g_closed": 4.0,
    "grip_a_deg": 0.37,
    "L_jaw": 0.068,
    "dL3": 0.0,
    "jaw_half_w": 0.012,
    "jaw_half_thick_tip": 0.0020,
    # Rope & knots geometry (metres)
    "rope_len": 0.190,
    "n_seg": 20,
    "r_cord": 0.0033,
    "r_knot": 0.0070,
    # Knot centers as fraction/distance along [0, rope_len]
    "knot_s": [0.018, 0.052, 0.138, 0.172],
    "knot_half_w": 0.007,
    # Hex nut (sliding bead)
    "nut_r_in": 0.0054,
    "nut_r_out": 0.0108,
    "nut_half_h": 0.0056,
    "nut_mass": 0.016,
    "rope_total_mass": 0.006,
    # Physics parameters (to be refined on dev/)
    "bend_stiff": 0.0015,
    "bend_damp": 0.0004,
    "twist_stiff": 0.0005,
    "twist_damp": 0.0002,
    "mu_table_rope": 0.55,
    "mu_table_nut": 0.40,
    "mu_jaw_rope": 1.60,
    "mu_nut_rope": 0.10,
    "jaw_force": 1.2,
    "arm_kp": 120.0,
    "arm_kv": 8.0,
    "grip_kp": 40.0,
    "grip_kv": 2.0,
    "timestep": 0.002,
    "settle_s": 0.15,
    # Visual mask radius scale (slight tuning for fuzzy cotton cord silhouette)
    "vis_cord_scale": 0.95,
    "vis_knot_scale": 0.95,
    "vis_nut_scale": 1.0,
    "air_visc": 0.010,
    # Optional camera/robot latency handled naturally by servo kp/kv
    "servo_lead_s": 0.0,
    "mj_iterations": 50,
    "mj_noslip": 10,
}


def load_params():
    p = dict(DEFAULT_PARAMS)
    pfile = os.path.join(os.path.dirname(os.path.abspath(__file__)), "params.json")
    if os.path.exists(pfile):
        with open(pfile, "r") as f:
            p.update(json.load(f))
    return p


def get_camera_mats(p):
    K = np.array([[p["fx"], 0.0, p["cx"]],
                  [0.0, p["fy"], p["cy"]],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([p["k1"], 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    rvec = np.array(p["rvec"], dtype=np.float64)
    tvec = np.array(p["tvec"], dtype=np.float64)
    R_cw, _ = cv2.Rodrigues(rvec)
    cam_pos = -R_cw.T @ tvec
    return K, dist, rvec, tvec, R_cw, cam_pos


def unproject_to_z(uv, z, K, dist, R_cw, cam_pos):
    uv_u = cv2.undistortPoints(uv.reshape(-1, 1, 2).astype(np.float64), K, dist).reshape(-1, 2)
    rays = (R_cw.T @ np.concatenate([uv_u, np.ones((len(uv_u), 1))], axis=1).T).T
    t = (z - cam_pos[2]) / rays[:, 2]
    return cam_pos + t[:, None] * rays


# ---------------------------------------------------------------------------
# Fit initial rope centerline & sliding nut position from first.png + mask
# ---------------------------------------------------------------------------
def fit_start_state(first_bgr, mask_u8, p):
    K, dist, rvec, tvec, R_cw, cam_pos = get_camera_mats(p)
    mask = mask_u8 > 127
    if not mask.any():
        # fallback straight rope on paper
        s = np.linspace(0.0, p["rope_len"], p["n_seg"] + 1)
        pts = np.stack([0.05 + 0.0 * s, -0.25 - (s - p["rope_len"] / 2), np.full_like(s, p["r_cord"])], axis=1)
        return pts, 0.065

    # Separate bead (dark hex nut) and yellow rope pixels, rejecting desaturated dark shadows on table
    b = first_bgr[:, :, 0].astype(np.int16)
    g = first_bgr[:, :, 1].astype(np.int16)
    r = first_bgr[:, :, 2].astype(np.int16)
    gray = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2HSV)

    # Largest dark connected component inside mask -> hex nut
    dark = (mask & (gray < 72)).astype(np.uint8)
    # Remove thin shadow specks via small opening
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n_d, lab_d, st_d, _ = cv2.connectedComponentsWithStats(dark)
    bead_mask = np.zeros_like(mask)
    if n_d >= 2:
        areas = st_d[1:, cv2.CC_STAT_AREA]
        bc = 1 + int(np.argmax(areas))
        if st_d[bc, cv2.CC_STAT_AREA] >= 40:
            bead_mask = (lab_d == bc)

    # Warm yellow rope pixels inside mask (high yellow excess & saturation rejects gray granite shadows)
    yellow = mask & (r - b > 16) & (g - b > 16) & (hsv[:, :, 1] >= 28) & (gray >= 85)
    clean = yellow | bead_mask
    if clean.sum() < 50:
        clean = mask

    # Keep only largest connected component (after slight dilation so nut gap doesn't split rope)
    dil = cv2.dilate(clean.astype(np.uint8), np.ones((7, 7), np.uint8))
    n_c, lab_c, st_c, _ = cv2.connectedComponentsWithStats(dil)
    if n_c >= 2:
        cc = 1 + int(np.argmax(st_c[1:, cv2.CC_STAT_AREA]))
        clean = clean & (lab_c == cc)

    ys, xs = np.where(clean)
    # Unproject smooth cord pixels to mid-rope height (~5 mm), giving tighter alignment at low camera angle
    pts3 = unproject_to_z(np.stack([xs, ys], axis=1), p["r_cord"] + 0.002, K, dist, R_cw, cam_pos)
    xy = pts3[:, :2]

    # Bead 3D center (at nut center height = nut_r_out)
    if bead_mask.any():
        bys, bxs = np.where(bead_mask & (dil > 0))
        if len(bxs) < 10:
            bys, bxs = np.where(bead_mask)
        b3 = unproject_to_z(np.stack([bxs, bys], axis=1), p["nut_r_out"], K, dist, R_cw, cam_pos)
        bead_xy = np.median(b3[:, :2], axis=0)
    else:
        bead_xy = np.median(xy, axis=0)

    # Fit smooth centerline along xy using PCA + binned medians
    cen = xy.mean(0)
    _, _, vt = np.linalg.svd(xy - cen)
    u = (xy - cen) @ vt[0]
    v = (xy - cen) @ vt[1]

    edges = np.linspace(u.min(), u.max(), 29)
    cl_u, cl_v = [], []
    for k in range(28):
        m = (u >= edges[k]) & (u < edges[k + 1])
        if m.sum() >= 6:
            cl_u.append(float(np.median(u[m])))
            cl_v.append(float(np.median(v[m])))
    cl_u = np.array(cl_u)
    cl_v = np.array(cl_v)
    if len(cl_u) < 4:
        cl_u = np.linspace(u.min(), u.max(), 10)
        cl_v = np.zeros_like(cl_u)

    # Keep exact endpoints from mask extremes projected along principal axis (avoid losing tip!)
    if u.min() < cl_u[0] - 0.002:
        cl_u = np.concatenate([[float(u.min())], cl_u])
        cl_v = np.concatenate([[float(np.median(v[u <= u.min() + 0.006]))], cl_v])
    if u.max() > cl_u[-1] + 0.002:
        cl_u = np.concatenate([cl_u, [float(u.max())]])
        cl_v = np.concatenate([cl_v, [float(np.median(v[u >= u.max() - 0.006]))]])

    # Gentle smoothing on interior points
    if len(cl_v) >= 5:
        v_sm = cl_v.copy()
        for k in range(1, len(cl_v) - 1):
            v_sm[k] = 0.25 * cl_v[k - 1] + 0.50 * cl_v[k] + 0.25 * cl_v[k + 1]
        cl_v = v_sm

    cl_xy = cen + cl_u[:, None] * vt[0] + cl_v[:, None] * vt[1]

    # Project bead onto centerline to determine arc-length s_bead and orientation (End A = closer to bead!)
    seg_lens = np.linalg.norm(np.diff(cl_xy, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg_lens)])
    obs_len = float(arc[-1])
    d_to_bead = np.linalg.norm(cl_xy - bead_xy, axis=1)
    bi = int(np.argmin(d_to_bead))
    s_b_obs = float(arc[bi])

    # Flip so s=0 is always closer to the bead (wait: even if bead is in middle, works either way)
    if s_b_obs > 0.5 * obs_len:
        cl_xy = cl_xy[::-1].copy()
        seg_lens = np.linalg.norm(np.diff(cl_xy, axis=0), axis=1)
        arc = np.concatenate([[0.0], np.cumsum(seg_lens)])
        s_b_obs = float(arc[-1] - s_b_obs)

    # Resample centerline to exact physical rope_len (centered on midpoint if slightly short/long,
    # keeping bead anchored accurately!)
    L = p["rope_len"]
    n_seg = p["n_seg"]
    # Anchor end A near cl_xy[0], extend/scale smoothly along tangent if obs_len != L
    # Specifically, map raw arc -> exact length L while keeping bead at its exact world xy!
    s_b_clamped = float(np.clip(s_b_obs, p["knot_s"][1] + p["knot_half_w"] + p["nut_half_h"] + 0.001,
                                p["knot_s"][2] - p["knot_half_w"] - p["nut_half_h"] - 0.001))

    # Build arc-length parameterization matching bead_xy at s_b_clamped
    s_query = np.linspace(0.0, L, n_seg + 1)
    # Piecewise linear warp: [0, s_b_clamped, L] <-> [0, s_b_obs, obs_len]
    # Keep endpoints anchored well without over-stretching the short end
    if obs_len > 0.05:
        if obs_len >= L:
            # Trim symmetrically around observed extent or scale
            scale = obs_len / L
            s_raw = s_query * scale
            nodes_xy = np.column_stack([
                np.interp(s_raw, arc, cl_xy[:, 0]),
                np.interp(s_raw, arc, cl_xy[:, 1]),
            ])
            s_b_clamped = float(np.clip(s_b_obs / scale,
                                        p["knot_s"][1] + p["knot_half_w"] + p["nut_half_h"] + 0.001,
                                        p["knot_s"][2] - p["knot_half_w"] - p["nut_half_h"] - 0.001))
        else:
            # Observed slightly shorter (e.g. slight bend/tilt): extend endpoints along end tangents
            t0 = cl_xy[min(2, len(cl_xy) - 1)] - cl_xy[0]
            t0 = t0 / (np.linalg.norm(t0) + 1e-9)
            t1 = cl_xy[-1] - cl_xy[max(0, len(cl_xy) - 3)]
            t1 = t1 / (np.linalg.norm(t1) + 1e-9)
            pad = 0.5 * (L - obs_len)
            ext_xy = np.vstack([cl_xy[0] - pad * t0, cl_xy, cl_xy[-1] + pad * t1])
            ext_arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(ext_xy, axis=0), axis=1))])
            nodes_xy = np.column_stack([
                np.interp(s_query, ext_arc, ext_xy[:, 0]),
                np.interp(s_query, ext_arc, ext_xy[:, 1]),
            ])
            s_b_clamped = float(np.clip(s_b_obs + pad,
                                        p["knot_s"][1] + p["knot_half_w"] + p["nut_half_h"] + 0.001,
                                        p["knot_s"][2] - p["knot_half_w"] - p["nut_half_h"] - 0.001))
    else:
        nodes_xy = np.column_stack([np.linspace(0, L, n_seg + 1) + bead_xy[0] - s_b_clamped,
                                    np.full(n_seg + 1, bead_xy[1])])

    # Enforce exact segment lengths = L / n_seg along the curve!
    seg_L = L / n_seg
    # Keep point closest to bead_xy anchored, walk backward and forward
    bi_node = int(np.clip(round(s_b_clamped / seg_L), 0, n_seg))
    fixed_xy = np.zeros_like(nodes_xy)
    fixed_xy[bi_node] = nodes_xy[bi_node]
    for i in range(bi_node + 1, n_seg + 1):
        d = nodes_xy[i] - fixed_xy[i - 1]
        dn = np.linalg.norm(d)
        fixed_xy[i] = fixed_xy[i - 1] + (d / dn if dn > 1e-9 else np.array([1.0, 0.0])) * seg_L
    for i in range(bi_node - 1, -1, -1):
        d = nodes_xy[i] - fixed_xy[i + 1]
        dn = np.linalg.norm(d)
        fixed_xy[i] = fixed_xy[i + 1] + (d / dn if dn > 1e-9 else np.array([-1.0, 0.0])) * seg_L

    # Set initial z-heights smoothly so cord, knots, and nut sit cleanly above table z=0
    zs = np.full(n_seg + 1, p["r_cord"] + 0.0005)
    for ks in p["knot_s"]:
        dist_k = np.abs(s_query - ks)
        zs = np.maximum(zs, p["r_knot"] + 0.0005 - 0.25 * np.maximum(0.0, dist_k - p["knot_half_w"]))
    dist_b = np.abs(s_query - s_b_clamped)
    # Nut raises cord through its center to nut_r_out
    zs = np.maximum(zs, p["nut_r_out"] + 0.0005 - 0.20 * dist_b)

    nodes3 = np.column_stack([fixed_xy, zs])
    return nodes3, s_b_clamped


# ---------------------------------------------------------------------------
# Build MuJoCo XML for SO-100 + Paper + Knotted Rope + Sliding Hex Nut
# ---------------------------------------------------------------------------
def rotmat_to_quat_str(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.ravel())
    return f"{q[0]:.7f} {q[1]:.7f} {q[2]:.7f} {q[3]:.7f}"


def seg_radius(s_mid, p):
    for ks in p["knot_s"]:
        if abs(s_mid - ks) <= p["knot_half_w"]:
            return p["r_knot"]
    return p["r_cord"]


def is_knot(s_mid, p):
    return any(abs(s_mid - ks) <= p["knot_half_w"] for ks in p["knot_s"])


def build_xml(nodes3, s_bead, p):
    K, dist, rvec, tvec, R_cw, cam_pos = get_camera_mats(p)
    # MuJoCo camera xyaxes: X=right (+R_cw[0]), Y=up (-R_cw[1])
    xyaxes = np.concatenate([R_cw[0], -R_cw[1]])
    fovy = float(np.rad2deg(2.0 * np.arctan(480.0 / (2.0 * p["fy"]))))

    # Paper pose
    px, py = p["paper_bl"]
    pang = np.deg2rad(p["paper_ang_deg"])
    W, L_p = p["paper_W"], p["paper_L"]
    ex = np.array([np.cos(pang), np.sin(pang), 0.0])
    ey = np.array([-np.sin(pang), np.cos(pang), 0.0])
    paper_cen = np.array([px, py, 0.0002]) + 0.5 * W * ex + 0.5 * L_p * ey
    paper_quat = f"{np.cos(pang/2):.7f} 0 0 {np.sin(pang/2):.7f}"

    # Initial rope chain transforms (body i sits at nodes3[i] and extends along local +X to nodes3[i+1])
    n_seg = p["n_seg"]
    seg_L = p["rope_len"] / n_seg
    seg_dirs = np.diff(nodes3, axis=0)
    seg_dirs = seg_dirs / (np.linalg.norm(seg_dirs, axis=1, keepdims=True) + 1e-12)

    def frame_from_x(x_hat):
        ref = np.array([0.0, 0.0, 1.0]) if abs(x_hat[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
        y_hat = np.cross(ref, x_hat)
        y_hat /= np.linalg.norm(y_hat)
        z_hat = np.cross(x_hat, y_hat)
        return np.column_stack([x_hat, y_hat, z_hat])

    Rs = [frame_from_x(seg_dirs[i]) for i in range(n_seg)]

    # Build nested XML for rope segments
    # Distribute mass: knots are ~3x heavier per length than smooth cord
    raw_masses = []
    for i in range(n_seg):
        s_mid = (i + 0.5) * seg_L
        raw_masses.append(2.8 if is_knot(s_mid, p) else 1.0)
    mass_scale = p["rope_total_mass"] / sum(raw_masses)

    rope_xml_open = []
    rope_xml_close = []
    for i in range(n_seg):
        s_mid = (i + 0.5) * seg_L
        r_phys = seg_radius(s_mid, p)
        knot_flag = is_knot(s_mid, p)
        m_i = raw_masses[i] * mass_scale
        rgba = "0.86 0.83 0.56 1" if not knot_flag else "0.82 0.78 0.48 1"
        r_vis = r_phys * (p["vis_knot_scale"] if knot_flag else p["vis_cord_scale"])

        if i == 0:
            pos_str = f"{nodes3[0,0]:.6f} {nodes3[0,1]:.6f} {nodes3[0,2]:.6f}"
            quat_str = rotmat_to_quat_str(Rs[0])
            joint_xml = '<freejoint name="rope_root"/>'
        else:
            rel_R = Rs[i - 1].T @ Rs[i]
            pos_str = f"{seg_L:.6f} 0 0"
            quat_str = rotmat_to_quat_str(rel_R)
            # Ball joint with bending stiffness & damping (isotropic!)
            joint_xml = (f'<joint name="rj_{i}" type="ball" '
                         f'stiffness="{p["bend_stiff"]:.6f}" damping="{p["bend_damp"]:.6f}" '
                         f'armature="1e-6"/>')

        # Collision geom (contype=1, conaffinity=14 => collides with nut(2), table(4), robot(8), NOT adjacent rope)
        # Visual-only geom if scale differs from physics radius
        if knot_flag:
            geom_xml = (
                f'<geom name="rg_{i}" type="capsule" fromto="0 0 0 {seg_L:.6f} 0 0" '
                f'size="{r_phys:.5f}" mass="{m_i:.6f}" contype="1" conaffinity="14" priority="0" '
                f'friction="{p["mu_table_rope"]:.3f} 0.01 0.002" '
                f'solref="{p.get("rope_solref", "0.004 1.0")}" solimp="{p.get("solimp", "0.98 0.995 0.0005")}" '
                f'rgba="{rgba}" group="2" condim="6"/>'
                f'<geom name="rv_{i}" type="ellipsoid" pos="{0.5*seg_L:.6f} 0 0" '
                f'size="{0.60*seg_L:.5f} {r_vis:.5f} {r_vis:.5f}" '
                f'contype="0" conaffinity="0" rgba="{rgba}" group="0"/>'
            )
        else:
            geom_xml = (
                f'<geom name="rg_{i}" type="capsule" fromto="0 0 0 {seg_L:.6f} 0 0" '
                f'size="{r_phys:.5f}" mass="{m_i:.6f}" contype="1" conaffinity="14" priority="0" '
                f'friction="{p["mu_table_rope"]:.3f} 0.01 0.002" '
                f'solref="{p.get("rope_solref", "0.004 1.0")}" solimp="{p.get("solimp", "0.98 0.995 0.0005")}" '
                f'rgba="{rgba}" group="2" condim="6"/>'
                f'<geom name="rv_{i}" type="capsule" fromto="0 0 0 {seg_L:.6f} 0 0" '
                f'size="{r_vis:.5f}" contype="0" conaffinity="0" rgba="{rgba}" group="0"/>'
            )
        rope_xml_open.append(f'<body name="rope_{i}" pos="{pos_str}" quat="{quat_str}">\n{joint_xml}\n{geom_xml}\n')
        rope_xml_close.append("</body>\n")
    rope_xml = "".join(rope_xml_open) + "".join(reversed(rope_xml_close))

    # Hex nut (sliding bead) initialized at s_bead along rope!
    s_grid = np.linspace(0.0, p["rope_len"], n_seg + 1)
    bi = int(np.clip(np.searchsorted(s_grid, s_bead) - 1, 0, n_seg - 1))
    alpha = float(np.clip((s_bead - s_grid[bi]) / seg_L, 0.0, 1.0))
    nut_pos = (1.0 - alpha) * nodes3[bi] + alpha * nodes3[bi + 1]
    nut_pos[2] = max(nut_pos[2], p["nut_r_out"] + 0.0002)
    nut_R = Rs[bi] # local +X is hole axis along rope!
    nut_quat = rotmat_to_quat_str(nut_R)

    # Build hollow ring of 8 overlapping capsules around local +X axis (smooth sliding, zero catch!)
    r_in = p["nut_r_in"]
    r_out = p["nut_r_out"]
    r_wall = 0.5 * (r_out - r_in)          # capsule radius ~ 2.7 mm
    r_ring = 0.5 * (r_out + r_in)          # ring centerline radius ~ 8.1 mm
    hh = p["nut_half_h"] - r_wall          # axial half-span of capsule center
    nut_geoms = []
    n_ring = 8
    m_cap = p["nut_mass"] / n_ring
    for k in range(n_ring):
        a = 2.0 * np.pi * k / n_ring
        cy_n = r_ring * np.cos(a)
        cz_n = r_ring * np.sin(a)
        # Capsule along X (hole axis) of length 2*hh + 2*r_wall = 2*nut_half_h
        nut_geoms.append(
            f'<geom name="nut_c{k}" type="capsule" fromto="{-hh:.6f} {cy_n:.6f} {cz_n:.6f} {hh:.6f} {cy_n:.6f} {cz_n:.6f}" '
            f'size="{r_wall:.5f}" mass="{m_cap:.6f}" contype="2" conaffinity="13" priority="1" '
            f'friction="{p["mu_nut_rope"]:.3f} 0.002 0.001" rgba="0.16 0.16 0.15 1" group="2" condim="4"/>'
        )
    # Also add 6 outer hex visual faces (no collision) so it looks like a crisp dark hex nut!
    r_vis_out = r_out * p["vis_nut_scale"]
    nut_hh_v = p["nut_half_h"]
    flat_half = r_vis_out * np.tan(np.pi / 6.0)
    wall_v = 0.5 * (r_vis_out * np.cos(np.pi / 6.0) - r_in)
    r_mid_v = r_in + wall_v
    for k in range(6):
        a = 2.0 * np.pi * k / 6.0
        cy_v = r_mid_v * np.cos(a)
        cz_v = r_mid_v * np.sin(a)
        nut_geoms.append(
            f'<geom name="nut_v{k}" type="box" pos="0 {cy_v:.6f} {cz_v:.6f}" '
            f'euler="{a:.6f} 0 0" '
            f'size="{nut_hh_v:.5f} {wall_v:.5f} {flat_half:.5f}" '
            f'contype="0" conaffinity="0" rgba="0.14 0.14 0.13 1" group="0"/>'
        )
    nut_xml = (f'<body name="nut" pos="{nut_pos[0]:.6f} {nut_pos[1]:.6f} {nut_pos[2]:.6f}" quat="{nut_quat}">\n'
               f'<freejoint name="nut_free"/>\n' + "\n".join(nut_geoms) + "\n</body>\n")

    # SO-100 robot arm XML matching our EXACT calibrated FK:
    #   pan = -deg2rad(j0 + dj0) around +Z at (0, -0.0452, 0), forward=-Y
    #   shoulder_lift axis: +X (in pan=0 frame, e_lat = (+1, 0, 0)), at (0, -0.0452-0.0306, 0.1190)
    #   Link 1 length 0.11600 along +u/-Y at th1 = j1 + dj1 - 13.967791 deg (rotating around +X tilts -Y toward +Z by -th1!)
    #   WAIT: check right-hand rule around +X:
    #     Rx(phi) @ [0, -1, 0] = [0, -cos(phi), -sin(phi)]!
    #     So to tilt forward (-Y) UPWARD (+Z) by th1, angle around +X is -th1!
    #     And at pan=0, rotating around +Z by `pan` takes [0, -1, 0] -> [sin(pan), -cos(pan), 0]!
    #     That matches our FK 100% EXACTLY!!
    # Let's double check wrist_roll:
    #   In wrist frame (local -Y = forward toward tips, +X = e_lat, +Z = e_up):
    #   Wait: in our FK, e_fwd = [0, -1, 0] (at pan=0, th3=0), e_lat = [1, 0, 0], e_up = cross(e_lat, e_fwd) = [0, 0, -1]?
    #   Check: [1,0,0] x [0,-1,0] = [0,0,-1]. Yes! So -e_up = [0,0,1]!
    #   When wrist_roll rotates around local -Y (e_fwd) by `wr = deg2rad(-j4 + wr_off)`:
    #     axis="0 -1 0" angle `wr` maps local +Z to cos(wr)*Z + sin(wr)*X -> matches our exact jaw opening direction!
    #   Let's verify at dev/1 f=0: wr_deg = -(-82.97) + 87.50 = 170.5 deg ~ 180 deg!
    #   At wr ~ 180 deg, jaws open along local Z (vertical in image, tilted by th3!) —
    #   WAIT! Look at dev/1 f=0 (`jaw_open.png`): the jaws open vertically/diagonally! FIXED jaw is lower (toward -Z), MOVING jaw is upper (toward +Z)!
    #   AND at dev/1 f=65 (wr ~ 0 or 180? Wait: dev/1 f=65 let's check!) — we'll verify exact jaw overlay on frame 0 and frame 74 immediately!

    L_jaw = p["L_jaw"]
    jt = p["jaw_half_thick_tip"]
    # Jaw base (pivot of moving jaw) is L_jaw behind the tip midpoint along -Y
    L_w2j = 0.160101 + p.get("dL3", 0.0) - L_jaw
    # Fixed jaw sits at z = -jt (inner face at z = 0) at tip, extending backward along +Y to jaw base
    # Moving jaw pivots around x-axis at (0, 0, +jt) (so when q_grip = 0, inner face is at z = 0, touching fixed jaw!)
    # Check angle sign in XML: joint axis="1 0 0" rotates [0, -1, 0] to [0, -cos(q), -sin(q)].
    # To swing moving jaw tip (at [0, -L_jaw, 0]) toward +Z (UP/OUTWARD when q > 0), use axis="-1 0 0"!

    air_visc = float(p.get("air_visc", 0.0))
    air_attr = f' viscosity="{air_visc:.5f}" density="1.2"' if air_visc > 0.0 else ""
    tex_dir = os.path.dirname(os.path.abspath(__file__))
    granite_tex_path = os.path.join(tex_dir, "granite_tex.png")
    paper_tex_path = os.path.join(tex_dir, "paper_tex.png")
    if os.path.exists(granite_tex_path):
        granite_asset = (
            f'<texture name="granite_tex" type="2d" file="{granite_tex_path}"/>'
            f'<material name="granite" texture="granite_tex" texrepeat="6 6" reflectance="0.0" specular="0.08" roughness="0.75"/>'
        )
    else:
        granite_asset = (
            '<texture name="granite_tex" type="2d" builtin="flat" width="128" height="128" '
            'rgb1="0.46 0.45 0.43" rgb2="0.34 0.33 0.32" mark="random" markrgb="0.16 0.15 0.15"/>'
            '<material name="granite" texture="granite_tex" texrepeat="24 24" reflectance="0.0" specular="0.08" roughness="0.75"/>'
        )
    if os.path.exists(paper_tex_path):
        paper_asset = (
            f'<texture name="paper_tex" type="2d" file="{paper_tex_path}"/>'
            f'<material name="paper_mat" texture="paper_tex" reflectance="0.0" specular="0.02" roughness="0.95"/>'
        )
    else:
        paper_asset = '<material name="paper_mat" rgba="0.70 0.70 0.72 1" reflectance="0.0" specular="0.02" roughness="0.95"/>'

    xml = f"""<mujoco model="so100_rope">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{p['timestep']}" integrator="implicitfast"{air_attr} gravity="0 0 -9.81"
          iterations="{p['mj_iterations']}" tolerance="1e-7" noslip_iterations="{p['mj_noslip']}"/>
  <size memory="64M"/>

  <default>
    <geom solref="{p.get('rope_solref', '0.004 1.0')}" solimp="{p.get('solimp', '0.98 0.995 0.0005')}" density="100"/>
    <joint damping="0.01"/>
  </default>

  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.88 0.89 0.90" rgb2="0.72 0.73 0.74" width="128" height="128"/>
    {granite_asset}
    {paper_asset}
    <material name="robot_white" rgba="0.90 0.90 0.87 1" specular="0.15" roughness="0.5"/>
    <material name="robot_black" rgba="0.11 0.11 0.12 1" specular="0.2" roughness="0.6"/>
    <material name="robot_green" rgba="0.38 0.50 0.14 1" specular="0.05" roughness="0.8"/>
    <material name="robot_teal" rgba="0.12 0.50 0.30 1" specular="0.1" roughness="0.5"/>
  </asset>

  <worldbody>
    <light pos="-0.25 -0.35 0.9" dir="0.25 0.25 -0.94" diffuse="0.56 0.56 0.55" ambient="0.36 0.36 0.36" castshadow="true"/>
    <light pos="0.35 -0.10 0.7" dir="-0.35 -0.10 -0.93" diffuse="0.22 0.22 0.24" castshadow="false"/>

    <camera name="main" pos="{cam_pos[0]:.6f} {cam_pos[1]:.6f} {cam_pos[2]:.6f}"
            xyaxes="{' '.join(f'{v:.6f}' for v in xyaxes)}" fovy="{fovy:.4f}"/>
    <camera name="novel" pos="0.30 -0.66 0.42"
            xyaxes="0.82 0.57 0.0  -0.34 0.49 0.80" fovy="46"/>

    <!-- Granite table plane at z=0 (priority 0: rope uses mu_table_rope; nut priority=1 overrides table->nut to mu_nut_rope) -->
    <geom name="table" type="plane" size="0.8 0.8 0.01" material="granite"
          contype="4" conaffinity="3" priority="0" friction="{p.get('mu_table_nut', 0.25):.3f} 0.005 0.001" condim="4"/>

    <!-- Backsplash wall (visual only) -->
    <geom name="backsplash" type="box" pos="0.36 -0.25 0.055" size="0.015 0.55 0.055"
          material="granite" contype="0" conaffinity="0"/>
    <geom name="back_wall" type="box" pos="0.40 -0.25 0.25" size="0.01 0.7 0.25"
          rgba="0.88 0.88 0.87 1" contype="0" conaffinity="0"/>

    <!-- Loose-leaf paper (visual only, table handles flat contact) -->
    <geom name="paper" type="box" pos="{paper_cen[0]:.6f} {paper_cen[1]:.6f} 0.00015"
          quat="{paper_quat}" size="{0.5*W:.5f} {0.5*L_p:.5f} 0.00015"
          material="paper_mat" contype="0" conaffinity="0"/>

    <!-- SO-100 Robot Arm (exact calibrated FK: horizontal links 0.11600, 0.13500, 0.160101) -->
    <body name="base" pos="0 0 0">
      <geom type="box" pos="0 -0.02 0.020" size="0.048 0.058 0.020" material="robot_white" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 -0.068 0.005" size="0.058 0.012 0.005" material="robot_teal" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 0.028 0.005" size="0.058 0.012 0.005" material="robot_teal" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 -0.0452 0.058" size="0.022 0.026 0.026" material="robot_white" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 -0.0452 0.066" size="0.015 0.018 0.018" material="robot_black" contype="0" conaffinity="0"/>

      <body name="shoulder_pan" pos="0 -0.0452 0.088">
        <joint name="j_pan" type="hinge" axis="0 0 1" armature="0.005" damping="0.1"/>
        <geom type="box" pos="0 -0.015 0.024" size="0.022 0.028 0.028" material="robot_white" contype="0" conaffinity="0"/>
        <geom type="box" pos="0 -0.0306 0.031" size="0.016 0.018 0.018" material="robot_black" contype="0" conaffinity="0"/>

        <body name="shoulder_lift" pos="0 -0.0306 0.031">
          <joint name="j_lift" type="hinge" axis="-1 0 0" armature="0.005" damping="0.1"/>
          <geom type="capsule" fromto="0 0 0 0 -0.11600 0" size="0.017" material="robot_white" contype="0" conaffinity="0"/>
          <geom type="box" pos="0 -0.058 0" size="0.019 0.054 0.017" material="robot_white" contype="0" conaffinity="0"/>

          <body name="elbow_flex" pos="0 -0.11600 0">
            <joint name="j_elbow" type="hinge" axis="1 0 0" armature="0.005" damping="0.1"/>
            <geom type="box" pos="0 0 0" size="0.018 0.018 0.018" material="robot_black" contype="0" conaffinity="0"/>
            <geom type="capsule" fromto="0 0 0 0 -0.13500 0" size="0.016" material="robot_white" contype="0" conaffinity="0"/>
            <geom type="box" pos="0 -0.0675 0" size="0.018 0.064 0.016" material="robot_white" contype="0" conaffinity="0"/>

            <body name="wrist_flex" pos="0 -0.13500 0">
              <joint name="j_wflex" type="hinge" axis="1 0 0" armature="0.003" damping="0.05"/>
              <geom type="box" pos="0 -0.020 0" size="0.020 0.026 0.018" material="robot_white" contype="0" conaffinity="0"/>
              <geom type="box" pos="0 -0.036 0" size="0.015 0.016 0.016" material="robot_black" contype="0" conaffinity="0"/>

              <body name="wrist_roll" pos="0 {-L_w2j:.5f} 0">
                <joint name="j_wroll" type="hinge" axis="0 -1 0" armature="0.002" damping="0.03"/>
                <!-- Gripper housing & STS3215 servo -->
                <geom type="box" pos="0 0.026 0" size="0.020 0.024 0.018" material="robot_white" contype="0" conaffinity="0"/>
                <geom type="box" pos="0 0.010 0.012" size="0.015 0.020 0.014" material="robot_black" contype="0" conaffinity="0"/>

                <!-- Fixed Jaw (inner gripping face at z=0, extending along -Y to tip at y=-L_jaw) -->
                <geom name="jaw_fixed_col" type="box"
                      pos="0 {-0.5*L_jaw:.5f} {-0.003:.5f}"
                      size="{p.get('jaw_half_w', 0.012):.5f} {0.5*L_jaw:.5f} 0.003"
                      contype="8" conaffinity="3" priority="2"
                      friction="{p['mu_jaw_rope']:.3f} 0.03 0.01" condim="6"
                      material="robot_white" group="0"/>
                <!-- Rounded fixed tip pad & SO-100 gripping ridges (teeth) -->
                <geom name="jaw_fixed_tip" type="capsule"
                      fromto="-{p.get('jaw_half_w', 0.012)-0.002:.5f} {-L_jaw + 0.002:.5f} {-0.0018:.5f} {p.get('jaw_half_w', 0.012)-0.002:.5f} {-L_jaw + 0.002:.5f} {-0.0018:.5f}"
                      size="0.0022" contype="8" conaffinity="3" priority="2"
                      friction="{p['mu_jaw_rope']:.3f} 0.03 0.01" condim="6"
                      material="robot_white" group="0"/>
                <geom type="capsule" fromto="-{p.get('jaw_half_w', 0.012)-0.001:.5f} {-L_jaw + 0.009:.5f} -0.0008 {p.get('jaw_half_w', 0.012)-0.001:.5f} {-L_jaw + 0.009:.5f} -0.0008"
                      size="0.0012" contype="8" conaffinity="3" priority="2" friction="{p['mu_jaw_rope']:.3f} 0.03 0.01" condim="6" material="robot_white" group="0"/>
                <geom type="capsule" fromto="-{p.get('jaw_half_w', 0.012)-0.001:.5f} {-L_jaw + 0.017:.5f} -0.0008 {p.get('jaw_half_w', 0.012)-0.001:.5f} {-L_jaw + 0.017:.5f} -0.0008"
                      size="0.0012" contype="8" conaffinity="3" priority="2" friction="{p['mu_jaw_rope']:.3f} 0.03 0.01" condim="6" material="robot_white" group="0"/>
                <geom type="capsule" fromto="-{p.get('jaw_half_w', 0.012)-0.001:.5f} {-L_jaw + 0.025:.5f} -0.0008 {p.get('jaw_half_w', 0.012)-0.001:.5f} {-L_jaw + 0.025:.5f} -0.0008"
                      size="0.0012" contype="8" conaffinity="3" priority="2" friction="{p['mu_jaw_rope']:.3f} 0.03 0.01" condim="6" material="robot_white" group="0"/>
                <!-- Tapered outer wedge & green tape on fixed jaw -->
                <geom type="box" pos="0 {-0.38*L_jaw:.5f} {-0.0095:.5f}" euler="0.12 0 0"
                      size="{p.get('jaw_half_w', 0.012)+0.0002:.5f} {0.36*L_jaw:.5f} 0.0045" contype="0" conaffinity="0" material="robot_white"/>
                <geom type="box" pos="{p.get('jaw_half_w', 0.012)+0.0010:.5f} {-0.48*L_jaw:.5f} {-0.0075:.5f}" euler="0.12 0 0"
                      size="0.0005 {0.32*L_jaw:.5f} 0.0035" contype="0" conaffinity="0" material="robot_green"/>
                <geom type="box" pos="-{p.get('jaw_half_w', 0.012)+0.0010:.5f} {-0.48*L_jaw:.5f} {-0.0075:.5f}" euler="0.12 0 0"
                      size="0.0005 {0.32*L_jaw:.5f} 0.0035" contype="0" conaffinity="0" material="robot_green"/>

                <!-- Moving Jaw (pivots at y=0, z=0 around axis -X so q>0 swings tip toward +Z!) -->
                <body name="moving_jaw" pos="0 0 0">
                  <joint name="j_grip" type="hinge" axis="-1 0 0" range="0 1.2" armature="0.001" damping="0.02"/>
                  <geom name="jaw_mov_col" type="box"
                        pos="0 {-0.5*L_jaw:.5f} {0.003:.5f}"
                        size="{p.get('jaw_half_w', 0.012):.5f} {0.5*L_jaw:.5f} 0.003"
                        contype="8" conaffinity="3" priority="2"
                        friction="{p['mu_jaw_rope']:.3f} 0.03 0.01" condim="6"
                        material="robot_white" group="0"/>
                  <geom name="jaw_mov_tip" type="capsule"
                        fromto="-{p.get('jaw_half_w', 0.012)-0.002:.5f} {-L_jaw + 0.002:.5f} {0.0018:.5f} {p.get('jaw_half_w', 0.012)-0.002:.5f} {-L_jaw + 0.002:.5f} {0.0018:.5f}"
                        size="0.0022" contype="8" conaffinity="3" priority="2"
                        friction="{p['mu_jaw_rope']:.3f} 0.03 0.01" condim="6"
                        material="robot_white" group="0"/>
                  <geom type="capsule" fromto="-{p.get('jaw_half_w', 0.012)-0.001:.5f} {-L_jaw + 0.009:.5f} 0.0008 {p.get('jaw_half_w', 0.012)-0.001:.5f} {-L_jaw + 0.009:.5f} 0.0008"
                        size="0.0012" contype="8" conaffinity="3" priority="2" friction="{p['mu_jaw_rope']:.3f} 0.03 0.01" condim="6" material="robot_white" group="0"/>
                  <geom type="capsule" fromto="-{p.get('jaw_half_w', 0.012)-0.001:.5f} {-L_jaw + 0.017:.5f} 0.0008 {p.get('jaw_half_w', 0.012)-0.001:.5f} {-L_jaw + 0.017:.5f} 0.0008"
                        size="0.0012" contype="8" conaffinity="3" priority="2" friction="{p['mu_jaw_rope']:.3f} 0.03 0.01" condim="6" material="robot_white" group="0"/>
                  <geom type="capsule" fromto="-{p.get('jaw_half_w', 0.012)-0.001:.5f} {-L_jaw + 0.025:.5f} 0.0008 {p.get('jaw_half_w', 0.012)-0.001:.5f} {-L_jaw + 0.025:.5f} 0.0008"
                        size="0.0012" contype="8" conaffinity="3" priority="2" friction="{p['mu_jaw_rope']:.3f} 0.03 0.01" condim="6" material="robot_white" group="0"/>
                  <geom type="box" pos="0 {-0.38*L_jaw:.5f} {0.0095:.5f}" euler="-0.12 0 0"
                        size="{p.get('jaw_half_w', 0.012)+0.0002:.5f} {0.36*L_jaw:.5f} 0.0045" contype="0" conaffinity="0" material="robot_white"/>
                  <geom type="box" pos="{p.get('jaw_half_w', 0.012)+0.0010:.5f} {-0.48*L_jaw:.5f} {0.0075:.5f}" euler="-0.12 0 0"
                        size="0.0005 {0.32*L_jaw:.5f} 0.0035" contype="0" conaffinity="0" material="robot_green"/>
                  <geom type="box" pos="-{p.get('jaw_half_w', 0.012)+0.0010:.5f} {-0.48*L_jaw:.5f} {0.0075:.5f}" euler="-0.12 0 0"
                        size="0.0005 {0.32*L_jaw:.5f} 0.0035" contype="0" conaffinity="0" material="robot_green"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- Deformable knotted rope (chain of capsules with ball joints & bending stiffness) -->
    {rope_xml}

    <!-- Heavy sliding hex nut (free rigid body constrained around the rope purely by contact!) -->
    {nut_xml}
  </worldbody>

  <actuator>
    <position name="a_pan"   joint="j_pan"   kp="{p['arm_kp']}" kv="{p['arm_kv']}" forcerange="-40 40"/>
    <position name="a_lift"  joint="j_lift"  kp="{p['arm_kp']}" kv="{p['arm_kv']}" forcerange="-40 40"/>
    <position name="a_elbow" joint="j_elbow" kp="{p['arm_kp']}" kv="{p['arm_kv']}" forcerange="-40 40"/>
    <position name="a_wflex" joint="j_wflex" kp="{p['arm_kp']}" kv="{p['arm_kv']}" forcerange="-30 30"/>
    <position name="a_wroll" joint="j_wroll" kp="{p['arm_kp']}" kv="{p['arm_kv']}" forcerange="-20 20"/>
    <position name="a_grip"  joint="j_grip"  kp="{p['grip_kp']}" kv="{p['grip_kv']}"
              forcerange="{-p['jaw_force']} {p['jaw_force']}"/>
  </actuator>
</mujoco>
"""
    return xml


def joints_to_ctrl(j_deg, grip, p):
    dj = p["dj"]
    # Match our exact calibrated SO-100 FK:
    #   pan = -deg2rad(j0 + dj0)  (axis = +Z => q_pan = -deg2rad(j0 + dj0))
    #   th1 = deg2rad(j1 + dj1 - 13.967791)  (axis = -X => q_lift = th1)
    #   rel2 = deg2rad(j2 + dj2 - 16.175625) (axis = +X => q_elbow = rel2)
    #   rel3 = deg2rad(j3 + dj3 + 2.207834)  (axis = +X => q_wflex = rel3)
    #   wr   = deg2rad(-j4 + wr_off)         (axis = -Y => q_wroll = wr)
    #   grip = max(0, deg2rad(a_deg * (grip - g_closed)))
    q_pan   = -np.deg2rad(j_deg[0] + dj[0])
    q_lift  =  np.deg2rad(j_deg[1] + dj[1] - 13.967791)
    q_elbow =  np.deg2rad(j_deg[2] + dj[2] - 16.175625)
    q_wflex =  np.deg2rad(j_deg[3] + dj[3] + 2.207834)
    q_wroll =  np.deg2rad(-j_deg[4] + p["wr_off_deg"])
    q_grip  =  max(0.0, np.deg2rad(p["grip_a_deg"] * (grip - p["g_closed"])))
    return np.array([q_pan, q_lift, q_elbow, q_wflex, q_wroll, q_grip], dtype=np.float64)


# ---------------------------------------------------------------------------
# Run simulation & produce masks.npz (+ optional camera.mp4, novel.mp4)
# ---------------------------------------------------------------------------
def write_video(path, frames_rgb, fps=10):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    import subprocess
    h, w = frames_rgb[0].shape[:2]
    cmd = [
        ffmpeg, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "fast", "-crf", "22", path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for fr in frames_rgb:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()


def run_sim(in_dir, out_dir, render=False, params=None):
    t_start = time.time()
    p = load_params() if params is None else params
    os.makedirs(out_dir, exist_ok=True)

    first_bgr = cv2.imread(os.path.join(in_dir, "first.png"))
    mask_u8 = cv2.imread(os.path.join(in_dir, "mask_rope.png"), cv2.IMREAD_GRAYSCALE)
    rob = np.load(os.path.join(in_dir, "robot.npz"))
    ts = rob["t"].astype(np.float64)
    joints = rob["joints"].astype(np.float64)
    gripper = rob["gripper"].astype(np.float64)
    n_frames = len(ts)

    # Fit start state purely from IN/first.png + IN/mask_rope.png
    nodes3, s_bead = fit_start_state(first_bgr, mask_u8, p)
    xml = build_xml(nodes3, s_bead, p)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    # Initialize robot arm at frame 0 pose
    c0 = joints_to_ctrl(joints[0], gripper[0], p)
    j_names = ["j_pan", "j_lift", "j_elbow", "j_wflex", "j_wroll", "j_grip"]
    for i, jn in enumerate(j_names):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        data.qpos[model.jnt_qposadr[jid]] = c0[i]
    data.ctrl[:] = c0
    mujoco.mj_forward(model, data)

    # Brief physics settle under gravity with robot held at frame 0
    dt = model.opt.timestep
    n_settle = int(round(p["settle_s"] / dt))
    for _ in range(n_settle):
        data.ctrl[:] = c0
        mujoco.mj_step(model, data)

    # Identify rope + nut geom IDs for segmentation mask
    rope_geom_ids = set()
    for gid in range(model.ngeom):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        if nm is not None and (nm.startswith("rv_") or nm.startswith("nut_v")):
            rope_geom_ids.add(gid)
    rope_lut = np.zeros(model.ngeom + 1, dtype=bool)
    for gid in rope_geom_ids:
        rope_lut[gid] = True

    # Setup MuJoCo renderer (group 0 = visual geoms only!)
    vopt = mujoco.MjvOption()
    vopt.geomgroup[:] = 0
    vopt.geomgroup[0] = 1
    renderer = mujoco.Renderer(model, height=480, width=640)

    masks = np.zeros((n_frames, 480, 640), dtype=bool)
    cam_frames = [] if render else None
    nov_frames = [] if render else None

    def capture_frame():
        # Segmentation mask for visible rope + nut (exact 3D occlusion by robot!)
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera="main", scene_option=vopt)
        seg = renderer.render()
        renderer.disable_segmentation_rendering()
        obj_id = seg[:, :, 0]
        obj_type = seg[:, :, 1]
        is_geom = (obj_type == mujoco.mjtObj.mjOBJ_GEOM)
        valid = is_geom & (obj_id >= 0) & (obj_id < model.ngeom)
        m = np.zeros((480, 640), dtype=bool)
        m[valid] = rope_lut[obj_id[valid]]
        if render:
            renderer.update_scene(data, camera="main", scene_option=vopt)
            cam_frames.append(renderer.render().copy())
            renderer.update_scene(data, camera="novel", scene_option=vopt)
            nov_frames.append(renderer.render().copy())
        return m

    # Frame 0
    masks[0] = capture_frame()

    # Step through recorded robot motion using linear interpolation of joints & gripper
    for fi in range(1, n_frames):
        t0, t1 = ts[fi - 1], ts[fi]
        dt_f = max(1e-6, t1 - t0)
        n_sub = max(1, int(round(dt_f / dt)))
        c_prev = joints_to_ctrl(joints[fi - 1], gripper[fi - 1], p)
        c_next = joints_to_ctrl(joints[fi], gripper[fi], p)
        for s in range(1, n_sub + 1):
            frac = s / n_sub
            data.ctrl[:] = (1.0 - frac) * c_prev + frac * c_next
            mujoco.mj_step(model, data)
        masks[fi] = capture_frame()

    renderer.close()

    np.savez_compressed(os.path.join(out_dir, "masks.npz"), rope=masks)
    if render:
        write_video(os.path.join(out_dir, "camera.mp4"), cam_frames, fps=10)
        write_video(os.path.join(out_dir, "novel.mp4"), nov_frames, fps=10)
    elapsed = time.time() - t_start
    return elapsed, masks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()
    elapsed, _ = run_sim(args.in_dir, args.out_dir, render=args.render)
    print(f"Done in {elapsed:.2f}s -> {args.out_dir}")


if __name__ == "__main__":
    main()
