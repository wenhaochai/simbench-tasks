#!/usr/bin/env python3
"""Pure-physics 3D simulator for SO-101 elastic band manipulation.

Usage:
    python sim.py IN OUT [--render]

All band motion arises solely from MuJoCo rigid-deformable contact, friction,
gravity, and 2D elastic shell (membrane + bending) forces.
"""

import os
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np


# ---------------------------------------------------------------------------
# Calibrated camera intrinsics / extrinsics & 3D scene geometry (robot base frame)
# ---------------------------------------------------------------------------
F_CAM = 836.093346827733
CX = 320.0
CY = 240.0
K1 = -0.36283721087548154
RVEC = np.array([1.9980124086671947, 2.224209016723927, -0.13584150929293817], dtype=np.float64)
TVEC = np.array([0.016636463840620185, -0.22850879186390566, 0.5614353559767724], dtype=np.float64)
R_CAM, _ = cv2.Rodrigues(RVEC)
CAM_POS = -R_CAM.T @ TVEC

PILLAR_YAW = 0.09878563566287905
PILLAR_PITCH = 0.01815142422074103
PILLAR_L_STEM = 0.0528
PILLAR_T_CAP = 0.0126
PILLAR_R_STEM = 0.0110
PILLAR_R_CAP = 0.0173
PILLAR_BASES = (
    np.array([0.3617, -0.0597, -0.0134], dtype=np.float64),
    np.array([0.3684, -0.0146, 0.0960], dtype=np.float64),
    np.array([0.3558, 0.0874, 0.0556], dtype=np.float64),
)

# Shared physical parameters (never branched on episode or gripper opening)
CFG = {
    "dt": 0.002,
    "N": 56,
    "M": 3,
    "z_table": -0.068,
    "w_ribbon": 0.016,
    "r_flex": 0.0014,
    "r_core": 0.0080,
    "jaw_half_gap": 0.0008,
    "t_jaw": 0.0020,
    "h_jaw": 0.0090,
    "x_tip": 0.102,
    "y_mid": 0.015,
    "z_jaw": 0.010,
    "tooth_r": 0.0015,
    "tooth_protrude": 0.0005,
    "mass": 0.003,
    "young": 3.5e4,
    "thickness": 0.0065,
    "damp": 0.12,
    "mu_band": 0.20,
    "mu_table": 0.45,
    "mu_pillar": 3.5,
    "mu_jaw": 15.0,
    "solref": "0.004 1",
    "jaw_solref": "0.0015 1",
    "grip_zero": 4.0,
    "grip_scale": 1.15,
    "grip_zero_p": 10.0,
    "grip_scale_p": 0.55,
    "grip_kp": 80.0,
    "grip_fmax": 15.0,
    "grip_kp_p": 300.0,
    "grip_fmax_p": 50.0,
    "target_perim": 0.390,
}


# ---------------------------------------------------------------------------
# Camera distortion & first-frame 3D band loop extraction
# ---------------------------------------------------------------------------
def undistort_pts(pts: np.ndarray) -> np.ndarray:
    xd = (pts[:, 0] - CX) / F_CAM
    yd = (pts[:, 1] - CY) / F_CAM
    x, y = xd.copy(), yd.copy()
    for _ in range(8):
        rad = 1.0 + K1 * (x * x + y * y)
        x = xd / rad
        y = yd / rad
    return np.column_stack([x * F_CAM + CX, y * F_CAM + CY])


def unproject_to_z(uv: np.ndarray, z_plane: float) -> np.ndarray:
    uv_u = undistort_pts(uv)
    d_cam = np.column_stack([(uv_u[:, 0] - CX) / F_CAM, (uv_u[:, 1] - CY) / F_CAM, np.ones(len(uv))])
    d_w = (R_CAM.T @ d_cam.T).T
    t = (z_plane - CAM_POS[2]) / d_w[:, 2]
    return CAM_POS[None, :] + t[:, None] * d_w


def make_distort_remap(ren_w: int, ren_h: int, ren_f: float) -> tuple[np.ndarray, np.ndarray]:
    uu, vv = np.meshgrid(np.arange(640, dtype=np.float32), np.arange(480, dtype=np.float32))
    pts = np.column_stack([uu.ravel(), vv.ravel()]).astype(np.float64)
    uv_u = undistort_pts(pts)
    map_x = ((uv_u[:, 0] - CX) / F_CAM * ren_f + ren_w / 2.0).reshape(480, 640).astype(np.float32)
    map_y = ((uv_u[:, 1] - CY) / F_CAM * ren_f + ren_h / 2.0).reshape(480, 640).astype(np.float32)
    return map_x, map_y


def _resample_closed(pts: np.ndarray, n_out: int) -> tuple[np.ndarray, float]:
    d = np.linalg.norm(np.diff(np.vstack([pts, pts[:1]]), axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(d)])
    total_len = float(s[-1])
    t_new = np.linspace(0.0, total_len, n_out, endpoint=False)
    p_wrap = np.vstack([pts, pts[:1]])
    return np.column_stack([np.interp(t_new, s, p_wrap[:, k]) for k in range(pts.shape[1])]), total_len


def _resample_open(pts: np.ndarray, n_out: int) -> np.ndarray:
    d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(d)])
    if s[-1] < 1e-9:
        return np.repeat(pts[:1], n_out, axis=0)
    t_new = np.linspace(0.0, s[-1], n_out)
    return np.column_stack([np.interp(t_new, s, pts[:, k]) for k in range(pts.shape[1])])


def _arc_centerline_from_contour(cnt_uv: np.ndarray, n_out: int = 120) -> np.ndarray:
    c_uv, _ = _resample_closed(cnt_uv, 400)
    k = 12
    v_in = c_uv - np.roll(c_uv, k, 0)
    v_in /= np.linalg.norm(v_in, axis=1, keepdims=True) + 1e-9
    v_out = np.roll(c_uv, -k, 0) - c_uv
    v_out /= np.linalg.norm(v_out, axis=1, keepdims=True) + 1e-9
    turn = np.sum(v_in * v_out, axis=1)
    idx1 = int(np.argmin(turn))
    dists_idx = np.minimum(np.abs(np.arange(400) - idx1), 400 - np.abs(np.arange(400) - idx1))
    turn2 = turn.copy()
    turn2[dists_idx < 50] = 10.0
    idx2 = int(np.argmin(turn2))
    if idx1 > idx2:
        idx1, idx2 = idx2, idx1
    side1 = c_uv[idx1 : idx2 + 1]
    side2 = np.vstack([c_uv[idx2:], c_uv[: idx1 + 1]])[::-1]
    mid = 0.5 * (_resample_open(side1, n_out) + _resample_open(side2, n_out))
    for _ in range(4):
        mid[1:-1] = 0.25 * mid[:-2] + 0.5 * mid[1:-1] + 0.25 * mid[2:]
    return mid


def _hermite_bridge(
    p_a: np.ndarray,
    t_a: np.ndarray,
    p_b: np.ndarray,
    t_b: np.ndarray,
    need_len: float | None = None,
    n_pts: int = 28,
) -> np.ndarray:
    gap_d = float(np.linalg.norm(p_b - p_a))
    u = np.linspace(0.0, 1.0, n_pts + 2)[1:-1]
    alphas = np.linspace(0.5, 3.0, 50) if need_len is not None else [1.0]
    best = None
    for alpha in alphas:
        br = (
            (2 * u**3 - 3 * u**2 + 1)[:, None] * p_a
            + (u**3 - 2 * u**2 + u)[:, None] * (t_a * gap_d * alpha)
            + (-2 * u**3 + 3 * u**2)[:, None] * p_b
            + (u**3 - u**2)[:, None] * (t_b * gap_d * alpha)
        )
        best = br
        if need_len is not None:
            br_len = float(np.linalg.norm(np.diff(np.vstack([p_a, br, p_b]), axis=0), axis=1).sum())
            if br_len >= need_len:
                break
    return best


def extract_band_loop_3d(
    mask_bool: np.ndarray,
    z_mid: float,
    n_verts: int = 56,
    target_perim: float = 0.390,
) -> tuple[np.ndarray, float]:
    """Reconstruct closed 3D ribbon centerline on the table plane from first-frame mask."""
    m = (mask_bool > 0).astype(np.uint8)
    m_clean = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(m_clean)
    keep = [i for i in range(1, n_cc) if stats[i, cv2.CC_STAT_AREA] >= 150]
    if not keep:
        if n_cc <= 1:
            # Fallback circle on board if mask is empty
            ang = np.linspace(0, 2 * np.pi, n_verts, endpoint=False)
            r = target_perim / (2 * np.pi)
            return np.column_stack([0.20 + r * np.cos(ang), 0.02 + r * np.sin(ang), np.full(n_verts, z_mid)]), target_perim
        keep = [int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1]
    keep.sort(key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True)

    m_main = (labels == keep[0]).astype(np.uint8)
    cnts, hier = cv2.findContours(m_main, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    outer_idx = max(range(len(cnts)), key=lambda i: cv2.contourArea(cnts[i]))
    hole_idx = None
    if hier is not None:
        c = hier[0, outer_idx, 2]
        best_a = 0.0
        while c != -1:
            a = cv2.contourArea(cnts[c])
            if a > best_a and a > 1200:
                best_a = a
                hole_idx = c
            c = hier[0, c, 0]

    if hole_idx is not None:
        outer_uv = cnts[outer_idx][:, 0, :].astype(float)
        inner_uv = cnts[hole_idx][:, 0, :].astype(float)
        outer_s, _ = _resample_closed(outer_uv, 200)
        dists = np.linalg.norm(outer_s[:, None, :] - inner_uv[None, :, :], axis=2)
        near_in = inner_uv[np.argmin(dists, axis=1)]
        mid_uv = 0.5 * (outer_s + near_in)
        for _ in range(3):
            mid_uv = 0.25 * np.roll(mid_uv, -1, 0) + 0.5 * mid_uv + 0.25 * np.roll(mid_uv, 1, 0)
        p3 = unproject_to_z(mid_uv, z_mid)
        pts3d, perim = _resample_closed(p3, n_verts)
    elif len(keep) == 1:
        mid_open = _arc_centerline_from_contour(cnts[outer_idx][:, 0, :].astype(float), 150)
        p3_open = unproject_to_z(mid_open, z_mid)
        t_end = p3_open[-1] - p3_open[-10]
        t_end /= np.linalg.norm(t_end) + 1e-9
        t_start = p3_open[9] - p3_open[0]
        t_start /= np.linalg.norm(t_start) + 1e-9
        gap_d = float(np.linalg.norm(p3_open[0] - p3_open[-1]))
        vis_len = float(np.linalg.norm(np.diff(p3_open, axis=0), axis=1).sum())
        need_len = max(gap_d * 1.05, target_perim - vis_len)
        br = _hermite_bridge(p3_open[-1], t_end, p3_open[0], t_start, need_len=need_len)
        pts3d, perim = _resample_closed(np.vstack([p3_open, br]), n_verts)
    else:
        arcs = []
        for cid in keep[:4]:
            mc = (labels == cid).astype(np.uint8)
            cs, _ = cv2.findContours(mc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not cs:
                continue
            c_big = max(cs, key=cv2.contourArea)[:, 0, :].astype(float)
            arcs.append(unproject_to_z(_arc_centerline_from_contour(c_big, 80), z_mid))
        ordered = [arcs[0]]
        rem = arcs[1:]
        while rem:
            tail = ordered[-1][-1]
            best_i, best_rev, best_d = 0, False, 1e9
            for i, a in enumerate(rem):
                d0 = float(np.linalg.norm(a[0] - tail))
                d1 = float(np.linalg.norm(a[-1] - tail))
                if d0 < best_d:
                    best_d, best_i, best_rev = d0, i, False
                if d1 < best_d:
                    best_d, best_i, best_rev = d1, i, True
            nxt = rem.pop(best_i)
            ordered.append(nxt[::-1] if best_rev else nxt)
        pieces = []
        for i, a in enumerate(ordered):
            pieces.append(a)
            b = ordered[(i + 1) % len(ordered)]
            k = min(8, len(a) - 1)
            t_a = a[-1] - a[-1 - k]
            t_a /= np.linalg.norm(t_a) + 1e-9
            k2 = min(8, len(b) - 1)
            t_b = b[k2] - b[0]
            t_b /= np.linalg.norm(t_b) + 1e-9
            pieces.append(_hermite_bridge(a[-1], t_a, b[0], t_b, need_len=None, n_pts=20))
        pts3d, perim = _resample_closed(np.vstack(pieces), n_verts)

    area2 = float(np.sum(pts3d[:, 0] * np.roll(pts3d[:, 1], -1) - np.roll(pts3d[:, 0], -1) * pts3d[:, 1]))
    if area2 < 0:
        pts3d = pts3d[::-1].copy()
    return pts3d, perim


# ---------------------------------------------------------------------------
# MuJoCo scene builder & procedural textures
# ---------------------------------------------------------------------------
def build_scene_xml(pts_band_xy: np.ndarray, cfg: dict) -> tuple[str, int, int]:
    z_table = cfg["z_table"]
    w_rib = cfg["w_ribbon"]
    r_flex = cfg["r_flex"]
    n_loop = len(pts_band_xy)
    m_rows = cfg["M"]

    verts, faces = [], []
    z0 = z_table + r_flex + 0.0002
    zs = np.linspace(z0, z0 + w_rib, m_rows)
    for i in range(n_loop):
        x, y = pts_band_xy[i, 0], pts_band_xy[i, 1]
        for r in range(m_rows):
            verts.append(f"{x:.5f} {y:.5f} {zs[r]:.5f}")
        j = (i + 1) % n_loop
        for r in range(m_rows - 1):
            a = m_rows * i + r
            b = m_rows * i + r + 1
            c = m_rows * j + r
            d_i = m_rows * j + r + 1
            faces.append(f"{a} {c} {b} {b} {c} {d_i}")

    ax = np.array(
        [
            -np.cos(PILLAR_PITCH) * np.cos(PILLAR_YAW),
            -np.cos(PILLAR_PITCH) * np.sin(PILLAR_YAW),
            np.sin(PILLAR_PITCH),
        ],
        dtype=np.float64,
    )
    pil_xml = []
    for k, b in enumerate(PILLAR_BASES):
        p_stem_end = b + PILLAR_L_STEM * ax
        p_cap_end = b + (PILLAR_L_STEM + PILLAR_T_CAP) * ax
        p_core_end = b + (PILLAR_L_STEM + PILLAR_T_CAP - 0.001) * ax
        pil_xml.append(
            f'<geom name="p{k}_stem" type="cylinder" '
            f'fromto="{b[0]:.5f} {b[1]:.5f} {b[2]:.5f} {p_stem_end[0]:.5f} {p_stem_end[1]:.5f} {p_stem_end[2]:.5f}" '
            f'size="{PILLAR_R_STEM:.5f}" rgba="0.14 0.78 0.42 1" '
            f'contype="4" conaffinity="1" priority="1" friction="{cfg["mu_pillar"]} 0.005 0.0001" solref="0.0015 1"/>'
        )
        pil_xml.append(
            f'<geom name="p{k}_cap" type="cylinder" '
            f'fromto="{p_stem_end[0]:.5f} {p_stem_end[1]:.5f} {p_stem_end[2]:.5f} {p_cap_end[0]:.5f} {p_cap_end[1]:.5f} {p_cap_end[2]:.5f}" '
            f'size="{PILLAR_R_CAP:.5f}" rgba="0.18 0.85 0.48 1" '
            f'contype="4" conaffinity="1" priority="1" friction="{cfg["mu_pillar"]} 0.005 0.0001" solref="0.0015 1"/>'
        )
        pil_xml.append(
            f'<geom name="p{k}_core" type="cylinder" '
            f'fromto="{b[0]:.5f} {b[1]:.5f} {b[2]:.5f} {p_core_end[0]:.5f} {p_core_end[1]:.5f} {p_core_end[2]:.5f}" '
            f'size="{cfg["r_core"]:.5f}" rgba="0 0 0 0" '
            f'contype="4" conaffinity="1" priority="1" friction="{cfg["mu_pillar"]} 0.005 0.0001" '
            f'solref="0.001 1" solimp="0.99 0.999 0.0001"/>'
        )

    yaw_deg = float(np.rad2deg(PILLAR_YAW))
    screws_xml = []
    for sy in (-0.098, -0.084, -0.070, -0.056, 0.056, 0.070, 0.084, 0.098):
        screws_xml.append(
            f'<geom type="cylinder" pos="0.016 {sy:.4f} 0.0053" size="0.0028 0.0005" '
            f'rgba="0.88 0.88 0.90 1" contype="0" conaffinity="0"/>'
        )

    # Recorded overhead camera (rendered oversized & barrel-distorted to 640x480)
    cam_x = R_CAM[0]
    cam_y = -R_CAM[1]
    ren_h, ren_w = 576, 768
    fovy = 2.0 * float(np.rad2deg(np.arctan((ren_h / 2.0) / F_CAM)))

    # Novel oblique 3/4 viewpoint clearly showing 3D depth of board, wall, pillars, arm, and band
    nov_pos = np.array([-0.14, -0.40, 0.30], dtype=np.float64)
    nov_tgt = np.array([0.23, 0.01, 0.035], dtype=np.float64)
    nov_fwd = nov_tgt - nov_pos
    nov_fwd /= np.linalg.norm(nov_fwd)
    nov_right = np.cross(nov_fwd, np.array([0.0, 0.0, 1.0]))
    nov_right /= np.linalg.norm(nov_right)
    nov_up = np.cross(nov_right, nov_fwd)

    # Gripper jaw geometry in link4 frame
    y_mid = cfg["y_mid"]
    z_jaw = cfg["z_jaw"]
    half_gap = cfg["jaw_half_gap"]
    t_jaw = cfg["t_jaw"]
    h_jaw = cfg["h_jaw"]
    x_tip = cfg["x_tip"]
    x_base = 0.028
    x_cen = 0.5 * (x_base + x_tip)
    x_hl = 0.5 * (x_tip - x_base)

    pj_hinge_x = 0.020
    pj_hinge_y = y_mid + 0.014
    pj_y = (y_mid - pj_hinge_y) + half_gap + t_jaw
    mj_hinge_x = 0.020
    mj_hinge_y = y_mid - 0.016
    mj_y = (y_mid - mj_hinge_y) - half_gap - t_jaw

    tooth_r = cfg["tooth_r"]
    tooth_p = cfg["tooth_protrude"]
    pj_teeth, mj_teeth = [], []
    for k, x4 in enumerate(np.linspace(0.052, x_tip - 0.003, 5)):
        xm = x4 - pj_hinge_x
        yt = (y_mid - pj_hinge_y) + half_gap + tooth_r - tooth_p
        pj_teeth.append(
            f'<geom name="pj_t{k}" type="capsule" '
            f'fromto="{xm:.4f} {yt:.5f} {-h_jaw:.4f} {xm:.4f} {yt:.5f} {h_jaw:.4f}" '
            f'size="{tooth_r:.4f}" rgba="0 0 0 0" contype="2" conaffinity="1" priority="2" '
            f'friction="{cfg["mu_jaw"]} 0.01 0.0005" solref="{cfg["jaw_solref"]}" solimp="0.98 0.995 0.0003"/>'
        )
    for k, x4 in enumerate(np.linspace(0.058, x_tip - 0.009, 4)):
        xm = x4 - mj_hinge_x
        yt = (y_mid - mj_hinge_y) - half_gap - tooth_r + tooth_p
        mj_teeth.append(
            f'<geom name="mj_t{k}" type="capsule" '
            f'fromto="{xm:.4f} {yt:.5f} {-h_jaw:.4f} {xm:.4f} {yt:.5f} {h_jaw:.4f}" '
            f'size="{tooth_r:.4f}" rgba="0 0 0 0" contype="2" conaffinity="1" priority="2" '
            f'friction="{cfg["mu_jaw"]} 0.01 0.0005" solref="{cfg["jaw_solref"]}" solimp="0.98 0.995 0.0003"/>'
        )

    xml = f"""
<mujoco model="so101_band">
  <option timestep="{cfg['dt']}" integrator="discrete" gravity="0 0 -9.81" density="1.2" viscosity="0.03" cone="elliptic"/>
  <visual>
    <global offwidth="{ren_w}" offheight="{ren_h}"/>
    <headlight ambient="0.46 0.46 0.46" diffuse="0.54 0.54 0.54" specular="0.14 0.14 0.14"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.88 0.90 0.92" rgb2="0.72 0.74 0.77" width="64" height="64"/>
    <texture name="wood_tex" type="2d" builtin="flat" width="256" height="256" rgb1="0.80 0.75 0.62"/>
    <texture name="peg_tex" type="2d" builtin="flat" width="256" height="256" rgb1="0.10 0.12 0.13"/>
    <material name="wood_mat" texture="wood_tex" texrepeat="3 3" specular="0.06" shininess="0.15"/>
    <material name="peg_mat" texture="peg_tex" texrepeat="1 1" specular="0.15" shininess="0.30"/>
    <material name="board_mat" rgba="0.16 0.19 0.21 1" specular="0.10" shininess="0.22"/>
  </asset>
  <worldbody>
    <light pos="0.20 0.00 0.90" dir="0 0 -1" diffuse="0.68 0.68 0.68" castshadow="false"/>
    <light pos="-0.25 -0.40 0.60" dir="0.45 0.55 -0.70" diffuse="0.30 0.30 0.30" castshadow="false"/>
    <camera name="main_cam" pos="{CAM_POS[0]:.5f} {CAM_POS[1]:.5f} {CAM_POS[2]:.5f}"
            xyaxes="{cam_x[0]:.6f} {cam_x[1]:.6f} {cam_x[2]:.6f} {cam_y[0]:.6f} {cam_y[1]:.6f} {cam_y[2]:.6f}"
            fovy="{fovy:.4f}"/>
    <camera name="novel_cam" pos="{nov_pos[0]:.4f} {nov_pos[1]:.4f} {nov_pos[2]:.4f}"
            xyaxes="{nov_right[0]:.6f} {nov_right[1]:.6f} {nov_right[2]:.6f} {nov_up[0]:.6f} {nov_up[1]:.6f} {nov_up[2]:.6f}"
            fovy="48"/>

    <!-- Collision table plane + offset visual wooden desk & 4-tile black baseplate -->
    <geom name="table_plane" type="plane" pos="0 0 {z_table:.5f}" size="1 1 0.1" rgba="0 0 0 0"
          contype="4" conaffinity="1" priority="1" friction="{cfg['mu_table']} 0.005 0.0001" solref="0.002 1"/>
    <geom name="wood_desk_vis" type="box" pos="0.22 0.0 {z_table - 0.0115:.5f}" size="0.55 0.55 0.010"
          material="wood_mat" contype="0" conaffinity="0"/>
    <body name="black_board" pos="0.190 0.016 {z_table - 0.0045:.5f}" euler="0 0 {yaw_deg:.2f}">
      <geom name="board_vis" type="box" size="0.165 0.155 0.0045" material="board_mat" contype="0" conaffinity="0"/>
      <geom type="box" pos="0.025 0.0 0.0047" size="0.0010 0.155 0.0003" rgba="0.05 0.06 0.07 1" contype="0" conaffinity="0"/>
      <geom type="box" pos="0.0 0.0 0.0047" size="0.165 0.0010 0.0003" rgba="0.05 0.06 0.07 1" contype="0" conaffinity="0"/>
      {''.join(screws_xml)}
    </body>

    <!-- Vertical pegboard wall & three green mushroom pillars -->
    <body name="pegboard" pos="0.376 0.015 0.06" euler="0 0 {yaw_deg:.2f}">
      <geom name="wall_geom" type="box" size="0.010 0.20 0.14" material="peg_mat"
            contype="4" conaffinity="1" priority="1" friction="0.7 0.005 0.0001" solref="0.0015 1"/>
    </body>
    {''.join(pil_xml)}

    <!-- White woven elastic band (2D shell FEM with 3 vertex rows across ribbon width) -->
    <flexcomp name="band" type="direct" dim="2" mass="{cfg['mass']}" radius="{r_flex:.5f}"
              rgba="0.96 0.97 0.98 1" point="{' '.join(verts)}" element="{' '.join(faces)}">
      <elasticity young="{cfg['young']}" poisson="0.3" thickness="{cfg['thickness']}" damping="{cfg['damp']}" elastic2d="both"/>
      <contact condim="3" friction="{cfg['mu_band']} 0.005 0.0001" selfcollide="none" contype="1" conaffinity="6"
               solref="{cfg['solref']}" solimp="0.96 0.995 0.0003"/>
    </flexcomp>

    <!-- SO-101 5-DOF robot arm + actuated gripper (exact FK matched to robot.npz) -->
    <body name="so_base" pos="0.0388353 0.0 0.0624">
      <geom type="cylinder" size="0.036 0.032" pos="0 0 -0.032" rgba="0.44 0.30 0.88 1" contype="0" conaffinity="0"/>
      <body name="link0" pos="0 0 0">
        <joint name="j0" type="hinge" axis="0 0 -1"/>
        <inertial pos="0 0 0.03" mass="0.2" diaginertia="1e-4 1e-4 1e-4"/>
        <geom type="box" size="0.025 0.024 0.030" pos="0.015 0 0.028" rgba="0.44 0.30 0.88 1" contype="0" conaffinity="0"/>
        <body name="link1" pos="0.0303992 0.0 0.0542">
          <joint name="j1" type="hinge" axis="0 1 0"/>
          <inertial pos="0.014 0 0.056" mass="0.2" diaginertia="1e-4 1e-4 1e-4"/>
          <geom type="box" size="0.022 0.024 0.062" pos="0.014 0 0.056" rgba="0.44 0.30 0.88 1" contype="0" conaffinity="0"/>
          <geom type="box" size="0.019 0.025 0.019" pos="0 0 0" rgba="0.12 0.12 0.14 1" contype="0" conaffinity="0"/>
          <body name="link2" pos="0.028 0.0 0.11257">
            <joint name="j2" type="hinge" axis="0 1 0"/>
            <inertial pos="0.067 0 0" mass="0.2" diaginertia="1e-4 1e-4 1e-4"/>
            <geom type="box" size="0.072 0.023 0.021" pos="0.067 0 0.002" rgba="0.44 0.30 0.88 1" contype="0" conaffinity="0"/>
            <geom type="box" size="0.020 0.026 0.020" pos="0 0 0" rgba="0.12 0.12 0.14 1" contype="0" conaffinity="0"/>
            <body name="link3" pos="0.1349 0.0 0.0052">
              <joint name="j3" type="hinge" axis="0 1 0"/>
              <inertial pos="0.03 0 0" mass="0.15" diaginertia="1e-4 1e-4 1e-4"/>
              <geom type="box" size="0.032 0.022 0.020" pos="0.028 0 0.002" rgba="0.44 0.30 0.88 1" contype="0" conaffinity="0"/>
              <geom type="box" size="0.018 0.024 0.018" pos="0 0 0" rgba="0.12 0.12 0.14 1" contype="0" conaffinity="0"/>
              <geom type="cylinder" fromto="0.055 0 0 0.062 0 0" size="0.019" rgba="0.78 0.78 0.82 1" contype="0" conaffinity="0"/>
              <body name="link4" pos="0.0611 -0.0001778 0.0">
                <joint name="j4" type="hinge" axis="-1 0 0"/>
                <inertial pos="0.03 0 0.01" mass="0.15" diaginertia="1e-4 1e-4 1e-4"/>
                <geom name="palm" type="box" size="0.022 0.021 0.020" pos="0.015 0 0.006" rgba="0.44 0.30 0.88 1"
                      contype="2" conaffinity="1" priority="1" friction="0.3 0.005 0.0001"/>
                <geom type="box" size="0.018 0.015 0.014" pos="0.018 -0.012 0.002" rgba="0.12 0.12 0.14 1" contype="0" conaffinity="0"/>
                <geom name="cam_plate" type="box" size="0.024 0.023 0.008" pos="0.030 0.000 0.054" euler="0 -26 0"
                      rgba="0.46 0.32 0.90 1" contype="2" conaffinity="1" priority="1" friction="0.3 0.005 0.0001"/>
                <geom name="cam_stem" type="box" size="0.012 0.022 0.020" pos="0.012 0.000 0.032" euler="0 12 0"
                      rgba="0.44 0.30 0.88 1" contype="2" conaffinity="1" priority="1" friction="0.3 0.005 0.0001"/>
                <geom type="box" size="0.005 0.006 0.003" pos="0.012 0.000 0.052" euler="0 -26 0" rgba="0.95 0.95 0.95 1" contype="0" conaffinity="0"/>
                <geom type="box" size="0.006 0.0025 0.003" pos="0.032 -0.012 0.062" euler="0 -26 0" rgba="0.52 0.38 0.95 1" contype="0" conaffinity="0"/>
                <geom type="box" size="0.006 0.0025 0.003" pos="0.032 +0.012 0.062" euler="0 -26 0" rgba="0.52 0.38 0.95 1" contype="0" conaffinity="0"/>
                <geom type="box" size="0.037 0.0035 0.008" pos="0.064 0.004 0.006" rgba="0.44 0.30 0.88 1" contype="0" conaffinity="0"/>
                <body name="plus_jaw_body" pos="{pj_hinge_x:.4f} {pj_hinge_y:.4f} {z_jaw:.4f}">
                  <joint name="j_grip_p" type="hinge" axis="0 0 1" range="0 60" damping="0.03" solreflimit="0.002 1"/>
                  <inertial pos="0.04 -0.01 0" mass="0.03" diaginertia="1e-5 1e-5 1e-5"/>
                  <geom name="plus_jaw" type="box" size="{x_hl:.4f} {t_jaw:.4f} {h_jaw:.4f}" pos="{x_cen - pj_hinge_x:.4f} {pj_y:.5f} 0"
                        rgba="0 0 0 0" contype="2" conaffinity="1" priority="2"
                        friction="{cfg['mu_jaw']} 0.01 0.0005" solref="{cfg['jaw_solref']}" solimp="0.98 0.995 0.0003"/>
                  {''.join(pj_teeth)}
                </body>
                <body name="moving_jaw_body" pos="{mj_hinge_x:.4f} {mj_hinge_y:.4f} {z_jaw:.4f}">
                  <joint name="j_grip" type="hinge" axis="0 0 -1" range="0 85" damping="0.03" solreflimit="0.002 1"/>
                  <inertial pos="0.04 0.015 0" mass="0.03" diaginertia="1e-5 1e-5 1e-5"/>
                  <geom type="box" size="0.022 0.0065 0.011" pos="0.030 {0.005 - (y_mid - 0.004):.4f} {0.006 - z_jaw:.4f}"
                        rgba="0.48 0.34 0.92 1" contype="0" conaffinity="0"/>
                  <geom type="box" size="0.022 0.0040 0.008" pos="0.062 {0.008 - (y_mid - 0.004):.4f} {0.006 - z_jaw:.4f}"
                        rgba="0.48 0.34 0.92 1" contype="0" conaffinity="0"/>
                  <geom name="moving_jaw" type="box" size="{x_hl:.4f} {t_jaw:.4f} {h_jaw:.4f}" pos="{x_cen - mj_hinge_x:.4f} {mj_y:.5f} 0"
                        rgba="0 0 0 0" contype="2" conaffinity="1" priority="2"
                        friction="{cfg['mu_jaw']} 0.01 0.0005" solref="{cfg['jaw_solref']}" solimp="0.98 0.995 0.0003"/>
                  {''.join(mj_teeth)}
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="a0" joint="j0" kp="150" kv="8"/>
    <position name="a1" joint="j1" kp="150" kv="8"/>
    <position name="a2" joint="j2" kp="150" kv="8"/>
    <position name="a3" joint="j3" kp="150" kv="8"/>
    <position name="a4" joint="j4" kp="150" kv="8"/>
    <position name="ag_p" joint="j_grip_p" kp="{cfg['grip_kp_p']}" kv="4.0" forcerange="-{cfg['grip_fmax_p']} {cfg['grip_fmax_p']}"/>
    <position name="ag" joint="j_grip" kp="{cfg['grip_kp']}" kv="1.0" forcerange="-{cfg['grip_fmax']} {cfg['grip_fmax']}"/>
  </actuator>
</mujoco>
"""
    return xml, ren_w, ren_h


def populate_procedural_textures(model: mujoco.MjModel) -> None:
    rng = np.random.default_rng(42)
    for t_id in range(model.ntex):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_TEXTURE, t_id)
        h, w = int(model.tex_height[t_id]), int(model.tex_width[t_id])
        adr = int(model.tex_adr[t_id])
        nch = int(model.tex_nchannel[t_id])
        if name == "wood_tex":
            y = np.linspace(0, 1, h)[:, None]
            x = np.linspace(0, 1, w)[None, :]
            grain = (
                0.5 * np.sin(2 * np.pi * (x * 22 + 0.12 * np.sin(2 * np.pi * y * 2)))
                + 0.3 * np.sin(2 * np.pi * (x * 51 + 0.07 * np.cos(2 * np.pi * y * 3)))
                + 0.2 * rng.normal(0, 0.35, (h, w))
            )
            base = np.array([210.0, 196.0, 165.0])
            img = np.clip(base[None, None, :] + grain[:, :, None] * np.array([13.0, 12.0, 11.0]), 0, 255).astype(np.uint8)
        elif name == "peg_tex":
            img = np.full((h, w, 3), [28, 34, 36], dtype=np.uint8)
            for gy in range(8, h, 16):
                for gx in range(8, w, 16):
                    cv2.circle(img, (gx, gy), 2, (10, 12, 13), -1)
        else:
            continue
        if nch == 4:
            rgba = np.dstack([img, np.full((h, w), 255, dtype=np.uint8)])
            model.tex_data[adr : adr + h * w * 4] = rgba.ravel()
        else:
            model.tex_data[adr : adr + h * w * 3] = img.ravel()


# ---------------------------------------------------------------------------
# Main simulation & rendering loop
# ---------------------------------------------------------------------------
def run_sim(in_dir: str, out_dir: str, render_videos: bool = False) -> None:
    os.makedirs(out_dir, exist_ok=True)
    mask_path = os.path.join(in_dir, "mask_band.png")
    rob_path = os.path.join(in_dir, "robot.npz")

    mask0 = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask0 is None:
        raise FileNotFoundError(f"Could not read {mask_path}")
    mask0_bool = mask0 > 127

    rob = np.load(rob_path)
    times = np.asarray(rob["t"], dtype=np.float64)
    joints_deg = np.asarray(rob["joints"], dtype=np.float64)
    grip_deg = np.asarray(rob["gripper"], dtype=np.float64)
    n_frames = len(times)

    z_mid = CFG["z_table"] + CFG["w_ribbon"] / 2.0 + CFG["r_flex"]
    pts3d, _ = extract_band_loop_3d(mask0_bool, z_mid=z_mid, n_verts=CFG["N"], target_perim=CFG["target_perim"])
    xml, ren_w, ren_h = build_scene_xml(pts3d[:, :2], CFG)

    model = mujoco.MjModel.from_xml_string(xml)
    if render_videos:
        populate_procedural_textures(model)
    data = mujoco.MjData(model)

    def grip_cmd(g_deg: float) -> float:
        return float(np.deg2rad((g_deg - CFG["grip_zero"]) * CFG["grip_scale"]))

    def grip_cmd_p(g_deg: float) -> float:
        return float(np.deg2rad((g_deg - CFG["grip_zero_p"]) * CFG["grip_scale_p"]))

    # Initialize robot pose from frame 0
    for k in range(5):
        data.joint(f"j{k}").qpos[0] = np.deg2rad(joints_deg[0, k])
    data.joint("j_grip_p").qpos[0] = max(0.0, grip_cmd_p(grip_deg[0]))
    data.joint("j_grip").qpos[0] = max(0.0, grip_cmd(grip_deg[0]))
    data.ctrl[:5] = np.deg2rad(joints_deg[0])
    data.ctrl[5] = grip_cmd_p(grip_deg[0])
    data.ctrl[6] = grip_cmd(grip_deg[0])
    mujoco.mj_forward(model, data)

    ren_main = mujoco.Renderer(model, height=ren_h, width=ren_w)
    ren_nov = mujoco.Renderer(model, height=480, width=640) if render_videos else None
    map_x, map_y = make_distort_remap(ren_w, ren_h, F_CAM)
    flex_type = int(mujoco.mjtObj.mjOBJ_FLEX)

    cam_writer = nov_writer = None
    if render_videos:
        cam_writer = imageio.get_writer(
            os.path.join(out_dir, "camera.mp4"),
            fps=10,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=1,
            output_params=["-crf", "20"],
        )
        nov_writer = imageio.get_writer(
            os.path.join(out_dir, "novel.mp4"),
            fps=10,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=1,
            output_params=["-crf", "20"],
        )

    masks = np.zeros((n_frames, 480, 640), dtype=bool)
    dt_nom = CFG["dt"]

    try:
        for fi in range(n_frames):
            # Visible band silhouette with exact occlusion by robot and pillars
            ren_main.enable_segmentation_rendering()
            ren_main.update_scene(data, camera="main_cam")
            seg = ren_main.render()
            band_u8 = (seg[:, :, 1] == flex_type).astype(np.uint8) * 255
            masks[fi] = cv2.remap(band_u8, map_x, map_y, cv2.INTER_NEAREST) > 127

            if render_videos:
                ren_main.disable_segmentation_rendering()
                ren_main.update_scene(data, camera="main_cam")
                rgb_cam = cv2.remap(ren_main.render(), map_x, map_y, cv2.INTER_LINEAR)
                cam_writer.append_data(rgb_cam)

                ren_nov.update_scene(data, camera="novel_cam")
                nov_writer.append_data(ren_nov.render())

            if fi < n_frames - 1:
                dt_frame = float(times[fi + 1] - times[fi])
                if dt_frame <= 0.0:
                    dt_frame = 0.1
                n_sub = max(1, int(round(dt_frame / dt_nom)))
                model.opt.timestep = dt_frame / n_sub
                ja = np.deg2rad(joints_deg[fi])
                jb = np.deg2rad(joints_deg[fi + 1])
                ga_p = grip_cmd_p(grip_deg[fi])
                gb_p = grip_cmd_p(grip_deg[fi + 1])
                ga = grip_cmd(grip_deg[fi])
                gb = grip_cmd(grip_deg[fi + 1])
                for s in range(n_sub):
                    u = (s + 1) / n_sub
                    data.ctrl[:5] = (1.0 - u) * ja + u * jb
                    data.ctrl[5] = (1.0 - u) * ga_p + u * gb_p
                    data.ctrl[6] = (1.0 - u) * ga + u * gb
                    mujoco.mj_step(model, data)
    finally:
        ren_main.close()
        if ren_nov is not None:
            ren_nov.close()
        if cam_writer is not None:
            cam_writer.close()
        if nov_writer is not None:
            nov_writer.close()

    np.savez_compressed(os.path.join(out_dir, "masks.npz"), band=masks)


def main() -> None:
    parser = argparse.ArgumentParser(description="SO-101 elastic band physics simulator")
    parser.add_argument("in_dir", help="Input directory containing first.png, mask_band.png, robot.npz")
    parser.add_argument("out_dir", help="Output directory for masks.npz (and camera.mp4, novel.mp4 if --render)")
    parser.add_argument("--render", action="store_true", help="Render camera.mp4 and novel.mp4")
    args = parser.parse_args()
    run_sim(args.in_dir, args.out_dir, render_videos=args.render)


if __name__ == "__main__":
    main()
