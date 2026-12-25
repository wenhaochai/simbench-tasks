"""Physics-based 3D tabletop SO-100 robot, knotted rope, and sliding hex-nut simulator.

Usage:
    python sim.py IN OUT [--render]
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import numpy as np
import cv2

cv2.setNumThreads(1)

import mujoco
import imageio_ffmpeg
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.optimize import least_squares

# -----------------------------------------------------------------------------
# Calibrated scene, camera, and SO-100 robot kinematics constants (fitted on dev)
# -----------------------------------------------------------------------------
K_CAM = np.array([
    [539.9999999999919, 0.0, 305.0000000007691],
    [0.0, 539.9999999999919, 236.8166481260383],
    [0.0, 0.0, 1.0],
])
K_INV = np.linalg.inv(K_CAM)

R_CAM = np.array([
    [0.5206323518673736, -0.8525827845239713, 0.0452166973849113],
    [-0.3454807391632451, -0.25880812262904346, -0.9020318256738216],
    [0.7807592542239028, 0.4540054528247226, -0.4292948121619379],
])
T_CAM = np.array([
    -0.203448888677739,
    -0.06433691487110593,
    0.45033719396672117,
])
C_WORLD = np.array([
    -0.26791002321880003,
    -0.39456347784138585,
    0.14449276314671067,
])

PW_PAPER = np.array([
    [0.15267411828141958, -0.163025326932156, 0.0],
    [0.15605725207287613, -0.36221620962395845, 0.0],
    [-0.1198228344360533, -0.3669018620516472, 0.0],
    [-0.12320596822750984, -0.16771097935984478, 0.0],
])
CORNERS_2D = np.array([
    [321.3036, 159.0726],
    [552.3441, 201.4515],
    [438.3553, 441.2471],
    [62.9691, 278.8898],
])

OFF4_RAD = 3.2599496331641995
KG_RAD_PER_UNIT = -0.015421803277182797
DQ_DEG = np.array([
    1.2082596335842388e-06,
    -1.4999999999999998,
    -1.2580348722780819,
    -1.4999999999999998,
])
P_FJ_GREEN_C = np.array([0.019715304135295486, -0.07254022219405466, -0.002077679546624006])
P_FJ_GREEN_T = np.array([0.016228660253311853, -0.09667819754244522, -0.005253446175048519])
PIV_MJ = np.array([-0.015166644352291956, -0.05551084202854408, 0.0])
D_MJ_GREEN_C = np.array([0.00427896329050681, -0.017411331961404205, -0.008172615768916222])
D_MJ_GREEN_T = np.array([0.020707056570254668, -0.036660572407694936, -0.00928846525793613])

# -----------------------------------------------------------------------------
# Physical rope & sliding steel hexagonal nut parameters
# -----------------------------------------------------------------------------
N_SEG = 28
SEG_LEN = 0.0064        # 28 * 6.4 mm = 179.2 mm centerline arc length
R_CORD = 0.0028         # 5.6 mm braided cord diameter
R_TAIL = 0.0035         # slightly frayed/thickened end tips
R_KNOT = 0.0068         # 13.6 mm overhand knot diameter
KNOT_SEGS = (2, 6, 21, 25)
TAIL_SEGS = (0, 1, 26, 27)
R_NUT_IN = 0.0048       # 9.6 mm inner bore diameter (> 5.6 mm cord, < 13.6 mm knots)
R_NUT_OUT = 0.0106      # 21.2 mm across-flats outer hexagonal apothem
H_NUT_HALF = 0.0052     # 10.4 mm axial thickness

NUT_CLEAR_SEGS = (R_KNOT + H_NUT_HALF) / SEG_LEN + 0.08
S_BEAD_MIN = KNOT_SEGS[1] + 0.5 + NUT_CLEAR_SEGS
S_BEAD_MAX = KNOT_SEGS[2] + 0.5 - NUT_CLEAR_SEGS

K_BEND = 0.00020        # braided rope bending stiffness (N*m/rad)
FRIC_LOSS = 0.0000065   # dry inter-strand bending hysteresis (N*m)
J_DAMP = 0.000045       # internal strand viscous damping (N*m*s/rad)
Z_SPRING_SET = 0.82     # planar resting curl plastic set fraction fitted at t=0
SETTLE_STEPS = 200      # 0.10 s pre-trajectory tabletop gravity equilibration
MU_ROPE_FLOOR = 0.62    # braided cotton/polypropylene rope on paper/granite
MU_NUT_FLOOR = 0.52     # steel hex-nut edges on US Letter paper/granite


def pixel_to_plane(uv, z_plane=0.004):
    uv = np.atleast_2d(uv)
    uv_h = np.column_stack([uv, np.ones(len(uv))])
    rw = (R_CAM.T @ K_INV @ uv_h.T).T
    s = (z_plane - C_WORLD[2]) / rw[:, 2]
    return C_WORLD[None, :] + s[:, None] * rw


def project_3d(pts3d):
    pc = (R_CAM @ np.atleast_2d(pts3d).T).T + T_CAM
    uv = (K_CAM @ pc.T).T
    denom = np.where(np.abs(uv[:, 2:3]) > 1e-9, uv[:, 2:3], 1e-9)
    return uv[:, :2] / denom, pc[:, 2]


def rotmat_to_quat_wxyz(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).ravel())
    return q


# -----------------------------------------------------------------------------
# Frame-0 3D initial state reconstruction (rope centerline + sliding hex nut)
# -----------------------------------------------------------------------------
def refine_mask_tips_with_color(img_bgr, mask):
    b = img_bgr[:, :, 0].astype(float)
    g = img_bgr[:, :, 1].astype(float)
    r = img_bgr[:, :, 2].astype(float)
    yellowness = 0.5 * (r + g) - b
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    yellow_seed = mask & (gray > 105) & (yellowness > 18)
    if yellow_seed.sum() < 50:
        return mask
    y_thr = max(18.0, np.percentile(yellowness[yellow_seed], 20) - 4.0)
    near_mask = (cv2.dilate(mask.astype(np.uint8), np.ones((19, 19), np.uint8)) > 0) & (~mask)
    extra_yellow = near_mask & (gray > 115) & (yellowness >= y_thr) & (r > b + 20) & (g > b + 16)
    combined = cv2.morphologyEx((mask | extra_yellow).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    nl, lbl, _, _ = cv2.connectedComponentsWithStats(combined)
    out = np.zeros_like(mask)
    for l_idx in range(1, nl):
        comp = lbl == l_idx
        if (comp & mask).any():
            out |= comp
    return out if out.any() else mask


def extract_medial_path_2d(mask):
    m_closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    nl, lbl, st, _ = cv2.connectedComponentsWithStats(m_closed)
    if nl > 2:
        main_l = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        keep = lbl == main_l
        ys0, xs0 = np.where(keep)
        m_clean = keep.astype(np.uint8)
        for l_idx in range(1, nl):
            if l_idx == main_l or st[l_idx, cv2.CC_STAT_AREA] < 15:
                continue
            ysl, xsl = np.where(lbl == l_idx)
            d2 = (xs0[:, None] - xsl[None, :]) ** 2 + (ys0[:, None] - ysl[None, :]) ** 2
            if np.sqrt(d2.min()) < 30:
                m_clean[ysl, xsl] = 1
                i0, il = divmod(int(np.argmin(d2)), len(xsl))
                cv2.line(m_clean, (int(xs0[i0]), int(ys0[i0])), (int(xsl[il]), int(ysl[il])), 1, 3)
        m_closed = m_clean
    elif nl == 2:
        m_closed = (lbl == 1).astype(np.uint8)

    dt = cv2.distanceTransform(m_closed, cv2.DIST_L2, 5)
    ys, xs = np.where(m_closed > 0)
    n_pix = len(ys)
    pix_id = -np.ones(mask.shape, dtype=int)
    pix_id[ys, xs] = np.arange(n_pix)

    w_node = 1.0 / ((dt[ys, xs] + 1.0) ** 1.6)
    rows, cols, vals = [], [], []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ny, nx = ys + dy, xs + dx
            valid = (ny >= 0) & (ny < mask.shape[0]) & (nx >= 0) & (nx < mask.shape[1])
            nbr = pix_id[ny[valid], nx[valid]]
            ok = nbr >= 0
            src = np.where(valid)[0][ok]
            dst = nbr[ok]
            step = 1.4142 if (dy != 0 and dx != 0) else 1.0
            rows.append(src)
            cols.append(dst)
            vals.append(step * 0.5 * (w_node[src] + w_node[dst]))
    G = csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_pix, n_pix))

    d0 = dijkstra(G, directed=False, indices=0)
    d0[np.isinf(d0)] = -1
    end1 = int(np.argmax(d0))
    d1, predecessors = dijkstra(G, directed=False, indices=end1, return_predecessors=True)
    d1[np.isinf(d1)] = -1
    end2 = int(np.argmax(d1))

    path_idx = []
    cur = end2
    while cur != -9999 and cur >= 0:
        path_idx.append(cur)
        if cur == end1:
            break
        cur = predecessors[cur]
    path_idx = np.array(path_idx[::-1])
    path_uv = np.column_stack([xs[path_idx], ys[path_idx]]).astype(float)

    if len(path_uv) >= 4:
        for end_side in (0, -1):
            p_tip = path_uv[end_side]
            p_in = path_uv[min(8, len(path_uv) - 1)] if end_side == 0 else path_uv[max(0, len(path_uv) - 9)]
            vec = p_tip - p_in
            nrm = np.linalg.norm(vec)
            if nrm > 1e-3:
                u_dir = vec / nrm
                best_pt = p_tip
                for step_px in range(1, 18):
                    cand = p_tip + step_px * u_dir
                    cx, cy = int(round(cand[0])), int(round(cand[1]))
                    if 0 <= cx < mask.shape[1] and 0 <= cy < mask.shape[0] and m_closed[cy, cx] > 0:
                        best_pt = cand
                    else:
                        break
                if not np.allclose(best_pt, p_tip):
                    path_uv = np.vstack([[best_pt], path_uv]) if end_side == 0 else np.vstack([path_uv, [best_pt]])
    return path_uv, dt


def segment_bead(img_bgr, mask):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    b = img_bgr[:, :, 0].astype(float)
    g = img_bgr[:, :, 1].astype(float)
    r = img_bgr[:, :, 2].astype(float)
    yellowness = 0.5 * (r + g) - b
    bead = mask & (gray < 98) & (yellowness < 28)
    bead = cv2.morphologyEx(bead.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    nl, lbl, st, _ = cv2.connectedComponentsWithStats(bead.astype(np.uint8))
    if nl > 1:
        best = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        if st[best, cv2.CC_STAT_AREA] >= 25:
            return lbl == best
    vals = gray[mask] + 0.8 * np.maximum(0, yellowness[mask])
    bead = np.zeros_like(mask)
    bead[mask] = vals <= np.percentile(vals, 15)
    nl, lbl, st, _ = cv2.connectedComponentsWithStats(bead.astype(np.uint8))
    if nl > 1:
        return lbl == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])))
    return bead


def fit_initial_rope_3d(img_bgr, raw_mask):
    if raw_mask.sum() < 10:
        vx = np.linspace(0.02, 0.02 + N_SEG * SEG_LEN, N_SEG + 1)
        vy = np.full(N_SEG + 1, -0.26)
        vz = np.full(N_SEG + 1, R_CORD + 0.0005)
        return np.column_stack([vx, vy, vz]), 14.0

    mask = refine_mask_tips_with_color(img_bgr, raw_mask)
    bead_mask = segment_bead(img_bgr, mask)
    uv_path, dt_in = extract_medial_path_2d(mask)
    dt_out = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
    sdf_2d = dt_out - dt_in

    mask_ys, mask_xs = np.where(mask)
    all_mask_uv = np.column_stack([mask_xs, mask_ys]).astype(float)
    d_to_path = np.sqrt(((all_mask_uv[:, None, :] - uv_path[None, ::3, :]) ** 2).sum(-1)).min(axis=1)
    clean_mask_uv = all_mask_uv[d_to_path < 18.0]
    if len(clean_mask_uv) < 10:
        clean_mask_uv = all_mask_uv
    idx_sub = np.linspace(0, len(clean_mask_uv) - 1, min(280, len(clean_mask_uv))).round().astype(int)
    target_uv = clean_mask_uv[idx_sub]

    pts3d_raw = pixel_to_plane(uv_path, z_plane=0.004)[:, :2]
    diffs = np.diff(pts3d_raw, axis=0)
    ds = np.linalg.norm(diffs, axis=1)
    s_cum = np.concatenate([[0.0], np.cumsum(ds)])
    s_tot = max(float(s_cum[-1]), 0.05)
    s_query = np.linspace(0.003, max(0.01, s_tot - 0.003), N_SEG + 1)
    xy_init = np.column_stack([
        np.interp(s_query, s_cum, pts3d_raw[:, 0]),
        np.interp(s_query, s_cum, pts3d_raw[:, 1]),
    ])

    dxy = np.diff(xy_init, axis=0)
    ang_links = np.unwrap(np.arctan2(dxy[:, 1], dxy[:, 0]))
    n_ctrl = 11
    ctrl_x = np.linspace(0, N_SEG - 1, n_ctrl)
    ctrl_init = np.interp(ctrl_x, np.arange(N_SEG), ang_links)

    bys, bxs = np.where(bead_mask if bead_mask.any() else mask)
    bead_uv = np.array([bxs.mean(), bys.mean()])
    bead_xy0 = pixel_to_plane(bead_uv, z_plane=0.0105)[0, :2]
    seg_mids_init = 0.5 * (xy_init[:-1] + xy_init[1:])
    dists_b = np.linalg.norm(seg_mids_init - bead_xy0, axis=1)
    s_bead_init = float(np.clip(np.argmin(dists_b) + 0.5, S_BEAD_MIN, S_BEAD_MAX))

    seg_radii = np.full(N_SEG, R_CORD)
    for ts in TAIL_SEGS:
        seg_radii[ts] = R_TAIL

    def build_3d_state(params):
        x0, y0 = params[0], params[1]
        ctrl_ang = params[2 : 2 + n_ctrl]
        s_bead = float(np.clip(params[2 + n_ctrl], S_BEAD_MIN, S_BEAD_MAX))
        nut_tilt = float(params[3 + n_ctrl])

        nut_zc = R_NUT_OUT + 0.0004
        v_idx = np.arange(N_SEG + 1, dtype=float)
        vz = np.full(N_SEG + 1, R_CORD + 0.0005)
        vz[0] = R_TAIL + 0.0003
        vz[-1] = R_TAIL + 0.0003
        for ks in KNOT_SEGS:
            vz = np.maximum(vz, (R_KNOT + 0.0003) * np.exp(-0.5 * ((v_idx - (ks + 0.5)) / 1.1) ** 2))
        vz = np.maximum(vz, nut_zc * np.exp(-0.5 * ((v_idx - s_bead) / 2.2) ** 2))
        dz = np.diff(vz)
        horiz_len = np.sqrt(np.maximum(SEG_LEN ** 2 - dz ** 2, (0.5 * SEG_LEN) ** 2))

        angs = np.interp(np.arange(N_SEG), ctrl_x, ctrl_ang)
        dx = horiz_len * np.cos(angs)
        dy = horiz_len * np.sin(angs)
        vx = np.concatenate([[x0], x0 + np.cumsum(dx)])
        vy = np.concatenate([[y0], y0 + np.cumsum(dy)])
        verts = np.column_stack([vx, vy, vz])

        sb_i = int(np.clip(np.floor(s_bead), 0, N_SEG - 1))
        sb_f = s_bead - sb_i
        p_nut = (1.0 - sb_f) * verts[sb_i] + sb_f * verts[sb_i + 1]
        tang = verts[min(N_SEG, sb_i + 2)] - verts[max(0, sb_i - 1)]
        tang /= np.linalg.norm(tang) + 1e-9
        return verts, p_nut, tang, nut_tilt, s_bead

    def get_spheres_2d(params):
        verts, p_nut, tang, nut_tilt, _ = build_3d_state(params)
        mids = 0.5 * (verts[:-1] + verts[1:])
        v_rad = np.full(N_SEG + 1, R_CORD)
        v_rad[:2] = R_TAIL
        v_rad[-2:] = R_TAIL
        centers = [verts, mids]
        radii = [v_rad, seg_radii]
        for ks in KNOT_SEGS:
            centers.append(np.array([0.5 * (verts[ks] + verts[ks + 1])]))
            radii.append(np.array([R_KNOT]))
        ez = np.array([0.0, 0.0, 1.0])
        ey_nut = np.cross(ez, np.array([tang[0], tang[1], 0.0]))
        ey_nut /= np.linalg.norm(ey_nut) + 1e-9
        th_h = np.array([tang[0], tang[1], 0.0])
        th_h /= np.linalg.norm(th_h) + 1e-9
        ax_nut = np.cos(nut_tilt) * th_h + np.sin(nut_tilt) * ez
        ez_nut = np.cross(ax_nut, ey_nut)
        r_ring = R_NUT_OUT - 0.0030
        phis = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        ring_pts = p_nut[None, :] + r_ring * (
            np.cos(phis)[:, None] * ey_nut[None, :] + np.sin(phis)[:, None] * ez_nut[None, :]
        )
        centers.append(ring_pts)
        radii.append(np.full(12, 0.0035))

        c3 = np.vstack(centers)
        r3 = np.concatenate(radii)
        uv_c, z_c = project_3d(c3)
        r_px = K_CAM[0, 0] * r3 / np.maximum(z_c, 0.05)
        return uv_c, r_px, p_nut

    uv_end_a, uv_end_b = uv_path[0], uv_path[-1]

    def loss_fn(params):
        uv_c, r_px, p_nut = get_spheres_2d(params)
        diff = target_uv[:, None, :] - uv_c[None, :, :]
        dists = np.sqrt(diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2 + 0.25) - r_px[None, :]
        res_cov = np.maximum(0.0, dists.min(axis=1)) * 1.6

        ui = np.clip(uv_c[:, 0], 0, 638.99)
        vi = np.clip(uv_c[:, 1], 0, 478.99)
        u0, v0 = ui.astype(int), vi.astype(int)
        du, dv = ui - u0, vi - v0
        sdf_val = (
            (1 - du) * (1 - dv) * sdf_2d[v0, u0]
            + du * (1 - dv) * sdf_2d[v0, u0 + 1]
            + (1 - du) * dv * sdf_2d[v0 + 1, u0]
            + du * dv * sdf_2d[v0 + 1, u0 + 1]
        )
        res_in = np.maximum(0.0, sdf_val + 0.80 * r_px - 0.5) * 1.8

        uv_nut, _ = project_3d(p_nut)
        res_bead = (uv_nut[0] - bead_uv) * 3.5
        res_ends = np.concatenate([
            np.maximum(0.0, np.abs(uv_c[0] - uv_end_a) - r_px[0] * 0.8) * 3.5,
            np.maximum(0.0, np.abs(uv_c[N_SEG] - uv_end_b) - r_px[N_SEG] * 0.8) * 3.5,
        ])
        res_smooth = np.diff(params[2 : 2 + n_ctrl], n=2) * 1.0
        return np.concatenate([res_cov, res_in, res_bead, res_ends, res_smooth])

    p0 = np.concatenate([[xy_init[0, 0], xy_init[0, 1]], ctrl_init, [s_bead_init, 0.0]])
    lb = np.full_like(p0, -np.inf)
    ub = np.full_like(p0, np.inf)
    lb[2 + n_ctrl] = S_BEAD_MIN
    ub[2 + n_ctrl] = S_BEAD_MAX
    lb[3 + n_ctrl] = -0.25
    ub[3 + n_ctrl] = 0.25
    opt = least_squares(loss_fn, p0, bounds=(lb, ub), method="trf", max_nfev=140)
    verts, _, _, _, s_bead = build_3d_state(opt.x)
    return verts, s_bead


# -----------------------------------------------------------------------------
# MuJoCo MJCF builder & concentric zero-penetration initial state setter
# -----------------------------------------------------------------------------
def build_mjcf(k_bend=K_BEND, fric_loss=FRIC_LOSS, j_damp=J_DAMP):
    f_px, cx_px, cy_px = K_CAM[0, 0], K_CAM[0, 2], K_CAM[1, 2]
    off4_deg = float(np.rad2deg(OFF4_RAD))
    kg_deg = float(np.rad2deg(KG_RAD_PER_UNIT))

    x_gl = R_CAM[0, :]
    y_gl = -R_CAM[1, :]
    xyaxes_str = " ".join(f"{v:.8f}" for v in np.concatenate([x_gl, y_gl]))
    pos_str = " ".join(f"{v:.8f}" for v in C_WORLD)
    pp_x, pp_y = 320.0 - cx_px, 240.0 - cy_px

    # Novel 3/4 front-right elevated camera framing full paper, rope, nut & SO-100 robot arm
    nov_pos = np.array([0.34, -0.45, 0.30])
    nov_tgt = np.array([0.00, -0.21, 0.05])
    nov_fwd = nov_tgt - nov_pos
    nov_fwd /= np.linalg.norm(nov_fwd)
    nov_right = np.cross(nov_fwd, [0.0, 0.0, 1.0])
    nov_right /= np.linalg.norm(nov_right)
    nov_up = np.cross(nov_right, nov_fwd)
    nov_up /= np.linalg.norm(nov_up)
    nov_pos_str = " ".join(f"{v:.5f}" for v in nov_pos)
    nov_xy_str = " ".join(f"{v:.6f}" for v in np.concatenate([nov_right, nov_up]))

    # Paper visual geometry on Z=0 (group 2: visible in novel view, hidden in camera foreground pass)
    p_top, p_right, p_bot, p_left = PW_PAPER
    p_center = 0.25 * (p_top + p_right + p_bot + p_left)
    u_vec = 0.5 * ((p_right - p_top) + (p_bot - p_left))
    v_vec = 0.5 * ((p_bot - p_right) + (p_left - p_top))
    half_w = 0.5 * np.linalg.norm(u_vec)
    half_l = 0.5 * np.linalg.norm(v_vec)
    ex_p = u_vec / (2.0 * half_w)
    ey_p = -v_vec / (2.0 * half_l)
    xyaxes_paper = " ".join(f"{x:.6f}" for x in np.concatenate([ex_p, ey_p]))

    # Compliant tapered V-pocket gripper collision pads (group 3: physical contact only)
    g_touch, y_top, y_tip, z_c, half_z, taper_deg = 12.2, -0.0615, -0.1195, -0.0015, 0.0125, -4.0
    y_mid, half_y = 0.5 * (y_top + y_tip), 0.5 * (y_top - y_tip)
    tap_rad = np.deg2rad(taper_deg)
    r_tap = np.array([
        [np.cos(tap_rad), -np.sin(tap_rad), 0.0],
        [np.sin(tap_rad), np.cos(tap_rad), 0.0],
        [0.0, 0.0, 1.0],
    ])
    seam_mid = np.array([0.0112, y_mid, z_c])

    def fj_box(dx, dy, dz):
        return seam_mid + r_tap @ np.array([dx, dy, dz])

    fj_main = fj_box(+0.0040, 0.0, 0.0)
    fj_rail1 = fj_box(+0.0012, 0.0, -(half_z - 0.0020))
    fj_rail2 = fj_box(+0.0012, 0.0, +(half_z - 0.0020))
    fj_lip = fj_box(+0.0008, -(half_y - 0.0020), 0.0)

    ang_touch = np.deg2rad(kg_deg * g_touch)
    c_t, s_t = np.cos(-ang_touch), np.sin(-ang_touch)
    rz_inv = np.array([[c_t, -s_t, 0.0], [s_t, c_t, 0.0], [0.0, 0.0, 1.0]])
    mj_euler_z = -float(np.rad2deg(ang_touch)) + taper_deg

    def mj_box(dx, dy, dz):
        return rz_inv @ ((seam_mid + r_tap @ np.array([dx, dy, dz])) - PIV_MJ)

    mj_main = mj_box(-0.0045, 0.0, 0.0)
    mj_rail1 = mj_box(-0.0014, 0.0, -(half_z - 0.0020))
    mj_rail2 = mj_box(-0.0014, 0.0, +(half_z - 0.0020))
    mj_lip = mj_box(-0.0010, -(half_y - 0.0020), 0.0)

    ang_vis = np.deg2rad(kg_deg * 2.5)
    cv_t, sv_t = np.cos(-ang_vis), np.sin(-ang_vis)
    rz_vis_inv = np.array([[cv_t, -sv_t, 0.0], [sv_t, cv_t, 0.0], [0.0, 0.0, 1.0]])
    mj_vis = rz_vis_inv @ (np.array([0.0060, -0.0850, -0.0035]) - PIV_MJ)
    mj_vis_euler = -float(np.rad2deg(ang_vis)) + 6.0

    lines = [f'''
<mujoco model="so100_rope_sim">
  <option timestep="0.0005" integrator="implicitfast" solver="Newton" cone="elliptic" impratio="60" iterations="50" noslip_iterations="0"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight ambient="0.42 0.42 0.42" diffuse="0.52 0.52 0.52" specular="0.18 0.18 0.18"/>
    <quality shadowsize="2048"/>
  </visual>
  <asset>
    <texture name="tex_granite" type="2d" builtin="flat" width="512" height="512" rgb1="0.5 0.5 0.5"/>
    <material name="mat_granite" texture="tex_granite" texrepeat="12 12" specular="0.22" shininess="0.35"/>
    <texture name="tex_paper" type="2d" builtin="flat" width="400" height="512" rgb1="0.82 0.82 0.83"/>
    <material name="mat_paper" texture="tex_paper" texrepeat="1 1" specular="0.05" shininess="0.10"/>
  </asset>
  <default>
    <geom solref="0.004 1.0" solimp="0.92 0.97 0.001"/>
    <default class="robot_vis"><geom contype="0" conaffinity="0"/></default>
    <default class="gripper_pad">
      <geom contype="2" conaffinity="1" priority="2" condim="4" friction="3.6 0.08 0.008" solref="0.008 1.1" solimp="0.90 0.98 0.001"/>
    </default>
    <default class="rope_geom">
      <geom contype="1" conaffinity="7" priority="0" condim="3" friction="{MU_ROPE_FLOOR:.3f} 0.005 0.0002" rgba="0.87 0.84 0.56 1"/>
    </default>
    <default class="rope_joint">
      <joint type="hinge" stiffness="{k_bend:.6f}" damping="{j_damp:.7f}" frictionloss="{fric_loss:.7f}" armature="0.000006"
             range="-62 62" solreflimit="0.012 1.0"/>
    </default>
  </default>
  <worldbody>
    <light pos="-0.12 -0.28 0.85" dir="0.14 0.10 -1" diffuse="0.72 0.72 0.72" specular="0.22 0.22 0.22" castshadow="true"/>
    <camera name="rec" pos="{pos_str}" xyaxes="{xyaxes_str}"
            sensorsize="0.0064 0.0048" resolution="640 480"
            focalpixel="{f_px:.6f} {f_px:.6f}" principalpixel="{pp_x:.6f} {pp_y:.6f}"/>
    <camera name="novel" pos="{nov_pos_str}" xyaxes="{nov_xy_str}" fovy="50"/>

    <geom name="table_floor" group="2" type="plane" size="0.8 0.8 0.05" contype="4" conaffinity="1" priority="0"
          friction="{MU_ROPE_FLOOR:.3f} 0.005 0.0003" material="mat_granite"/>
    <geom class="robot_vis" group="2" name="vis_paper" type="box" pos="{p_center[0]:.5f} {p_center[1]:.5f} 0.0003"
          xyaxes="{xyaxes_paper}" size="{half_w:.5f} {half_l:.5f} 0.0002" material="mat_paper"/>
    <geom class="robot_vis" group="2" name="vis_tape1" type="box" pos="{p_top[0]:.5f} {p_top[1]:.5f} 0.0006"
          xyaxes="{xyaxes_paper}" size="0.009 0.007 0.0002" rgba="0.12 0.32 0.72 1"/>
    <geom class="robot_vis" group="2" name="vis_tape2" type="box" pos="{p_bot[0]:.5f} {p_bot[1]:.5f} 0.0006"
          xyaxes="{xyaxes_paper}" size="0.011 0.010 0.0002" rgba="0.12 0.32 0.72 1"/>
    <geom class="robot_vis" group="2" name="vis_wall_rear" type="box" pos="-0.15 0.18 0.32" euler="0 0 -15"
          size="0.90 0.012 0.32" rgba="0.85 0.85 0.84 1"/>
    <geom class="robot_vis" group="2" name="vis_wall_left" type="box" pos="-0.48 -0.25 0.32" euler="0 0 -15"
          size="0.012 0.70 0.32" rgba="0.82 0.82 0.81 1"/>
    <geom class="robot_vis" group="2" name="vis_backsplash_rear" type="box" pos="-0.15 0.165 0.048" euler="0 0 -15"
          size="0.88 0.010 0.048" rgba="0.48 0.47 0.45 1"/>

    <body name="base" pos="0 0 0">
      <geom class="robot_vis" group="2" name="base_plate" type="box" pos="0 -0.025 0.008" size="0.048 0.055 0.008" rgba="0.93 0.93 0.92 1"/>
      <geom class="robot_vis" group="2" name="base_col" type="cylinder" pos="0 -0.0452 0.036" size="0.030 0.028" rgba="0.93 0.93 0.92 1"/>
      <geom class="robot_vis" group="2" name="base_servo" type="box" pos="0 -0.020 0.038" size="0.022 0.032 0.022" rgba="0.12 0.12 0.12 1"/>
      <body name="shoulder" pos="0 -0.0452 0.0165" gravcomp="1">
        <joint name="j0" type="hinge" axis="0 0 -1" damping="2.0" armature="0.02"/>
        <geom class="robot_vis" name="sh_box" type="box" pos="0 -0.015 0.072" size="0.026 0.028 0.034" rgba="0.94 0.94 0.93 1"/>
        <geom class="robot_vis" name="sh_servo" type="box" pos="0 -0.028 0.098" size="0.021 0.022 0.022" rgba="0.12 0.12 0.12 1"/>
        <body name="upper_arm" pos="0 -0.0306 0.1025" gravcomp="1">
          <joint name="j1" type="hinge" axis="-1 0 0" damping="2.0" armature="0.02"/>
          <geom class="robot_vis" name="ua_link" type="capsule" fromto="0 0 0 0 -0.11257 -0.028" size="0.021" rgba="0.94 0.94 0.93 1"/>
          <geom class="robot_vis" name="ua_servo" type="box" pos="0 -0.105 -0.022" size="0.021 0.025 0.020" rgba="0.12 0.12 0.12 1"/>
          <body name="lower_arm" pos="0 -0.11257 -0.028" gravcomp="1">
            <joint name="j2" type="hinge" axis="1 0 0" damping="2.0" armature="0.015"/>
            <geom class="robot_vis" name="la_horn" type="cylinder" fromto="-0.023 0 0 0.023 0 0" size="0.018" rgba="0.95 0.95 0.94 1"/>
            <geom class="robot_vis" name="la_link" type="capsule" fromto="0 0 0 0 -0.1349 0.0052" size="0.018" rgba="0.94 0.94 0.93 1"/>
            <geom class="robot_vis" name="la_servo" type="box" pos="0 -0.122 0.005" size="0.020 0.024 0.019" rgba="0.12 0.12 0.12 1"/>
            <body name="wrist_pitch" pos="0 -0.1349 0.0052" gravcomp="1">
              <joint name="j3" type="hinge" axis="1 0 0" damping="1.5" armature="0.01"/>
              <geom class="robot_vis" name="wp_bracket" type="box" pos="0 -0.030 0" size="0.022 0.026 0.018" rgba="0.94 0.94 0.93 1"/>
              <geom class="robot_vis" name="wp_servo" type="box" pos="0 -0.036 0" size="0.019 0.022 0.020" rgba="0.12 0.12 0.12 1"/>
              <body name="fixed_jaw" pos="0 -0.0601 0" euler="0 {off4_deg:.4f} 0" gravcomp="1">
                <joint name="j4" type="hinge" axis="0 1 0" damping="1.0" armature="0.005"/>
                <geom class="gripper_pad" name="fj_housing" type="box" pos="0.003 -0.034 -0.002" size="0.026 0.025 0.015" rgba="0.94 0.94 0.93 1"/>
                <geom class="robot_vis" name="fj_servo" type="box" pos="-0.008 -0.034 -0.001" size="0.020 0.018 0.018" rgba="0.12 0.12 0.12 1"/>
                <geom class="gripper_pad" group="3" name="fj_pad"   type="box" pos="{fj_main[0]:.5f} {fj_main[1]:.5f} {fj_main[2]:.5f}" euler="0 0 {taper_deg:.3f}" size="0.0040 {half_y:.5f} {half_z:.5f}"/>
                <geom class="gripper_pad" group="3" name="fj_rail1" type="box" pos="{fj_rail1[0]:.5f} {fj_rail1[1]:.5f} {fj_rail1[2]:.5f}" euler="0 0 {taper_deg:.3f}" size="0.0022 {half_y-0.001:.5f} 0.0020"/>
                <geom class="gripper_pad" group="3" name="fj_rail2" type="box" pos="{fj_rail2[0]:.5f} {fj_rail2[1]:.5f} {fj_rail2[2]:.5f}" euler="0 0 {taper_deg:.3f}" size="0.0022 {half_y-0.001:.5f} 0.0020"/>
                <geom class="gripper_pad" group="3" name="fj_lip"   type="box" pos="{fj_lip[0]:.5f} {fj_lip[1]:.5f} {fj_lip[2]:.5f}" euler="0 0 {taper_deg:.3f}" size="0.0022 0.0020 {half_z-0.001:.5f}"/>
                <geom class="robot_vis" name="fj_vis_wedge" type="box" pos="0.0150 -0.0850 -0.0035" euler="0 0 -4.5" size="0.0038 0.0230 0.0095" rgba="0.94 0.94 0.93 1"/>
                <geom class="robot_vis" name="fj_green" type="capsule" fromto="{P_FJ_GREEN_C[0]:.5f} {P_FJ_GREEN_C[1]:.5f} {P_FJ_GREEN_C[2]:.5f} {P_FJ_GREEN_T[0]:.5f} {P_FJ_GREEN_T[1]:.5f} {P_FJ_GREEN_T[2]:.5f}" size="0.0045" rgba="0.38 0.55 0.15 1"/>
                <body name="moving_jaw" pos="{PIV_MJ[0]:.5f} {PIV_MJ[1]:.5f} 0" gravcomp="1">
                  <joint name="j_grip" type="hinge" axis="0 0 1" damping="0.15" armature="0.001"/>
                  <geom class="robot_vis" name="mj_hub" type="cylinder" fromto="0 0 -0.017 0 0 0.015" size="0.013" rgba="0.94 0.94 0.93 1"/>
                  <geom class="gripper_pad" group="3" name="mj_pad"   type="box" pos="{mj_main[0]:.5f} {mj_main[1]:.5f} {mj_main[2]:.5f}" euler="0 0 {mj_euler_z:.3f}" size="0.0045 {half_y:.5f} {half_z:.5f}"/>
                  <geom class="gripper_pad" group="3" name="mj_rail1" type="box" pos="{mj_rail1[0]:.5f} {mj_rail1[1]:.5f} {mj_rail1[2]:.5f}" euler="0 0 {mj_euler_z:.3f}" size="0.0022 {half_y-0.001:.5f} 0.0020"/>
                  <geom class="gripper_pad" group="3" name="mj_rail2" type="box" pos="{mj_rail2[0]:.5f} {mj_rail2[1]:.5f} {mj_rail2[2]:.5f}" euler="0 0 {mj_euler_z:.3f}" size="0.0022 {half_y-0.001:.5f} 0.0020"/>
                  <geom class="gripper_pad" group="3" name="mj_lip"   type="box" pos="{mj_lip[0]:.5f} {mj_lip[1]:.5f} {mj_lip[2]:.5f}" euler="0 0 {mj_euler_z:.3f}" size="0.0022 0.0020 {half_z-0.001:.5f}"/>
                  <geom class="robot_vis" name="mj_vis_wedge" type="box" pos="{mj_vis[0]:.5f} {mj_vis[1]:.5f} {mj_vis[2]:.5f}" euler="0 0 {mj_vis_euler:.3f}" size="0.0042 0.0230 0.0095" rgba="0.94 0.94 0.93 1"/>
                  <geom class="robot_vis" name="mj_green" type="capsule" fromto="{D_MJ_GREEN_C[0]:.5f} {D_MJ_GREEN_C[1]:.5f} {D_MJ_GREEN_C[2]:.5f} {D_MJ_GREEN_T[0]:.5f} {D_MJ_GREEN_T[1]:.5f} {D_MJ_GREEN_T[2]:.5f}" size="0.0045" rgba="0.38 0.55 0.15 1"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
''']

    lines.append('    <body name="rope_0" pos="0 0 0.01"><freejoint name="rope_root"/>')
    r0 = R_TAIL if 0 in TAIL_SEGS else R_CORD
    lines.append(f'      <geom class="rope_geom" name="rg_0" type="capsule" fromto="0 0 0 {SEG_LEN} 0 0" size="{r0}" mass="0.00013"/>')
    for i in range(1, N_SEG):
        ri = R_TAIL if i in TAIL_SEGS else R_CORD
        lines.append(f'      <body name="rope_{i}" pos="{SEG_LEN} 0 0">')
        lines.append(f'        <joint type="hinge" name="rj_{i}_x" axis="1 0 0" stiffness="{k_bend*0.4:.6f}" damping="0.000025" armature="0.000004" range="-90 90"/>')
        lines.append(f'        <joint class="rope_joint" name="rj_{i}_y" axis="0 1 0"/>')
        lines.append(f'        <joint class="rope_joint" name="rj_{i}_z" axis="0 0 1"/>')
        lines.append(f'        <geom class="rope_geom" name="rg_{i}" type="capsule" fromto="0 0 0 {SEG_LEN} 0 0" size="{ri}" mass="0.00013"/>')
        if i in KNOT_SEGS:
            lines.append(f'        <geom class="rope_geom" name="rk_{i}" type="sphere" pos="{0.5*SEG_LEN} 0 0" size="{R_KNOT}" mass="0.00040"/>')
    for _ in range(1, N_SEG):
        lines.append("      </body>")
    lines.append("    </body>")

    r_mid = 0.5 * (R_NUT_IN + R_NUT_OUT)
    half_rad = 0.5 * (R_NUT_OUT - R_NUT_IN)
    half_tan = R_NUT_OUT * np.tan(np.pi / 6.0)
    lines.append('    <body name="hex_nut" pos="0 0 0.02"><freejoint name="nut_free"/>')
    for k in range(6):
        ang_deg = k * 60.0 + 30.0
        ang = np.deg2rad(ang_deg)
        cy, cz = r_mid * np.cos(ang), r_mid * np.sin(ang)
        lines.append(
            f'      <geom name="nut_w{k}" type="box" pos="0 {cy:.5f} {cz:.5f}" euler="{ang_deg} 0 0" '
            f'size="{H_NUT_HALF:.5f} {half_rad:.5f} {half_tan:.5f}" contype="1" conaffinity="7" priority="1" condim="3" '
            f'friction="0.03 0.001 0.0001" mass="0.0033" rgba="0.16 0.16 0.18 1"/>'
        )
    lines.append("    </body></worldbody>")

    lines.append("  <contact>")
    for i in range(N_SEG):
        for j in range(i + 2, min(N_SEG, i + 4)):
            lines.append(f'    <exclude body1="rope_{i}" body2="rope_{j}"/>')
    for k in range(6):
        lines.append(
            f'    <pair geom1="nut_w{k}" geom2="table_floor" condim="3" '
            f'friction="{MU_NUT_FLOOR:.3f} {MU_NUT_FLOOR:.3f} 0.002 0.0001 0.0001"/>'
        )
    lines.append("  </contact>")

    lines.append('''
  <actuator>
    <position name="a_j0" joint="j0" kp="4500" kv="0"/>
    <position name="a_j1" joint="j1" kp="5500" kv="0"/>
    <position name="a_j2" joint="j2" kp="5000" kv="0"/>
    <position name="a_j3" joint="j3" kp="3500" kv="0"/>
    <position name="a_j4" joint="j4" kp="2500" kv="0"/>
    <position name="a_grip" joint="j_grip" kp="14" kv="0.6" forcerange="-0.600 0.600"/>
    <velocity name="v_j0" joint="j0" kv="120"/>
    <velocity name="v_j1" joint="j1" kv="140"/>
    <velocity name="v_j2" joint="j2" kv="130"/>
    <velocity name="v_j3" joint="j3" kv="90"/>
    <velocity name="v_j4" joint="j4" kv="60"/>
  </actuator>
</mujoco>
''')
    return "\n".join(lines)


def set_initial_state(m, d, verts, s_bead, q_robot0):
    m.qpos_spring[:] = m.qpos0[:]
    d.qpos[:6] = q_robot0
    d.ctrl[:6] = q_robot0
    d.ctrl[6:11] = 0.0

    u0 = verts[1] - verts[0]
    u0 /= np.linalg.norm(u0)
    z_up = np.array([0.0, 0.0, 1.0])
    y0 = np.cross(z_up, u0)
    y0 /= np.linalg.norm(y0) + 1e-9
    z0 = np.cross(u0, y0)
    r_cur = np.column_stack([u0, y0, z0])

    adr_root = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "rope_root")]
    d.qpos[adr_root : adr_root + 3] = verts[0]
    d.qpos[adr_root + 3 : adr_root + 7] = rotmat_to_quat_wxyz(r_cur)

    for i in range(1, N_SEG):
        ui_world = verts[i + 1] - verts[i]
        ui_world /= np.linalg.norm(ui_world)
        v_loc = r_cur.T @ ui_world
        az = float(np.arcsin(np.clip(v_loc[1], -0.999, 0.999)))
        ay = float(np.arctan2(-v_loc[2], max(v_loc[0], 1e-6)))
        adr_x = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"rj_{i}_x")]
        adr_y = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"rj_{i}_y")]
        adr_z = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"rj_{i}_z")]
        d.qpos[adr_x] = 0.0
        d.qpos[adr_y] = ay
        d.qpos[adr_z] = az
        m.qpos_spring[adr_z] = Z_SPRING_SET * az
        cy, sy = np.cos(ay), np.sin(ay)
        cz, sz = np.cos(az), np.sin(az)
        ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
        rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
        r_cur = r_cur @ ry @ rz

    mujoco.mj_kinematics(m, d)
    rbids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"rope_{i}") for i in range(N_SEG)]
    r_starts = d.xpos[rbids]
    r_end_last = r_starts[-1] + d.xmat[rbids[-1]].reshape(3, 3)[:, 0] * SEG_LEN
    r_verts = np.vstack([r_starts, [r_end_last]])

    sb_i = int(np.clip(np.floor(s_bead), 0, N_SEG - 1))
    sb_f = s_bead - sb_i
    p_nut_exact = (1.0 - sb_f) * r_verts[sb_i] + sb_f * r_verts[sb_i + 1]
    p_nut_exact[2] = max(p_nut_exact[2], R_NUT_OUT + 0.0002)

    ax_nut = r_verts[min(N_SEG, sb_i + 2)] - r_verts[max(0, sb_i - 1)]
    ax_nut /= np.linalg.norm(ax_nut) + 1e-9
    ey_nut = np.cross(z_up, ax_nut)
    ey_nut /= np.linalg.norm(ey_nut) + 1e-9
    ez_nut = np.cross(ax_nut, ey_nut)
    r_nut = np.column_stack([ax_nut, ey_nut, ez_nut])

    adr_nut = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "nut_free")]
    d.qpos[adr_nut : adr_nut + 3] = p_nut_exact
    d.qpos[adr_nut + 3 : adr_nut + 7] = rotmat_to_quat_wxyz(r_nut)
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)


# -----------------------------------------------------------------------------
# Zero-disk procedural textures & single-frame background plate synthesis
# -----------------------------------------------------------------------------
def make_seamless_granite_texture(h=512, w=512, seed=7):
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(h)[:, None] * h
    fx = np.fft.fftfreq(w)[None, :] * w
    r2 = fx * fx + fy * fy
    base = np.full((h, w, 3), [136.0, 134.0, 128.0], dtype=np.float32)
    for sigma_px, amp in ((18.0, 26.0), (7.0, 38.0), (3.0, 48.0), (1.3, 30.0)):
        n = rng.normal(0.0, 1.0, (h, w))
        filt = np.exp(-2.0 * (np.pi ** 2) * (sigma_px ** 2) * r2 / (h * w))
        nb = np.fft.ifft2(np.fft.fft2(n) * filt).real.astype(np.float32)
        nb /= nb.std() + 1e-6
        base[:, :, 0] += amp * nb
        base[:, :, 1] += amp * 0.98 * nb
        base[:, :, 2] += amp * 0.93 * nb
    n_f = rng.uniform(0.0, 1.0, (h, w))
    filt_f = np.exp(-2.0 * (np.pi ** 2) * (1.8 ** 2) * r2 / (h * w))
    flecks = np.fft.ifft2(np.fft.fft2(n_f) * filt_f).real
    fn = (flecks - flecks.min()) / (flecks.max() - flecks.min() + 1e-6)
    base[fn < 0.30] *= 0.44
    bright = fn > 0.72
    base[bright] = np.minimum(235.0, base[bright] * 1.25 + 16.0)
    return np.clip(base, 18, 240).astype(np.uint8)


def make_letter_paper_texture(h=512, w=400):
    img = np.full((h, w, 3), [202, 203, 205], dtype=np.uint8)
    for y in np.linspace(int(0.10 * h), int(0.95 * h), 32).round().astype(int):
        cv2.line(img, (0, int(y)), (int(0.90 * w), int(y)), (184, 189, 198), 1)
    perf_x = int(0.89 * w)
    for y in range(0, h, 6):
        cv2.line(img, (perf_x, y), (perf_x, min(h - 1, y + 3)), (170, 172, 176), 1)
    hole_x = int(0.945 * w)
    for frac_y in (0.11, 0.50, 0.89):
        cv2.circle(img, (hole_x, int(round(frac_y * h))), int(0.015 * h), (55, 55, 55), -1, cv2.LINE_AA)
    return img


def upload_procedural_textures(m):
    for tname, img_rgb in (
        ("tex_granite", make_seamless_granite_texture(512, 512, seed=7)),
        ("tex_paper", make_letter_paper_texture(512, 400)),
    ):
        tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TEXTURE, tname)
        if tid < 0:
            continue
        adr = m.tex_adr[tid]
        h, w, nch = m.tex_height[tid], m.tex_width[tid], m.tex_nchannel[tid]
        if nch == 3:
            m.tex_data[adr : adr + h * w * 3] = img_rgb[::-1].ravel()
        elif nch == 4:
            rgba = np.dstack([img_rgb[::-1], np.full((h, w), 255, np.uint8)])
            m.tex_data[adr : adr + h * w * 4] = rgba.ravel()


def synthesize_clean_background(first_bgr, mask0, q0, m):
    """Synthesize static background plate solely from IN/first.png, IN/mask_rope.png, and q0."""
    h_img, w_img = first_bgr.shape[:2]
    d = mujoco.MjData(m)
    d.qpos[:6] = q0
    mujoco.mj_forward(m, d)

    base_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    sh_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "shoulder")
    mov_gids = np.zeros(m.ngeom, dtype=bool)
    for gid in range(m.ngeom):
        bid = m.geom_bodyid[gid]
        gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if (
            bid not in (0, base_bid, sh_bid)
            and m.geom_group[gid] == 0
            and not (gname.startswith("rg_") or gname.startswith("rk_") or gname.startswith("nut_"))
        ):
            mov_gids[gid] = True

    ren = mujoco.Renderer(m, height=h_img, width=w_img)
    ren.enable_segmentation_rendering()
    opt = mujoco.MjvOption()
    opt.geomgroup[2] = 0
    opt.geomgroup[3] = 0
    ren.update_scene(d, camera="rec", scene_option=opt)
    seg = ren.render()[:, :, 0]
    ren.close()

    valid = seg >= 0
    mov_mask = np.zeros((h_img, w_img), dtype=bool)
    mov_mask[valid] = mov_gids[seg[valid]]

    yy, xx = np.mgrid[0:h_img, 0:w_img]
    rem_rob = cv2.dilate(mov_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))) > 0
    rem_rob &= ~((xx < 128) & (yy > 56))
    rem_rope = cv2.dilate(mask0.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))) > 0
    hole = rem_rob | rem_rope

    out = first_bgr.copy()
    paper_poly = np.zeros((h_img, w_img), dtype=np.uint8)
    cv2.fillConvexPoly(paper_poly, np.round(CORNERS_2D).astype(np.int32), 1)
    paper_bool = paper_poly > 0
    near_rope_paper = (
        cv2.dilate(mask0.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (43, 43))) > 0
    ) & paper_bool
    clean_paper_ref = paper_bool & (~near_rope_paper) & (~rem_rob)
    if clean_paper_ref.any():
        py_c, px_c = np.where(clean_paper_ref)
        sub = np.linspace(0, len(py_c) - 1, min(4000, len(py_c))).round().astype(int)
        u_s, v_s = px_c[sub] / float(w_img), py_c[sub] / float(h_img)
        a_mat = np.column_stack([np.ones_like(u_s), u_s, v_s, u_s * u_s, u_s * v_s, v_s * v_s])
        coef, _, _, _ = np.linalg.lstsq(a_mat, first_bgr[py_c[sub], px_c[sub]].astype(float), rcond=None)
        paper_hole = (hole | near_rope_paper) & paper_bool
        if paper_hole.any():
            hy, hx = np.where(paper_hole)
            uh, vh = hx / float(w_img), hy / float(h_img)
            ah = np.column_stack([np.ones_like(uh), uh, vh, uh * uh, uh * vh, vh * vh])
            pred = ah @ coef + np.random.default_rng(7).normal(0, 1.8, (len(hy), 3))
            out[hy, hx] = np.clip(pred, 0, 255).astype(np.uint8)

    wall_line_y = 102.0 - (102.0 - 83.0) * (xx - 138.0) / (324.0 - 138.0)
    wall_bool = (yy < wall_line_y) & (xx < 326)
    wall_hole = hole & wall_bool
    if wall_hole.any():
        clean_wall = wall_bool & (~hole) & (xx >= 136)
        if clean_wall.sum() > 50:
            wy_c, wx_c = np.where(clean_wall)
            a_w = np.column_stack([np.ones_like(wx_c), wx_c / float(w_img), wy_c / float(h_img)])
            coef_w, _, _, _ = np.linalg.lstsq(a_w, first_bgr[wy_c, wx_c].astype(float), rcond=None)
            hy, hx = np.where(wall_hole)
            pred_w = np.column_stack([np.ones_like(hx), hx / float(w_img), hy / float(h_img)]) @ coef_w
            pred_w += np.random.default_rng(42).normal(0, 1.8, pred_w.shape)
            out[hy, hx] = np.clip(pred_w, 0, 255).astype(np.uint8)

    granite_bool = (~paper_bool) & (~wall_bool)
    granite_hole = hole & granite_bool
    if granite_hole.any():
        gray_img = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2GRAY)
        clean_granite = granite_bool & (~hole) & (~((xx < 175) & (yy < 165))) & (gray_img > 30)
        if clean_granite.any():
            g_med = np.median(first_bgr[clean_granite], axis=0).astype(np.uint8)
            tmp_g = first_bgr.copy()
            tmp_g[~clean_granite] = g_med
            low_g = cv2.GaussianBlur(
                cv2.inpaint(tmp_g, (~clean_granite).astype(np.uint8) * 255, 7, cv2.INPAINT_TELEA), (15, 15), 4.0
            )
            eroded_cg = cv2.erode(clean_granite.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
            cy_pool, cx_pool = np.where(eroded_cg)
            synth_g = out.copy()
            rng = np.random.default_rng(123)
            ys_g, xs_g = np.where(granite_hole)
            if len(cy_pool) > 50:
                for by in range(int(ys_g.min()), int(ys_g.max()) + 1, 16):
                    for bx in range(int(xs_g.min()), int(xs_g.max()) + 1, 16):
                        sub_h = granite_hole[by : min(h_img, by + 20), bx : min(w_img, bx + 20)]
                        if not sub_h.any():
                            continue
                        y_diffs = np.abs(cy_pool - (by + 8))
                        near_idxs = np.where(y_diffs <= np.percentile(y_diffs, 15) + 18)[0]
                        pick = near_idxs[rng.integers(0, len(near_idxs))]
                        ph, pw = sub_h.shape
                        sy = int(np.clip(cy_pool[pick] - 10, 0, h_img - ph))
                        sx = int(np.clip(cx_pool[pick] - 10, 0, w_img - pw))
                        src_patch = first_bgr[sy : sy + ph, sx : sx + pw].astype(float)
                        src_low = cv2.GaussianBlur(src_patch, (15, 15), 4.0)
                        dst_low = low_g[by : by + ph, bx : bx + pw].astype(float)
                        adapted = np.clip(dst_low + (src_patch - src_low), 0, 255).astype(np.uint8)
                        cur = synth_g[by : by + ph, bx : bx + pw]
                        cur[sub_h] = adapted[sub_h]
            out[granite_hole] = synth_g[granite_hole]

    seam_band = hole & (np.abs(yy - wall_line_y) < 8) & (xx < 328)
    if seam_band.any():
        blurred_out = cv2.GaussianBlur(out, (13, 13), 3.5)
        out[seam_band] = blurred_out[seam_band]

    alpha_h = cv2.GaussianBlur((hole | near_rope_paper).astype(np.float32), (11, 11), 2.8)[:, :, None]
    out = np.clip(first_bgr.astype(np.float32) * (1.0 - alpha_h) + out.astype(np.float32) * alpha_h, 0, 255).astype(np.uint8)
    return out


def project_soft_shadow_mask(d, rope_bids, nut_bid, h=480, w=640):
    r_pos = d.xpos[rope_bids]
    nut_p = d.xpos[nut_bid]
    light_dir = np.array([0.14, 0.10, -1.0])
    sh_img = np.zeros((h, w), dtype=np.float32)

    s_pts = []
    alphas = []
    for p in r_pos:
        t = max(0.0, p[2]) / (-light_dir[2])
        s_pts.append([p[0] + t * light_dir[0], p[1] + t * light_dir[1], 0.0005])
        alphas.append(float(np.clip(0.30 * np.exp(-max(0.0, p[2] - 0.004) / 0.075), 0.05, 0.30)))
    s_uv, _ = project_3d(np.array(s_pts))
    s_uv_i = np.round(s_uv).astype(np.int32)
    for i in range(len(s_uv_i) - 1):
        cv2.line(sh_img, tuple(s_uv_i[i]), tuple(s_uv_i[i + 1]), 0.5 * (alphas[i] + alphas[i + 1]), 6, cv2.LINE_AA)

    tn = max(0.0, nut_p[2]) / (-light_dir[2])
    snp = np.array([nut_p[0] + tn * light_dir[0], nut_p[1] + tn * light_dir[1], 0.0005])
    nuv, nzc = project_3d([snp])
    nr_px = int(round(K_CAM[0, 0] * 0.0112 / max(float(nzc[0]), 0.1)))
    n_alpha = float(np.clip(0.40 * np.exp(-max(0.0, nut_p[2] - 0.011) / 0.085), 0.08, 0.40))
    cv2.circle(sh_img, tuple(np.round(nuv[0]).astype(int)), nr_px, n_alpha, -1, cv2.LINE_AA)
    return cv2.GaussianBlur(sh_img, (13, 13), 3.8)


# -----------------------------------------------------------------------------
# Main single-pass forward simulation & output writer
# -----------------------------------------------------------------------------
def simulate_episode(in_dir, out_dir, do_render=False):
    os.makedirs(out_dir, exist_ok=True)
    first_bgr = cv2.imread(os.path.join(in_dir, "first.png"), cv2.IMREAD_COLOR)
    mask0_raw = cv2.imread(os.path.join(in_dir, "mask_rope.png"), cv2.IMREAD_GRAYSCALE)
    if first_bgr is None or mask0_raw is None:
        raise FileNotFoundError(f"Missing first.png or mask_rope.png in {in_dir}")
    mask0 = mask0_raw > 127

    rob = np.load(os.path.join(in_dir, "robot.npz"))
    t_arr = np.asarray(rob["t"], dtype=np.float64)
    joints_deg = np.asarray(rob["joints"], dtype=np.float64)
    gripper_arr = np.asarray(rob["gripper"], dtype=np.float64)
    n_frames = len(t_arr)

    kg_deg = float(np.rad2deg(KG_RAD_PER_UNIT))
    q_traj = np.zeros((n_frames, 6), dtype=np.float64)
    q_traj[:, :4] = np.deg2rad(joints_deg[:, :4] + DQ_DEG[None, :])
    q_traj[:, 4] = np.deg2rad(joints_deg[:, 4])
    q_traj[:, 5] = np.deg2rad(kg_deg * gripper_arr)

    verts, s_bead = fit_initial_rope_3d(first_bgr, mask0)
    m = mujoco.MjModel.from_xml_string(build_mjcf())
    if do_render:
        upload_procedural_textures(m)
        bg_plate_bgr = synthesize_clean_background(first_bgr, mask0, q_traj[0], m)
        bg_plate_rgb = cv2.cvtColor(bg_plate_bgr, cv2.COLOR_BGR2RGB)

    d = mujoco.MjData(m)
    set_initial_state(m, d, verts, s_bead, q_traj[0])

    # Pre-trajectory tabletop gravity equilibration (0.10 s) at t[0]
    for st in range(SETTLE_STEPS):
        d.ctrl[:6] = q_traj[0]
        d.ctrl[6:11] = 0.0
        mujoco.mj_step(m, d)
        if st % 20 == 19:
            d.qvel[6:] *= 0.65
    d.qvel[6:] = 0.0
    mujoco.mj_forward(m, d)

    obj_gids = np.zeros(m.ngeom, dtype=bool)
    fg_gids = np.zeros(m.ngeom, dtype=bool)
    base_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    for gid in range(m.ngeom):
        gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        bid = m.geom_bodyid[gid]
        if gname.startswith("rg_") or gname.startswith("rk_") or gname.startswith("nut_w"):
            obj_gids[gid] = True
            fg_gids[gid] = True
        elif bid != 0 and bid != base_bid and m.geom_group[gid] == 0:
            fg_gids[gid] = True

    ren_seg = mujoco.Renderer(m, height=480, width=640)
    ren_seg.enable_segmentation_rendering()
    cam_opt = mujoco.MjvOption()
    cam_opt.geomgroup[2] = 0
    cam_opt.geomgroup[3] = 0

    if do_render:
        ren_cam = mujoco.Renderer(m, height=480, width=640)
        ren_nov = mujoco.Renderer(m, height=480, width=640)
        nov_opt = mujoco.MjvOption()
        nov_opt.geomgroup[3] = 0
        rope_bids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"rope_{i}") for i in range(N_SEG)]
        nut_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hex_nut")

        cam_writer = imageio_ffmpeg.write_frames(
            os.path.join(out_dir, "camera.mp4"),
            (640, 480),
            fps=10,
            codec="libx264",
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            quality=8,
            ffmpeg_log_level="error",
        )
        nov_writer = imageio_ffmpeg.write_frames(
            os.path.join(out_dir, "novel.mp4"),
            (640, 480),
            fps=10,
            codec="libx264",
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            quality=8,
            ffmpeg_log_level="error",
        )
        cam_writer.send(None)
        nov_writer.send(None)

    masks_out = np.zeros((n_frames, 480, 640), dtype=bool)
    dt_sim = m.opt.timestep
    sim_time = float(t_arr[0]) if n_frames > 0 else 0.0

    for f_idx in range(n_frames):
        target_t = float(t_arr[f_idx])
        if f_idx > 0:
            dt_frm = max(float(t_arr[f_idx] - t_arr[f_idx - 1]), 1e-6)
            qdot_seg = (q_traj[f_idx, :5] - q_traj[f_idx - 1, :5]) / dt_frm
        else:
            dt_frm = 0.1
            qdot_seg = np.zeros(5)

        while sim_time < target_t - 1e-9:
            next_t = min(sim_time + dt_sim, target_t)
            alpha = (next_t - float(t_arr[f_idx - 1])) / max(float(t_arr[f_idx] - t_arr[f_idx - 1]), 1e-9)
            d.ctrl[:6] = (1.0 - alpha) * q_traj[f_idx - 1] + alpha * q_traj[f_idx]
            d.ctrl[6:11] = qdot_seg
            mujoco.mj_step(m, d)
            sim_time += dt_sim

        ren_seg.update_scene(d, camera="rec", scene_option=cam_opt)
        seg = ren_seg.render()[:, :, 0]
        valid = seg >= 0
        frm_mask = np.zeros((480, 640), dtype=bool)
        frm_mask[valid] = obj_gids[seg[valid]]
        masks_out[f_idx] = frm_mask

        if do_render:
            ren_cam.update_scene(d, camera="rec", scene_option=cam_opt)
            fg_rgb = ren_cam.render()
            fg_mask = np.zeros((480, 640), dtype=bool)
            fg_mask[valid] = fg_gids[seg[valid]]

            sh_alpha = project_soft_shadow_mask(d, rope_bids, nut_bid)
            cam_frm = (bg_plate_rgb.astype(np.float32) * (1.0 - sh_alpha[:, :, None])).astype(np.uint8)
            alpha_fg = cv2.GaussianBlur(fg_mask.astype(np.float32), (3, 3), 0.65)
            alpha_fg = np.where(fg_mask, 1.0, alpha_fg * 0.45)[:, :, None]
            fg_dil = cv2.dilate(fg_rgb, np.ones((3, 3), np.uint8))
            fg_src = np.where(fg_mask[:, :, None], fg_rgb, fg_dil)
            cam_frm = np.clip(cam_frm * (1.0 - alpha_fg) + fg_src * alpha_fg, 0, 255).astype(np.uint8)

            ren_nov.update_scene(d, camera="novel", scene_option=nov_opt)
            nov_frm = ren_nov.render()

            cam_writer.send(np.ascontiguousarray(cam_frm, dtype=np.uint8))
            nov_writer.send(np.ascontiguousarray(nov_frm, dtype=np.uint8))

    ren_seg.close()
    if do_render:
        cam_writer.close()
        nov_writer.close()
        ren_cam.close()
        ren_nov.close()

    np.savez_compressed(os.path.join(out_dir, "masks.npz"), rope=masks_out)


def main():
    parser = argparse.ArgumentParser(description="Simulate SO-100 robot interaction with knotted rope and hex nut.")
    parser.add_argument("IN", help="Input directory containing first.png, mask_rope.png, and robot.npz")
    parser.add_argument("OUT", help="Output directory for masks.npz (and camera.mp4, novel.mp4 with --render)")
    parser.add_argument("--render", action="store_true", help="Render OUT/camera.mp4 and OUT/novel.mp4 at 10 fps")
    args = parser.parse_args()
    simulate_episode(args.IN, args.OUT, do_render=args.render)


if __name__ == "__main__":
    main()
