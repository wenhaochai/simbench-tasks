#!/usr/bin/env python3
"""Physical 3D dual-arm compliant paintbrush & granular bead DEM simulator.

Usage:
    python sim.py IN OUT [--render]
"""
import argparse
import ctypes
import os
import subprocess

for _env_k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'OPENCV_NUM_THREADS'):
    os.environ.setdefault(_env_k, '1')

import numpy as np
import cv2
from scipy.spatial.transform import Rotation

cv2.setNumThreads(1)


SUB_DIR = os.path.dirname(os.path.abspath(__file__))

# Calibrated 6-DOF Product-of-Exponentials (PoE) screw axes (w_i, p_i) + home pose (M_rotvec, M_pos)
FK_PARAMS = np.array([
    -8.58817252e-04, -3.96529264e-04,  9.99999554e-01, -2.76450078e-03, -1.03785139e-03,  3.31536360e+00,
     2.96978078e-04,  9.99999906e-01, -3.00934164e-04,  4.77791293e-04, -3.52072675e-01,  1.23474168e-01,
    -9.53277073e-05,  9.99999273e-01, -1.19903268e-03, -2.80692284e-01, -1.37969296e+01,  1.78919313e-01,
     9.96202793e-01, -2.40822421e-04,  8.70627416e-02,  1.37218680e+01, -3.16468370e-03,  1.40758536e+00,
     2.83610373e-04,  9.99999937e-01,  2.39269242e-04, -3.58174588e-02, -7.16113206e+00,  2.04691793e-01,
     9.96159854e-01, -6.24621645e-04,  8.75507692e-02, -6.27940576e+00,  3.93179975e-03, -3.44149381e-01,
     7.57063521e-04,  1.48423224e+00, -9.06444603e-04,  5.72687260e-02, -2.43679936e-04,  2.12925587e-01,
], dtype=np.float64)

# Base 3D scene & rectilinear pinhole camera calibration (world frame = Left Arm base on table Z = 0)
F_CAM = 194.276462
CX_CAM = 130.610104
CY_CAM = 120.758829
RC_CAM = np.ascontiguousarray(
    Rotation.from_rotvec([1.90047815, -2.06730340, 0.55772512]).as_matrix(),
    dtype=np.float64,
)
TC_CAM = np.array([-0.27633579, 0.19952363, 0.41662374], dtype=np.float64)

DXR_BASE = -0.00779354
DYR_BASE = -0.49891676
YAWR_BASE = -0.08211795

GRIPL_BASE = np.array([-0.01975515, -0.00661545, 0.20718578, 0.11137952,  0.03007110, 0.03956912], dtype=np.float64)
GRIPR_BASE = np.array([ 0.01025541, -0.02299560, 0.18692895, 0.12394510, -0.01508784, 0.03003607], dtype=np.float64)
DIMS_BASE = np.array([0.10677532, 0.02498088, 0.04298941], dtype=np.float64)
SQ_PARAMS = np.array([0.16733637, 0.51730152, -0.37640606, -0.12555442, -0.04547563], dtype=np.float64)

# Fitted geometry, compliant elastica/DEM physics, and optical PSF parameters
TUNED_CFG = {
    'dxR_adj': 0.005500,
    'dyR_adj': -0.014800,
    'yawR_adj': -0.013200,
    'dx_gR': -0.012250,
    'dy_gR': 0.023360,
    'dz_gR': 0.000000,
    'd_ay_R': 0.112750,
    'd_ax_R': -0.033000,
    'dx_gL': -0.007600,
    'dy_gL': 0.015760,
    'dz_gL': 0.006300,
    'd_ay_L': -0.079750,
    'd_ax_L': 0.000000,
    'W_R': 0.119050,
    'W_L': 0.111600,
    'dLb_R': 0.003950,
    'dLb_L': 0.000508,
    'elastica_blend': 0.742000,
    'splay_alpha': 0.366000,
    'r_bead': 0.002700,
    'r_tip': 0.001575,
    'mu_table': 0.415000,
    'damp_xy': 15.000000,
    'k_bend': 26.200000,
    'k_bb': 13.675000,
    'mu_bb': 0.215000,
    'mu_nb': 0.250000,
    'spacing_scale': 1.912000,
    'r_render_mult': 1.448500,
    'blur_w': 1.000000,
    'thresh': 0.406625,
}

BOX_TRIS = np.array([
    [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
    [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
    [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
], dtype=np.int32)


class SimParamsC(ctypes.Structure):
    _fields_ = [
        ('dt', ctypes.c_double),
        ('r_bead', ctypes.c_double),
        ('h_bead', ctypes.c_double),
        ('m_bead', ctypes.c_double),
        ('mu_table', ctypes.c_double),
        ('damp_xy', ctypes.c_double),
        ('k_bb', ctypes.c_double),
        ('gamma_bb', ctypes.c_double),
        ('mu_bb', ctypes.c_double),
        ('gamma_t_bb', ctypes.c_double),
        ('k_tbl', ctypes.c_double),
        ('gamma_tbl', ctypes.c_double),
        ('n_bristles', ctypes.c_int),
        ('r_root', ctypes.c_double),
        ('r_tip', ctypes.c_double),
        ('m_bristle', ctypes.c_double),
        ('k_bend', ctypes.c_double),
        ('c_bend', ctypes.c_double),
        ('mu_bristle_tbl', ctypes.c_double),
        ('splay_alpha', ctypes.c_double),
        ('elastica_blend', ctypes.c_double),
        ('k_nb', ctypes.c_double),
        ('gamma_nb', ctypes.c_double),
        ('mu_nb', ctypes.c_double),
        ('seal_h_frac', ctypes.c_double),
        ('z_table_offset', ctypes.c_double),
    ]


class ColTriV2(ctypes.Structure):
    _fields_ = [
        ('v', (ctypes.c_double * 3) * 3),
        ('vn', (ctypes.c_float * 3) * 3),
        ('col', ctypes.c_float * 3),
        ('spec', ctypes.c_float),
    ]


COLTRIV2_DTYPE = np.dtype([
    ('v', np.float64, (3, 3)),
    ('vn', np.float32, (3, 3)),
    ('col', np.float32, (3,)),
    ('spec', np.float32),
], align=True)
assert ctypes.sizeof(ColTriV2) == COLTRIV2_DTYPE.itemsize


def _load_sim_lib():
    lib = ctypes.CDLL(os.path.join(SUB_DIR, '_sim_core.so'))
    lib.run_simulation_v3.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(SimParamsC),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.rasterize_triangles_batch.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.render_beads_optical_batch.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    return lib


def _load_render_lib():
    rlib = ctypes.CDLL(os.path.join(SUB_DIR, '_render_3d.so'))
    rlib.render_frame_ssaa_v2.argtypes = [
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.POINTER(ColTriV2),
        ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float),
        ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    return rlib


def make_frustum_verts(z0, z1, wx0, wy0, wx1, wy1, xo0=0.0, xo1=0.0):
    return np.array([
        [xo0 - wx0, -wy0, z0], [xo0 + wx0, -wy0, z0], [xo0 + wx0, +wy0, z0], [xo0 - wx0, +wy0, z0],
        [xo1 - wx1, -wy1, z1], [xo1 + wx1, -wy1, z1], [xo1 + wx1, +wy1, z1], [xo1 - wx1, +wy1, z1],
    ], dtype=np.float64)


def get_joint_positions_batch(Q, H_target=None):
    N = len(Q)
    T = np.broadcast_to(np.eye(4), (N, 4, 4)).copy()
    j_pos = []
    for i in range(6):
        w = FK_PARAMS[6 * i:6 * i + 3]
        w = w / np.linalg.norm(w)
        pt = FK_PARAMS[6 * i + 3:6 * i + 6]
        pt_perp = pt - np.dot(pt, w) * w
        j_pos.append(np.einsum('nij,j->ni', T[:, :3, :3], pt_perp) + T[:, :3, 3])
        Ri = Rotation.from_rotvec(np.outer(Q[:, i], w)).as_matrix()
        ti = pt - np.einsum('nij,j->ni', Ri, pt)
        Ti = np.zeros((N, 4, 4), dtype=np.float64)
        Ti[:, :3, :3] = Ri
        Ti[:, :3, 3] = ti
        Ti[:, 3, 3] = 1.0
        T = np.einsum('nij,njk->nik', T, Ti)
    fk_H = np.einsum('nij,j->ni', T[:, :3, :3], FK_PARAMS[39:42]) + T[:, :3, 3]
    j2, j3, j5 = j_pos[1], j_pos[2], j_pos[4]
    if H_target is not None:
        dh = H_target - fk_H
        err = np.linalg.norm(dh, axis=1, keepdims=True)
        mask = err > 0.02
        j3 = np.where(mask, j3 + 0.45 * dh, j3)
        j5 = np.where(mask, j5 + 0.90 * dh, j5)
    return j2, j3, j5


def make_cyl_batch(pA, pB, rA, rB, n_sides=10):
    axis = pB - pA
    L = np.linalg.norm(axis, axis=1, keepdims=True) + 1e-12
    ez = axis / L
    ref = np.where(np.abs(ez[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    ex = np.cross(ez, ref)
    ex /= (np.linalg.norm(ex, axis=1, keepdims=True) + 1e-12)
    ey = np.cross(ez, ex)
    ang = np.linspace(0.0, 2.0 * np.pi, n_sides, endpoint=False)
    ca = np.cos(ang)[None, :, None]
    sa = np.sin(ang)[None, :, None]
    rad_dir = ca * ex[:, None, :] + sa * ey[:, None, :]
    ringA = pA[:, None, :] + rA * rad_dir
    ringB = pB[:, None, :] + rB * rad_dir
    verts = np.concatenate([ringA, ringB, pA[:, None, :], pB[:, None, :]], axis=1)
    tris = []
    cA, cB = 2 * n_sides, 2 * n_sides + 1
    for k in range(n_sides):
        kn = (k + 1) % n_sides
        tris.extend([[k, kn, n_sides + kn], [k, n_sides + kn, n_sides + k], [cA, kn, k], [cB, n_sides + k, n_sides + kn]])
    return verts[:, np.array(tris, dtype=np.int32), :]


def build_all_robot_tris_batch(rob, gripL, gripR, dimsL, dimsR, tipsL_W, tipsR_W, R_WR, t_WR):
    all_parts = []
    for is_r, side, grip, dims, tips_W in [
        (False, 'left', gripL, dimsL, tipsL_W),
        (True, 'right', gripR, dimsR, tipsR_W),
    ]:
        Q = rob[f'joints_{side}']
        H = rob[f'hand_{side}']
        R = rob[f'hand_rot_{side}']
        _, j3, j5 = get_joint_positions_batch(Q, H)
        t_fore = make_cyl_batch(j3, j5, 0.033, 0.033, 10)
        t_wris = make_cyl_batch(j5, H, 0.034, 0.032, 10)

        pos_fh = grip[0:3]
        Rb = Rotation.from_euler('yxz', grip[3:6]).as_matrix()
        W, Lf, _ = dims
        local_boxes = []
        for zb0, zb1, wx0, wy0, wx1, wy1, xo0, xo1 in [
            (-0.035,  0.025, 0.024, 0.064, 0.022, 0.036,  0.0,    0.0),
            ( 0.025,  0.095, 0.017, 0.022, 0.016, 0.016,  0.0,    0.0),
            (-0.085, -0.010, 0.032, 0.024, 0.032, 0.024, -0.058, -0.058),
        ]:
            local_boxes.append(make_frustum_verts(zb0, zb1, wx0, wy0, wx1, wy1, xo0, xo1)[BOX_TRIS])
        sections = [(-0.11, 0.014, 0.008), (-0.04, 0.020, 0.008), (0.00, W / 2.0, 0.008), (Lf, W / 2.0, 0.008)]
        for k in range(len(sections) - 1):
            za, wa, ta = sections[k]
            zb, wb, tb_s = sections[k + 1]
            vb = (make_frustum_verts(za, zb, wa, ta, wb, tb_s) @ Rb.T) + pos_fh
            local_boxes.append(vb[BOX_TRIS])
        loc_tris = np.concatenate(local_boxes, axis=0)
        hand_tris = np.einsum('tij,fkj->tfki', R, loc_tris) + H[:, None, None, :]

        arm_tris = np.concatenate([t_fore, t_wris, hand_tris], axis=1)
        if is_r:
            arm_tris = np.einsum('ij,tfkj->tfki', R_WR, arm_tris) + t_WR[None, None, None, :]

        M = tips_W.shape[1]
        us = np.linspace(-W / 2.0, W / 2.0, M)
        roots_loc = (np.column_stack([us, np.zeros(M), np.full(M, Lf)]) @ Rb.T) + pos_fh
        roots_W = np.einsum('tij,mj->tmi', R, roots_loc) + H[:, None, :]
        ny_W = np.einsum('tij,j->ti', R, Rb[:, 1])
        if is_r:
            roots_W = roots_W @ R_WR.T + t_WR
            ny_W = ny_W @ R_WR.T

        rib_list = []
        for s_off in (-0.0045, 0.0045):
            r_s = roots_W + s_off * ny_W[:, None, :]
            q_s = tips_W + (0.35 * s_off) * ny_W[:, None, :]
            t1 = np.stack([r_s[:, :-1], q_s[:, :-1], q_s[:, 1:]], axis=2)
            t2 = np.stack([r_s[:, :-1], q_s[:, 1:], r_s[:, 1:]], axis=2)
            rib_list.extend([t1, t2])
        rib_tris = np.concatenate(rib_list, axis=1)
        all_parts.append(np.concatenate([arm_tris, rib_tris], axis=1))

    return np.ascontiguousarray(np.concatenate(all_parts, axis=1), dtype=np.float64)


def get_brush_filaments_world(h_arr, R_arr, grip_yxz, dims, M, R_WR, t_WR, is_right=False):
    pos_fh = grip_yxz[0:3]
    Rb = Rotation.from_euler('yxz', grip_yxz[3:6]).as_matrix()
    W, Lf, Lb = dims
    us = np.linspace(-W / 2.0, W / 2.0, M)
    root_loc = (np.column_stack([us, np.zeros(M), np.full(M, Lf)]) @ Rb.T) + pos_fh
    free_loc = (np.column_stack([us, np.zeros(M), np.full(M, Lf + Lb)]) @ Rb.T) + pos_fh
    root_W = np.einsum('tij,mj->tmi', R_arr, root_loc) + h_arr[:, None, :]
    free_W = np.einsum('tij,mj->tmi', R_arr, free_loc) + h_arr[:, None, :]
    if is_right:
        root_W = np.einsum('ij,tmj->tmi', R_WR, root_W) + t_WR
        free_W = np.einsum('ij,tmj->tmi', R_WR, free_W) + t_WR
    return np.ascontiguousarray(root_W, dtype=np.float64), np.ascontiguousarray(free_W, dtype=np.float64)


def init_beads_from_mask(mask_u8, rob0_mask, r_bead, h_bead, spacing_scale, z_tbl=0.0):
    raw = (mask_u8 > 127).astype(np.uint8)
    n_lbl, lbl = cv2.connectedComponents(raw)
    tbl_mask = raw > 0
    for cid in range(1, n_lbl):
        comp = lbl == cid
        if np.mean(rob0_mask[comp] > 0) > 0.5:
            tbl_mask[comp] = False
    z_c = z_tbl + 0.5 * h_bead
    dx = spacing_scale * r_bead
    dy = dx * np.sqrt(3.0) / 2.0
    xs = np.arange(0.02, 0.65, dx)
    ys = np.arange(-0.60, 0.05, dy)
    X, Y = np.meshgrid(xs, ys)
    X[1::2, :] += 0.5 * dx
    rng = np.random.default_rng(42)
    X += rng.uniform(-0.06 * r_bead, 0.06 * r_bead, size=X.shape)
    Y += rng.uniform(-0.06 * r_bead, 0.06 * r_bead, size=Y.shape)
    pts = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, z_c)])
    pc = pts @ RC_CAM.T + TC_CAM
    u = np.round(F_CAM * pc[:, 0] / pc[:, 2] + CX_CAM).astype(int)
    v = np.round(F_CAM * pc[:, 1] / pc[:, 2] + CY_CAM).astype(int)
    inside = (u >= 0) & (u < 224) & (v >= 0) & (v < 224)
    keep = np.zeros(len(pts), dtype=bool)
    keep[inside] = tbl_mask[v[inside], u[inside]]
    return np.ascontiguousarray(pts[keep], dtype=np.float64)


# ---------------------- 3D Rendering Helpers (--render) ----------------------

def build_clean_background(first_bgr, mask_beads_u8, rob0_u8):
    rgb = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    B = first_bgr[:, :, 0].astype(np.float32)
    G = first_bgr[:, :, 1].astype(np.float32)
    R = first_bgr[:, :, 2].astype(np.float32)

    yy, xx = np.mgrid[0:224, 0:224]
    top_wall = yy < (5.2 - 0.032 * xx)
    bot_mounts = (yy >= 185) & ((xx < 64) | (xx > 172))

    is_pure_teal = (B - R > 85.0) & (G - R > 65.0) & (~top_wall) & (~bot_mounts) & (mask_beads_u8 == 0) & (rob0_u8 == 0)
    is_pure_teal = cv2.erode(is_pure_teal.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0

    if np.count_nonzero(is_pure_teal) < 20:
        teal_albedo_224 = np.broadcast_to(np.array([22, 138, 162], dtype=np.uint8), (224, 224, 3)).copy()
    else:
        w_mask = is_pure_teal.astype(np.float32)
        w_blur = cv2.GaussianBlur(w_mask, (0, 0), 18.0) + 1e-6
        teal_smooth = np.zeros_like(rgb)
        for c in range(3):
            teal_smooth[:, :, c] = cv2.GaussianBlur(rgb[:, :, c] * w_mask, (0, 0), 18.0) / w_blur
        feather = cv2.GaussianBlur(w_mask, (0, 0), 3.0)[:, :, None]
        teal_albedo_224 = np.clip(feather * rgb + (1.0 - feather) * teal_smooth, 0, 255).astype(np.uint8)

    st_roi = np.zeros((224, 224), dtype=bool)
    for us, vs in ((51, 17), (169, 17), (5, 182), (202, 178)):
        st_roi[max(0, vs - 4):min(224, vs + 5), max(0, us - 4):min(224, us + 5)] = True
    rob0_dil = cv2.dilate((rob0_u8 > 0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    beads_dil = cv2.dilate((mask_beads_u8 > 64).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    yellow_st = st_roi & (R > 155.0) & (G > 175.0) & (G - B > 16.0) & (~rob0_dil) & (~beads_dil)

    blur_bgr = cv2.GaussianBlur(first_bgr.astype(np.float32), (9, 9), 2.0)
    diff_bg = (blur_bgr[:, :, 0] - B) + (blur_bgr[:, :, 1] - G)
    black_line = (diff_bg > 15.0) & (R < 95.0) & (B + 8.0 >= R) & (~beads_dil) & (~rob0_dil)
    black_line[:36, :] = False
    black_line[140:, :] = False
    black_line[:, :58] = False
    black_line[:, 165:] = False

    non_teal = ((B - R < 92.0) | (mask_beads_u8 > 0) | rob0_dil) & (~top_wall) & (~bot_mounts)
    non_teal = cv2.dilate(non_teal.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    replace_mask = non_teal & (~yellow_st) & (~black_line) & (~top_wall) & (~bot_mounts)

    # Restore static black target trapezoid and 4 yellow fiducial stickers underneath frame-0 occlusions
    target_plate = teal_albedo_224.astype(np.float32).copy()
    quad_pts = np.array([[75.12, 42.65], [146.35, 41.02], [158.16, 133.03], [62.20, 134.95]], dtype=np.float32)
    line_canvas = np.zeros((224 * 4, 224 * 4), dtype=np.uint8)
    q4 = np.round(quad_pts * 4.0).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(line_canvas, [q4], isClosed=True, color=255, thickness=3, lineType=cv2.LINE_AA)
    line_alpha = (cv2.resize(line_canvas, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0)[:, :, None] * 0.72
    line_col = np.array([18.0, 32.0, 38.0], dtype=np.float32)[None, None, :]
    target_plate = (1.0 - line_alpha) * target_plate + line_alpha * line_col

    st_canvas = np.zeros((224 * 4, 224 * 4), dtype=np.uint8)
    for us, vs, hs_px in ((50.6, 17.1, 2.2), (168.7, 16.5, 2.2), (5.3, 182.2, 3.3), (201.9, 178.1, 3.4)):
        p0 = (int(round((us - hs_px) * 4.0)), int(round((vs - hs_px) * 4.0)))
        p1 = (int(round((us + hs_px) * 4.0)), int(round((vs + hs_px) * 4.0)))
        cv2.rectangle(st_canvas, p0, p1, 255, -1, lineType=cv2.LINE_AA)
    st_alpha = (cv2.resize(st_canvas, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0)[:, :, None]
    st_col = np.array([235.0, 246.0, 182.0], dtype=np.float32)[None, None, :]
    target_plate = (1.0 - st_alpha) * target_plate + st_alpha * st_col

    alpha_rep = cv2.GaussianBlur(replace_mask.astype(np.float32), (5, 5), 1.2)[:, :, None]
    alpha_rep[black_line | yellow_st | top_wall | bot_mounts] = 0.0
    bg_224 = np.clip((1.0 - alpha_rep) * rgb + alpha_rep * target_plate, 0, 255).astype(np.uint8)
    bg_448 = cv2.resize(bg_224, (448, 448), interpolation=cv2.INTER_CUBIC)
    return np.ascontiguousarray(bg_448, np.uint8), np.ascontiguousarray(teal_albedo_224, np.uint8)


def make_cyl_tris_smooth(pA, pB, rA, rB, R_to_W=None, t_to_W=None, n_sides=14):
    axis = pB - pA
    L = np.linalg.norm(axis)
    if L < 1e-6:
        return np.zeros((0, 3, 3), dtype=np.float64), np.zeros((0, 3, 3), dtype=np.float32)
    ez = axis / L
    ref = np.array([0.0, 0.0, 1.0]) if abs(ez[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    ex = np.cross(ez, ref)
    ex /= np.linalg.norm(ex)
    ey = np.cross(ez, ex)
    ang = np.linspace(0.0, 2.0 * np.pi, n_sides, endpoint=False)
    rad = np.cos(ang)[:, None] * ex + np.sin(ang)[:, None] * ey
    r0 = pA + rA * rad
    r1 = pB + rB * rad
    verts = np.vstack([r0, r1, pA[None, :], pB[None, :]])
    norms = np.vstack([rad, rad, -ez[None, :], ez[None, :]])
    if R_to_W is not None:
        verts = verts @ R_to_W.T + t_to_W
        norms = norms @ R_to_W.T

    side_t, capA_t, capB_t = [], [], []
    cA, cB = 2 * n_sides, 2 * n_sides + 1
    for k in range(n_sides):
        kn = (k + 1) % n_sides
        side_t.extend([[k, kn, n_sides + kn], [k, n_sides + kn, n_sides + k]])
        capA_t.append([cA, kn, k])
        capB_t.append([cB, n_sides + k, n_sides + kn])
    v_side = verts[np.array(side_t)]
    vn_side = norms[np.array(side_t)].astype(np.float32)
    v_caps = verts[np.vstack([capA_t, capB_t])]
    vn_caps = np.zeros_like(v_caps, dtype=np.float32)
    return np.vstack([v_side, v_caps]), np.vstack([vn_side, vn_caps])


def pack_col_tris_v2(blocks):
    tot = sum(len(b[0]) for b in blocks)
    arr = np.zeros(tot, dtype=COLTRIV2_DTYPE)
    idx = 0
    for v, vn, col, spec in blocks:
        n = len(v)
        if n == 0:
            continue
        arr['v'][idx:idx + n] = v
        if vn is not None:
            arr['vn'][idx:idx + n] = vn
        arr['col'][idx:idx + n] = col
        arr['spec'][idx:idx + n] = spec
        idx += n
    return np.ascontiguousarray(arr)


def build_novel_static_env(teal_albedo_224, R_WR, t_WR):
    blocks = []
    cam_W = -RC_CAM.T @ TC_CAM
    default_teal = teal_albedo_224[150:175, 95:130].mean(axis=(0, 1)).astype(np.float32)

    xA, xB, yA, yB = -0.18, 0.72, -0.76, 0.28
    top_q = np.array([
        [[xA, yA, 0.0], [xB, yA, 0.0], [xB, yB, 0.0]],
        [[xA, yA, 0.0], [xB, yB, 0.0], [xA, yB, 0.0]],
    ])
    blocks.append((top_q, None, tuple(default_teal.tolist()), -1.0))

    skirt_col = tuple((default_teal * 0.62).tolist())
    skirts = np.array([
        [[xA, yA, -0.028], [xB, yA, -0.028], [xB, yA, 0.0]], [[xA, yA, -0.028], [xB, yA, 0.0], [xA, yA, 0.0]],
        [[xA, yB, -0.028], [xB, yB, -0.028], [xB, yB, 0.0]], [[xA, yB, -0.028], [xB, yB, 0.0], [xA, yB, 0.0]],
        [[xA, yA, -0.028], [xA, yB, -0.028], [xA, yB, 0.0]], [[xA, yA, -0.028], [xA, yB, 0.0], [xA, yA, 0.0]],
        [[xB, yA, -0.028], [xB, yB, -0.028], [xB, yB, 0.0]], [[xB, yA, -0.028], [xB, yB, 0.0], [xB, yA, 0.0]],
    ])
    blocks.append((skirts, None, skirt_col, 0.05))

    x0_sq, x1_sq, y0_sq, y1_sq, yaw_sq = SQ_PARAMS
    cx_s, cy_s = 0.5 * (x0_sq + x1_sq), 0.5 * (y0_sq + y1_sq)
    hx, hy = 0.5 * (x1_sq - x0_sq), 0.5 * (y1_sq - y0_sq)
    R_sq = Rotation.from_rotvec([0.0, 0.0, yaw_sq]).as_matrix()
    corners = (np.array([[+hx, +hy, 0.0], [+hx, -hy, 0.0], [-hx, -hy, 0.0], [-hx, +hy, 0.0]]) @ R_sq.T) + np.array([cx_s, cy_s, 0.0007])
    lw = 0.0020
    for k in range(4):
        A, B = corners[k], corners[(k + 1) % 4]
        d = (B - A) / np.linalg.norm(B - A)
        n = np.array([-d[1], d[0], 0.0]) * lw
        blocks.append((np.array([[A - n, B - n, B + n], [A - n, B + n, A + n]]), None, (22.0, 27.0, 30.0), -0.2))

    for u_s, v_s in ((50.6, 17.1), (168.7, 16.5), (5.3, 182.2), (201.9, 178.1)):
        ray_W = RC_CAM.T @ np.array([(u_s - CX_CAM) / F_CAM, (v_s - CY_CAM) / F_CAM, 1.0])
        if ray_W[2] < -1e-4:
            pt = cam_W + ((0.0007 - cam_W[2]) / ray_W[2]) * ray_W
            hs = 0.0085
            st_q = np.array([
                [[pt[0] - hs, pt[1] - hs, 0.0007], [pt[0] + hs, pt[1] - hs, 0.0007], [pt[0] + hs, pt[1] + hs, 0.0007]],
                [[pt[0] - hs, pt[1] - hs, 0.0007], [pt[0] + hs, pt[1] + hs, 0.0007], [pt[0] - hs, pt[1] + hs, 0.0007]],
            ])
            blocks.append((st_q, None, (235.0, 246.0, 182.0), -0.2))

    for b_pos in (np.zeros(3), t_WR):
        plate = make_frustum_verts(0.0, 0.006, 0.075, 0.085, 0.075, 0.085)[BOX_TRIS] + b_pos
        blocks.append((plate, None, (36.0, 40.0, 45.0), 0.22))
    return pack_col_tris_v2(blocks)


def build_robot_frame_tris(qL, hL, RL, gripL, dimsL, tipsL_W,
                           qR, hR, RR, gripR, dimsR, tipsR_W,
                           R_WR, t_WR, full_base_links=True):
    blocks = []

    def get_joints_1(q, h_target):
        T = np.eye(4)
        pts = [np.zeros(3)]
        for i in range(6):
            w = FK_PARAMS[6 * i:6 * i + 3]
            w = w / np.linalg.norm(w)
            pt = FK_PARAMS[6 * i + 3:6 * i + 6]
            pt_perp = pt - np.dot(pt, w) * w
            pts.append((T @ np.append(pt_perp, 1.0))[:3])
            Ri = Rotation.from_rotvec(q[i] * w).as_matrix()
            Ti = np.eye(4)
            Ti[:3, :3] = Ri
            Ti[:3, 3] = pt - Ri @ pt
            T = T @ Ti
        fk_h = (T @ np.append(FK_PARAMS[39:42], 1.0))[:3]
        dh = h_target - fk_h
        if np.linalg.norm(dh) > 0.02:
            pts[3] = pts[3] + 0.45 * dh
            pts[5] = pts[5] + 0.90 * dh
        return pts

    for is_r, q, h_pos, h_rot, grip, dims, tips_W in (
        (False, qL, hL, RL, gripL, dimsL, tipsL_W),
        (True,  qR, hR, RR, gripR, dimsR, tipsR_W),
    ):
        pts = get_joints_1(q, h_pos)
        Rw = R_WR if is_r else None
        tw = t_WR if is_r else None

        def to_W(v_tris):
            return (np.einsum('ij,fkj->fki', R_WR, v_tris) + t_WR) if is_r else v_tris

        if full_base_links:
            v, vn = make_cyl_tris_smooth(np.zeros(3), pts[2], 0.042, 0.038, Rw, tw, 14)
            blocks.append((v, vn, (34.0, 38.0, 44.0), 0.28))
            v, vn = make_cyl_tris_smooth(pts[2], pts[3], 0.035, 0.033, Rw, tw, 14)
            blocks.append((v, vn, (36.0, 40.0, 46.0), 0.28))
            v, vn = make_cyl_tris_smooth(pts[3] - np.array([0.0, 0.035, 0.0]), pts[3] + np.array([0.0, 0.035, 0.0]), 0.037, 0.037, Rw, tw, 12)
            blocks.append((v, vn, (48.0, 52.0, 58.0), 0.34))

        v, vn = make_cyl_tris_smooth(pts[3], pts[5], 0.033, 0.033, Rw, tw, 16)
        blocks.append((v, vn, (32.0, 36.0, 42.0), 0.32))
        v, vn = make_cyl_tris_smooth(pts[5], h_pos, 0.034, 0.032, Rw, tw, 16)
        blocks.append((v, vn, (30.0, 34.0, 40.0), 0.32))

        g1 = (make_frustum_verts(-0.035, 0.025, 0.024, 0.064, 0.022, 0.034)[BOX_TRIS] @ h_rot.T) + h_pos
        blocks.append((to_W(g1), None, (28.0, 31.0, 36.0), 0.22))
        g2 = (make_frustum_verts(0.025, 0.054, 0.017, 0.024, 0.016, 0.018)[BOX_TRIS] @ h_rot.T) + h_pos
        blocks.append((to_W(g2), None, (36.0, 40.0, 45.0), 0.24))
        tape = (make_frustum_verts(0.052, 0.098, 0.017, 0.018, 0.015, 0.015)[BOX_TRIS] @ h_rot.T) + h_pos
        blocks.append((to_W(tape), None, (245.0, 216.0, 32.0), 0.12))
        wb = (make_frustum_verts(-0.085, -0.010, 0.030, 0.023, 0.030, 0.023, -0.056, -0.056)[BOX_TRIS] @ h_rot.T) + h_pos
        blocks.append((to_W(wb), None, (242.0, 245.0, 248.0), 0.12))

        pos_fh = grip[0:3]
        Rb = Rotation.from_euler('yxz', grip[3:6]).as_matrix()
        W, Lf, _ = dims
        for za, zb, wa, wb_w, col_h, sp in (
            (-0.105, -0.040, 0.013, 0.019,   (246.0, 240.0, 226.0), 0.10),
            (-0.040,  0.000, 0.019, W / 2.0, (248.0, 242.0, 228.0), 0.10),
            ( 0.000, Lf * 0.32, W / 2.0, W / 2.0, (218.0, 112.0, 116.0) if is_r else (218.0, 225.0, 232.0), 0.42),
            (Lf * 0.32, Lf,     W / 2.0, W / 2.0, (208.0, 216.0, 225.0), 0.45),
        ):
            bt = ((make_frustum_verts(za, zb, wa, 0.008, wb_w, 0.008)[BOX_TRIS] @ Rb.T) + pos_fh) @ h_rot.T + h_pos
            blocks.append((to_W(bt), None, col_h, sp))

        M = len(tips_W)
        us = np.linspace(-W / 2.0, W / 2.0, M)
        roots_loc = (np.column_stack([us, np.zeros(M), np.full(M, Lf)]) @ Rb.T) + pos_fh
        roots_W = (roots_loc @ h_rot.T) + h_pos
        ny_W = Rb[:, 1] @ h_rot.T
        if is_r:
            roots_W = roots_W @ R_WR.T + t_WR
            ny_W = ny_W @ R_WR.T

        b_col_base = np.array([244.0, 246.0, 250.0]) if is_r else np.array([248.0, 232.0, 192.0])
        r_front = roots_W + 0.0065 * ny_W
        r_back = roots_W - 0.0065 * ny_W
        q_front = tips_W + 0.0018 * ny_W
        q_back = tips_W - 0.0018 * ny_W
        for m in range(M - 1):
            strand_shade = 0.96 + 0.06 * ((m * 7) % 3) / 2.0
            c_m = tuple(np.clip(b_col_base * strand_shade, 0, 255).tolist())
            quads = np.array([
                [r_front[m], q_front[m], q_front[m + 1]],
                [r_front[m], q_front[m + 1], r_front[m + 1]],
                [r_back[m],  q_back[m + 1], q_back[m]],
                [r_back[m],  r_back[m + 1], q_back[m + 1]],
                [q_front[m], q_back[m], q_back[m + 1]],
                [q_front[m], q_back[m + 1], q_front[m + 1]],
            ])
            blocks.append((quads, None, c_m, 0.05))
        side_caps = np.array([
            [r_front[0], r_back[0], q_back[0]], [r_front[0], q_back[0], q_front[0]],
            [r_front[-1], q_back[-1], r_back[-1]], [r_front[-1], q_front[-1], q_back[-1]],
        ])
        blocks.append((side_caps, None, tuple((b_col_base * 0.94).tolist()), 0.05))

    return pack_col_tris_v2(blocks)


def look_at_camera(cam_pos_W, target_W, up_W=np.array([0.0, 0.0, 1.0])):
    z_axis = target_W - cam_pos_W
    z_axis = z_axis / np.linalg.norm(z_axis)
    x_axis = np.cross(z_axis, up_W)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    Rc = np.vstack([x_axis, y_axis, z_axis])
    tc = -Rc @ cam_pos_W
    return np.ascontiguousarray(Rc, np.float64), np.ascontiguousarray(tc, np.float64)


def write_mp4_10fps(out_path, frames_rgb):
    import imageio_ffmpeg
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, '-y',
        '-f', 'rawvideo',
        '-vcodec', 'rawvideo',
        '-s', '224x224',
        '-pix_fmt', 'rgb24',
        '-r', '10',
        '-i', '-',
        '-an',
        '-threads', '1',
        '-vcodec', 'libx264',
        '-pix_fmt', 'yuv420p',
        '-crf', '18',
        '-preset', 'fast',
        out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for fr in frames_rgb:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f'ffmpeg failed writing {out_path}')


def run_simulator(in_dir, out_dir, do_render=False):
    os.makedirs(out_dir, exist_ok=True)
    lib = _load_sim_lib()

    rob_npz = np.load(os.path.join(in_dir, 'robot.npz'))
    rob = {k: np.asarray(rob_npz[k], dtype=np.float64) for k in rob_npz.files}
    mb0 = cv2.imread(os.path.join(in_dir, 'mask_beads.png'), cv2.IMREAD_UNCHANGED)
    if mb0 is None:
        raise FileNotFoundError(f'Missing mask_beads.png in {in_dir}')
    if mb0.ndim == 3:
        mb0 = mb0[:, :, 0]

    T = len(rob['t'])
    M = 25
    m_bead = 0.0005
    m_bristle = 0.0015
    c = TUNED_CFG

    P = SimParamsC(
        dt=0.002,
        r_bead=c['r_bead'],
        h_bead=0.0045,
        m_bead=m_bead,
        mu_table=c['mu_table'],
        damp_xy=c['damp_xy'],
        k_bb=c['k_bb'],
        gamma_bb=float(2.0 * 0.90 * np.sqrt(c['k_bb'] * m_bead)),
        mu_bb=c['mu_bb'],
        gamma_t_bb=0.04,
        k_tbl=30.0,
        gamma_tbl=0.22,
        n_bristles=M,
        r_root=0.0040,
        r_tip=c['r_tip'],
        m_bristle=m_bristle,
        k_bend=c['k_bend'],
        c_bend=float(2.0 * 1.05 * np.sqrt(c['k_bend'] * m_bristle)),
        mu_bristle_tbl=0.14,
        splay_alpha=c['splay_alpha'],
        elastica_blend=c['elastica_blend'],
        k_nb=26.0,
        gamma_nb=float(2.0 * 0.90 * np.sqrt(26.0 * m_bead)),
        mu_nb=c['mu_nb'],
        seal_h_frac=1.05,
        z_table_offset=0.0,
    )

    dimsL = DIMS_BASE.copy()
    dimsL[0] = c['W_L']
    dimsL[2] += c['dLb_L']

    dimsR = DIMS_BASE.copy()
    dimsR[0] = c['W_R']
    dimsR[2] += c['dLb_R']

    gripL = GRIPL_BASE.copy()
    gripL[0] += c['dx_gL']
    gripL[1] += c['dy_gL']
    gripL[2] += c['dz_gL']
    gripL[3] += c['d_ay_L']
    gripL[4] += c['d_ax_L']

    gripR = GRIPR_BASE.copy()
    gripR[0] += c['dx_gR']
    gripR[1] += c['dy_gR']
    gripR[2] += c['dz_gR']
    gripR[3] += c['d_ay_R']
    gripR[4] += c['d_ax_R']

    R_WR = Rotation.from_rotvec([0.0, 0.0, YAWR_BASE + c['yawR_adj']]).as_matrix()
    t_WR = np.array([DXR_BASE + c['dxR_adj'], DYR_BASE + c['dyR_adj'], 0.0], dtype=np.float64)

    rootL, freeL = get_brush_filaments_world(rob['hand_left'], rob['hand_rot_left'], gripL, dimsL, M, R_WR, t_WR, False)
    rootR, freeR = get_brush_filaments_world(rob['hand_right'], rob['hand_rot_right'], gripR, dimsR, M, R_WR, t_WR, True)

    rob0 = {k: rob[k][:1] for k in rob}
    tris0 = build_all_robot_tris_batch(rob0, gripL, gripR, dimsL, dimsR, freeL[:1], freeR[:1], R_WR, t_WR)
    cnt0 = np.array([tris0.shape[1]], dtype=np.int32)
    rm0 = np.zeros((1, 224, 224), dtype=np.uint8)
    lib.rasterize_triangles_batch(
        1,
        cnt0.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        tris0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        RC_CAM.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        TC_CAM.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        F_CAM, CX_CAM, CY_CAM, 0.15,
        rm0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )

    beads_init = init_beads_from_mask(mb0, rm0[0], P.r_bead, P.h_bead, c['spacing_scale'], P.z_table_offset)
    N = len(beads_init)
    if N > 0:
        # Settle initial bead packing on bare table to static DEM equilibrium at t[0] before trajectory starts
        t_settle = np.array([0.0, 0.6], dtype=np.float64)
        far_brush = np.zeros((2, M, 3), dtype=np.float64)
        far_brush[:, :, 2] = 1.0
        b_settled = np.zeros((2, N, 3), dtype=np.float64)
        tL_tmp = np.zeros((2, M, 3), dtype=np.float64)
        tR_tmp = np.zeros((2, M, 3), dtype=np.float64)
        lib.run_simulation_v3(
            2,
            t_settle.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            far_brush.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            far_brush.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            far_brush.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            far_brush.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            N,
            beads_init.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(P),
            b_settled.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            tL_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            tR_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        beads_init = np.ascontiguousarray(b_settled[1], dtype=np.float64)

    beads_init_buf = beads_init if N > 0 else np.zeros((1, 3), dtype=np.float64)
    beads_out = np.zeros((T, max(1, N), 3), dtype=np.float64)
    tipsL_out = np.zeros((T, M, 3), dtype=np.float64)
    tipsR_out = np.zeros((T, M, 3), dtype=np.float64)
    t_arr = np.ascontiguousarray(rob['t'], dtype=np.float64)

    lib.run_simulation_v3(
        T,
        t_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        rootL.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        freeL.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        rootR.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        freeR.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        N,
        beads_init_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(P),
        beads_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tipsL_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tipsR_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )

    all_tris = build_all_robot_tris_batch(rob, gripL, gripR, dimsL, dimsR, tipsL_out, tipsR_out, R_WR, t_WR)
    cnts = np.full(T, all_tris.shape[1], dtype=np.int32)
    rob_masks = np.zeros((T, 224, 224), dtype=np.uint8)
    lib.rasterize_triangles_batch(
        T,
        cnts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        all_tris.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        RC_CAM.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        TC_CAM.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        F_CAM, CX_CAM, CY_CAM, 0.15,
        rob_masks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )

    out_u8 = np.zeros((T, 224, 224), dtype=np.uint8)
    lib.render_beads_optical_batch(
        T, N,
        beads_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        rob_masks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        RC_CAM.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        TC_CAM.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        F_CAM, CX_CAM, CY_CAM,
        P.r_bead * c['r_render_mult'], c['blur_w'], c['thresh'],
        out_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    np.savez_compressed(os.path.join(out_dir, 'masks.npz'), beads=out_u8.astype(bool))

    if do_render:
        rlib = _load_render_lib()
        f0_bgr = cv2.imread(os.path.join(in_dir, 'first.png'), cv2.IMREAD_COLOR)
        if f0_bgr is None:
            raise FileNotFoundError(f'Missing first.png in {in_dir}')

        bg_448, teal_224 = build_clean_background(f0_bgr, mb0, rm0[0])
        Rc_nov, tc_nov = look_at_camera(
            cam_pos_W=np.array([0.74, 0.18, 0.44], dtype=np.float64),
            target_W=np.array([0.24, -0.26, 0.05], dtype=np.float64),
            up_W=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        )
        f_nov, cx_nov, cy_nov = 190.0, 112.0, 116.0
        env_nov = build_novel_static_env(teal_224, R_WR, t_WR)

        bead_var = np.random.default_rng(777).uniform(-1.0, 1.0, size=max(1, N)).astype(np.float32)
        cam_frames = np.zeros((T, 224, 224, 3), dtype=np.uint8)
        nov_frames = np.zeros((T, 224, 224, 3), dtype=np.uint8)

        for fi in range(T):
            b_fi = np.ascontiguousarray(beads_out[fi], dtype=np.float64)
            ct_cam = build_robot_frame_tris(
                rob['joints_left'][fi], rob['hand_left'][fi], rob['hand_rot_left'][fi], gripL, dimsL, tipsL_out[fi],
                rob['joints_right'][fi], rob['hand_right'][fi], rob['hand_rot_right'][fi], gripR, dimsR, tipsR_out[fi],
                R_WR, t_WR, full_base_links=False,
            )
            rlib.render_frame_ssaa_v2(
                RC_CAM.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                TC_CAM.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                F_CAM, CX_CAM, CY_CAM, 0.15, P.z_table_offset,
                1,
                bg_448.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                teal_224.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                RC_CAM.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                TC_CAM.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                F_CAM, CX_CAM, CY_CAM,
                len(ct_cam), ct_cam.ctypes.data_as(ctypes.POINTER(ColTriV2)),
                N, b_fi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                bead_var.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                P.r_bead * 1.12, P.h_bead,
                cam_frames[fi].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )

            ct_rob_nov = build_robot_frame_tris(
                rob['joints_left'][fi], rob['hand_left'][fi], rob['hand_rot_left'][fi], gripL, dimsL, tipsL_out[fi],
                rob['joints_right'][fi], rob['hand_right'][fi], rob['hand_rot_right'][fi], gripR, dimsR, tipsR_out[fi],
                R_WR, t_WR, full_base_links=True,
            )
            ct_nov = np.ascontiguousarray(np.concatenate([env_nov, ct_rob_nov]))
            rlib.render_frame_ssaa_v2(
                Rc_nov.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                tc_nov.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                f_nov, cx_nov, cy_nov, 0.05, P.z_table_offset,
                0, None,
                teal_224.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                RC_CAM.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                TC_CAM.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                F_CAM, CX_CAM, CY_CAM,
                len(ct_nov), ct_nov.ctypes.data_as(ctypes.POINTER(ColTriV2)),
                N, b_fi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                bead_var.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                P.r_bead * 1.12, P.h_bead,
                nov_frames[fi].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )

        write_mp4_10fps(os.path.join(out_dir, 'camera.mp4'), cam_frames)
        write_mp4_10fps(os.path.join(out_dir, 'novel.mp4'), nov_frames)


def main():
    parser = argparse.ArgumentParser(description='Dual-arm compliant brush & granular bead DEM simulator.')
    parser.add_argument('in_dir', help='Input directory containing first.png, mask_beads.png, and robot.npz')
    parser.add_argument('out_dir', help='Output directory for masks.npz (and camera.mp4, novel.mp4 with --render)')
    parser.add_argument('--render', action='store_true', help='Render camera.mp4 and novel.mp4 at 10 fps')
    args = parser.parse_args()
    run_simulator(args.in_dir, args.out_dir, do_render=args.render)


if __name__ == '__main__':
    main()
