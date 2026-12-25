#!/usr/bin/env python3
"""Physics-based 3D scene simulator for SO-101 elastic band manipulation.

Usage:
    python sim.py IN OUT [--render]
"""
import argparse
import ctypes
import os
from collections import deque

import cv2
import imageio
import mujoco
import numpy as np
from scipy.interpolate import CubicSpline

# Calibrated camera & 3D scene geometry (fitted on dev scene)
F_CAM = 668.6648614474063
FOVY = 39.48858138996428
R_CAM = np.array([
    [-0.12343901363104592,  0.99152766818253650, -0.040443703370194165],
    [ 0.97786077662665230,  0.11459582280464820, -0.175088831542294880],
    [-0.16897074139896207, -0.06116110385062926, -0.983721610989032700],
], dtype=np.float64)
C_CAM = np.array([0.2991875853240472, 0.031114441598009596, 0.41818268478641873], dtype=np.float64)

Z_TABLE = -0.0645
YC_MAT = -0.015663213207650212
HALF_W = 0.15409606569166898
X_WALL = 0.33969860303492994
TH_MAT = 0.11520158211837707
ALPHA_WALL = 0.10316935957046604

R_CAP = 0.016385592742047782
R_STEM = 0.009780552739150159
PILLARS_WORLD = np.array([
    [
        [0.35372347747301164, -0.06054796950851903, -0.0015186276156554076],
        [0.30492217864160237, -0.06619495963708777, -0.0015186276156554076],
        [0.29368252616115800, -0.06749554400933735, -0.0015186276156554076],
    ],
    [
        [0.35644635230562390, -0.00610841333354496,  0.0850445305933234400],
        [0.30764505347421456, -0.01175540346211369,  0.0850445305933234400],
        [0.29640540099377016, -0.01305598783436327,  0.0850445305933234400],
    ],
    [
        [0.35411533821400300,  0.08788953317992296,  0.0567014069508481460],
        [0.30531403938259365,  0.08224254305135423,  0.0567014069508481460],
        [0.29407438690214925,  0.08094195867910464,  0.0567014069508481460],
    ],
], dtype=np.float64)


class Vec3(ctypes.Structure):
    _fields_ = [('x', ctypes.c_double), ('y', ctypes.c_double), ('z', ctypes.c_double)]


class SimParams(ctypes.Structure):
    _fields_ = [
        ('z_table', ctypes.c_double),
        ('wall_pt', Vec3),
        ('wall_normal', Vec3),
        ('mu_table', ctypes.c_double),
        ('mu_wall', ctypes.c_double),
        ('mu_stem', ctypes.c_double),
        ('mu_cap', ctypes.c_double),
        ('mu_jaw', ctypes.c_double),
        ('mu_body', ctypes.c_double),
        ('mass_total', ctypes.c_double),
        ('r_thick', ctypes.c_double),
        ('k_stretch', ctypes.c_double),
        ('c_stretch', ctypes.c_double),
        ('k_width', ctypes.c_double),
        ('c_width', ctypes.c_double),
        ('k_shear', ctypes.c_double),
        ('c_shear', ctypes.c_double),
        ('k_bend', ctypes.c_double),
        ('c_bend', ctypes.c_double),
        ('rest_strain_scale', ctypes.c_double),
        ('air_drag', ctypes.c_double),
        ('k_contact', ctypes.c_double),
        ('c_contact', ctypes.c_double),
        ('k_tan', ctypes.c_double),
        ('kp_grip', ctypes.c_double),
        ('kv_grip', ctypes.c_double),
        ('tau_max', ctypes.c_double),
        ('grip_offset_deg', ctypes.c_double),
        ('grip_scale', ctypes.c_double),
        ('hz_slope', ctypes.c_double),
        ('use_jaw_rungs', ctypes.c_int),
        ('stem_draft', ctypes.c_double),
        ('z_piv', ctypes.c_double),
    ]


def _load_physics_lib():
    here = os.path.dirname(os.path.abspath(__file__))
    lib_path = os.path.join(here, 'libband.so')
    lib = ctypes.CDLL(lib_path)
    lib.simulate_band.argtypes = [
        ctypes.c_int,
        np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS'),
        ctypes.c_int,
        np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS'),
        np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS'),
        np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS'),
        np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS'),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(SimParams),
        ctypes.c_int,
        np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS'),
        np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS'),
    ]
    return lib


def pixel_to_3d_z(u, v, z_val):
    d_cam = np.column_stack([(u - 320.0) / F_CAM, (v - 240.0) / F_CAM, np.ones_like(u, dtype=np.float64)])
    d_w = d_cam @ R_CAM
    s = (z_val - C_CAM[2]) / d_w[:, 2]
    return C_CAM[None, :] + s[:, None] * d_w


def zhang_suen_thinning(binary):
    P = np.pad(binary > 0, 1, mode='constant')
    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            p2 = P[:-2, 1:-1]; p3 = P[:-2, 2:]; p4 = P[1:-1, 2:]; p5 = P[2:, 2:]
            p6 = P[2:, 1:-1]; p7 = P[2:, :-2]; p8 = P[1:-1, :-2]; p9 = P[:-2, :-2]
            B = (p2.astype(int) + p3 + p4 + p5 + p6 + p7 + p8 + p9)
            A = ((~p2 & p3).astype(int) + (~p3 & p4) + (~p4 & p5) + (~p5 & p6) +
                 (~p6 & p7) + (~p7 & p8) + (~p8 & p9) + (~p9 & p2))
            if step == 0:
                m = P[1:-1, 1:-1] & (B >= 2) & (B <= 6) & (A == 1) & ~(p2 & p4 & p6) & ~(p4 & p6 & p8)
            else:
                m = P[1:-1, 1:-1] & (B >= 2) & (B <= 6) & (A == 1) & ~(p2 & p4 & p8) & ~(p2 & p6 & p8)
            if m.any():
                P[1:-1, 1:-1][m] = False
                changed = True
    return P[1:-1, 1:-1]


def reconstruct_band_3d(mask_u8, n_nodes=54, H_rib=0.0135):
    m_raw = (mask_u8 > 0).astype(np.uint8)
    if int(m_raw.sum()) < 20:
        ang = np.linspace(0, 2 * np.pi, n_nodes, endpoint=False)
        return np.column_stack([0.21 + 0.06 * np.cos(ang), 0.06 * np.sin(ang), np.full(n_nodes, Z_TABLE + 0.5 * H_rib)])

    m = cv2.morphologyEx(m_raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    m = ((m > 0) | (cv2.GaussianBlur(m.astype(np.float32), (7, 7), 1.5) > 0.35)).astype(np.uint8)

    inv = (1 - m).copy()
    ff = inv.copy()
    cv2.floodFill(ff, None, (0, 0), 2)
    hole_area = int(np.sum(ff == 1))
    is_closed_ring = (hole_area > 500)

    skel = zhang_suen_thinning(m)
    pts_yx = np.argwhere(skel)
    if len(pts_yx) < 8:
        pts_yx = np.argwhere(m_raw)

    idx_map = -np.ones(skel.shape, dtype=int)
    for idx, (y, x) in enumerate(pts_yx):
        idx_map[y, x] = idx
    N_px = len(pts_yx)
    adj = [[] for _ in range(N_px)]
    for idx, (y, x) in enumerate(pts_yx):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = y + dy, x + dx
                if 0 <= ny < 480 and 0 <= nx < 640 and idx_map[ny, nx] >= 0:
                    adj[idx].append(idx_map[ny, nx])

    def bfs(start):
        dist = np.full(N_px, -1, dtype=int)
        par = np.full(N_px, -1, dtype=int)
        dist[start] = 0
        q = deque([start])
        last = start
        while q:
            u = q.popleft()
            last = u
            for v in adj[u]:
                if dist[v] == -1:
                    dist[v] = dist[u] + 1
                    par[v] = u
                    q.append(v)
        return last, dist, par

    if not is_closed_ring:
        u1, _, _ = bfs(0)
        u2, _, par = bfs(u1)
        path = []
        cur = u2
        while cur != -1:
            path.append(cur)
            cur = par[cur]
        ordered_uv = pts_yx[path][:, ::-1].astype(np.float64)
        P3_raw = pixel_to_3d_z(ordered_uv[:, 0], ordered_uv[:, 1], Z_TABLE + 0.5 * H_rib)
        chord = np.linalg.norm(P3_raw[0] - P3_raw[-1])
        k_tan = max(1, min(22, len(P3_raw) // 5))
        t_end = P3_raw[-1] - P3_raw[-1 - k_tan]
        t_end /= (np.linalg.norm(t_end) + 1e-12)
        t_beg = P3_raw[k_tan] - P3_raw[0]
        t_beg /= (np.linalg.norm(t_beg) + 1e-12)
        m0 = t_end * (1.20 * chord)
        m1 = t_beg * (1.20 * chord)
        nb_pts = max(14, int(round(chord / 0.003)))
        u_b = np.linspace(0.0, 1.0, nb_pts + 2)[1:-1][:, None]
        bridge = ((2 * u_b**3 - 3 * u_b**2 + 1) * P3_raw[-1] +
                  (u_b**3 - 2 * u_b**2 + u_b) * m0 +
                  (-2 * u_b**3 + 3 * u_b**2) * P3_raw[0] +
                  (u_b**3 - u_b**2) * m1)
        P3_full = np.vstack([P3_raw, bridge])
    else:
        deg = np.array([len(a) for a in adj])
        alive = np.ones(N_px, dtype=bool)
        q = deque(np.where(deg <= 1)[0])
        while q:
            u = q.popleft()
            if not alive[u]:
                continue
            alive[u] = False
            for v in adj[u]:
                if alive[v]:
                    deg[v] -= 1
                    if deg[v] <= 1:
                        q.append(v)
        core_idx = np.where(alive)[0]
        if len(core_idx) < 8:
            core_idx = np.arange(N_px)
        pts_core = pts_yx[core_idx]
        visited = np.zeros(len(core_idx), dtype=bool)
        cur = 0
        order = [0]
        visited[0] = True
        for _ in range(len(core_idx) - 1):
            d2 = np.sum((pts_core - pts_core[cur])**2, axis=1)
            d2[visited] = 1e9
            nxt = int(np.argmin(d2))
            if d2[nxt] > 36:
                break
            visited[nxt] = True
            order.append(nxt)
            cur = nxt
        ordered_uv = pts_core[order][:, ::-1].astype(np.float64)
        P3_full = pixel_to_3d_z(ordered_uv[:, 0], ordered_uv[:, 1], Z_TABLE + 0.5 * H_rib)

    area2 = np.sum(P3_full[:, 0] * np.roll(P3_full[:, 1], -1) - np.roll(P3_full[:, 0], -1) * P3_full[:, 1])
    if area2 < 0:
        P3_full = P3_full[::-1]

    P3_c = np.vstack([P3_full, P3_full[:1]])
    ds = np.linalg.norm(np.diff(P3_c, axis=0), axis=1)
    P3_c = P3_c[np.concatenate([[True], ds > 1e-5])]
    if np.linalg.norm(P3_c[-1] - P3_c[0]) > 1e-5:
        P3_c = np.vstack([P3_c, P3_c[:1]])
    s_cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P3_c, axis=0), axis=1))])
    L_tot = float(s_cum[-1])
    cs_x = CubicSpline(s_cum, P3_c[:, 0], bc_type='periodic')
    cs_y = CubicSpline(s_cum, P3_c[:, 1], bc_type='periodic')

    s_ctrl = np.linspace(0.0, L_tot, 25)
    xc, yc = cs_x(s_ctrl), cs_y(s_ctrl)
    xc[-1] = xc[0]
    yc[-1] = yc[0]
    cs_xs = CubicSpline(s_ctrl, xc, bc_type='periodic')
    cs_ys = CubicSpline(s_ctrl, yc, bc_type='periodic')

    s_uni = np.linspace(0.0, L_tot, n_nodes, endpoint=False)
    return np.column_stack([cs_xs(s_uni), cs_ys(s_uni), np.full(n_nodes, Z_TABLE + 0.5 * H_rib)])


def build_initial_verts(mid_3d, mask_u8, H_rib=0.0135, r_thick=0.0016):
    N = len(mid_3d)
    tangents = np.roll(mid_3d, -1, axis=0) - np.roll(mid_3d, 1, axis=0)
    tangents /= (np.linalg.norm(tangents, axis=1, keepdims=True) + 1e-12)
    normals = np.column_stack([-tangents[:, 1], tangents[:, 0], np.zeros(N)])

    dt_px = cv2.distanceTransform((mask_u8 > 0).astype(np.uint8), cv2.DIST_L2, 5)
    Pc = (mid_3d - C_CAM[None, :]) @ R_CAM.T
    us = np.clip(np.round(F_CAM * Pc[:, 0] / Pc[:, 2] + 320.0).astype(int), 0, 639)
    vs = np.clip(np.round(F_CAM * Pc[:, 1] / Pc[:, 2] + 240.0).astype(int), 0, 479)
    w_loc = np.clip((dt_px[vs, us] * 2.0) * 0.00068 - 2 * r_thick, 0.0010, 0.0055)
    s_ang = 2.0 * np.pi * np.arange(N) / N
    lean_m = 0.5 * w_loc * np.sign(np.sin(2.0 * s_ang + 0.3))
    lean_m = np.convolve(np.tile(lean_m, 3), np.ones(3) / 3.0, mode='same')[N:2 * N]

    z_bot = Z_TABLE + r_thick
    z_top = Z_TABLE + H_rib - r_thick
    v_bot = np.column_stack([mid_3d[:, 0] - lean_m * normals[:, 0], mid_3d[:, 1] - lean_m * normals[:, 1], np.full(N, z_bot)])
    v_top = np.column_stack([mid_3d[:, 0] + lean_m * normals[:, 0], mid_3d[:, 1] + lean_m * normals[:, 1], np.full(N, z_top)])
    return np.ascontiguousarray(np.vstack([v_bot, v_top]), dtype=np.float64)


def make_sim_params():
    Rz_m = np.array([
        [np.cos(TH_MAT), -np.sin(TH_MAT), 0.0],
        [np.sin(TH_MAT),  np.cos(TH_MAT), 0.0],
        [0.0,             0.0,            1.0],
    ])
    wall_pt_w = Rz_m @ np.array([X_WALL, 0.0, Z_TABLE]) + np.array([0.0, YC_MAT, 0.0])
    wall_n_w = Rz_m @ np.array([-np.cos(ALPHA_WALL), 0.0, np.sin(ALPHA_WALL)])

    sp = SimParams()
    sp.z_table = Z_TABLE
    sp.wall_pt = Vec3(*wall_pt_w)
    sp.wall_normal = Vec3(*wall_n_w)
    sp.mu_table = 0.55
    sp.mu_wall = 0.25
    sp.mu_stem = 0.075
    sp.mu_cap = 0.14
    sp.mu_jaw = 2.70
    sp.mu_body = 0.10

    sp.mass_total = 0.015
    sp.r_thick = 0.0016
    sp.k_stretch = 580.0
    sp.c_stretch = 0.35
    sp.k_width = 600.0
    sp.c_width = 0.20
    sp.k_shear = 240.0
    sp.c_shear = 0.12
    sp.k_bend = 22.0
    sp.c_bend = 0.015
    sp.rest_strain_scale = 1.00
    sp.air_drag = 0.00045

    sp.k_contact = 4800.0
    sp.c_contact = 0.25
    sp.k_tan = 3400.0

    sp.kp_grip = 31.98
    sp.kv_grip = 0.22
    sp.tau_max = 3.90
    sp.grip_offset_deg = 2.5
    sp.grip_scale = 1.15
    sp.hz_slope = 0.0035
    sp.use_jaw_rungs = 1
    sp.stem_draft = 0.0028
    sp.z_piv = -0.011
    return sp


def build_scene_xml(init_verts, radius=0.0016):
    N = len(init_verts) // 2
    X_mj = R_CAM[0, :]
    Y_mj = -R_CAM[1, :]
    xyaxes_str = ' '.join(f'{v:.7f}' for v in np.concatenate([X_mj, Y_mj]))
    cam_pos_str = ' '.join(f'{v:.7f}' for v in C_CAM)

    # Oblique 3/4 front-left-side 3D viewpoint clearly showing arm, mat, standing band, wall, and 3D T-pillars
    nov_pos = np.array([-0.06, -0.44, 0.21], dtype=np.float64)
    nov_tgt = np.array([0.23, 0.01, 0.02], dtype=np.float64)
    nov_fwd = nov_tgt - nov_pos
    nov_fwd /= np.linalg.norm(nov_fwd)
    nov_right = np.cross(nov_fwd, np.array([0.0, 0.0, 1.0]))
    nov_right /= np.linalg.norm(nov_right)
    nov_up = np.cross(nov_right, nov_fwd)
    nov_xyaxes = ' '.join(f'{v:.6f}' for v in np.concatenate([nov_right, nov_up]))
    nov_pos_str = ' '.join(f'{v:.6f}' for v in nov_pos)

    pillar_xml = []
    for i in range(3):
        wb, wn, wt = PILLARS_WORLD[i]
        axis_u = (wb - wn) / np.linalg.norm(wb - wn)
        wb_ext = wb + 0.030 * axis_u
        wn_in = wn - 0.004 * axis_u
        pillar_xml.append(
            f'<geom name="p{i}_stem" type="cylinder" '
            f'fromto="{wb_ext[0]:.5f} {wb_ext[1]:.5f} {wb_ext[2]:.5f} {wn_in[0]:.5f} {wn_in[1]:.5f} {wn_in[2]:.5f}" '
            f'size="{R_STEM:.5f}" rgba="0.12 0.78 0.30 1" contype="0" conaffinity="0"/>'
        )
        pillar_xml.append(
            f'<geom name="p{i}_cap" type="cylinder" '
            f'fromto="{wn[0]:.5f} {wn[1]:.5f} {wn[2]:.5f} {wt[0]:.5f} {wt[1]:.5f} {wt[2]:.5f}" '
            f'size="{R_CAP:.5f}" rgba="0.16 0.86 0.35 1" contype="0" conaffinity="0"/>'
        )

    # M4 silver pegboard joiner screws flush on the horizontal black mat (purely below z_table + 0.5mm)
    screws_xml = []
    for idx_s, y_s in enumerate([-0.111, -0.095, -0.079, -0.063, 0.067, 0.083, 0.099, 0.115]):
        screws_xml.append(
            f'<geom name="m4_screw_{idx_s}" type="cylinder" pos="0.205 {y_s:.4f} {Z_TABLE + 0.0002:.5f}" '
            f'size="0.0024 0.0003" rgba="0.72 0.74 0.77 1" contype="0" conaffinity="0"/>'
        )

    verts_str = ' '.join(f'{v[0]:.5f} {v[1]:.5f} {v[2]:.5f}' for v in init_verts)
    faces_str = ' '.join(f'{i} {(i + 1) % N} {N + (i + 1) % N} {i} {N + (i + 1) % N} {N + i}' for i in range(N))

    return f"""<mujoco model="so101_band_scene">
  <compiler angle="radian" autolimits="true"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <quality shadowsize="2048" offsamples="4"/>
    <headlight ambient="0.44 0.44 0.44" diffuse="0.54 0.54 0.54" specular="0.14 0.14 0.14"/>
  </visual>
  <worldbody>
    <light pos="0.25 0.0 0.78" dir="0 0 -1" diffuse="0.62 0.62 0.62" specular="0.20 0.20 0.20" castshadow="true"/>
    <camera name="main_cam" pos="{cam_pos_str}" xyaxes="{xyaxes_str}" fovy="{FOVY:.5f}"/>
    <camera name="novel_cam" pos="{nov_pos_str}" xyaxes="{nov_xyaxes}" fovy="42"/>

    <geom name="wood_desk" type="box" pos="0.20 0.0 {Z_TABLE - 0.012:.5f}" size="0.55 0.65 0.010" rgba="0.80 0.71 0.58 1" contype="0" conaffinity="0"/>

    <body name="mat_frame" pos="0 {YC_MAT:.5f} 0" euler="0 0 {TH_MAT:.6f}">
      <geom name="black_mat_vis" type="box" pos="{0.5 * (-0.04 + X_WALL):.5f} 0 {Z_TABLE - 0.001:.5f}" size="{0.5 * (X_WALL + 0.04):.5f} {HALF_W:.5f} 0.001" rgba="0.15 0.16 0.18 1" contype="0" conaffinity="0"/>
      <geom name="mat_seam_h" type="box" pos="0.205 0 {Z_TABLE + 0.00005:.5f}" size="0.0008 {HALF_W - 0.002:.5f} 0.0001" rgba="0.08 0.09 0.10 1" contype="0" conaffinity="0"/>
      <geom name="mat_seam_v" type="box" pos="0.272 0 {Z_TABLE + 0.00005:.5f}" size="0.067 0.0008 0.0001" rgba="0.08 0.09 0.10 1" contype="0" conaffinity="0"/>
      {''.join(screws_xml)}
      <body name="front_wall" pos="{X_WALL:.5f} 0 {Z_TABLE:.5f}" euler="0 {ALPHA_WALL:.6f} 0">
        <geom name="pegboard_wall_vis" type="box" pos="0.005 0 0.14" size="0.005 {HALF_W:.5f} 0.14" rgba="0.12 0.13 0.15 1" contype="0" conaffinity="0"/>
        <geom name="wall_seam_v" type="box" pos="-0.0002 0 0.14" size="0.0002 0.0008 0.14" rgba="0.07 0.08 0.09 1" contype="0" conaffinity="0"/>
      </body>
    </body>

    {''.join(pillar_xml)}

    <body name="arm_base" pos="0 0 0">
      <geom name="base_housing" type="cylinder" fromto="0.01 0 {Z_TABLE:.5f} 0.01 0 0.055" size="0.038" rgba="0.38 0.24 0.88 1" contype="0" conaffinity="0"/>
      <geom name="base_front" type="box" pos="0.0388353 0 0.025" size="0.025 0.026 0.030" rgba="0.38 0.24 0.88 1" contype="0" conaffinity="0"/>

      <body name="shoulder_pan_link" pos="0.0388353 0 0">
        <joint name="j0" type="hinge" axis="0 0 -1"/>
        <geom name="turret" type="box" pos="0.015 0 0.085" size="0.028 0.024 0.036" rgba="0.38 0.24 0.88 1" contype="0" conaffinity="0"/>
        <geom name="lift_servo" type="box" pos="0.030 0 0.1166" size="0.020 0.018 0.020" rgba="0.12 0.12 0.14 1" contype="0" conaffinity="0"/>

        <body name="upper_arm_link" pos="0.0303992 0 0.1166000">
          <joint name="j1" type="hinge" axis="0 1 0"/>
          <geom name="upper_arm_v" type="capsule" fromto="0 0 0 0.005 0 0.105" size="0.022" rgba="0.38 0.24 0.88 1" contype="0" conaffinity="0"/>
          <geom name="upper_arm_h" type="box" pos="0.016 0 0.108" size="0.022 0.022 0.016" rgba="0.38 0.24 0.88 1" contype="0" conaffinity="0"/>

          <body name="forearm_link" pos="0.0280000 0 0.1125700">
            <joint name="j2" type="hinge" axis="0 1 0"/>
            <geom name="elbow_servo" type="box" pos="0.015 0 0.002" size="0.020 0.017 0.018" rgba="0.12 0.12 0.14 1" contype="0" conaffinity="0"/>
            <geom name="forearm_body" type="box" pos="0.072 0 0.003" size="0.058 0.021 0.018" rgba="0.38 0.24 0.88 1" contype="0" conaffinity="0"/>

            <body name="wrist_flex_link" pos="0.1349000 0 0.0052000">
              <joint name="j3" type="hinge" axis="0 1 0"/>
              <geom name="wrist_servo" type="box" pos="0.018 0 0" size="0.020 0.016 0.017" rgba="0.12 0.12 0.14 1" contype="0" conaffinity="0"/>
              <geom name="wrist_bracket" type="box" pos="0.038 0 0" size="0.022 0.021 0.018" rgba="0.38 0.24 0.88 1" contype="0" conaffinity="0"/>

              <body name="gripper_base" pos="0.0600000 -0.0001778 0">
                <joint name="j4" type="hinge" axis="-1 0 0"/>
                <geom name="grip_servo" type="box" pos="0.016 0 -0.004" size="0.017 0.015 0.020" rgba="0.12 0.12 0.14 1" contype="0" conaffinity="0"/>
                <geom name="grip_housing" type="box" pos="0.018 0 0.002" size="0.019 0.020 0.022" rgba="0.38 0.24 0.88 1" contype="0" conaffinity="0"/>

                <geom name="cam_mount_neck" type="box" pos="0.018 0 0.030" euler="0 0.50 0" size="0.014 0.017 0.016" rgba="0.38 0.24 0.88 1" contype="0" conaffinity="0"/>
                <geom name="cam_mount_box" type="box" pos="0.029 0 0.053" euler="0 0.55 0" size="0.021 0.022 0.009" rgba="0.40 0.26 0.90 1" contype="0" conaffinity="0"/>

                <geom name="fixed_jaw_pad" type="box" pos="0.0708 0.0002 0.0182" euler="0 0.10 0" size="0.0368 0.0066 0.0040" rgba="0.38 0.24 0.88 1" contype="0" conaffinity="0"/>

                <body name="moving_jaw" pos="0.016 -0.0008 -0.011">
                  <joint name="j_grip" type="hinge" axis="0 1 0" range="-0.025 0.58"/>
                  <geom name="mov_jaw_shank" type="box" pos="0.020 0 0.006" euler="0 -0.32 0" size="0.018 0.008 0.0045" rgba="0.38 0.24 0.88 1" contype="0" conaffinity="0"/>
                  <geom name="mov_jaw_pad" type="box" pos="0.0548 0.0010 0.0148" euler="0 -0.10 0" size="0.0368 0.0066 0.0040" rgba="0.38 0.24 0.88 1" contype="0" conaffinity="0"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <flexcomp name="band" type="direct" dim="2" radius="{radius:.5f}" mass="0.015" rgba="0.96 0.96 0.96 1"
              point="{verts_str}" element="{faces_str}">
      <contact condim="1" selfcollide="none" contype="0" conaffinity="0"/>
      <elasticity young="3.5e5" poisson="0.25" damping="0.02" thickness="0.0028" elastic2d="both"/>
    </flexcomp>
  </worldbody>
</mujoco>"""


def run_simulation(in_dir, out_dir, render=False):
    os.makedirs(out_dir, exist_ok=True)

    mask_u8 = cv2.imread(os.path.join(in_dir, 'mask_band.png'), cv2.IMREAD_GRAYSCALE)
    if mask_u8 is None:
        raise FileNotFoundError(f'Missing mask_band.png in {in_dir}')
    rob = np.load(os.path.join(in_dir, 'robot.npz'))

    t_arr = np.ascontiguousarray(rob['t'], dtype=np.float64)
    j_rad = np.ascontiguousarray(np.deg2rad(rob['joints']), dtype=np.float64)
    g_raw = np.ascontiguousarray(rob['gripper'], dtype=np.float64)
    n_frames = len(t_arr)

    N = 54
    sp = make_sim_params()
    mid_3d = reconstruct_band_3d(mask_u8, n_nodes=N, H_rib=0.0135)
    init_verts = build_initial_verts(mid_3d, mask_u8, H_rib=0.0135, r_thick=sp.r_thick)

    out_verts = np.zeros((n_frames, 2 * N, 3), dtype=np.float64)
    out_qgrip = np.zeros(n_frames, dtype=np.float64)

    lib = _load_physics_lib()
    lib.simulate_band(
        N, init_verts, n_frames, t_arr, j_rad, g_raw,
        PILLARS_WORLD, R_STEM, R_CAP, ctypes.byref(sp), 1000,
        out_verts, out_qgrip,
    )

    xml = build_scene_xml(init_verts, radius=sp.r_thick)
    mj_model = mujoco.MjModel.from_xml_string(xml)
    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_forward(mj_model, mj_data)
    flex_body_start = mj_model.nbody - 2 * N
    ref_pos = mj_data.xpos[flex_body_start:].copy()

    renderer = mujoco.Renderer(mj_model, height=480, width=640)
    pred_masks = np.zeros((n_frames, 480, 640), dtype=bool)
    flex_obj_id = int(mujoco.mjtObj.mjOBJ_FLEX)

    cam_writer = None
    nov_writer = None
    if render:
        cam_writer = imageio.get_writer(
            os.path.join(out_dir, 'camera.mp4'),
            fps=10, codec='libx264', quality=8, pixelformat='yuv420p', macro_block_size=1,
        )
        nov_writer = imageio.get_writer(
            os.path.join(out_dir, 'novel.mp4'),
            fps=10, codec='libx264', quality=8, pixelformat='yuv420p', macro_block_size=1,
        )

    try:
        for f_idx in range(n_frames):
            mj_data.qpos[:5] = j_rad[f_idx]
            mj_data.qpos[5] = out_qgrip[f_idx]
            mj_data.qpos[6:] = (out_verts[f_idx] - ref_pos).ravel()
            mujoco.mj_forward(mj_model, mj_data)

            renderer.enable_segmentation_rendering()
            renderer.update_scene(mj_data, camera='main_cam')
            seg = renderer.render()
            renderer.disable_segmentation_rendering()
            pred_masks[f_idx] = (seg[:, :, 1] == flex_obj_id)

            if render:
                renderer.update_scene(mj_data, camera='main_cam')
                cam_writer.append_data(renderer.render())
                renderer.update_scene(mj_data, camera='novel_cam')
                nov_writer.append_data(renderer.render())
    finally:
        renderer.close()
        if cam_writer is not None:
            cam_writer.close()
        if nov_writer is not None:
            nov_writer.close()

    np.savez_compressed(os.path.join(out_dir, 'masks.npz'), band=pred_masks)


def main():
    parser = argparse.ArgumentParser(description='SO-101 elastic band 3D physics simulator')
    parser.add_argument('in_dir', help='Input directory with first.png, mask_band.png, robot.npz')
    parser.add_argument('out_dir', help='Output directory for masks.npz (and camera.mp4, novel.mp4)')
    parser.add_argument('--render', action='store_true', help='Also render camera.mp4 and novel.mp4 at 10 fps')
    args = parser.parse_args()
    run_simulation(args.in_dir, args.out_dir, render=args.render)


if __name__ == '__main__':
    main()
