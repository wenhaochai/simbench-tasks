#!/usr/bin/env python3
"""
First-principles 3D DEM granular simulator for the YAM robot pea-scooping scene.

Usage:
    python sim.py IN OUT [--render]

Physics:
    Every dried pea is simulated as a 3D spherical grain with translational and
    rotational degrees of freedom governed solely by gravity, spring-dashpot
    normal contact, semi-implicit Coulomb stick-slip tangential friction, and
    rolling resistance (to model flat dried split peas). The robot trajectory
    in robot.npz moves only the kinematic bodies of the YAM arm and its rigid
    scoop; peas move strictly through contact, friction, and gravity.
"""

import argparse
import ctypes
import os
import sys
import numpy as np
import cv2
from scipy.optimize import minimize
import imageio_ffmpeg


# =============================================================================
# Calibrated Camera, Robot Kinematics, and Scene Geometry (robot base frame, m)
# =============================================================================

F_CAM = 555.0908012463464
CX = 323.5565782506726
CY = 237.89239358838063
DF_CAL = -0.25593609018201846  # sub-frame sync offset (~25 ms) between video and joint log

R_C = np.array([
    [-0.06686337317228234, 0.9959928604784135, -0.059392854823212465],
    [ 0.8444749126226431,  0.024787329614917763, -0.535021224103811],
    [-0.5314051291425433, -0.08592909964958612,  -0.8427483482952713],
], dtype=np.float64)

T_C = np.array([-0.20806769382871873, -0.384149124230181, 0.8567186035614021], dtype=np.float64)

# 5-vertex pyramidal scoop geometry in the YAM hand frame:
# [V_tip, R_left, R_right, R_back, B_back]
V_SCOOP = np.array([
    [ 0.16433057137457768,  0.003082828079534682, -0.024129233271184602],
    [ 0.045439891298921675, -0.0697497649533971,  -0.029468026428595195],
    [ 0.0373170993247003,   0.06182361379865141,  -0.03280260441813121],
    [-0.0250979286499022,  -0.009456620232678839, -0.03529902823157394],
    [ 0.04319943196408712,  0.0009831299224141703,-0.09021121896555369],
], dtype=np.float64)

# White box: [xb, xf, yl, yr, z_top, z_bot, tap_x, tap_y, yaw]
BOX_BASE = np.array([0.22, 0.47, -0.145, 0.036, 0.062, -0.062, 0.015, 0.006, -0.035], dtype=np.float64)
Z_TABLE = float(BOX_BASE[5] - 0.003)

# Red tray shape: [z_floor, z_rim, lx_bot, ly_bot, tap_x, tap_y, corner_r]
TRAY_SHAPE = np.array([
    -0.005, 0.043484804558327386,
    0.17860782435824168, 0.1098622495965969,
    0.0066697706408715175, 0.00511769415230264,
    0.02742490441189737,
], dtype=np.float64)

TRAY_DEFAULT = np.array([0.3627225586396997, 0.22284496624973682, 0.048669670676177446], dtype=np.float64)

# Fitted granular physics parameters (FINAL_2)
PEA_RADIUS = 0.0050        # m (coarse-grained DEM sphere radius)
PEA_RHO = 1310.0           # kg/m^3 particle density (~780 kg/m^3 bulk density)
PEA_Z_TOP = 0.0365         # m initial settled fill surface in white box
KN_STIFF = 60.0 * (PEA_RHO / 1400.0)
ZETA_PP = 0.28
ZETA_TRAY = 0.12
MU_PP = 0.52
MU_ROLL_PP = 0.20
MU_SCOOP = 0.36
MU_ROLL_SCOOP = 0.14
MU_TRAY = 0.22
MU_ROLL_TRAY = 0.05
MU_BOX = 0.45
SCOOP_THICK = 0.0020
AIR_DRAG = 1.2
ANG_DRAG = 3.5
SUBSTEPS_PER_FRAME = 100
R_VIS_SCALE = 1.20


# =============================================================================
# C++ Library Interface
# =============================================================================

class SimParams(ctypes.Structure):
    _fields_ = [
        ('radius', ctypes.c_double),
        ('mass', ctypes.c_double),
        ('kn', ctypes.c_double),
        ('cn', ctypes.c_double),
        ('cn_tray', ctypes.c_double),
        ('mu_pp', ctypes.c_double),
        ('mu_roll_pp', ctypes.c_double),
        ('mu_scoop', ctypes.c_double),
        ('mu_roll_scoop', ctypes.c_double),
        ('mu_tray', ctypes.c_double),
        ('mu_roll_tray', ctypes.c_double),
        ('mu_box', ctypes.c_double),
        ('scoop_thick', ctypes.c_double),
        ('air_drag', ctypes.c_double),
        ('ang_drag', ctypes.c_double),
        ('gravity', ctypes.c_double),
        ('dt', ctypes.c_double),
        ('substeps_per_frame', ctypes.c_int),
        ('use_sleep', ctypes.c_int),
        ('sleep_disp', ctypes.c_double),
        ('wake_v', ctypes.c_double),
        ('box', ctypes.c_double * 9),
        ('tray', ctypes.c_double * 11),
        ('z_table', ctypes.c_double),
        ('scoop_V', ctypes.c_double * 15),
    ]


def load_lib():
    lib_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'libdem.so')
    lib = ctypes.CDLL(lib_path)
    lib.run_dem_sim.argtypes = [
        ctypes.POINTER(SimParams), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.render_masks_c.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_float, ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_float), ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.render_two_views_c.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_float,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
    ]
    return lib


# =============================================================================
# Exact YAM 6-DOF Forward Kinematics & Geometry Helpers
# =============================================================================

def rot(axis, ang):
    c, s = np.cos(ang), np.sin(ang)
    if axis == 'x':
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    if axis == 'y':
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def fk_links(q):
    """Exact YAM 6-DOF forward kinematics returning [(pos, R), ...] for joints 0..5."""
    R0 = rot('z', q[0])
    p0 = np.array([0.0, 0.0, 0.0])
    p1 = R0 @ np.array([0.020, 0.0, 0.104])
    R1 = R0 @ rot('y', q[1])
    p2 = p1 + R1 @ np.array([-0.264, 0.0, 0.0])
    R2 = R1 @ rot('y', -q[2])
    p3 = p2 + R2 @ np.array([0.245, 0.0, 0.060])
    R3 = R2 @ rot('y', -q[3])
    p4 = p3 + R3 @ np.array([0.074, 0.0, 0.0])
    R4 = R3 @ rot('z', -q[4])
    p5 = p4 + R4 @ np.array([0.170, 0.0, 0.0])
    R5 = R4 @ rot('x', q[5])
    return [(p0, R0), (p1, R1), (p2, R2), (p3, R3), (p4, R4), (p5, R5)]


def get_hand_traj(Q, df_shift=DF_CAL):
    nf = len(Q)
    hpos = np.zeros((nf, 3), dtype=np.float64)
    hrot = np.zeros((nf, 9), dtype=np.float64)
    q_interp = np.zeros((nf, 6), dtype=np.float64)
    for fr in range(nf):
        if nf > 1:
            fc = np.clip(fr + df_shift, 0.0, nf - 1.0001)
            i0 = int(np.floor(fc))
            a = fc - i0
            q = (1.0 - a) * Q[i0] + a * Q[i0 + 1]
        else:
            q = Q[0]
        q_interp[fr] = q
        p5, R5 = fk_links(q)[5]
        hpos[fr] = p5
        hrot[fr] = R5.ravel()
    return hpos, hrot, q_interp


def proj_cam(pts):
    pts = np.atleast_2d(pts)
    pc = (R_C @ pts.T).T + T_C[None, :]
    return np.stack([F_CAM * pc[:, 0] / pc[:, 2] + CX, F_CAM * pc[:, 1] / pc[:, 2] + CY], axis=1)


def rounded_rect_ring(xc, yc, yaw, lx, ly, rc, z, n_arc=6):
    hx, hy = max(lx / 2.0 - rc, 1e-3), max(ly / 2.0 - rc, 1e-3)
    c, s = np.cos(yaw), np.sin(yaw)
    pts = []
    corners = [
        ( hx,  hy, 0.0, 0.5 * np.pi),
        (-hx,  hy, 0.5 * np.pi, np.pi),
        (-hx, -hy, np.pi, 1.5 * np.pi),
        ( hx, -hy, 1.5 * np.pi, 2.0 * np.pi),
    ]
    for cx0, cy0, a0, a1 in corners:
        for a in np.linspace(a0, a1, n_arc, endpoint=False):
            lx0, ly0 = cx0 + rc * np.cos(a), cy0 + rc * np.sin(a)
            pts.append([xc + c * lx0 - s * ly0, yc + s * lx0 + c * ly0, z])
    return np.array(pts, dtype=np.float64)


def fit_tray_pose(region_mask):
    """Fit red tray (xc, yc, yaw) on the scale to the first-frame region.png mask."""
    n_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(region_mask.astype(np.uint8))
    if n_cc < 3:
        return TRAY_DEFAULT.copy()
    # Select the rightmost large connected component (the red tray)
    valid_ids = [i for i in range(1, n_cc) if stats[i, cv2.CC_STAT_AREA] > 2000]
    if len(valid_ids) < 2:
        return TRAY_DEFAULT.copy()
    c_tray = max(valid_ids, key=lambda i: centroids[i][0])
    gt = (labels == c_tray).astype(np.uint8)
    zf, zr, lx_b, ly_b, tap_x, tap_y, rc = TRAY_SHAPE

    def loss(p):
        if abs(p[2]) > 0.35 or abs(p[0] - TRAY_DEFAULT[0]) > 0.08 or abs(p[1] - TRAY_DEFAULT[1]) > 0.08:
            return 10.0
        uv_t = proj_cam(rounded_rect_ring(p[0], p[1], p[2], lx_b + 2 * tap_x, ly_b + 2 * tap_y, rc, zr, 5))
        uv_b = proj_cam(rounded_rect_ring(p[0], p[1], p[2], lx_b, ly_b, rc * 0.85, zf, 5))
        hull = cv2.convexHull(np.round(np.vstack([uv_t, uv_b])).astype(np.int32))
        m = np.zeros((480, 640), dtype=np.uint8)
        cv2.fillConvexPoly(m, hull, 1)
        return 1.0 - np.sum(m & gt) / max(np.sum(m | gt), 1)

    init_simplex = np.array([
        TRAY_DEFAULT,
        TRAY_DEFAULT + np.array([0.015, 0.0, 0.0]),
        TRAY_DEFAULT + np.array([0.0, 0.015, 0.0]),
        TRAY_DEFAULT + np.array([0.0, 0.0, 0.08]),
    ])
    res = minimize(loss, TRAY_DEFAULT, method='Nelder-Mead',
                   options={'initial_simplex': init_simplex, 'maxiter': 400})
    return res.x if res.fun < 0.25 else TRAY_DEFAULT.copy()


def build_occluder_tris(tray_pose, box_params):
    """Build 3D wall triangles of red tray and white box for exact Z-buffer mask occlusion."""
    tris = []
    xc, yc, yaw = tray_pose
    zf, zr, lx_b, ly_b, tap_x, tap_y, rc = TRAY_SHAPE
    rb = rounded_rect_ring(xc, yc, yaw, lx_b, ly_b, rc * 0.85, zf, 6)
    rt = rounded_rect_ring(xc, yc, yaw, lx_b + 2 * tap_x, ly_b + 2 * tap_y, rc, zr, 6)
    n = len(rb)
    for i in range(n):
        j = (i + 1) % n
        tris.append(np.concatenate([rb[i], rb[j], rt[j]]))
        tris.append(np.concatenate([rb[i], rt[j], rt[i]]))

    xb, xf, yl, yr, zt, zb, tx, ty, byaw = box_params
    bxc, byc = 0.5 * (xb + xf), 0.5 * (yl + yr)
    c, s = np.cos(byaw), np.sin(byaw)
    lx_t, ly_t = xf - xb, yr - yl

    def bpt(lx, ly, z):
        return np.array([bxc + c * lx - s * ly, byc + s * lx + c * ly, z])

    bt = [bpt(-lx_t / 2, -ly_t / 2, zt), bpt(lx_t / 2, -ly_t / 2, zt),
          bpt(lx_t / 2, ly_t / 2, zt), bpt(-lx_t / 2, ly_t / 2, zt)]
    bb = [bpt(-lx_t / 2 + tx, -ly_t / 2 + ty, zb), bpt(lx_t / 2 - tx, -ly_t / 2 + ty, zb),
          bpt(lx_t / 2 - tx, ly_t / 2 - ty, zb), bpt(-lx_t / 2 + tx, ly_t / 2 - ty, zb)]
    for i in range(4):
        j = (i + 1) % 4
        tris.append(np.concatenate([bb[i], bb[j], bt[j]]))
        tris.append(np.concatenate([bb[i], bt[j], bt[i]]))
    return np.array(tris, dtype=np.float32)


def make_settled_box(lib, box, z_pea_top, r, P_base, seed=42):
    """Initialize packed pea bed in the white box, settle under gravity, and trim to z_pea_top."""
    rng = np.random.default_rng(seed)
    xb, xf, yl, yr, zt, zb, tx, ty, yaw = box
    xc, yc = 0.5 * (xb + xf), 0.5 * (yl + yr)
    lx_t, ly_t = xf - xb, yr - yl
    H = zt - zb
    c, s = np.cos(yaw), np.sin(yaw)
    dx, dy, dz = 2.02 * r, 1.75 * r, 1.65 * r
    pts = []
    iz = 0
    z = zb + r + 0.001
    while z <= z_pea_top + 0.024:
        alpha = min(1.0, (z - zb) / H)
        hx = lx_t * 0.5 - (1.0 - alpha) * tx - r - 0.002
        hy = ly_t * 0.5 - (1.0 - alpha) * ty - r - 0.002
        iy = 0
        y = -hy
        while y <= hy:
            x = -hx + (0.5 * dx if (iy + iz) % 2 else 0.0)
            while x <= hx:
                jx = x + rng.uniform(-0.1 * r, 0.1 * r)
                jy = y + rng.uniform(-0.1 * r, 0.1 * r)
                pts.append([xc + c * jx - s * jy, yc + s * jx + c * jy, z])
                x += dx
            y += dy
            iy += 1
        z += dz
        iz += 1
    pts = np.array(pts, dtype=np.float64)
    hp = np.zeros((1, 3), dtype=np.float64)
    hr = np.eye(3, dtype=np.float64).reshape(1, 9)
    out_p = np.zeros((1, len(pts), 3), dtype=np.float32)
    out_g = np.zeros(1, dtype=np.float64)
    lib.run_dem_sim(
        ctypes.byref(P_base), 1, len(pts), 500,
        hp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        hr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_g.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    settled = out_p[0].astype(np.float64)
    keep = settled[:, 2] <= (z_pea_top - r * 0.25)
    return settled[keep]


# =============================================================================
# 3D Mesh Builders for --render (camera.mp4 and novel.mp4)
# =============================================================================

def add_quad(tris, p0, p1, p2, p3, col, spec=0.15, sh=1.0):
    tris.append(list(p0) + list(p1) + list(p2) + list(col) + [spec, sh])
    tris.append(list(p0) + list(p2) + list(p3) + list(col) + [spec, sh])


def add_box_mesh(tris, center, R, half_ext, col, spec=0.15, sh=1.0):
    hx, hy, hz = half_ext
    corners = np.array([
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy,  hz], [hx, -hy,  hz], [hx, hy,  hz], [-hx, hy,  hz],
    ])
    w = center[None, :] + (R @ corners.T).T
    for a, b, c, d in [(0,1,2,3),(4,5,6,7),(0,1,5,4),(2,3,7,6),(1,2,6,5),(3,0,4,7)]:
        add_quad(tris, w[a], w[b], w[c], w[d], col, spec, sh)


def add_seg_bar(tris, pa, pb, radius, col, spec=0.25, sh=1.0):
    d = pb - pa
    L = np.linalg.norm(d)
    if L < 1e-5:
        return
    z = d / L
    ref = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = np.cross(ref, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.column_stack([x, y, z])
    add_box_mesh(tris, 0.5 * (pa + pb), R, [radius, radius, 0.5 * L], col, spec, sh)


def add_disk(tris, center, radius, thickness, col, n_seg=14, spec=0.15, sh=1.0):
    ang = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    z0, z1 = center[2], center[2] + thickness
    c_top = np.array([center[0], center[1], z1])
    ring_b = [np.array([center[0] + radius * np.cos(a), center[1] + radius * np.sin(a), z0]) for a in ang]
    ring_t = [np.array([center[0] + radius * np.cos(a), center[1] + radius * np.sin(a), z1]) for a in ang]
    for i in range(n_seg):
        j = (i + 1) % n_seg
        tris.append(list(c_top) + list(ring_t[i]) + list(ring_t[j]) + list(col) + [spec, sh])
        add_quad(tris, ring_b[i], ring_b[j], ring_t[j], ring_t[i], col, spec, sh)


def build_static_scene_tris(tray_pose):
    tris = []
    I3 = np.eye(3)
    # Dark workbench & warm plywood table top
    add_quad(tris, [-0.15, -0.35, Z_TABLE - 0.015], [0.85, -0.35, Z_TABLE - 0.015],
             [0.85, 0.75, Z_TABLE - 0.015], [-0.15, 0.75, Z_TABLE - 0.015], [0.16, 0.16, 0.17], 0.05, 0.0)
    add_box_mesh(tris, np.array([0.38, 0.19, Z_TABLE - 0.007]), I3, [0.27, 0.37, 0.007], [0.76, 0.61, 0.46], 0.06, 0.0)
    # Aluminum extrusion rail (top at z = 0.0 where YAM base stands)
    add_box_mesh(tris, np.array([0.02, 0.12, 0.5 * Z_TABLE]), I3, [0.05, 0.36, -0.5 * Z_TABLE], [0.74, 0.76, 0.78], 0.45, 1.0)
    # Cardboard scale box + dark circular calibration weights on right
    add_box_mesh(tris, np.array([0.28, 0.47, Z_TABLE + 0.036]), rot('z', -0.04), [0.095, 0.068, 0.036], [0.58, 0.46, 0.31], 0.05, 1.0)
    add_disk(tris, np.array([0.52, 0.53, Z_TABLE]), 0.075, 0.012, [0.18, 0.21, 0.18], 14, 0.18, 1.0)
    add_disk(tris, np.array([0.14, 0.47, Z_TABLE]), 0.055, 0.012, [0.18, 0.21, 0.18], 14, 0.18, 1.0)

    # White storage box (inner walls, outer walls, top lip, floor)
    xb, xf, yl, yr, zt, zb, tx, ty, byaw = BOX_BASE
    bxc, byc = 0.5 * (xb + xf), 0.5 * (yl + yr)
    c, s = np.cos(byaw), np.sin(byaw)
    lx_t, ly_t = xf - xb, yr - yl

    def bpt(lx, ly, z):
        return np.array([bxc + c * lx - s * ly, byc + s * lx + c * ly, z])

    bt_i = [bpt(-lx_t / 2, -ly_t / 2, zt), bpt(lx_t / 2, -ly_t / 2, zt),
            bpt(lx_t / 2, ly_t / 2, zt), bpt(-lx_t / 2, ly_t / 2, zt)]
    bb_i = [bpt(-lx_t / 2 + tx, -ly_t / 2 + ty, zb), bpt(lx_t / 2 - tx, -ly_t / 2 + ty, zb),
            bpt(lx_t / 2 - tx, ly_t / 2 - ty, zb), bpt(-lx_t / 2 + tx, ly_t / 2 - ty, zb)]
    wt = 0.004
    bt_o = [bpt(-lx_t / 2 - wt, -ly_t / 2 - wt, zt), bpt(lx_t / 2 + wt, -ly_t / 2 - wt, zt),
            bpt(lx_t / 2 + wt, ly_t / 2 + wt, zt), bpt(-lx_t / 2 - wt, ly_t / 2 + wt, zt)]
    bb_o = [bpt(-lx_t / 2 + tx - wt, -ly_t / 2 + ty - wt, zb), bpt(lx_t / 2 - tx + wt, -ly_t / 2 + ty - wt, zb),
            bpt(lx_t / 2 - tx + wt, ly_t / 2 - ty + wt, zb), bpt(-lx_t / 2 + tx - wt, ly_t / 2 - ty + wt, zb)]
    add_quad(tris, bb_i[0], bb_i[1], bb_i[2], bb_i[3], [0.85, 0.85, 0.84], 0.10, 1.0)
    for i in range(4):
        j = (i + 1) % 4
        add_quad(tris, bb_i[i], bb_i[j], bt_i[j], bt_i[i], [0.87, 0.87, 0.86], 0.15, 1.0)
        add_quad(tris, bb_o[i], bb_o[j], bt_o[j], bt_o[i], [0.92, 0.92, 0.91], 0.20, 1.0)
        add_quad(tris, bt_i[i], bt_i[j], bt_o[j], bt_o[i], [0.95, 0.95, 0.94], 0.25, 1.0)

    # Load-cell scale platform strictly below red tray floor (no Z-fighting!)
    xc, yc, tyaw = tray_pose
    zf, zr, lx_b, ly_b, tap_x, tap_y, rc = TRAY_SHAPE
    scale_top = zf - 0.004
    add_box_mesh(tris, np.array([xc, yc, 0.5 * (Z_TABLE + scale_top)]), rot('z', tyaw),
                 [0.058, 0.042, 0.5 * (scale_top - Z_TABLE)], [0.24, 0.25, 0.27], 0.20, 1.0)
    # Thin dark wire from load cell to cardboard scale box
    add_seg_bar(tris, np.array([xc, yc + 0.05, Z_TABLE + 0.015]), np.array([0.30, 0.40, Z_TABLE + 0.035]),
                0.0018, [0.15, 0.15, 0.15], 0.1, 0.0)

    # Red tray (inner floor, inner walls, outer walls, top rim, handle tabs)
    rb_i = rounded_rect_ring(xc, yc, tyaw, lx_b, ly_b, rc * 0.85, zf, 5)
    rt_i = rounded_rect_ring(xc, yc, tyaw, lx_b + 2 * tap_x, ly_b + 2 * tap_y, rc, zr, 5)
    rb_o = rounded_rect_ring(xc, yc, tyaw, lx_b + 0.006, ly_b + 0.006, rc * 0.85 + 0.003, zf - 0.003, 5)
    rt_o = rounded_rect_ring(xc, yc, tyaw, lx_b + 2 * tap_x + 0.006, ly_b + 2 * tap_y + 0.006, rc + 0.003, zr, 5)
    n = len(rb_i)
    cen_f = np.array([xc, yc, zf])
    for i in range(n):
        j = (i + 1) % n
        tris.append(list(cen_f) + list(rb_i[i]) + list(rb_i[j]) + [0.80, 0.15, 0.13, 0.18, 1.0])
        add_quad(tris, rb_i[i], rb_i[j], rt_i[j], rt_i[i], [0.76, 0.14, 0.12], 0.25, 1.0)
        add_quad(tris, rb_o[i], rb_o[j], rt_o[j], rt_o[i], [0.82, 0.16, 0.13], 0.30, 1.0)
        add_quad(tris, rt_i[i], rt_i[j], rt_o[j], rt_o[i], [0.88, 0.19, 0.15], 0.35, 1.0)
    ct, st = np.cos(tyaw), np.sin(tyaw)
    for sx in [-1.0, 1.0]:
        tab_c = np.array([xc + ct * sx * (lx_b / 2 + tap_x + 0.009),
                          yc + st * sx * (lx_b / 2 + tap_x + 0.009), zr - 0.003])
        add_box_mesh(tris, tab_c, rot('z', tyaw), [0.008, 0.015, 0.003], [0.82, 0.15, 0.13], 0.25, 1.0)
    return tris


def build_robot_tris(q):
    tris = []
    links = fk_links(q)
    p0, R0 = links[0]
    p1, R1 = links[1]
    p2, R2 = links[2]
    p3, R3 = links[3]
    p4, R4 = links[4]
    p5, R5 = links[5]

    arm_col = [0.28, 0.30, 0.33]
    joint_col = [0.20, 0.22, 0.25]
    # Base pedestal & shoulder turret
    add_box_mesh(tris, np.array([0.0, 0.0, 0.035]), R0, [0.042, 0.042, 0.035], joint_col, 0.35, 1.0)
    add_seg_bar(tris, np.array([0.0, 0.0, 0.05]), p1, 0.026, arm_col, 0.35, 1.0)
    # Shoulder joint, upper arm, elbow joint
    add_box_mesh(tris, p1, R1, [0.028, 0.034, 0.028], joint_col, 0.40, 1.0)
    add_seg_bar(tris, p1, p2, 0.018, arm_col, 0.35, 1.0)
    add_box_mesh(tris, p2, R2, [0.024, 0.030, 0.024], joint_col, 0.40, 1.0)
    # Stepped forearm link
    p2_mid = p2 + R2 @ np.array([0.050, 0.0, 0.060])
    add_seg_bar(tris, p2, p2_mid, 0.016, arm_col, 0.35, 1.0)
    add_seg_bar(tris, p2_mid, p3, 0.015, arm_col, 0.35, 1.0)
    # Wrist pitch, wrist yaw/roll, gripper body
    add_box_mesh(tris, p3, R3, [0.021, 0.024, 0.021], joint_col, 0.40, 1.0)
    add_seg_bar(tris, p3, p4, 0.014, arm_col, 0.35, 1.0)
    p4_mid = p4 + R4 @ np.array([0.115, 0.0, 0.0])
    add_seg_bar(tris, p4, p4_mid, 0.016, joint_col, 0.35, 1.0)
    # White 3D-printed scoop mounting bracket
    p_br = p5 + R5 @ np.array([-0.022, 0.0, -0.022])
    add_box_mesh(tris, p_br, R5, [0.025, 0.016, 0.022], [0.91, 0.91, 0.90], 0.25, 1.0)
    # Dark greenish-gray hollow pyramidal scoop (4 triangular walls)
    sw = p5[None, :] + (R5 @ V_SCOOP.T).T
    for f0, f1, f2 in [(0, 1, 4), (0, 2, 4), (1, 3, 4), (2, 3, 4)]:
        tris.append(list(sw[f0]) + list(sw[f1]) + list(sw[f2]) + [0.22, 0.27, 0.23, 0.32, 1.0])
    return tris


def look_at_cam(cam_pos, target):
    z = target - cam_pos
    z /= np.linalg.norm(z)
    x = np.cross(z, np.array([0.0, 0.0, 1.0]))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z]).astype(np.float32)
    t = (-R @ cam_pos).astype(np.float32)
    return R, t


def render_videos(lib, out_dir, out_pos, q_interp, tray_pose):
    nf, N, _ = out_pos.shape
    static_tris = build_static_scene_tris(tray_pose)

    # Deterministic per-pea golden split-pea colors
    rng = np.random.default_rng(123)
    pea_cols = np.zeros((N, 3), dtype=np.float32)
    v_rand = rng.uniform(-0.08, 0.08, N)
    pea_cols[:, 0] = np.clip(0.89 + v_rand, 0.72, 0.98)
    pea_cols[:, 1] = np.clip(0.68 + v_rand * 0.9, 0.52, 0.80)
    pea_cols[:, 2] = np.clip(0.32 + v_rand * 0.6, 0.20, 0.45)

    R1 = R_C.astype(np.float32)
    t1 = T_C.astype(np.float32)
    # Elevated 3/4 side-front-right novel viewpoint framing full YAM arm, white box, and red tray
    R2, t2 = look_at_cam(np.array([0.56, 0.72, 0.38]), np.array([0.22, 0.08, 0.08]))

    cam_path = os.path.join(out_dir, 'camera.mp4')
    nov_path = os.path.join(out_dir, 'novel.mp4')
    w_cam = imageio_ffmpeg.write_frames(cam_path, (640, 480), fps=10, codec='libx264', pix_fmt_out='yuv420p')
    w_nov = imageio_ffmpeg.write_frames(nov_path, (640, 480), fps=10, codec='libx264', pix_fmt_out='yuv420p')
    w_cam.send(None)
    w_nov.send(None)

    rgb1 = np.zeros((480, 640, 3), dtype=np.uint8)
    rgb2 = np.zeros((480, 640, 3), dtype=np.uint8)
    r_render = float(PEA_RADIUS * 1.12)

    try:
        for fr in range(nf):
            all_tris = np.array(static_tris + build_robot_tris(q_interp[fr]), dtype=np.float32)
            pts = np.ascontiguousarray(out_pos[fr], dtype=np.float32)
            lib.render_two_views_c(
                480, 640,
                float(F_CAM), float(CX), float(CY),
                R1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                t1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                500.0, 320.0, 240.0,
                R2.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                t2.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                all_tris.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(all_tris),
                pts.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                pea_cols.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                N, r_render,
                rgb1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                rgb2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
            w_cam.send(rgb1)
            w_nov.send(rgb2)
    finally:
        w_cam.close()
        w_nov.close()


# =============================================================================
# Main Entry Point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='3D DEM granular simulator for YAM pea scooping')
    parser.add_argument('in_dir', help='Input directory (first.png, mask_peas.png, region.png, robot.npz)')
    parser.add_argument('out_dir', help='Output directory (writes masks.npz, scale.npz, optional mp4s)')
    parser.add_argument('--render', action='store_true', help='Also render camera.mp4 and novel.mp4')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    lib = load_lib()

    # Load inputs
    rob = np.load(os.path.join(args.in_dir, 'robot.npz'))
    t_arr = np.asarray(rob['t'], dtype=np.float64)
    Q = np.asarray(rob['joints'], dtype=np.float64)
    nf = len(t_arr)
    dt_frame = float(np.median(np.diff(t_arr))) if nf > 1 else 0.1

    reg_img = cv2.imread(os.path.join(args.in_dir, 'region.png'), cv2.IMREAD_GRAYSCALE)
    if reg_img is None:
        raise FileNotFoundError(f'Missing region.png in {args.in_dir}')
    reg_mask = (reg_img > 127).astype(np.uint8)

    # Fit red tray horizontal pose on the scale to the first-frame region mask
    tray_pose = fit_tray_pose(reg_mask)

    # Configure physical parameters
    r = PEA_RADIUS
    mass = PEA_RHO * (4.0 / 3.0) * np.pi * (r ** 3)
    kn = KN_STIFF
    cn = 2.0 * ZETA_PP * np.sqrt(kn * mass * 0.5)
    cn_tray = 2.0 * ZETA_TRAY * np.sqrt(kn * 1.1 * mass)

    P = SimParams()
    P.radius = r
    P.mass = mass
    P.kn = kn
    P.cn = cn
    P.cn_tray = cn_tray
    P.mu_pp = MU_PP
    P.mu_roll_pp = MU_ROLL_PP
    P.mu_scoop = MU_SCOOP
    P.mu_roll_scoop = MU_ROLL_SCOOP
    P.mu_tray = MU_TRAY
    P.mu_roll_tray = MU_ROLL_TRAY
    P.mu_box = MU_BOX
    P.scoop_thick = SCOOP_THICK
    P.air_drag = AIR_DRAG
    P.ang_drag = ANG_DRAG
    P.gravity = 9.81
    P.substeps_per_frame = SUBSTEPS_PER_FRAME
    P.dt = dt_frame / SUBSTEPS_PER_FRAME
    P.use_sleep = 1
    P.sleep_disp = 0.0008
    P.wake_v = 0.08
    for i in range(9):
        P.box[i] = BOX_BASE[i]
    tray_full = [
        tray_pose[0], tray_pose[1], tray_pose[2],
        TRAY_SHAPE[0], TRAY_SHAPE[1], TRAY_SHAPE[2], TRAY_SHAPE[3],
        TRAY_SHAPE[4], TRAY_SHAPE[5], TRAY_SHAPE[6], 0.003,
    ]
    for i in range(11):
        P.tray[i] = tray_full[i]
    P.z_table = Z_TABLE
    for i in range(15):
        P.scoop_V[i] = V_SCOOP.ravel()[i]

    # Settle initial granular bed in the white box
    init_pts = make_settled_box(lib, BOX_BASE, PEA_Z_TOP, r, P, seed=42)
    N = len(init_pts)

    # Compute continuous kinematic hand poses from robot.npz joints
    hpos, hrot, q_interp = get_hand_traj(Q, df_shift=DF_CAL)

    # Run single-pass DEM granular physics simulation from frame 0 to nf-1
    out_pos = np.zeros((nf, N, 3), dtype=np.float32)
    out_grams = np.zeros(nf, dtype=np.float64)
    lib.run_dem_sim(
        ctypes.byref(P), nf, N, 80,
        hpos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        hrot.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        init_pts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_grams.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )

    # Project visible peas inside region.png with exact Z-buffered occlusion
    occ_tris = build_occluder_tris(tray_pose, BOX_BASE)
    out_masks = np.zeros((nf, 480, 640), dtype=np.uint8)
    R_cf = R_C.astype(np.float32)
    t_cf = T_C.astype(np.float32)
    V_sf = V_SCOOP.astype(np.float32)

    lib.render_masks_c(
        nf, N, 480, 640, float(F_CAM), float(CX), float(CY),
        R_cf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        t_cf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        float(r * R_VIS_SCALE),
        V_sf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        hpos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        hrot.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        occ_tris.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(occ_tris),
        out_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        reg_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out_masks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )

    np.savez_compressed(os.path.join(args.out_dir, 'masks.npz'), peas=out_masks.astype(bool))
    np.savez(os.path.join(args.out_dir, 'scale.npz'), grams=out_grams)

    if args.render:
        render_videos(lib, args.out_dir, out_pos, q_interp, tray_pose)


if __name__ == '__main__':
    main()
