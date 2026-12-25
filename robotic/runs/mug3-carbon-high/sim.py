import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import struct
import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

cv2.setNumThreads(1)

# Stationary calibrated camera parameters (UR5 base frame, Z up, 640x360)
FX = 450.0
FOVY = 43.60281897
CX = 320.0
CY = 180.0
R_CAM = np.array([
    [0.78334278, -0.62126879, -0.01997950],
    [-0.50481659, -0.61709932, -0.60361298],
    [0.36267657,  0.48292186, -0.79702709],
], dtype=np.float64)
C_W = np.array([-0.98504009, -0.78381868, 0.76321082], dtype=np.float64)
MJ_CAM_POS = C_W
MJ_CAM_XYAXES = np.concatenate([R_CAM[0], -R_CAM[1]])
Z_TABLE = -0.003

# Calibrated wooden mug tree geometry (m, rad)
W_BASE = 0.1379
H_BASE = 0.0140
W_POST = 0.0240
H_POST = 0.3350
R_POST_COL = 0.0115
L_DOWEL = 0.0783
R_DOWEL = 0.0043
ALPHA_DOWEL = np.radians(12.35)
Z_B1, Z_B2, Z_B3, Z_B4 = 0.1461, 0.1526, 0.2133, 0.2959

# Calibrated green tapered mug geometry (IKEA KALAS cup with open-bottom stacking handle, m)
MUG_R_BOT = 0.0315
MUG_R_TOP = 0.0400
MUG_H = 0.0900
MUG_WALL = 0.0032
HANDLE_OUT = 0.0255
HANDLE_W = 0.0110


def backproj_to_z(uv, z_val):
    ray_w = R_CAM.T @ np.array([(uv[0] - CX) / FX, (uv[1] - CY) / FX, 1.0], dtype=np.float64)
    return C_W + ((z_val - C_W[2]) / ray_w[2]) * ray_w


def build_mug_stl_bytes():
    """Watertight visual & segmentation mesh for the tapered hollow mug + stacking handle."""
    tris = []
    n_seg = 64
    n_z = 16
    thetas = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    ct, st = np.cos(thetas), np.sin(thetas)

    def r_out(z):
        return MUG_R_BOT + (z / MUG_H) * (MUG_R_TOP - MUG_R_BOT)

    def r_in(z):
        return max(0.005, r_out(z) - MUG_WALL)

    zs = np.linspace(0.0, MUG_H, n_z + 1)
    for iz in range(n_z):
        z0, z1 = zs[iz], zs[iz + 1]
        ro0, ro1 = r_out(z0), r_out(z1)
        for i in range(n_seg):
            j = (i + 1) % n_seg
            p00, p10 = [ro0 * ct[i], ro0 * st[i], z0], [ro0 * ct[j], ro0 * st[j], z0]
            p01, p11 = [ro1 * ct[i], ro1 * st[i], z1], [ro1 * ct[j], ro1 * st[j], z1]
            tris.append((p00, p10, p11))
            tris.append((p00, p11, p01))

    zs_in = np.linspace(0.0035, MUG_H, n_z)
    for iz in range(len(zs_in) - 1):
        z0, z1 = zs_in[iz], zs_in[iz + 1]
        ri0, ri1 = r_in(z0), r_in(z1)
        for i in range(n_seg):
            j = (i + 1) % n_seg
            p00, p10 = [ri0 * ct[i], ri0 * st[i], z0], [ri0 * ct[j], ri0 * st[j], z0]
            p01, p11 = [ri1 * ct[i], ri1 * st[i], z1], [ri1 * ct[j], ri1 * st[j], z1]
            tris.append((p00, p11, p10))
            tris.append((p00, p01, p11))

    ro_t, ri_t = r_out(MUG_H), r_in(MUG_H)
    ri_b = r_in(0.0035)
    for i in range(n_seg):
        j = (i + 1) % n_seg
        po0, po1 = [ro_t * ct[i], ro_t * st[i], MUG_H], [ro_t * ct[j], ro_t * st[j], MUG_H]
        pi0, pi1 = [ri_t * ct[i], ri_t * st[i], MUG_H], [ri_t * ct[j], ri_t * st[j], MUG_H]
        tris.append((po0, po1, pi1))
        tris.append((po0, pi1, pi0))
        tris.append(([0.0, 0.0, 0.0], [MUG_R_BOT * ct[j], MUG_R_BOT * st[j], 0.0], [MUG_R_BOT * ct[i], MUG_R_BOT * st[i], 0.0]))
        tris.append(([0.0, 0.0, 0.0035], [ri_b * ct[i], ri_b * st[i], 0.0035], [ri_b * ct[j], ri_b * st[j], 0.0035]))

    def add_box_tris(x0, x1, y0, y1, z0, z1):
        v = [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ]
        faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
                 (2, 3, 7), (2, 7, 6), (1, 2, 6), (1, 6, 5), (3, 0, 4), (3, 4, 7)]
        for a, b, c in faces:
            tris.append((v[a], v[b], v[c]))

    hw = 0.5 * HANDLE_W
    x_end = MUG_R_TOP + HANDLE_OUT
    add_box_tris(0.039, x_end, -hw, hw, 0.0825, 0.0870)
    add_box_tris(0.035, x_end - 0.003, -hw, hw, 0.0375, 0.0415)
    z_strap = np.linspace(0.012, 0.0870, 12)
    for k in range(len(z_strap) - 1):
        za, zb = z_strap[k], z_strap[k + 1]
        zm = 0.5 * (za + zb)
        frac = (0.0870 - zm) / (0.0870 - 0.012)
        xo = x_end - 0.011 * (frac ** 1.7)
        add_box_tris(xo - 0.0042, xo, -hw, hw, za, zb)

    buf = bytearray(80) + struct.pack("<I", len(tris))
    for p0, p1, p2 in tris:
        p0, p1, p2 = np.array(p0, np.float32), np.array(p1, np.float32), np.array(p2, np.float32)
        n = np.cross(p1 - p0, p2 - p0)
        ln = np.linalg.norm(n)
        if ln > 1e-12:
            n /= ln
        buf += struct.pack("<12fH", *n, *p0, *p1, *p2, 0)
    return bytes(buf)


def build_finray_stl_bytes(sgn=1.0):
    """Watertight 3D Fin-Ray finger visual mesh with 7 raised V-ribs."""
    tris = []

    def add_prism(v8, flip=False):
        faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
                 (2, 3, 7), (2, 7, 6), (1, 2, 6), (1, 6, 5), (3, 0, 4), (3, 4, 7)]
        for a, b, c in faces:
            tris.append((v8[a], v8[c], v8[b]) if flip else (v8[a], v8[b], v8[c]))

    fl = (sgn < 0)
    z0, z1 = 0.140, 0.228

    def x_spine(z):
        return sgn * (0.023 + (z - z0) / (z1 - z0) * (0.0032 - 0.023))

    yw = 0.0072
    add_prism([
        [0.0, -yw, z0], [x_spine(z0), -yw, z0], [x_spine(z0), yw, z0], [0.0, yw, z0],
        [0.0, -yw, z1], [x_spine(z1), -yw, z1], [x_spine(z1), yw, z1], [0.0, yw, z1],
    ], flip=fl)

    yf = 0.0110
    tw = sgn * 0.0024
    add_prism([
        [0.0, -yf, z0], [tw, -yf, z0], [tw, yf, z0], [0.0, yf, z0],
        [0.0, -yf, z1], [tw, -yf, z1], [tw, yf, z1], [0.0, yf, z1],
    ], flip=fl)

    ts = sgn * 0.0024
    add_prism([
        [x_spine(z0) - ts, -yf, z0], [x_spine(z0), -yf, z0], [x_spine(z0), yf, z0], [x_spine(z0) - ts, yf, z0],
        [x_spine(z1) - ts, -yf, z1], [x_spine(z1), -yf, z1], [x_spine(z1), yf, z1], [x_spine(z1) - ts, yf, z1],
    ], flip=fl)

    zb = 0.143
    add_prism([
        [0.0, -yf, z0], [x_spine(z0), -yf, z0], [x_spine(z0), yf, z0], [0.0, yf, z0],
        [0.0, -yf, zb], [x_spine(zb), -yf, zb], [x_spine(zb), yf, zb], [0.0, yf, zb],
    ], flip=fl)

    for zr in np.linspace(0.149, 0.214, 7):
        z_in = zr
        z_out = zr + 0.0045
        rt = 0.0011
        xi = sgn * 0.0018
        xo0 = x_spine(z_out - rt) - sgn * 0.0010
        xo1 = x_spine(z_out + rt) - sgn * 0.0010
        if abs(xo1) > abs(xi) + 0.001:
            add_prism([
                [xi, -yf, z_in - rt], [xo0, -yf, z_out - rt], [xo0, yf, z_out - rt], [xi, yf, z_in - rt],
                [xi, -yf, z_in + rt], [xo1, -yf, z_out + rt], [xo1, yf, z_out + rt], [xi, yf, z_in + rt],
            ], flip=fl)

    buf = bytearray(80) + struct.pack("<I", len(tris))
    for p0, p1, p2 in tris:
        p0, p1, p2 = np.array(p0, np.float32), np.array(p1, np.float32), np.array(p2, np.float32)
        n = np.cross(p1 - p0, p2 - p0)
        ln = np.linalg.norm(n)
        if ln > 1e-12:
            n /= ln
        buf += struct.pack("<12fH", *n, *p0, *p1, *p2, 0)
    return bytes(buf)


def make_mat_png_bytes():
    """Procedural 512x512 warm-gray EVA foam puzzle mat texture."""
    h, w = 512, 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[:, :] = [97.0, 101.0, 104.0]

    cell = 10.6667
    u1 = (xx % cell) - 0.5 * cell
    v1 = (yy % cell) - 0.5 * cell
    parity = (((xx // cell).astype(int) + (yy // cell).astype(int)) % 2 == 0)
    r_a = ((u1 + v1) * 0.707) ** 2 / 11.0 + ((u1 - v1) * 0.707) ** 2 / 2.2
    r_b = ((u1 - v1) * 0.707) ** 2 / 11.0 + ((u1 + v1) * 0.707) ** 2 / 2.2
    r_d = np.where(parity, r_a, r_b)
    bump = np.clip(1.0 - r_d, 0.0, 1.0)
    grad = np.where(parity, (u1 - v1), (u1 + v1)) * 0.45 * (r_d < 1.15)
    base += (3.5 * bump - np.clip(grad, -4.5, 4.5))[:, :, None]

    seam = np.zeros((h, w), dtype=bool)
    for y_c in [8, 256, 503]:
        wave = np.round(5.5 * np.tanh(2.4 * np.sin(2.0 * np.pi * np.arange(w) / 36.0))).astype(int)
        ye = np.clip(y_c + wave, 1, h - 2)
        seam[ye, np.arange(w)] = True
        seam[np.clip(ye + 1, 0, h - 1), np.arange(w)] = True
    for x_c in [8, 256, 503]:
        wave = np.round(5.5 * np.tanh(2.4 * np.sin(2.0 * np.pi * np.arange(h) / 36.0))).astype(int)
        xe = np.clip(x_c + wave, 1, w - 2)
        seam[np.arange(h), xe] = True
        seam[np.arange(h), np.clip(xe + 1, 0, w - 1)] = True
    base[seam] -= 21.0

    ok, enc = cv2.imencode(".png", np.clip(base, 0, 255).astype(np.uint8))
    return bytes(enc)


def make_breadboard_png_bytes():
    """Procedural 128x128 anodized blue optical breadboard texture with 25mm hole grid."""
    h, w = 128, 128
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :] = [132.0, 92.0, 48.0]
    img += (2.5 * np.sin(2.0 * np.pi * yy / 32.0))[:, :, None]

    step = 32.0
    dx = (xx % step) - 0.5 * step
    dy = (yy % step) - 0.5 * step
    rr = np.sqrt(dx * dx + dy * dy)
    img[(rr >= 3.3) & (rr <= 4.7)] = [150.0, 114.0, 72.0]
    img[rr < 3.3] = [34.0, 24.0, 15.0]

    ok, enc = cv2.imencode(".png", np.clip(img, 0, 255).astype(np.uint8))
    return bytes(enc)


def make_wood_png_bytes():
    """Procedural 128x128 warm beechwood grain texture."""
    h, w = 128, 128
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grain = (
        6.0 * np.sin(2.0 * np.pi * xx / 18.0 + 0.35 * np.sin(2.0 * np.pi * yy / 64.0))
        + 3.5 * np.sin(2.0 * np.pi * xx / 7.0 + 0.2 * yy / 16.0)
        + 2.0 * np.cos(2.0 * np.pi * yy / 43.0)
    )
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :, 0] = 142.0 + 0.85 * grain
    img[:, :, 1] = 196.0 + 0.95 * grain
    img[:, :, 2] = 228.0 + 1.00 * grain
    ok, enc = cv2.imencode(".png", np.clip(img, 0, 255).astype(np.uint8))
    return bytes(enc)


MUG_STL = build_mug_stl_bytes()
FIN_PLUS_STL = build_finray_stl_bytes(+1.0)
FIN_MINUS_STL = build_finray_stl_bytes(-1.0)
MAT_PNG = make_mat_png_bytes()
BB_PNG = make_breadboard_png_bytes()
WOOD_PNG = make_wood_png_bytes()

ASSETS = {
    "mug_vis.stl": MUG_STL,
    "fin_plus.stl": FIN_PLUS_STL,
    "fin_minus.stl": FIN_MINUS_STL,
    "mat.png": MAT_PNG,
    "bb.png": BB_PNG,
    "wood.png": WOOD_PNG,
}


def build_mjcf_xml(mug_xy_yaw, tree_xy_yaw):
    mx, my, myaw = mug_xy_yaw
    tx, ty, tyaw = tree_xy_yaw
    mq = Rotation.from_euler("z", myaw).as_quat()[[3, 0, 1, 2]]
    tq = Rotation.from_euler("z", tyaw).as_quat()[[3, 0, 1, 2]]
    s2 = 0.7071067811865476

    # Hollow tapered mug collision decomposition (group 3: invisible to renderer, active for physics)
    # contype=1 conaffinity=3 collides with objects/table (1) and robot bodies (2).
    mug_col_geoms = []
    n_w = 24
    h_mid = 0.5 * MUG_H
    r_mid = 0.5 * (MUG_R_BOT + MUG_R_TOP) - 0.5 * MUG_WALL
    taper_ang = np.arctan2(MUG_R_TOP - MUG_R_BOT, MUG_H)
    panel_half_len = 0.5 * np.hypot(MUG_H, MUG_R_TOP - MUG_R_BOT)
    panel_half_w = np.pi * r_mid / n_w * 1.04
    panel_half_t = 0.5 * MUG_WALL
    for i in range(n_w):
        th = 2.0 * np.pi * i / n_w
        q_p = Rotation.from_euler("ZY", [th, taper_ang]).as_quat()[[3, 0, 1, 2]]
        px, py = r_mid * np.cos(th), r_mid * np.sin(th)
        mug_col_geoms.append(
            f'<geom name="mw_{i}" type="box" pos="{px:.5f} {py:.5f} {h_mid:.5f}" '
            f'quat="{q_p[0]:.6f} {q_p[1]:.6f} {q_p[2]:.6f} {q_p[3]:.6f}" '
            f'size="{panel_half_t:.5f} {panel_half_w:.5f} {panel_half_len:.5f}" '
            f'group="3" contype="1" conaffinity="3" friction="0.12 0.001 0.0002" condim="4" mass="0.0014"/>'
        )
    mug_col_geoms.append(
        f'<geom name="m_bot" type="cylinder" pos="0 0 0.002" size="{MUG_R_BOT:.5f} 0.002" '
        f'group="3" contype="1" conaffinity="3" friction="0.12 0.001 0.0002" condim="4" mass="0.015"/>'
    )
    x_h_end = MUG_R_TOP + HANDLE_OUT
    hw = 0.5 * HANDLE_W
    mug_col_geoms.append(
        f'<geom name="mh_top" type="box" pos="{0.5 * (0.039 + x_h_end):.5f} 0 0.0848" '
        f'size="{0.5 * (x_h_end - 0.039):.5f} {hw:.5f} 0.0022" group="3" contype="1" conaffinity="3" '
        f'friction="0.14 0.001 0.0002" mass="0.0025"/>'
    )
    mug_col_geoms.append(
        f'<geom name="mh_mid" type="box" pos="{0.5 * (0.036 + x_h_end - 0.003):.5f} 0 0.0395" '
        f'size="{0.5 * (x_h_end - 0.003 - 0.036):.5f} {hw:.5f} 0.0020" group="3" contype="1" conaffinity="3" '
        f'friction="0.14 0.001 0.0002" mass="0.0020"/>'
    )
    mug_col_geoms.append(
        f'<geom name="mh_out1" type="box" pos="{x_h_end - 0.0020:.5f} 0 0.0640" '
        f'size="0.0020 0.0025 0.023" group="3" contype="1" conaffinity="3" '
        f'friction="0.08 0.001 0.0002" mass="0.0025"/>'
    )
    mug_col_geoms.append(
        f'<geom name="mh_out2" type="capsule" fromto="{x_h_end - 0.003:.5f} 0 0.042 {x_h_end - 0.011:.5f} 0 0.012" '
        f'size="0.0022" group="3" contype="1" conaffinity="3" friction="0.12 0.001 0.0002" mass="0.0015"/>'
    )
    mug_col_xml = "\n        ".join(mug_col_geoms)

    hp = 0.5 * W_POST
    ca, sa = np.cos(ALPHA_DOWEL), np.sin(ALPHA_DOWEL)
    branches = [
        ("b1", [-hp + 0.004, 0.0, Z_B1 - 0.001], [-hp - L_DOWEL * ca, 0.0, Z_B1 + L_DOWEL * sa]),
        ("b2", [+hp - 0.004, 0.0, Z_B2 - 0.001], [+hp + L_DOWEL * ca, 0.0, Z_B2 + L_DOWEL * sa]),
        ("b3", [0.0, -hp + 0.004, Z_B3 - 0.001], [0.0, -hp - L_DOWEL * ca, Z_B3 + L_DOWEL * sa]),
        ("b4", [-hp + 0.004, 0.0, Z_B4 - 0.001], [-hp - L_DOWEL * ca, 0.0, Z_B4 + L_DOWEL * sa]),
    ]
    branch_xml = "\n        ".join([
        f'<geom name="tree_{nm}" type="capsule" fromto="{a[0]:.5f} {a[1]:.5f} {a[2]:.5f} {b[0]:.5f} {b[1]:.5f} {b[2]:.5f}" '
        f'size="{R_DOWEL:.5f}" material="wood_mat" contype="1" conaffinity="3" friction="0.14 0.001 0.0002" mass="0.012"/>'
        for nm, a, b in branches
    ])
    b5_a = [+hp - 0.004, 0.0, 0.304]
    b5_b = [+hp + L_DOWEL * ca, 0.0, 0.304 + L_DOWEL * sa]
    branch_xml += (
        f'\n        <geom name="tree_b5_vis" type="capsule" '
        f'fromto="{b5_a[0]:.5f} {b5_a[1]:.5f} {b5_a[2]:.5f} {b5_b[0]:.5f} {b5_b[1]:.5f} {b5_b[2]:.5f}" '
        f'size="{R_DOWEL:.5f}" material="wood_mat" contype="0" conaffinity="0"/>'
    )

    nov_pos = np.array([-0.10, -0.92, 0.44])
    nov_tgt = np.array([-0.57, -0.25, 0.14])
    nov_fwd = (nov_tgt - nov_pos) / np.linalg.norm(nov_tgt - nov_pos)
    nov_right = np.cross(nov_fwd, [0.0, 0.0, 1.0])
    nov_right /= np.linalg.norm(nov_right)
    nov_up = np.cross(nov_right, nov_fwd)
    nov_xy = np.concatenate([nov_right, nov_up])

    zt = Z_TABLE
    return f"""
<mujoco model="ur5_mug_sim">
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="5" noslip_iterations="2"/>
  <visual>
    <global offwidth="640" offheight="360"/>
    <quality shadowsize="2048"/>
    <headlight ambient="0.46 0.46 0.46" diffuse="0.42 0.42 0.42" specular="0.12 0.12 0.12"/>
    <rgba haze="0.86 0.87 0.88 1"/>
  </visual>
  <asset>
    <mesh name="mug_vis_mesh" file="mug_vis.stl"/>
    <mesh name="fin_plus_mesh" file="fin_plus.stl"/>
    <mesh name="fin_minus_mesh" file="fin_minus.stl"/>
    <texture name="mat_tex" type="2d" file="mat.png"/>
    <texture name="bb_tex" type="2d" file="bb.png"/>
    <texture name="wood_tex" type="2d" file="wood.png"/>
    <material name="mat_foam" texture="mat_tex" texrepeat="1.0 1.0" specular="0.10" shininess="0.2"/>
    <material name="mat_bb" texture="bb_tex" texrepeat="18.0 9.0" specular="0.28" shininess="0.4"/>
    <material name="wood_mat" texture="wood_tex" texrepeat="2.0 2.0" specular="0.25" shininess="0.35"/>
    <material name="mug_green" rgba="0.55 0.83 0.22 1" specular="0.30" shininess="0.45"/>
    <material name="fin_orange" rgba="0.93 0.42 0.08 1" specular="0.18" shininess="0.3"/>
  </asset>
  <worldbody>
    <light pos="-0.45 -0.35 1.65" dir="0.08 0.10 -1" diffuse="0.58 0.58 0.56" specular="0.22 0.22 0.22" castshadow="true"/>
    <light pos="-0.90 -0.80 1.30" dir="0.30 0.35 -0.88" diffuse="0.22 0.22 0.23" specular="0.05 0.05 0.05" castshadow="false"/>
    <camera name="recorded_cam" pos="{MJ_CAM_POS[0]:.6f} {MJ_CAM_POS[1]:.6f} {MJ_CAM_POS[2]:.6f}"
            xyaxes="{' '.join(f'{x:.6f}' for x in MJ_CAM_XYAXES)}" fovy="{FOVY:.5f}"/>
    <camera name="novel_cam" pos="{nov_pos[0]:.5f} {nov_pos[1]:.5f} {nov_pos[2]:.5f}"
            xyaxes="{' '.join(f'{x:.6f}' for x in nov_xy)}" fovy="46"/>

    <geom name="table_col" type="plane" priority="1" pos="0 0 {zt:.5f}" size="2.5 2.5 0.05"
          group="3" contype="1" conaffinity="3" friction="0.75 0.01 0.002" condim="4"/>
    <geom name="eva_mat_vis" type="box" pos="-0.735 -0.200 {zt - 0.003:.5f}" size="0.605 0.415 0.003"
          material="mat_foam" contype="0" conaffinity="0"/>
    <geom name="breadboard_vis" type="box" pos="-0.55 -0.16 {zt - 0.031:.5f}" size="0.90 0.455 0.025"
          material="mat_bb" contype="0" conaffinity="0"/>
    <geom name="table_back_rail" type="box" pos="-0.55 0.250 {zt - 0.004:.5f}" size="0.90 0.042 0.004"
          rgba="0.17 0.20 0.23 1" contype="0" conaffinity="0"/>
    <geom name="table_leg_fr" type="cylinder" pos="0.22 -0.56 {zt - 0.42:.5f}" size="0.038 0.36"
          rgba="0.15 0.16 0.18 1" contype="0" conaffinity="0"/>
    <geom name="table_leg_fl" type="cylinder" pos="-1.32 -0.56 {zt - 0.42:.5f}" size="0.038 0.36"
          rgba="0.15 0.16 0.18 1" contype="0" conaffinity="0"/>
    <geom name="lab_floor_vis" type="plane" pos="0 0 -0.78" size="4.0 4.0 0.05"
          rgba="0.78 0.80 0.81 1" contype="0" conaffinity="0"/>
    <geom name="lab_back_wall" type="box" pos="-0.60 0.42 0.35" size="2.4 0.02 1.15"
          rgba="0.87 0.88 0.88 1" contype="0" conaffinity="0"/>
    <geom name="lab_left_wall" type="box" pos="-1.95 -0.40 0.35" size="0.02 1.50 1.15"
          rgba="0.85 0.86 0.86 1" contype="0" conaffinity="0"/>

    <geom name="ur5_base_plate" type="cylinder" pos="0 0 0.005" size="0.0745 0.010"
          rgba="0.68 0.70 0.73 1" contype="0" conaffinity="0"/>

    <body name="link1" pos="0 0 0">
      <inertial pos="0 0 0.05" mass="3.7" diaginertia="0.01 0.01 0.01"/>
      <joint name="j1" type="hinge" axis="0 0 1" armature="2.0" damping="450"/>
      <geom name="g_l1" type="cylinder" pos="0 0 0.055" size="0.060 0.055" rgba="0.48 0.49 0.51 1" contype="2" conaffinity="1"/>
      <body name="link2" pos="0 0 0.089159" quat="{s2} {s2} 0 0">
        <inertial pos="-0.21 0 0.13" mass="8.39" diaginertia="0.13 0.13 0.02"/>
        <joint name="j2" type="hinge" axis="0 0 1" armature="2.0" damping="450"/>
        <geom name="g_l2_cap" type="cylinder" pos="0 0 0.136" size="0.060 0.065" rgba="0.64 0.82 0.89 1" contype="2" conaffinity="1"/>
        <geom name="g_l2_arm" type="capsule" fromto="0 0 0.136 -0.425 0 0.136" size="0.044" rgba="0.54 0.55 0.57 1" contype="2" conaffinity="1"/>
        <body name="link3" pos="-0.425 0 0">
          <inertial pos="-0.19 0 0.02" mass="2.27" diaginertia="0.03 0.03 0.005"/>
          <joint name="j3" type="hinge" axis="0 0 1" armature="1.5" damping="360"/>
          <geom name="g_l3_cap" type="cylinder" pos="0 0 0.05" size="0.050 0.055" rgba="0.64 0.82 0.89 1" contype="2" conaffinity="1"/>
          <geom name="g_l3_arm" type="capsule" fromto="0 0 0.016 -0.39225 0 0.016" size="0.038" rgba="0.54 0.55 0.57 1" contype="2" conaffinity="1"/>
          <body name="link4" pos="-0.39225 0 0">
            <inertial pos="0 0 0.09" mass="1.22" diaginertia="0.003 0.003 0.002"/>
            <joint name="j4" type="hinge" axis="0 0 1" armature="1.0" damping="240"/>
            <geom name="g_l4" type="cylinder" pos="0 0 0.095" size="0.0375 0.046" rgba="0.64 0.82 0.89 1" contype="2" conaffinity="1"/>
            <body name="link5" pos="0 0 0.10915" quat="{s2} {s2} 0 0">
              <inertial pos="0 0 0.08" mass="1.22" diaginertia="0.003 0.003 0.002"/>
              <joint name="j5" type="hinge" axis="0 0 1" armature="1.0" damping="240"/>
              <geom name="g_l5_cyl" type="cylinder" pos="0 0 0.045" size="0.0375 0.045" rgba="0.50 0.51 0.53 1" contype="2" conaffinity="1"/>
              <geom name="g_l5_cap" type="cylinder" pos="0 0 0.095" size="0.0378 0.042" rgba="0.64 0.82 0.89 1" contype="2" conaffinity="1"/>
              <body name="link6" pos="0 0 0.09465" quat="{s2} -{s2} 0 0">
                <inertial pos="0 0 0.05" mass="0.8" diaginertia="0.002 0.002 0.002"/>
                <joint name="j6" type="hinge" axis="0 0 1" armature="0.8" damping="190"/>
                <geom name="g_l6_grey" type="cylinder" pos="0 0 0.035" size="0.0375 0.035" rgba="0.48 0.49 0.51 1" contype="2" conaffinity="1"/>
                <geom name="g_l6_silv" type="cylinder" pos="0 0 0.072" size="0.0378 0.010" rgba="0.78 0.79 0.81 1" contype="2" conaffinity="1"/>

                <body name="flange" pos="0 0 0.0823">
                  <geom name="wsg_adapter" type="cylinder" pos="0 0 0.014" size="0.038 0.014" rgba="0.74 0.75 0.77 1" contype="2" conaffinity="1"/>
                  <geom name="wsg_body" type="box" pos="0 0 0.064" size="0.073 0.025 0.036" rgba="0.20 0.21 0.22 1" contype="2" conaffinity="1"/>
                  <geom name="wsg_led" type="box" pos="0.052 -0.0255 0.042" size="0.0035 0.001 0.0035" rgba="0.85 0.96 1.0 1" contype="0" conaffinity="0"/>
                  <geom name="wsg_plug1" type="cylinder" pos="0.056 -0.030 0.036" quat="{s2} {s2} 0 0" size="0.0045 0.007" rgba="0.28 0.68 0.48 1" contype="0" conaffinity="0"/>
                  <geom name="wsg_plug2" type="cylinder" pos="0.043 -0.030 0.036" quat="{s2} {s2} 0 0" size="0.0045 0.007" rgba="0.28 0.68 0.48 1" contype="0" conaffinity="0"/>

                  <body name="jaw_plus" pos="0 0 0">
                    <inertial pos="0.012 0 0.16" mass="0.12" diaginertia="0.0002 0.0002 0.0001"/>
                    <joint name="j_jaw_p" type="slide" axis="1 0 0" range="-0.012 0.062" armature="0.05" damping="120"/>
                    <geom name="mount_p_vis" type="box" pos="0.013 0 0.121" size="0.013 0.015 0.021" rgba="0.93 0.93 0.94 1" contype="2" conaffinity="1"/>
                    <geom name="fin_p_vis" type="mesh" mesh="fin_plus_mesh" material="fin_orange" contype="0" conaffinity="0"/>
                    <geom name="fin_p_col" type="box" priority="1" pos="0.0022 0 0.204" size="0.0022 0.0105 0.014"
                          group="3" contype="2" conaffinity="1" friction="1.40 0.03 0.003" condim="4"
                          solref="0.005 1.0" solimp="0.93 0.98 0.001"/>
                  </body>

                  <body name="jaw_minus" pos="0 0 0">
                    <inertial pos="-0.012 0 0.16" mass="0.12" diaginertia="0.0002 0.0002 0.0001"/>
                    <joint name="j_jaw_m" type="slide" axis="-1 0 0" range="-0.012 0.062" armature="0.05" damping="120"/>
                    <geom name="mount_m_vis" type="box" pos="-0.013 0 0.121" size="0.013 0.015 0.021" rgba="0.93 0.93 0.94 1" contype="2" conaffinity="1"/>
                    <geom name="fin_m_vis" type="mesh" mesh="fin_minus_mesh" material="fin_orange" contype="0" conaffinity="0"/>
                    <geom name="fin_m_col" type="box" priority="1" pos="-0.0022 0 0.204" size="0.0022 0.0105 0.014"
                          group="3" contype="2" conaffinity="1" friction="1.40 0.03 0.003" condim="4"
                          solref="0.005 1.0" solimp="0.93 0.98 0.001"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <body name="mug_tree" pos="{tx:.5f} {ty:.5f} {zt:.5f}" quat="{tq[0]:.6f} {tq[1]:.6f} {tq[2]:.6f} {tq[3]:.6f}">
      <freejoint name="tree_free"/>
      <geom name="tree_base" type="box" pos="0 0 {0.5 * H_BASE:.5f}" size="{0.5 * W_BASE:.5f} {0.5 * W_BASE:.5f} {0.5 * H_BASE:.5f}"
            material="wood_mat" contype="1" conaffinity="3" friction="0.85 0.02 0.005" condim="4" mass="0.50"/>
      <geom name="tree_post" type="box" pos="0 0 {H_BASE + 0.5 * H_POST:.5f}" size="{0.5 * W_POST:.5f} {0.5 * W_POST:.5f} {0.5 * H_POST:.5f}"
            material="wood_mat" contype="0" conaffinity="0" mass="0.01"/>
      <geom name="tree_post_col" type="cylinder" pos="0 0 {H_BASE + 0.5 * H_POST:.5f}" size="{R_POST_COL:.5f} {0.5 * H_POST:.5f}"
            group="3" contype="1" conaffinity="3" friction="0.08 0.001 0.0002" mass="0.13"/>
      {branch_xml}
    </body>

    <body name="mug" pos="{mx:.5f} {my:.5f} {zt + 0.0002:.5f}" quat="{mq[0]:.6f} {mq[1]:.6f} {mq[2]:.6f} {mq[3]:.6f}">
      <freejoint name="mug_free"/>
      <geom name="mug_visual" type="mesh" mesh="mug_vis_mesh" material="mug_green" contype="0" conaffinity="0"/>
      {mug_col_xml}
    </body>
  </worldbody>

  <contact>
    <exclude body1="jaw_plus" body2="jaw_minus"/>
    <exclude body1="flange" body2="jaw_plus"/>
    <exclude body1="flange" body2="jaw_minus"/>
  </contact>

  <actuator>
    <position name="act_j1" joint="j1" kp="3000"/>
    <position name="act_j2" joint="j2" kp="3000"/>
    <position name="act_j3" joint="j3" kp="2400"/>
    <position name="act_j4" joint="j4" kp="1600"/>
    <position name="act_j5" joint="j5" kp="1600"/>
    <position name="act_j6" joint="j6" kp="1260"/>
    <position name="act_jaw_p" joint="j_jaw_p" kp="18000" forcerange="-35 35"/>
    <position name="act_jaw_m" joint="j_jaw_m" kp="18000" forcerange="-35 35"/>
  </actuator>
</mujoco>
"""


def detect_initial_poses(first_bgr, mask_mug, init_joints, init_grip):
    """Fit 3D table poses (x, y, yaw) of the wooden mug tree and green mug to IN/first.png and IN/mask_mug.png."""
    b, g, r = cv2.split(first_bgr.astype(int))
    wood_core = ((r - b) > 24) & (r > 132) & (g > 108) & (~mask_mug)
    wood_core[:38, 400:] = False
    nl, lb, st, _ = cv2.connectedComponentsWithStats(wood_core.astype(np.uint8))
    valid = [l for l in range(1, nl) if (st[l, 1] + st[l, 3]) > 80]
    if not valid:
        valid = list(range(1, nl))

    if valid:
        best_l = max(valid, key=lambda l: st[l, 4])
        core_mask = (lb == best_l)
        y_top, h_box = st[best_l, 1], st[best_l, 3]
        glare_low = (r > 190) & (g > 180) & ((r - b) > 6) & (~mask_mug)
        glare_low[:y_top + int(0.45 * h_box), :] = False
        near_core = cv2.dilate(core_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
        full_tree_mask = (core_mask | (glare_low & near_core)).astype(np.uint8)
        low_closed = cv2.morphologyEx(
            full_tree_mask[y_top + int(0.40 * h_box):, :],
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
        )
        full_tree_mask[y_top + int(0.40 * h_box):, :] = low_closed
        full_tree_mask = full_tree_mask > 0
        base_open = cv2.morphologyEx(
            full_tree_mask.astype(np.uint8),
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)),
        ) > 0
        ys_b, xs_b = np.where(base_open if base_open.any() else full_tree_mask)
        P_t0 = backproj_to_z(np.array([xs_b.mean(), ys_b.mean()]), Z_TABLE + 0.5 * H_BASE)
    else:
        full_tree_mask = np.zeros_like(mask_mug, dtype=bool)
        P_t0 = np.array([-0.58, -0.13, Z_TABLE + 0.5 * H_BASE])

    if mask_mug.any():
        ys_m, xs_m = np.where(mask_mug)
        P_m0 = backproj_to_z(np.array([xs_m.mean(), ys_m.mean()]), Z_TABLE + 0.045)
    else:
        P_m0 = np.array([-0.56, -0.46, Z_TABLE + 0.045])

    xml = build_mjcf_xml((P_m0[0], P_m0[1], -np.pi), (P_t0[0], P_t0[1], 0.0))
    m = mujoco.MjModel.from_xml_string(xml, assets=ASSETS)
    d = mujoco.MjData(m)
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = 0

    base_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "tree_base")
    post_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "tree_post")
    b5_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "tree_b5_vis")
    tree_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "mug_tree")
    tree_gid_lut = np.zeros(m.ngeom + 2, dtype=bool)
    for gid in np.where(m.geom_bodyid == tree_bid)[0]:
        if gid != b5_gid and m.geom_group[gid] != 3:
            tree_gid_lut[gid + 1] = True
    branch_gid_lut = np.zeros(m.ngeom + 2, dtype=bool)
    for bname in ["tree_b1", "tree_b2", "tree_b3", "tree_b4"]:
        branch_gid_lut[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, bname) + 1] = True
    mug_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "mug_visual")

    tree_qadr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "tree_free")]
    mug_qadr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "mug_free")]
    d.qpos[:6] = init_joints
    d.qpos[6:8] = 0.5 * max(0.0, float(init_grip))
    d.qpos[mug_qadr + 2] = -2.0

    ren = mujoco.Renderer(m, height=360, width=640)
    ren.enable_segmentation_rendering()

    if full_tree_mask.any():
        orig_gpos = m.geom_pos.copy()
        for bname in ["tree_b1", "tree_b2", "tree_b3", "tree_b4", "tree_b5_vis"]:
            m.geom_pos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, bname), 2] -= 5.0

        def eval_trunk(tx, ty, tyaw):
            d.qpos[tree_qadr:tree_qadr + 3] = [tx, ty, Z_TABLE]
            d.qpos[tree_qadr + 3:tree_qadr + 7] = Rotation.from_euler("z", tyaw).as_quat()[[3, 0, 1, 2]]
            mujoco.mj_forward(m, d)
            ren.update_scene(d, camera="recorded_cam", scene_option=opt)
            seg = ren.render()[:, :, 0]
            pred = (seg == base_gid) | (seg == post_gid)
            return (pred & full_tree_mask).sum() / max(1, (pred | full_tree_mask).sum())

        best_tr = max([
            (eval_trunk(P_t0[0], P_t0[1], y), P_t0[0], P_t0[1], y)
            for y in np.linspace(-0.25 * np.pi, 0.25 * np.pi, 18, endpoint=False)
        ])
        for sxy, syaw in [(0.008, 0.05), (0.003, 0.02), (0.001, 0.008)]:
            imp = True
            while imp:
                imp = False
                _, bx, by, byaw = best_tr
                for dx, dy, dyaw in [(sxy, 0, 0), (-sxy, 0, 0), (0, sxy, 0), (0, -sxy, 0), (0, 0, syaw), (0, 0, -syaw)]:
                    s = eval_trunk(bx + dx, by + dy, byaw + dyaw)
                    if s > best_tr[0] + 1e-4:
                        best_tr = (s, bx + dx, by + dy, byaw + dyaw)
                        imp = True

        _, tx0, ty0, yaw0 = best_tr
        d.qpos[tree_qadr:tree_qadr + 3] = [tx0, ty0, Z_TABLE]
        d.qpos[tree_qadr + 3:tree_qadr + 7] = Rotation.from_euler("z", yaw0).as_quat()[[3, 0, 1, 2]]
        mujoco.mj_forward(m, d)
        ren.update_scene(d, camera="recorded_cam", scene_option=opt)
        seg_tr = ren.render()[:, :, 0]
        trunk_dil = cv2.dilate(((seg_tr == base_gid) | (seg_tr == post_gid)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        branches_obs = full_tree_mask & (~trunk_dil)

        m.geom_pos[:] = orig_gpos
        m.geom_pos[b5_gid, 2] -= 5.0

        gray = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2GRAY)
        edges_dil = cv2.dilate((cv2.Canny(gray, 35, 90) > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

        quad_scores = []
        for k in range(4):
            yk = (yaw0 + k * 0.5 * np.pi + np.pi) % (2.0 * np.pi) - np.pi
            d.qpos[tree_qadr + 3:tree_qadr + 7] = Rotation.from_euler("z", yk).as_quat()[[3, 0, 1, 2]]
            mujoco.mj_forward(m, d)
            ren.update_scene(d, camera="recorded_cam", scene_option=opt)
            seg_k = ren.render()[:, :, 0]
            pred_full = tree_gid_lut[seg_k + 1]
            full_iou = (pred_full & full_tree_mask).sum() / max(1, (pred_full | full_tree_mask).sum())

            pred_br = branch_gid_lut[seg_k + 1]
            pred_br_out = cv2.dilate((pred_br & (~trunk_dil)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            br_recall = (pred_br_out & branches_obs).sum() / max(1, branches_obs.sum())
            br_prec = (pred_br_out & branches_obs).sum() / max(1, pred_br_out.sum())
            br_in_trunk = pred_br & trunk_dil
            br_in_boundary = cv2.morphologyEx(br_in_trunk.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
            front_edge_hit = (br_in_boundary & edges_dil).sum() / max(10, br_in_boundary.sum())
            total_s = full_iou + 0.6 * br_recall + 0.3 * br_prec + 0.25 * front_edge_hit
            quad_scores.append((total_s, yk))

        quad_scores.sort(reverse=True)
        best_yaw = quad_scores[0][1]

        def eval_full(tx, ty, tyaw):
            d.qpos[tree_qadr:tree_qadr + 3] = [tx, ty, Z_TABLE]
            d.qpos[tree_qadr + 3:tree_qadr + 7] = Rotation.from_euler("z", tyaw).as_quat()[[3, 0, 1, 2]]
            mujoco.mj_forward(m, d)
            ren.update_scene(d, camera="recorded_cam", scene_option=opt)
            pred = tree_gid_lut[ren.render()[:, :, 0] + 1]
            return (pred & full_tree_mask).sum() / max(1, (pred | full_tree_mask).sum())

        cur_t = (eval_full(tx0, ty0, best_yaw), tx0, ty0, best_yaw)
        for sxy, syaw in [(0.002, 0.012), (0.001, 0.006)]:
            imp = True
            while imp:
                imp = False
                _, bx, by, byaw = cur_t
                for dx, dy, dyaw in [(sxy, 0, 0), (-sxy, 0, 0), (0, sxy, 0), (0, -sxy, 0), (0, 0, syaw), (0, 0, -syaw)]:
                    s = eval_full(bx + dx, by + dy, byaw + dyaw)
                    if s > cur_t[0] + 1e-4:
                        cur_t = (s, bx + dx, by + dy, byaw + dyaw)
                        imp = True
        m.geom_pos[:] = orig_gpos
        tree_pose = (cur_t[1], cur_t[2], cur_t[3])
    else:
        tree_pose = (P_t0[0], P_t0[1], 0.0)

    d.qpos[tree_qadr:tree_qadr + 3] = [tree_pose[0], tree_pose[1], Z_TABLE]
    d.qpos[tree_qadr + 3:tree_qadr + 7] = Rotation.from_euler("z", tree_pose[2]).as_quat()[[3, 0, 1, 2]]

    if mask_mug.any():
        def eval_mug(mx, my, myaw):
            d.qpos[mug_qadr:mug_qadr + 3] = [mx, my, Z_TABLE]
            d.qpos[mug_qadr + 3:mug_qadr + 7] = Rotation.from_euler("z", myaw).as_quat()[[3, 0, 1, 2]]
            mujoco.mj_forward(m, d)
            ren.update_scene(d, camera="recorded_cam", scene_option=opt)
            pred = (ren.render()[:, :, 0] == mug_gid)
            return (pred & mask_mug).sum() / max(1, (pred | mask_mug).sum())

        best_m = max([
            (eval_mug(P_m0[0], P_m0[1], y), P_m0[0], P_m0[1], y)
            for y in np.linspace(-np.pi, np.pi, 36, endpoint=False)
        ])
        for sxy, syaw in [(0.008, 0.12), (0.003, 0.04), (0.001, 0.015)]:
            imp = True
            while imp:
                imp = False
                _, bx, by, byaw = best_m
                for dx, dy, dyaw in [(sxy, 0, 0), (-sxy, 0, 0), (0, sxy, 0), (0, -sxy, 0), (0, 0, syaw), (0, 0, -syaw)]:
                    s = eval_mug(bx + dx, by + dy, byaw + dyaw)
                    if s > best_m[0] + 1e-4:
                        best_m = (s, bx + dx, by + dy, byaw + dyaw)
                        imp = True
        mug_pose = (best_m[1], best_m[2], best_m[3])
    else:
        mug_pose = (P_m0[0], P_m0[1], -np.pi)

    ren.close()
    return mug_pose, tree_pose


def run_simulation(in_dir, out_dir, render_videos=False):
    os.makedirs(out_dir, exist_ok=True)
    first_bgr = cv2.imread(os.path.join(in_dir, "first.png"), cv2.IMREAD_COLOR)
    mask_mug = cv2.imread(os.path.join(in_dir, "mask_mug.png"), cv2.IMREAD_GRAYSCALE) > 0
    rob = np.load(os.path.join(in_dir, "robot.npz"))
    ts = rob["t"]
    joints = rob["joints"]
    gripper = rob["gripper"]
    n_frames = len(ts)

    mug_pose, tree_pose = detect_initial_poses(first_bgr, mask_mug, joints[0], gripper[0])

    xml = build_mjcf_xml(mug_pose, tree_pose)
    m = mujoco.MjModel.from_xml_string(xml, assets=ASSETS)
    d = mujoco.MjData(m)
    mug_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "mug_visual")

    # Initialize robot actuators and allow resting table contact to settle before t[0]
    d.qpos[:6] = joints[0]
    g0 = 0.5 * max(0.0, float(gripper[0]))
    d.qpos[6:8] = g0
    d.ctrl[:6] = joints[0]
    d.ctrl[6:8] = g0
    mujoco.mj_forward(m, d)
    for _ in range(25):
        mujoco.mj_step(m, d)

    ren = mujoco.Renderer(m, height=360, width=640)
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = 0

    masks = np.zeros((n_frames, 360, 640), dtype=bool)
    dt_sim = m.opt.timestep

    cam_writer = None
    nov_writer = None
    if render_videos:
        cam_writer = imageio.get_writer(
            os.path.join(out_dir, "camera.mp4"),
            fps=10,
            codec="libx264",
            quality=8,
            pixelformat="yuv420p",
            macro_block_size=1,
        )
        nov_writer = imageio.get_writer(
            os.path.join(out_dir, "novel.mp4"),
            fps=10,
            codec="libx264",
            quality=8,
            pixelformat="yuv420p",
            macro_block_size=1,
        )

    try:
        for k in range(n_frames):
            if k > 0:
                dt_k = float(ts[k]) - float(ts[k - 1])
                n_steps = max(1, int(round(dt_k / dt_sim))) if dt_k > 0.0 else 1
                for s in range(1, n_steps + 1):
                    a = s / n_steps
                    d.ctrl[:6] = (1.0 - a) * joints[k - 1] + a * joints[k]
                    gk = 0.5 * ((1.0 - a) * float(gripper[k - 1]) + a * float(gripper[k]))
                    d.ctrl[6] = gk
                    d.ctrl[7] = gk
                    mujoco.mj_step(m, d)

            ren.enable_segmentation_rendering()
            ren.update_scene(d, camera="recorded_cam", scene_option=opt)
            masks[k] = (ren.render()[:, :, 0] == mug_gid)

            if render_videos:
                ren.disable_segmentation_rendering()
                ren.update_scene(d, camera="recorded_cam", scene_option=opt)
                cam_writer.append_data(ren.render())
                ren.update_scene(d, camera="novel_cam", scene_option=opt)
                nov_writer.append_data(ren.render())
    finally:
        if cam_writer is not None:
            cam_writer.close()
        if nov_writer is not None:
            nov_writer.close()
        ren.close()

    np.savez_compressed(os.path.join(out_dir, "masks.npz"), mug=masks)


def main():
    parser = argparse.ArgumentParser(description="UR5 mug-hanging physics simulator.")
    parser.add_argument("in_dir", help="Input directory containing first.png, mask_mug.png, robot.npz")
    parser.add_argument("out_dir", help="Output directory for masks.npz and optional videos")
    parser.add_argument("--render", action="store_true", help="Also render camera.mp4 and novel.mp4 at 10 fps")
    args = parser.parse_args()
    run_simulation(args.in_dir, args.out_dir, render_videos=args.render)


if __name__ == "__main__":
    main()
