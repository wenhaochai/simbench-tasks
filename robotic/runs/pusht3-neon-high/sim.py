#!/usr/bin/env python3
"""Physics simulator and 3D renderer for the Push-T robot pushing scene.

Usage:
    python sim.py IN OUT [--render]

Reads IN/mask_T.png and IN/robot.npz (and IN/first.png if needed), fits the
initial 2D pose of the 3D T-block from the first-frame silhouette, simulates
the full trajectory forward via rigid-body contact and Coulomb friction
dynamics, writes OUT/masks.npz (bool array T of shape (len(t), 240, 320)),
and with --render also renders OUT/camera.mp4 and OUT/novel.mp4 at 10 FPS.
"""

import argparse
import math
import os
import sys

import cv2
import imageio
import mujoco
import numpy as np
from scipy.optimize import minimize

# ---------------------------------------------------------------------------
# Calibrated scene constants (world frame: robot base at (0, 0, 0), +x toward
# camera, +y right in camera view, +z up, table surface at z = 0).
# ---------------------------------------------------------------------------
IMG_W = 320
IMG_H = 240

# Rectified pinhole camera intrinsics & extrinsics (OpenCV convention)
CAM_FX = 302.010658421841
CAM_FY = 302.010658421841
CAM_CX = 160.0
CAM_CY = 120.0
CAM_R = np.array([
    [-0.01630838669734802,  0.9998371936845938,  -0.00772157032251658],
    [ 0.7539117162011113,   0.007223682140423127, -0.6569360262544814],
    [-0.6567732947509546,  -0.016534949085193207, -0.7539067812141801],
], dtype=np.float64)
CAM_T = np.array([0.08655133635520017, -0.3751440832600797, 1.2833695331573007], dtype=np.float64)
CAM_POS = -CAM_R.T @ CAM_T

# 3D T-block geometry (metres): union of crossbar box and stem box on z in [0, H_T]
# Local origin is at the center of the crossbar bottom face (x along crossbar, +y along stem).
W_BAR = 0.1599271220486519
T_BAR = 0.04388070001079941
L_STEM = 0.11768022146325173
T_STEM = 0.04233824776437072
H_T = 0.025079914640281115

# Physical rigid-body parameters (fitted & robustness-validated on dev/1..3)
# 3-pad bottom contact support under gravity mg:
#   left crossbar pad (-PAD_X, 0), right crossbar pad (+PAD_X, 0), stem pad (0, PAD_YS)
STICK_RADIUS = 0.01253      # effective cylindrical pusher radius (m)
PAD_X = 0.06687             # crossbar support pad half-spacing (m)
PAD_YS = 0.12212            # stem support pad y-position (m)
W_STEM = 0.3770             # gravitational normal load fraction on stem pad
MU_TABLE = 0.45             # block-table Coulomb friction coefficient
MU_PUSHER = 0.4070          # stick-block Coulomb friction coefficient
BLOCK_MASS = 0.35           # rigid block mass (kg)
GRAVITY = 9.81              # gravitational acceleration (m/s^2)

# Table visual bounds & markings (metres)
TABLE_X_MIN, TABLE_X_MAX = 0.265, 0.855
TABLE_Y_MIN, TABLE_Y_MAX = -0.630, 0.490
TARGET_T_POSE = (0.505, -0.135, math.radians(-59.5))
HOME_CIRCLE_XY = (0.3314, 0.2087)


# ---------------------------------------------------------------------------
# 3D geometry & exact analytical silhouette projection
# ---------------------------------------------------------------------------
def _make_T_box_corners():
    b1 = np.array([
        [-W_BAR / 2, -T_BAR / 2, 0.0], [ W_BAR / 2, -T_BAR / 2, 0.0],
        [ W_BAR / 2,  T_BAR / 2, 0.0], [-W_BAR / 2,  T_BAR / 2, 0.0],
        [-W_BAR / 2, -T_BAR / 2, H_T], [ W_BAR / 2, -T_BAR / 2, H_T],
        [ W_BAR / 2,  T_BAR / 2, H_T], [-W_BAR / 2,  T_BAR / 2, H_T],
    ], dtype=np.float64)
    b2 = np.array([
        [-T_STEM / 2, T_BAR / 2,          0.0], [ T_STEM / 2, T_BAR / 2,          0.0],
        [ T_STEM / 2, T_BAR / 2 + L_STEM, 0.0], [-T_STEM / 2, T_BAR / 2 + L_STEM, 0.0],
        [-T_STEM / 2, T_BAR / 2,          H_T], [ T_STEM / 2, T_BAR / 2,          H_T],
        [ T_STEM / 2, T_BAR / 2 + L_STEM, H_T], [-T_STEM / 2, T_BAR / 2 + L_STEM, H_T],
    ], dtype=np.float64)
    return b1, b2


_BOX1_LOCAL, _BOX2_LOCAL = _make_T_box_corners()


def project_3d(pts_w):
    pc = pts_w @ CAM_R.T + CAM_T[None, :]
    z = np.maximum(pc[:, 2], 1e-6)
    return np.column_stack([CAM_FX * pc[:, 0] / z + CAM_CX, CAM_FY * pc[:, 1] / z + CAM_CY])


def unproject_to_z(uv, z_plane):
    dc = np.column_stack([(uv[:, 0] - CAM_CX) / CAM_FX, (uv[:, 1] - CAM_CY) / CAM_FY, np.ones(len(uv))])
    dw = dc @ CAM_R
    s = (z_plane - CAM_POS[2]) / dw[:, 2]
    return CAM_POS[None, :] + s[:, None] * dw


def render_T_mask(tx, ty, theta):
    """Exact perspective silhouette of the 3D T-block (union of two convex boxes)."""
    c = math.cos(theta)
    s = math.sin(theta)
    rz_t = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    shift = np.array([tx, ty, 0.0], dtype=np.float64)
    uv1 = project_3d(_BOX1_LOCAL @ rz_t + shift)
    uv2 = project_3d(_BOX2_LOCAL @ rz_t + shift)
    mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    h1 = cv2.convexHull(np.round(uv1 * 16.0).astype(np.int32))
    h2 = cv2.convexHull(np.round(uv2 * 16.0).astype(np.int32))
    cv2.fillConvexPoly(mask, h1, 1, shift=4)
    cv2.fillConvexPoly(mask, h2, 1, shift=4)
    return mask > 0


# ---------------------------------------------------------------------------
# Initial 2D pose fitting from first-frame mask_T.png
# ---------------------------------------------------------------------------
def fit_initial_pose(mask_T):
    """Globally fit (x0, y0, theta0) of the 3D T-block to the first-frame mask."""
    m = mask_T.astype(bool)
    ys, xs = np.where(m)
    if len(ys) == 0:
        return np.array([0.55, 0.0, 0.0], dtype=np.float64)

    pw = unproject_to_z(np.column_stack([xs.astype(np.float64), ys.astype(np.float64)]), 0.5 * H_T)
    mx, my = float(pw[:, 0].mean()), float(pw[:, 1].mean())

    a1 = W_BAR * T_BAR
    a2 = T_STEM * L_STEM
    yc_geo = (a2 * (0.5 * T_BAR + 0.5 * L_STEM)) / (a1 + a2)

    # Coarse 72-angle global search (5-degree spacing)
    angles = np.linspace(-math.pi, math.pi, 72, endpoint=False)
    scores = []
    cands = []
    for th in angles:
        tx = mx + math.sin(th) * yc_geo
        ty = my - math.cos(th) * yc_geo
        pred = render_T_mask(tx, ty, th)
        inter = int(np.logical_and(pred, m).sum())
        union = int(np.logical_or(pred, m).sum())
        scores.append(inter / max(1, union))
        cands.append((tx, ty, float(th)))

    order = np.argsort(scores)[::-1]
    seeds = []
    for idx in order:
        th = cands[idx][2]
        if all(abs(((th - s[2] + math.pi) % (2.0 * math.pi)) - math.pi) > 0.45 for s in seeds):
            seeds.append(cands[idx])
            if len(seeds) >= 3:
                break

    dt_out = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
    dt_in = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)

    def loss_fn(p):
        pred = render_T_mask(float(p[0]), float(p[1]), float(p[2]))
        fp = pred & (~m)
        fn = m & (~pred)
        return float((int(fp.sum()) + int(fn.sum())) + 0.5 * (float(dt_out[fp].sum()) + float(dt_in[fn].sum())))

    best_loss = float("inf")
    best_p = np.array(seeds[0], dtype=np.float64)
    for s0 in seeds:
        simp = np.array([
            s0,
            [s0[0] + 0.015, s0[1], s0[2]],
            [s0[0], s0[1] + 0.015, s0[2]],
            [s0[0], s0[1], s0[2] + 0.08],
        ], dtype=np.float64)
        res = minimize(
            loss_fn,
            np.array(s0, dtype=np.float64),
            method="Nelder-Mead",
            options={"xatol": 5e-5, "fatol": 0.2, "maxiter": 220, "initial_simplex": simp},
        )
        if res.fun < best_loss:
            best_loss = float(res.fun)
            best_p = res.x.copy()
    return best_p


# ---------------------------------------------------------------------------
# Pure-physics planar rigid-body pushing dynamics (Projected Gauss-Seidel)
# ---------------------------------------------------------------------------
def simulate_pushing(t_arr, tips, p0, max_sub_dt=1.0 / 300.0, n_pgs=60):
    """Integrate Newton-Euler rigid-body dynamics for the T-block pushed by the stick.

    Forces computed strictly from physics:
      1. Unilateral normal contact + Coulomb tangential friction (MU_PUSHER)
         between the cylindrical stick (driven solely by `tips`) and the two
         boxes forming the T-block (allowing simultaneous dual-wall contact
         in the concave inner corners).
      2. Distributed table Coulomb friction (MU_TABLE) across 3 bottom support
         contact pads supporting gravitational weight BLOCK_MASS * GRAVITY.
    Solved per substep via coupled Projected Gauss-Seidel (sequential impulses).
    """
    hx1 = 0.5 * W_BAR
    hy1 = 0.5 * T_BAR
    hx2 = 0.5 * T_STEM
    y2_min = hy1
    y2_max = hy1 + L_STEM
    r_s = STICK_RADIUS
    r_s2 = r_s * r_s

    sup_pts = [(-PAD_X, 0.0), (PAD_X, 0.0), (0.0, PAD_YS)]
    sup_w = [0.5 * (1.0 - W_STEM), 0.5 * (1.0 - W_STEM), W_STEM]
    n_sup = 3

    xc_com = sum(sup_w[k] * sup_pts[k][0] for k in range(n_sup))
    yc_com = sum(sup_w[k] * sup_pts[k][1] for k in range(n_sup))
    rx_s = [sup_pts[k][0] - xc_com for k in range(n_sup)]
    ry_s = [sup_pts[k][1] - yc_com for k in range(n_sup)]

    mass = BLOCK_MASS
    I_body = mass * sum(sup_w[k] * (rx_s[k] * rx_s[k] + ry_s[k] * ry_s[k]) for k in range(n_sup))
    inv_m = 1.0 / mass
    inv_I = 1.0 / max(I_body, 1e-9)
    f_max_sup = [MU_TABLE * mass * GRAVITY * sup_w[k] for k in range(n_sup)]
    mw_sup = [0.8 * mass * sup_w[k] for k in range(n_sup)]
    mu_p = MU_PUSHER

    tx0, ty0, th0 = float(p0[0]), float(p0[1]), float(p0[2])
    c0, s0 = math.cos(th0), math.sin(th0)
    X = tx0 + c0 * xc_com - s0 * yc_com
    Y = ty0 + s0 * xc_com + c0 * yc_com
    th = th0
    vx = 0.0
    vy = 0.0
    om = 0.0

    N = len(t_arr)
    poses = np.zeros((N, 3), dtype=np.float64)
    poses[0] = (tx0, ty0, th0)

    cos = math.cos
    sin = math.sin
    hypot = math.hypot

    for i in range(N - 1):
        dt_frame = float(t_arr[i + 1] - t_arr[i])
        if dt_frame <= 1e-9:
            poses[i + 1] = poses[i]
            continue
        n_sub = max(4, int(round(dt_frame / max_sub_dt)))
        dt = dt_frame / n_sub
        inv_dt = 1.0 / dt

        p0x = float(tips[i, 0])
        p0y = float(tips[i, 1])
        p1x = float(tips[i + 1, 0])
        p1y = float(tips[i + 1, 1])
        dpx_step = (p1x - p0x) / n_sub
        dpy_step = (p1y - p0y) / n_sub
        vpw_x = (p1x - p0x) / dt_frame
        vpw_y = (p1y - p0y) / dt_frame
        j_max_sup = [fm * dt for fm in f_max_sup]

        px_w = p0x
        py_w = p0y
        for _ in range(n_sub):
            px_w += dpx_step
            py_w += dpy_step

            c = cos(th)
            sn = sin(th)
            tx = X - (c * xc_com - sn * yc_com)
            ty = Y - (sn * xc_com + c * yc_com)
            dxp = px_w - tx
            dyp = py_w - ty
            lx = c * dxp + sn * dyp
            ly = -sn * dxp + c * dyp

            # Broad-phase AABB rejection + narrow-phase circle-vs-2-box contact detection
            if lx < -hx1 - r_s or lx > hx1 + r_s or ly < -hy1 - r_s or ly > y2_max + r_s:
                if abs(vx) < 1e-8 and abs(vy) < 1e-8 and abs(om) < 1e-8:
                    continue
                contacts = []
            else:
                contacts = []
                # Box 1 (crossbar)
                cx1 = -hx1 if lx < -hx1 else (hx1 if lx > hx1 else lx)
                cy1 = -hy1 if ly < -hy1 else (hy1 if ly > hy1 else ly)
                dx1 = lx - cx1
                dy1 = ly - cy1
                d1_sq = dx1 * dx1 + dy1 * dy1
                if d1_sq < r_s2:
                    if d1_sq > 1e-18:
                        d1 = d1_sq ** 0.5
                        nx1 = dx1 / d1
                        ny1 = dy1 / d1
                        pen1 = r_s - d1
                    else:
                        px_d = hx1 - abs(lx)
                        py_d = hy1 - abs(ly)
                        if px_d < py_d:
                            nx1 = 1.0 if lx >= 0.0 else -1.0
                            ny1 = 0.0
                            pen1 = r_s + px_d
                            cx1 = hx1 * nx1
                        else:
                            nx1 = 0.0
                            ny1 = 1.0 if ly >= 0.0 else -1.0
                            pen1 = r_s + py_d
                            cy1 = hy1 * ny1
                    if not (cy1 >= hy1 - 1e-7 and abs(cx1) < hx2 - 1e-7 and ny1 > 0.5):
                        contacts.append((cx1, cy1, nx1, ny1, pen1))

                # Box 2 (stem)
                cx2 = -hx2 if lx < -hx2 else (hx2 if lx > hx2 else lx)
                cy2 = y2_min if ly < y2_min else (y2_max if ly > y2_max else ly)
                dx2 = lx - cx2
                dy2 = ly - cy2
                d2_sq = dx2 * dx2 + dy2 * dy2
                if d2_sq < r_s2:
                    if d2_sq > 1e-18:
                        d2 = d2_sq ** 0.5
                        nx2 = dx2 / d2
                        ny2 = dy2 / d2
                        pen2 = r_s - d2
                    else:
                        px_d = hx2 - abs(lx)
                        py_d = min(ly - y2_min, y2_max - ly)
                        if px_d < py_d:
                            nx2 = 1.0 if lx >= 0.0 else -1.0
                            ny2 = 0.0
                            pen2 = r_s + px_d
                            cx2 = hx2 * nx2
                        else:
                            if y2_max - ly < ly - y2_min:
                                nx2, ny2, pen2, cy2 = 0.0, 1.0, r_s + (y2_max - ly), y2_max
                            else:
                                nx2, ny2, pen2, cy2 = 0.0, -1.0, r_s + (ly - y2_min), y2_min
                    if not (cy2 <= y2_min + 1e-7 and abs(cx2) < hx2 - 1e-7 and ny2 < -0.5):
                        contacts.append((cx2, cy2, nx2, ny2, pen2))

            nc = len(contacts)
            if nc == 0 and abs(vx) < 1e-8 and abs(vy) < 1e-8 and abs(om) < 1e-8:
                continue

            # Solve coupled contact + distributed table Coulomb friction in body frame
            vb_x = c * vx + sn * vy
            vb_y = -sn * vx + c * vy
            vpb_x = c * vpw_x + sn * vpw_y
            vpb_y = -sn * vpw_x + c * vpw_y

            c_data = []
            for cx_l, cy_l, nx, ny, pen in contacts:
                rcx = cx_l - xc_com
                rcy = cy_l - yc_com
                dnx = -nx
                dny = -ny
                dtx = -dny
                dty = dnx
                rn_c = rcx * dny - rcy * dnx
                rt_c = rcx * dty - rcy * dtx
                inv_kn = 1.0 / (inv_m + rn_c * rn_c * inv_I)
                inv_kt = 1.0 / (inv_m + rt_c * rt_c * inv_I)
                c_data.append((rcx, rcy, dnx, dny, dtx, dty, rn_c, rt_c, inv_kn, inv_kt, pen * inv_dt))

            jn_acc = [0.0] * nc
            jt_acc = [0.0] * nc
            jx_sup = [0.0, 0.0, 0.0]
            jy_sup = [0.0, 0.0, 0.0]

            for _ in range(n_pgs):
                # Pusher contact normal + Coulomb tangential impulses
                for ci in range(nc):
                    rcx, rcy, dnx, dny, dtx, dty, rn_c, rt_c, inv_kn, inv_kt, pen_v = c_data[ci]
                    vn = (vb_x - om * rcy) * dnx + (vb_y + om * rcx) * dny
                    old_jn = jn_acc[ci]
                    new_jn = old_jn + (pen_v - vn) * inv_kn
                    if new_jn < 0.0:
                        new_jn = 0.0
                    dj = new_jn - old_jn
                    if dj != 0.0:
                        jn_acc[ci] = new_jn
                        vb_x += dj * dnx * inv_m
                        vb_y += dj * dny * inv_m
                        om += dj * rn_c * inv_I
                    if mu_p > 0.0 and new_jn > 0.0:
                        vt = (vb_x - om * rcy - vpb_x) * dtx + (vb_y + om * rcx - vpb_y) * dty
                        old_jt = jt_acc[ci]
                        lim_t = mu_p * new_jn
                        new_jt = old_jt - vt * inv_kt
                        if new_jt > lim_t:
                            new_jt = lim_t
                        elif new_jt < -lim_t:
                            new_jt = -lim_t
                        djt = new_jt - old_jt
                        if djt != 0.0:
                            jt_acc[ci] = new_jt
                            vb_x += djt * dtx * inv_m
                            vb_y += djt * dty * inv_m
                            om += djt * rt_c * inv_I

                # Distributed table Coulomb friction across support pads
                sdx = 0.0
                sdy = 0.0
                stau = 0.0
                for k in range(n_sup):
                    rkx = rx_s[k]
                    rky = ry_s[k]
                    mw = mw_sup[k]
                    njx = jx_sup[k] - mw * (vb_x - om * rky)
                    njy = jy_sup[k] - mw * (vb_y + om * rkx)
                    jmag = hypot(njx, njy)
                    jm = j_max_sup[k]
                    if jmag > jm:
                        sc = jm / jmag
                        njx *= sc
                        njy *= sc
                    adx = njx - jx_sup[k]
                    ady = njy - jy_sup[k]
                    jx_sup[k] = njx
                    jy_sup[k] = njy
                    sdx += adx
                    sdy += ady
                    stau += rkx * ady - rky * adx
                vb_x += sdx * inv_m
                vb_y += sdy * inv_m
                om += stau * inv_I

            vx = c * vb_x - sn * vb_y
            vy = sn * vb_x + c * vb_y
            X += vx * dt
            Y += vy * dt
            th += om * dt

        c = cos(th)
        sn = sin(th)
        poses[i + 1, 0] = X - (c * xc_com - sn * yc_com)
        poses[i + 1, 1] = Y - (sn * xc_com + c * yc_com)
        poses[i + 1, 2] = th

    return poses


# ---------------------------------------------------------------------------
# 3D MuJoCo scene builder & renderer (camera.mp4 and novel.mp4)
# ---------------------------------------------------------------------------
def _rot_to_quat(R):
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        return np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    if R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        return np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
    return np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])


def _look_at_xyaxes(eye, target, up=(0.0, 0.0, 1.0)):
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    z_ax = eye - target
    z_ax /= np.linalg.norm(z_ax)
    x_ax = np.cross(up, z_ax)
    x_ax /= np.linalg.norm(x_ax)
    y_ax = np.cross(z_ax, x_ax)
    return x_ax, y_ax


def _build_render_xml():
    # Convert OpenCV camera extrinsics to MuJoCo/OpenGL camera axes
    s_gl = np.diag([1.0, -1.0, -1.0])
    r_w_gl = (s_gl @ CAM_R).T
    x_ax = r_w_gl[:, 0]
    y_ax = r_w_gl[:, 1]
    fovy = 2.0 * math.degrees(math.atan((IMG_H * 0.5) / CAM_FY))

    # Novel viewpoint: unobstructed 3/4 view from front-left-above
    nov_eye = np.array([0.88, -0.74, 0.64])
    nov_x, nov_y = _look_at_xyaxes(nov_eye, [0.50, -0.02, 0.06])

    # Target T outline drawn on table
    tx_t, ty_t, th_t = TARGET_T_POSE
    ct, st = math.cos(th_t), math.sin(th_t)
    hw1, hh1, hw2, pad = 0.5 * W_BAR, 0.5 * T_BAR, 0.5 * T_STEM, 0.0025
    verts_loc = [
        (-hw1 - pad, -hh1 - pad), (hw1 + pad, -hh1 - pad),
        (hw1 + pad, hh1 + pad), (hw2 + pad, hh1 + pad),
        (hw2 + pad, hh1 + L_STEM + pad), (-hw2 - pad, hh1 + L_STEM + pad),
        (-hw2 - pad, hh1 + pad), (-hw1 - pad, hh1 + pad),
    ]
    verts_w = [(tx_t + ct * x - st * y, ty_t + st * x + ct * y) for x, y in verts_loc]
    markings = []
    for k in range(len(verts_w)):
        p0, p1 = verts_w[k], verts_w[(k + 1) % len(verts_w)]
        mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
        ln = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        markings.append(
            f'<geom name="tline_{k}" type="box" pos="{mx:.5f} {my:.5f} 0.0003" '
            f'quat="{math.cos(ang / 2):.5f} 0 0 {math.sin(ang / 2):.5f}" '
            f'size="{ln / 2 + 0.001:.5f} 0.0012 0.0003" rgba="0.30 0.42 0.56 0.78" contype="0" conaffinity="0"/>'
        )
    hx, hy, hr = HOME_CIRCLE_XY[0], HOME_CIRCLE_XY[1], 0.014
    for k in range(16):
        a0 = 2.0 * math.pi * k / 16.0
        a1 = 2.0 * math.pi * (k + 1) / 16.0
        p0 = (hx + hr * math.cos(a0), hy + hr * math.sin(a0))
        p1 = (hx + hr * math.cos(a1), hy + hr * math.sin(a1))
        mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
        ln = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        markings.append(
            f'<geom name="hc_{k}" type="box" pos="{mx:.5f} {my:.5f} 0.0003" '
            f'quat="{math.cos(ang / 2):.5f} 0 0 {math.sin(ang / 2):.5f}" '
            f'size="{ln / 2 + 0.0005:.5f} 0.0010 0.0003" rgba="0.32 0.40 0.50 0.72" contype="0" conaffinity="0"/>'
        )
    seg_xml = "\n        ".join(markings)

    tx_c = 0.5 * (TABLE_X_MIN + TABLE_X_MAX)
    ty_c = 0.5 * (TABLE_Y_MIN + TABLE_Y_MAX)
    tx_h = 0.5 * (TABLE_X_MAX - TABLE_X_MIN)
    ty_h = 0.5 * (TABLE_Y_MAX - TABLE_Y_MIN)

    return f"""
    <mujoco>
      <visual>
        <global offwidth="{IMG_W}" offheight="{IMG_H}"/>
        <quality shadowsize="2048"/>
        <headlight ambient="0.38 0.38 0.38" diffuse="0.22 0.22 0.22" specular="0.06 0.06 0.06"/>
        <map znear="0.05" zfar="12"/>
      </visual>
      <asset>
        <material name="table_mat" rgba="0.73 0.73 0.74 1" specular="0.05" shininess="0.15"/>
        <material name="red_T_mat" rgba="0.68 0.12 0.10 1" specular="0.10" shininess="0.22"/>
        <material name="ur_dark" rgba="0.30 0.31 0.32 1" specular="0.28" shininess="0.45"/>
        <material name="ur_silver" rgba="0.62 0.64 0.66 1" specular="0.45" shininess="0.65"/>
        <material name="ur_blue" rgba="0.40 0.62 0.72 1" specular="0.20" shininess="0.35"/>
        <material name="stick_mat" rgba="0.15 0.16 0.18 1" specular="0.12" shininess="0.22"/>
        <material name="collar_mat" rgba="0.06 0.06 0.07 1" specular="0.15" shininess="0.25"/>
        <material name="wall_mat" rgba="0.36 0.35 0.32 1" specular="0.02" shininess="0.05"/>
        <material name="floor_mat" rgba="0.20 0.19 0.17 1" specular="0.03" shininess="0.08"/>
      </asset>
      <worldbody>
        <light name="ceil_main" pos="0.55 -0.05 2.0" dir="-0.05 0.02 -1" diffuse="0.30 0.30 0.29" specular="0.10 0.10 0.10" castshadow="true"/>
        <light name="ceil_left" pos="0.60 -0.80 1.8" dir="-0.05 0.35 -0.9" diffuse="0.22 0.22 0.22" specular="0.04 0.04 0.04" castshadow="false"/>
        <light name="ceil_right" pos="0.60 0.80 1.8" dir="-0.05 -0.35 -0.9" diffuse="0.20 0.20 0.21" specular="0.04 0.04 0.04" castshadow="false"/>

        <camera name="recorded" pos="{CAM_POS[0]:.6f} {CAM_POS[1]:.6f} {CAM_POS[2]:.6f}"
                xyaxes="{x_ax[0]:.6f} {x_ax[1]:.6f} {x_ax[2]:.6f} {y_ax[0]:.6f} {y_ax[1]:.6f} {y_ax[2]:.6f}" fovy="{fovy:.4f}"/>
        <camera name="novel" pos="{nov_eye[0]:.4f} {nov_eye[1]:.4f} {nov_eye[2]:.4f}"
                xyaxes="{nov_x[0]:.5f} {nov_x[1]:.5f} {nov_x[2]:.5f} {nov_y[0]:.5f} {nov_y[1]:.5f} {nov_y[2]:.5f}" fovy="45"/>

        <!-- Room enclosure (floor + back & side walls for clean novel view) -->
        <geom name="floor" type="plane" pos="0 0 -0.72" size="5 5 0.1" material="floor_mat" contype="0" conaffinity="0"/>
        <geom name="back_wall" type="box" pos="-0.55 0 0.8" size="0.02 4.0 2.0" material="wall_mat" contype="0" conaffinity="0"/>
        <geom name="right_wall" type="box" pos="1.0 1.8 0.8" size="3.0 0.02 2.0" material="wall_mat" contype="0" conaffinity="0"/>
        <geom name="baseboard" type="box" pos="-0.52 0 -0.25" size="0.015 4.0 0.08" rgba="0.14 0.13 0.12 1" contype="0" conaffinity="0"/>

        <!-- White Table + Frame + Legs -->
        <geom name="table_top" type="box" pos="{tx_c:.5f} {ty_c:.5f} -0.015" size="{tx_h:.5f} {ty_h:.5f} 0.015" material="table_mat" contype="0" conaffinity="0"/>
        <geom name="table_frame" type="box" pos="{tx_c:.5f} {ty_c:.5f} -0.045" size="{tx_h - 0.02:.5f} {ty_h - 0.02:.5f} 0.015" rgba="0.15 0.15 0.16 1" contype="0" conaffinity="0"/>
        <geom name="leg_1" type="box" pos="{TABLE_X_MIN + 0.04:.4f} {TABLE_Y_MIN + 0.05:.4f} -0.37" size="0.02 0.02 0.35" rgba="0.10 0.10 0.11 1" contype="0" conaffinity="0"/>
        <geom name="leg_2" type="box" pos="{TABLE_X_MIN + 0.04:.4f} {TABLE_Y_MAX - 0.05:.4f} -0.37" size="0.02 0.02 0.35" rgba="0.10 0.10 0.11 1" contype="0" conaffinity="0"/>
        <geom name="leg_3" type="box" pos="{TABLE_X_MAX - 0.04:.4f} {TABLE_Y_MIN + 0.05:.4f} -0.37" size="0.02 0.02 0.35" rgba="0.10 0.10 0.11 1" contype="0" conaffinity="0"/>
        <geom name="leg_4" type="box" pos="{TABLE_X_MAX - 0.04:.4f} {TABLE_Y_MAX - 0.05:.4f} -0.37" size="0.02 0.02 0.35" rgba="0.10 0.10 0.11 1" contype="0" conaffinity="0"/>
        {seg_xml}

        <!-- UR5 Base Pedestal -->
        <geom name="pedestal" type="cylinder" pos="0 0 -0.36" size="0.068 0.36" material="ur_dark" contype="0" conaffinity="0"/>
        <geom name="base_flange" type="cylinder" pos="0 0 0.012" size="0.085 0.012" material="ur_silver" contype="0" conaffinity="0"/>
        <geom name="base_turret" type="cylinder" pos="0 0 0.055" size="0.064 0.045" material="ur_dark" contype="0" conaffinity="0"/>

        <!-- Red 3D T-Block -->
        <body name="T_vis" mocap="true" pos="0.5 0 0">
          <geom name="T_bar" type="box" pos="0 0 {H_T / 2:.6f}" size="{W_BAR / 2:.6f} {T_BAR / 2:.6f} {H_T / 2:.6f}" material="red_T_mat" contype="0" conaffinity="0"/>
          <geom name="T_stem" type="box" pos="0 {T_BAR / 2 + L_STEM / 2:.6f} {H_T / 2:.6f}" size="{T_STEM / 2:.6f} {L_STEM / 2:.6f} {H_T / 2:.6f}" material="red_T_mat" contype="0" conaffinity="0"/>
        </body>

        <!-- UR5 Upper Arm -->
        <body name="ur_upper" mocap="true" pos="0 0 0.2">
          <geom name="sh_joint" type="cylinder" pos="0 0 0" quat="0.7071 0.7071 0 0" size="0.058 0.062" material="ur_dark" contype="0" conaffinity="0"/>
          <geom name="sh_cap" type="cylinder" pos="0 -0.064 0" quat="0.7071 0.7071 0 0" size="0.056 0.010" material="ur_blue" contype="0" conaffinity="0"/>
          <geom name="upper_tube" type="capsule" fromto="0 0 0 0 0 0.425" size="0.042" material="ur_silver" contype="0" conaffinity="0"/>
          <geom name="upper_band" type="cylinder" pos="0 0 0.22" size="0.044 0.022" material="collar_mat" contype="0" conaffinity="0"/>
        </body>

        <!-- UR5 Forearm -->
        <body name="ur_forearm" mocap="true" pos="0 0 0.4">
          <geom name="el_joint" type="cylinder" pos="0 0 0" quat="0.7071 0.7071 0 0" size="0.050 0.058" material="ur_dark" contype="0" conaffinity="0"/>
          <geom name="el_cap" type="cylinder" pos="0 0.060 0" quat="0.7071 0.7071 0 0" size="0.048 0.010" material="ur_blue" contype="0" conaffinity="0"/>
          <geom name="fore_tube" type="capsule" fromto="0 0 0 0 0 0.392" size="0.036" material="ur_dark" contype="0" conaffinity="0"/>
        </body>

        <!-- UR5 Wrist + Black Collar + Vertical Pusher Stick -->
        <body name="ur_wrist_and_stick" mocap="true" pos="0.5 0 0.2">
          <geom name="stick_cyl" type="capsule" fromto="0 0 {STICK_RADIUS:.5f} 0 0 0.130" size="{STICK_RADIUS:.5f}" material="stick_mat" contype="0" conaffinity="0"/>
          <geom name="collar" type="cylinder" pos="0 0 0.148" size="0.040 0.020" material="collar_mat" contype="0" conaffinity="0"/>
          <geom name="w3_housing" type="cylinder" pos="0 0 0.190" size="0.038 0.025" material="ur_silver" contype="0" conaffinity="0"/>
          <geom name="w2_housing" type="cylinder" pos="0 0 0.240" size="0.043 0.032" material="ur_dark" contype="0" conaffinity="0"/>
          <geom name="w2_cap" type="cylinder" pos="0 0 0.274" size="0.042 0.011" material="ur_blue" contype="0" conaffinity="0"/>
          <geom name="w1_bridge" type="capsule" fromto="0 0 0.255 0 0.095 0.255" size="0.038" material="ur_dark" contype="0" conaffinity="0"/>
          <geom name="w1_cap" type="cylinder" pos="0 0.105 0.255" quat="0.7071 0.7071 0 0" size="0.042 0.011" material="ur_blue" contype="0" conaffinity="0"/>
        </body>
      </worldbody>
    </mujoco>
    """


def _set_visual_poses(data, tip_xy, T_pose):
    """Set T-block and analytical elbow-up UR5 visual arm pose for rendering."""
    data.mocap_pos[0] = [T_pose[0], T_pose[1], 0.0]
    data.mocap_quat[0] = [math.cos(0.5 * T_pose[2]), 0.0, 0.0, math.sin(0.5 * T_pose[2])]

    tx, ty = float(tip_xy[0]), float(tip_xy[1])
    z_bot = 0.002
    r_xy = max(math.hypot(tx, ty), 0.05)
    d4 = min(0.095, 0.85 * r_xy)
    q1 = math.atan2(ty, tx) + math.asin(d4 / r_xy)
    u = np.array([math.cos(q1), math.sin(q1), 0.0], dtype=np.float64)
    v = np.array([-math.sin(q1), math.cos(q1), 0.0], dtype=np.float64)

    data.mocap_pos[3] = [tx, ty, z_bot]
    data.mocap_quat[3] = [math.cos(0.5 * q1), 0.0, 0.0, math.sin(0.5 * q1)]

    p_w1 = np.array([tx, ty, z_bot + 0.255], dtype=np.float64) + 0.095 * v
    p_sh = np.array([0.0, 0.0, 0.090], dtype=np.float64)
    vec = p_w1 - p_sh
    dr = float(np.dot(vec, u))
    dz = float(vec[2])
    a2, a3 = 0.425, 0.392
    dist = max(0.05, min(math.hypot(dr, dz), a2 + a3 - 0.004))
    cos_b = max(-1.0, min(1.0, (a2 * a2 + dist * dist - a3 * a3) / (2.0 * a2 * dist)))
    th_sh = math.atan2(dz, dr) + math.acos(cos_b)
    p_el = p_sh + (a2 * math.cos(th_sh)) * u + np.array([0.0, 0.0, a2 * math.sin(th_sh)], dtype=np.float64)

    z1 = p_el - p_sh
    z1 /= max(float(np.linalg.norm(z1)), 1e-9)
    x1 = np.cross(v, z1)
    x1 /= max(float(np.linalg.norm(x1)), 1e-9)
    data.mocap_pos[1] = p_sh
    data.mocap_quat[1] = _rot_to_quat(np.column_stack([x1, v, z1]))

    z2 = p_w1 - p_el
    z2 /= max(float(np.linalg.norm(z2)), 1e-9)
    x2 = np.cross(v, z2)
    x2 /= max(float(np.linalg.norm(x2)), 1e-9)
    data.mocap_pos[2] = p_el
    data.mocap_quat[2] = _rot_to_quat(np.column_stack([x2, v, z2]))


def render_videos(out_dir, tips, poses):
    model = mujoco.MjModel.from_xml_string(_build_render_xml())
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, IMG_H, IMG_W)
    cam_path = os.path.join(out_dir, "camera.mp4")
    nov_path = os.path.join(out_dir, "novel.mp4")
    w_cam = imageio.get_writer(
        cam_path, fps=10, codec="libx264", quality=8, macro_block_size=1,
        pixelformat="yuv420p",
    )
    w_nov = imageio.get_writer(
        nov_path, fps=10, codec="libx264", quality=8, macro_block_size=1,
        pixelformat="yuv420p",
    )
    try:
        for i in range(len(poses)):
            _set_visual_poses(data, tips[i], poses[i])
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera="recorded")
            w_cam.append_data(renderer.render())
            renderer.update_scene(data, camera="novel")
            w_nov.append_data(renderer.render())
    finally:
        w_cam.close()
        w_nov.close()
        renderer.close()


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Push-T rigid-body simulator and renderer.")
    parser.add_argument("in_dir", help="Input directory containing first.png, mask_T.png, robot.npz")
    parser.add_argument("out_dir", help="Output directory for masks.npz (and camera.mp4/novel.mp4)")
    parser.add_argument("--render", action="store_true", help="Also render camera.mp4 and novel.mp4")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    mask_path = os.path.join(args.in_dir, "mask_T.png")
    robot_path = os.path.join(args.in_dir, "robot.npz")
    mask0_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask0_img is None:
        raise FileNotFoundError(f"Could not read {mask_path}")
    mask0 = mask0_img > 127

    rob = np.load(robot_path)
    t_arr = np.asarray(rob["t"], dtype=np.float64)
    tips = np.asarray(rob["tip"], dtype=np.float64)

    # 1. Fit initial 2D pose (x0, y0, theta0) to first-frame silhouette
    p0 = fit_initial_pose(mask0)

    # 2. Single deterministic physics rollout driven solely by robot stick contact & friction
    poses = simulate_pushing(t_arr, tips, p0)

    # 3. Project 3D T-block silhouettes for every frame
    masks = np.zeros((len(t_arr), IMG_H, IMG_W), dtype=bool)
    for i in range(len(t_arr)):
        masks[i] = render_T_mask(float(poses[i, 0]), float(poses[i, 1]), float(poses[i, 2]))

    np.savez_compressed(os.path.join(args.out_dir, "masks.npz"), T=masks)

    # 4. Optional 3D MuJoCo rendering from recorded and novel viewpoints
    if args.render:
        render_videos(args.out_dir, tips, poses)


if __name__ == "__main__":
    main()
