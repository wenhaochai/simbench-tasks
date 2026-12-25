#!/usr/bin/env python3
"""Physics simulator for an SO-101 robot stretching a flat white elastic band
around three mushroom-shaped green pillars.

Usage:
    python sim.py IN OUT [--render]

All band motion comes strictly from XPBD (Extended Position-Based Dynamics)
with local elastic stretch and multi-hop bending constraints, gravity, and
analytic contact + Coulomb friction against the table, tilted back wall, three
mushroom-shaped pillars, and the SO-101 robot's articulated gripper jaws and
wrist body. No gluing, attachment, or trajectory correction is used.
"""
import argparse
import os
import time
import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Calibrated scene geometry (SO-101 base frame, meters, z-up)
# ---------------------------------------------------------------------------
IMG_W, IMG_H = 640, 480
CAM_FL = 573.09
CAM_CX, CAM_CY = 320.0, 240.0
CAM_K1 = -0.2492
CAM_R = np.array([
    [-0.06632,  0.99628, -0.05496],
    [ 0.98536,  0.05673, -0.16075],
    [-0.15704, -0.06482, -0.98546],
], dtype=np.float64)
_U, _, _Vt = np.linalg.svd(CAM_R)
CAM_R = _U @ _Vt
if np.linalg.det(CAM_R) < 0:
    CAM_R = -CAM_R
CAM_CPOS = np.array([0.2844, 0.0220, 0.3514], dtype=np.float64)
CAM_T = -CAM_R @ CAM_CPOS
CAM_K = np.array([[CAM_FL, 0.0, CAM_CX], [0.0, CAM_FL, CAM_CY], [0.0, 0.0, 1.0]], dtype=np.float64)
CAM_D = np.array([CAM_K1, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

# Horizontal 2x2 black baseplate height for frame-0 backprojection and physics floor
Z_TABLE = -0.064
Z_FLOOR = -0.068  # clears bottom of back-left pillar shaft (-0.0569)

# Perforated black wall plane: x = WALL_X0 + WALL_DY*y + WALL_DZ*z (normal ~ -x)
WALL_X0 = 0.3595
WALL_DY = -0.02812
WALL_DZ = 0.02954
WALL_N = np.array([-1.0, WALL_DY, WALL_DZ], dtype=np.float64)
WALL_N /= np.linalg.norm(WALL_N)

# Three identical green mushroom pillars protruding along -x from the wall
PILLAR_SHAFT_LEN = 0.05664
PILLAR_CAP_H = 0.01509
PILLAR_SHAFT_R = 0.01232
PILLAR_CAP_R = 0.02163
PILLAR_YZ = np.array([
    [-0.08601, -0.04460],  # back-left (BL)
    [-0.02563,  0.04345],  # front-left (FL)
    [ 0.08336, -0.00688],  # right (R)
], dtype=np.float64)
PILLAR_XBASE = np.array([
    WALL_X0 + WALL_DY * y + WALL_DZ * z for y, z in PILLAR_YZ
], dtype=np.float64)
PILLAR_XCB = PILLAR_XBASE - PILLAR_SHAFT_LEN
PILLAR_XCT = PILLAR_XCB - PILLAR_CAP_H

# Default elastic band physical parameters
BAND_N = 40
BAND_WIDTH = 0.016        # flat woven elastic ribbon width (m)
BAND_THICKNESS = 0.0028   # 2 * contact radius (m)
BAND_REST_CIRC = 0.400    # unstretched loop circumference (m)

# ---------------------------------------------------------------------------
# SO-101 forward kinematics (0.146 mm max residual vs robot.npz['hand'])
# ---------------------------------------------------------------------------
def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

def _ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)

def _rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)

def so101_frames(j_deg):
    a0, a1, a2, a3, a4 = np.radians([-j_deg[0], j_deg[1], j_deg[2], j_deg[3], -j_deg[4]])
    T = np.eye(4, dtype=np.float64)
    F = {}
    F['base'] = T.copy()
    T[:3, 3] += T[:3, :3] @ np.array([0.0388762, 0.0, 0.0])
    T[:3, :3] = T[:3, :3] @ _rz(a0)
    F['pan'] = T.copy()
    T[:3, 3] += T[:3, :3] @ np.array([0.03033, 0.0, 0.1166112])
    T[:3, :3] = T[:3, :3] @ _ry(a1)
    F['lift'] = T.copy()
    T[:3, 3] += T[:3, :3] @ np.array([0.0279932, 0.0, 0.1125475])
    T[:3, :3] = T[:3, :3] @ _ry(a2)
    F['elbow'] = T.copy()
    T[:3, 3] += T[:3, :3] @ np.array([0.1349351, 0.0, 0.0052161])
    T[:3, :3] = T[:3, :3] @ _ry(a3)
    F['wflex'] = T.copy()
    T[:3, 3] += T[:3, :3] @ np.array([0.0611, 0.0, 0.0])
    T[:3, :3] = T[:3, :3] @ _rx(a4)
    F['wroll'] = T.copy()
    return F

def jaw_transforms(Tw, g_deg):
    """Return world 4x4 frames for fixed (+y) and moving (-y) jaws.
    In each jaw's local frame, the inner clamping face lies on y=0.
    """
    alpha_f = np.arctan2(0.011 - 0.0005, 0.098 - 0.022)
    Tf_loc = np.eye(4, dtype=np.float64)
    Tf_loc[:3, 3] = np.array([0.022, 0.011, 0.012])
    Tf_loc[:3, :3] = _rz(-alpha_f)
    Tf = Tw @ Tf_loc

    g_rad = np.radians(max(0.0, g_deg))
    piv = np.array([0.022, -0.020, 0.012])
    Rp = _rz(-g_rad)
    Tm0_p = np.array([0.022, -0.011, 0.012])
    Tm_loc = np.eye(4, dtype=np.float64)
    Tm_loc[:3, 3] = piv + Rp @ (Tm0_p - piv)
    Tm_loc[:3, :3] = Rp @ _rz(alpha_f)
    Tm = Tw @ Tm_loc
    return Tf, Tm

# ---------------------------------------------------------------------------
# Camera projection / backprojection
# ---------------------------------------------------------------------------
def project_pts(pts):
    P = pts @ CAM_R.T + CAM_T
    z = np.maximum(P[:, 2], 1e-4)
    xn = P[:, 0] / z
    yn = P[:, 1] / z
    d = 1.0 + CAM_K1 * (xn * xn + yn * yn)
    return np.stack([CAM_FL * xn * d + CAM_CX, CAM_FL * yn * d + CAM_CY], axis=1), P[:, 2]

def backproject_z(uv, z0):
    und = cv2.undistortPoints(uv.reshape(-1, 1, 2).astype(np.float64), CAM_K, CAM_D).reshape(-1, 2)
    dirs = np.hstack([und, np.ones((len(und), 1))]) @ CAM_R
    t = (z0 - CAM_CPOS[2]) / dirs[:, 2]
    return CAM_CPOS[None, :] + t[:, None] * dirs

def _make_camera_basis(cpos, target, up_hint=np.array([0.0, 0.0, 1.0])):
    fwd = target - cpos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up_hint)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], axis=0)
    return R, -R @ cpos

# ---------------------------------------------------------------------------
# Initial loop extraction from frame-0 band mask (closed or occluded C-shape)
# ---------------------------------------------------------------------------
def _prune_and_trace_loop(mask_u8, n_pts=BAND_N):
    cnts, hier = cv2.findContours(mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None or len(cnts) == 0:
        raise ValueError("Empty band mask")
    areas = np.array([cv2.contourArea(c) for c in cnts])
    outer_idx = int(np.argmax(areas))
    outer = cnts[outer_idx][:, 0, :].astype(np.float64)
    hole_candidates = [i for i in range(len(cnts)) if hier[0, i, 3] == outer_idx and areas[i] > 1500]

    if hole_candidates:
        hole_idx = max(hole_candidates, key=lambda i: areas[i])
        inner = cnts[hole_idx][:, 0, :].astype(np.float64)
        M = 240
        o_len = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(np.vstack([outer, outer[:1]]), axis=0), axis=1))])
        s_o = np.linspace(0.0, o_len[-1], M, endpoint=False)
        O = np.stack([
            np.interp(s_o, o_len, np.append(outer[:, 0], outer[0, 0])),
            np.interp(s_o, o_len, np.append(outer[:, 1], outer[0, 1])),
        ], axis=1)
        d2 = (O[:, None, 0] - inner[None, :, 0]) ** 2 + (O[:, None, 1] - inner[None, :, 1]) ** 2
        loop = 0.5 * (O + inner[np.argmin(d2, axis=1)])
    else:
        ys, xs = np.where(mask_u8 > 0)
        cxy = np.array([xs.mean(), ys.mean()])
        ang = np.arctan2(ys - cxy[1], xs - cxy[0])
        ang_s = np.sort(ang)
        gaps = np.diff(np.append(ang_s, ang_s[0] + 2.0 * np.pi))
        gi = int(np.argmax(gaps))
        a_start = ang_s[(gi + 1) % len(ang_s)]
        ang_u = (ang - a_start) % (2.0 * np.pi)
        max_a = float(np.percentile(ang_u, 99.8))
        nb = 90
        bins = np.linspace(0.0, max_a, nb + 1)
        arc = []
        for k in range(nb):
            sel = (ang_u >= bins[k]) & (ang_u < bins[k + 1])
            if sel.sum() >= 3:
                arc.append([np.median(xs[sel]), np.median(ys[sel])])
        arc = np.array(arc, dtype=np.float64)
        p0, p1 = arc[-1], arc[0]
        mid = 0.5 * (p0 + p1)
        out_dir = mid - cxy
        out_dir /= max(np.linalg.norm(out_dir), 1e-6)
        ctrl = mid + out_dir * (0.28 * np.linalg.norm(p1 - p0))
        ts = np.linspace(0.0, 1.0, 18)[1:-1]
        bridge = np.array([(1 - t) ** 2 * p0 + 2 * (1 - t) * t * ctrl + t ** 2 * p1 for t in ts])
        loop = np.vstack([arc, bridge])

    for _ in range(3):
        loop = 0.25 * np.roll(loop, 1, axis=0) + 0.5 * loop + 0.25 * np.roll(loop, -1, axis=0)
    cl = np.vstack([loop, loop[:1]])
    slen = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(cl, axis=0), axis=1))])
    s_new = np.linspace(0.0, slen[-1], n_pts, endpoint=False)
    return np.stack([np.interp(s_new, slen, cl[:, 0]), np.interp(s_new, slen, cl[:, 1])], axis=1)

def init_band_state(mask_u8, n_pts=BAND_N, width=BAND_WIDTH, z_table=Z_TABLE):
    uv = _prune_and_trace_loop(mask_u8, n_pts=n_pts)
    p_mid = backproject_z(uv, z_table + 0.5 * width)
    area = 0.5 * np.sum(p_mid[:, 0] * np.roll(p_mid[:, 1], -1) - np.roll(p_mid[:, 0], -1) * p_mid[:, 1])
    if area < 0:
        p_mid = p_mid[::-1].copy()
    return p_mid

# ---------------------------------------------------------------------------
# Pure-local Cosserat centerline XPBD elastic ribbon simulator
# ---------------------------------------------------------------------------
class CosseratLoopSim:
    """Closed elastic ribbon modeled as an N-vertex centerline loop with smooth
    width-axis directors b[i]. Uses:
      - Disjoint red-black Gauss-Seidel Hookean stretch constraints
      - Pure local multi-hop XPBD bending compliance (circular rest curvature)
      - Analytic solid-cap mushroom pillar, tilted wall, and table contact
      - Watertight bilateral jaw-pinch contact with wrist body backstop
      - Once-per-substep max-penetration Coulomb friction (table, wall, pillars)
      - Midpoint anti-tunneling pass and velocity limit
    """
    def __init__(self, p0, params=None):
        cfg = dict(
            rest_circ=BAND_REST_CIRC,
            width=BAND_WIDTH,
            thickness=BAND_THICKNESS,
            alpha_stretch=2.0e-5,
            alpha_bend_loc=8.0e-4,
            bend_hops=(2, 4, 6),
            z_floor=Z_FLOOR,
            cap_hw=0.006,
            wall_hw=0.008,
            mu_table=0.80,
            mu_wall=0.50,
            mu_pillar=0.65,
            mu_jaw=2.0,
            pinch_fn=0.08,
            jaw_L=0.086,
            jaw_t=0.006,
            jaw_hz=0.014,
            jaw_y_off=0.002,
            damping=0.985,
            substeps=28,
            iters=14,
            v_max=0.9,
        )
        if params:
            cfg.update(params)
        self.p = cfg
        N = len(p0)
        assert N % 2 == 0
        self.N = N
        self.x = p0.astype(np.float64).copy()
        self.v = np.zeros_like(self.x)
        self.prev_x = self.x.copy()
        self.b = np.tile(np.array([0.0, 0.0, 1.0]), (N, 1))

        even = np.arange(0, N, 2)
        odd = np.arange(1, N, 2)
        self.ei, self.ej = even, (even + 1) % N
        self.oi, self.oj = odd, (odd + 1) % N
        self.edge_i = np.arange(N)
        self.edge_j = (np.arange(N) + 1) % N
        self.l_seg = cfg['rest_circ'] / N

        R = cfg['rest_circ'] / (2.0 * np.pi)
        idx = np.arange(N)
        self.b_ops = [(idx, (idx + k) % N, 2.0 * R * np.sin(k * np.pi / N)) for k in cfg['bend_hops']]

    def _solve(self, dt):
        x = self.x
        ls = self.l_seg
        idt2 = 1.0 / (dt * dt)
        inv = 1.0 / (2.0 + self.p['alpha_stretch'] * idt2)
        for ci, cj in ((self.ei, self.ej), (self.oi, self.oj)):
            d = x[cj] - x[ci]
            dist = np.sqrt(d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2])
            s = (ls - dist) * inv / np.maximum(dist, 1e-8)
            c = d * s[:, None]
            x[ci] -= c
            x[cj] += c

        ba = self.p['alpha_bend_loc']
        if ba < 1.0 and self.b_ops:
            invb = 0.5 / (2.0 + ba * idt2)
            for ci, cj, lk in self.b_ops:
                d = x[cj] - x[ci]
                dist = np.sqrt(d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2])
                pen = lk - dist
                hit = pen > 0.0
                if np.any(hit):
                    s = (pen[hit] * invb) / np.maximum(dist[hit], 1e-8)
                    c = d[hit] * s[:, None]
                    np.add.at(x, ci[hit], -c)
                    np.add.at(x, cj[hit], c)

    def _env_proj(self, xa, r, cap_hw, wall_hw, at=None, ap=None, aw=None, prev_a=None):
        # 1) Table plane
        pen = (self.p['z_floor'] + r) - xa[:, 2]
        hit = pen > 0.0
        if np.any(hit):
            xa[hit, 2] += pen[hit]
            if at is not None:
                at[hit] = np.maximum(at[hit], pen[hit])

        # 2) Tilted back wall
        wx = WALL_X0 + WALL_DY * xa[:, 1] + WALL_DZ * xa[:, 2] - wall_hw
        pw = xa[:, 0] - wx
        hit_w = pw > 0.0
        if np.any(hit_w):
            xa[hit_w] += pw[hit_w, None] * WALL_N[None, :]
            if aw is not None:
                aw[hit_w] = np.maximum(aw[hit_w], pw[hit_w])

        # 3) Three mushroom-shaped pillars (axis along -x)
        rs = PILLAR_SHAFT_R + r
        rc = PILLAR_CAP_R + r
        x0, y0, z0 = xa[:, 0], xa[:, 1], xa[:, 2]
        for i in range(3):
            xb, xcb, xct = PILLAR_XBASE[i], PILLAR_XCB[i], PILLAR_XCT[i]
            py, pz = PILLAR_YZ[i, 0], PILLAR_YZ[i, 1]
            dy = y0 - py
            dz = z0 - pz
            rho2 = dy * dy + dz * dz

            hs = (x0 >= xcb) & (x0 <= xb + wall_hw) & (rho2 < rs * rs)
            if np.any(hs):
                rho = np.sqrt(rho2[hs])
                sr = np.maximum(rho, 1e-8)
                ps_ = rs - rho
                ny = dy[hs] / sr
                nz = dz[hs] / sr
                xa[hs, 1] += ps_ * ny
                xa[hs, 2] += ps_ * nz
                if ap is not None:
                    ap[hs, 0] = np.maximum(ap[hs, 0], ps_)
                    ap[hs, 1] = 0.0
                    ap[hs, 2] = ny
                    ap[hs, 3] = nz

            hc = (x0 >= xct - r) & (x0 <= xcb + cap_hw) & (rho2 < rc * rc)
            if np.any(hc):
                idx = np.where(hc)[0]
                rho = np.sqrt(rho2[idx])
                sr = np.maximum(rho, 1e-8)
                d_rad = rc - rho
                d_fr = xa[idx, 0] - (xct - r)
                d_bk = (xcb + cap_hw) - xa[idx, 0]
                ny = dy[idx] / sr
                nz = dz[idx] / sr
                if prev_a is not None:
                    p_dy = prev_a[idx, 1] - py
                    p_dz = prev_a[idx, 2] - pz
                    p_r2 = p_dy * p_dy + p_dz * p_dz
                    sb = (prev_a[idx, 0] >= xcb) & (p_r2 < rc * rc)
                    sf = (~sb) & (prev_a[idx, 0] <= xct) & (p_r2 < rc * rc)
                    sd = ~(sb | sf)
                else:
                    sb = (d_bk <= d_fr) & (d_bk <= d_rad)
                    sf = (~sb) & (d_fr <= d_rad)
                    sd = ~(sb | sf)
                pc = np.empty(len(idx))
                nc = np.zeros((len(idx), 3))
                if np.any(sb):
                    pc[sb] = d_bk[sb]
                    nc[sb, 0] = 1.0
                if np.any(sf):
                    pc[sf] = d_fr[sf]
                    nc[sf, 0] = -1.0
                if np.any(sd):
                    pc[sd] = d_rad[sd]
                    nc[sd, 1] = ny[sd]
                    nc[sd, 2] = nz[sd]
                xa[idx] += pc[:, None] * nc
                if ap is not None:
                    ap[idx, 0] = np.maximum(ap[idx, 0], pc)
                    ap[idx, 1:4] = nc

    def _jaw_proj(self, xa, pa, Tw, Tw_p, gs, gp, r, do_fric=True):
        yo = self.p['jaw_y_off']
        if yo != 0.0:
            Tw = Tw.copy()
            Tw[:3, 3] = Tw[:3, 3] + Tw[:3, 1] * yo
            Tw_p = Tw_p.copy()
            Tw_p[:3, 3] = Tw_p[:3, 3] + Tw_p[:3, 1] * yo
        near = np.where(np.sum((xa - Tw[:3, 3]) ** 2, axis=1) < 0.0196)[0]
        if not len(near):
            return 0
        Tf, Tm = jaw_transforms(Tw, gs)
        Rf, tf = Tf[:3, :3], Tf[:3, 3]
        Rm, tm = Tm[:3, :3], Tm[:3, 3]
        L, th, hz = self.p['jaw_L'], self.p['jaw_t'], self.p['jaw_hz']
        xs, ps = xa[near], pa[near]
        lf = (xs - tf) @ Rf
        lm = (xs - tm) @ Rm

        # Signed depth into each jaw (>0 inside solid, <0 in gap)
        df_in = lf[:, 1]
        dm_in = -lm[:, 1]
        gap = -(df_in + dm_in)
        in_xz_f = (lf[:, 0] > -r) & (lf[:, 0] < L + r) & (np.abs(lf[:, 2]) < hz + r)
        in_xz_m = (lm[:, 0] > -r) & (lm[:, 0] < L + r) & (np.abs(lm[:, 2]) < hz + r)
        pin = (in_xz_f & in_xz_m & (gap <= 2.0 * r + 0.0008) &
               (df_in < th + r) & (dm_in < th + r))
        inf = in_xz_f & (df_in > -r) & (df_in < th + r) & ~pin
        inm = in_xz_m & (dm_in > -r) & (dm_in < th + r) & ~pin

        for flag, loc, R, t, sgn in ((inf, lf, Rf, tf, -1.0), (inm, lm, Rm, tm, 1.0)):
            if np.any(flag):
                idx = np.where(flag)[0]
                p = loc[idx]
                d0, d1 = p[:, 0] + r, L + r - p[:, 0]
                if sgn < 0:
                    d2, d3 = p[:, 1] + r, th + r - p[:, 1]
                    sg = (-1, 1, -1, 1, -1, 1)
                else:
                    d2, d3 = r - p[:, 1], p[:, 1] + th + r
                    sg = (-1, 1, 1, -1, -1, 1)
                ds = np.stack([d0, d1, d2, d3, p[:, 2] + hz + r, hz + r - p[:, 2]], axis=1)
                fc = np.argmin(ds, axis=1)
                pen = ds[np.arange(len(idx)), fc]
                n = np.zeros_like(p)
                for k, fv in enumerate(fc):
                    n[k, fv >> 1] = sg[fv]
                xs[idx] = (p + pen[:, None] * n) @ R.T + t

        npin = int(pin.sum())
        if npin:
            idx = np.where(pin)[0]
            pfs = lf[idx].copy(); pfs[:, 1] = -r
            pms = lm[idx].copy(); pms[:, 1] =  r
            pmw = 0.5 * (pfs @ Rf.T + tf + pms @ Rm.T + tm)
            if do_fric:
                Tfp, _ = jaw_transforms(Tw_p, gp)
                Rfp, tfp = Tfp[:3, :3], Tfp[:3, 3]
                pl = (pmw - tf) @ Rf
                pr = (ps[idx] - tfp) @ Rfp
                dpt = pl - pr
                dpt[:, 1] = 0.0
                dn = np.sqrt(dpt[:, 0] * dpt[:, 0] + dpt[:, 2] * dpt[:, 2])
                sc = np.minimum(1.0, self.p['mu_jaw'] * self.p['pinch_fn'] / np.maximum(dn, 1e-12))
                pl -= dpt * sc[:, None]
                xs[idx] = pl @ Rf.T + tf
            else:
                xs[idx] = pmw

        # Wrist palm / servo body backstop
        lw = (xs - Tw[:3, 3]) @ Tw[:3, :3]
        inw = ((lw[:, 0] > -0.030 - r) & (lw[:, 0] < 0.022 + r) &
               (np.abs(lw[:, 1]) < 0.025 + r) &
               (lw[:, 2] > -0.015 - r) & (lw[:, 2] < 0.032 + r))
        if np.any(inw):
            idx = np.where(inw)[0]
            p = lw[idx]
            ds = np.stack([
                p[:, 0] + 0.030 + r, 0.022 + r - p[:, 0],
                p[:, 1] + 0.025 + r, 0.025 + r - p[:, 1],
                p[:, 2] + 0.015 + r, 0.032 + r - p[:, 2],
            ], axis=1)
            fc = np.argmin(ds, axis=1)
            pen = ds[np.arange(len(idx)), fc]
            sg = (-1, 1, -1, 1, -1, 1)
            n = np.zeros_like(p)
            for k, fv in enumerate(fc):
                n[k, fv >> 1] = sg[fv]
            xs[idx] = (p + pen[:, None] * n) @ Tw[:3, :3].T + Tw[:3, 3]

        xa[near] = xs
        return npin

    def _update_directors(self):
        tang = np.roll(self.x, -1, axis=0) - np.roll(self.x, 1, axis=0)
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-8)
        w_x = np.clip((self.x[:, 0] - 0.25) / 0.05, 0.0, 1.0)[:, None]
        target = w_x * np.array([1.0, 0.0, 0.0]) + (1.0 - w_x) * np.array([0.0, 0.0, 1.0])
        target -= np.sum(target * tang, axis=1, keepdims=True) * tang
        tn = np.linalg.norm(target, axis=1, keepdims=True)
        ok = tn[:, 0] > 0.1
        if np.any(ok):
            target[ok] /= tn[ok]
            flip = np.sum(target * self.b, axis=1) < 0.0
            target[flip] *= -1.0
            b_new = self.b * 0.8 + target * 0.2
            b_new -= np.sum(b_new * tang, axis=1, keepdims=True) * tang
            self.b = b_new / np.maximum(np.linalg.norm(b_new, axis=1, keepdims=True), 1e-8)

    def step_frame(self, j0, j1, g0, g1, dt_f=0.1):
        p = self.p
        ns = p['substeps']
        dt = dt_f / ns
        r = 0.5 * p['thickness']
        cap_hw, wall_hw, vmax = p['cap_hw'], p['wall_hw'], p['v_max']
        Twp = so101_frames(j0)['wroll']
        gp = float(g0)

        for s in range(1, ns + 1):
            fr = s / ns
            Tw = so101_frames(j0 * (1.0 - fr) + j1 * fr)['wroll']
            gs = g0 * (1.0 - fr) + g1 * fr
            self.v[:, 2] -= 9.81 * dt
            self.v *= p['damping']
            self.prev_x[:] = self.x
            self.x += self.v * dt

            at = np.zeros(self.N)
            aw = np.zeros(self.N)
            ap = np.zeros((self.N, 4))
            for _ in range(p['iters']):
                self._solve(dt)
                self._env_proj(self.x, r, cap_hw, wall_hw, at, ap, aw, prev_a=self.prev_x)
                self._jaw_proj(self.x, self.prev_x, Tw, Twp, gs, gp, r, True)

            # Midpoint anti-tunneling pass
            mx = 0.5 * (self.x[self.edge_i] + self.x[self.edge_j])
            mp = 0.5 * (self.prev_x[self.edge_i] + self.prev_x[self.edge_j])
            mo = mx.copy()
            self._env_proj(mx, r, cap_hw, wall_hw, prev_a=mp)
            self._jaw_proj(mx, mp, Tw, Twp, gs, gp, r, False)
            dm = mx - mo
            hm = np.sum(dm * dm, axis=1) > 1e-12
            if np.any(hm):
                np.add.at(self.x, self.edge_i[hm], 0.5 * dm[hm])
                np.add.at(self.x, self.edge_j[hm], 0.5 * dm[hm])
                self._env_proj(self.x, r, cap_hw, wall_hw, prev_a=self.prev_x)

            # Once-per-substep max-penetration Coulomb friction
            ht = at > 0.0
            if np.any(ht):
                dp = self.x[ht, :2] - self.prev_x[ht, :2]
                dn = np.maximum(np.linalg.norm(dp, axis=1), 1e-12)
                self.x[ht, :2] -= dp * np.minimum(1.0, p['mu_table'] * at[ht] / dn)[:, None]
            hw_ = aw > 0.0
            if np.any(hw_):
                dp = self.x[hw_] - self.prev_x[hw_]
                dpt = dp - (dp @ WALL_N)[:, None] * WALL_N[None, :]
                dn = np.maximum(np.linalg.norm(dpt, axis=1), 1e-12)
                self.x[hw_] -= dpt * np.minimum(1.0, p['mu_wall'] * aw[hw_] / dn)[:, None]
            hp = ap[:, 0] > 0.0
            if np.any(hp):
                nc_ = ap[hp, 1:4]
                dp = self.x[hp] - self.prev_x[hp]
                dpt = dp - np.sum(dp * nc_, axis=1)[:, None] * nc_
                dn = np.maximum(np.linalg.norm(dpt, axis=1), 1e-12)
                self.x[hp] -= dpt * np.minimum(1.0, p['mu_pillar'] * ap[hp, 0] / dn)[:, None]

            self.v = (self.x - self.prev_x) / dt
            sp = np.linalg.norm(self.v, axis=1)
            fa = sp > vmax
            if np.any(fa):
                self.v[fa] *= (vmax / sp[fa])[:, None]
            Twp, gp = Tw, float(gs)

        self._update_directors()

    def get_AB(self):
        hw = 0.5 * self.p['width']
        return self.x + hw * self.b, self.x - hw * self.b

# ---------------------------------------------------------------------------
# Fast Z-buffered silhouette renderer (band occluded by pillars & SO-101 arm)
# ---------------------------------------------------------------------------
_CYL_TH = np.linspace(0.0, 2.0 * np.pi, 20, endpoint=False)
_CYL_C = np.cos(_CYL_TH)
_CYL_S = np.sin(_CYL_TH)

def _raster_poly_depth(label_buf, depth_buf, uv, z_cam, label):
    if np.any(z_cam <= 0.05) or not np.all(np.isfinite(uv)):
        return
    if np.any(np.abs(uv) > 4000):
        return
    zm = float(np.mean(z_cam))
    u0 = max(0, int(np.floor(uv[:, 0].min())))
    u1 = min(IMG_W, int(np.ceil(uv[:, 0].max())) + 1)
    v0 = max(0, int(np.floor(uv[:, 1].min())))
    v1 = min(IMG_H, int(np.ceil(uv[:, 1].max())) + 1)
    if u1 <= u0 or v1 <= v0:
        return
    if zm >= depth_buf[v0:v1, u0:u1].max():
        return
    tmp = np.zeros((v1 - v0, u1 - u0), dtype=np.uint8)
    pts_i = np.round(uv - np.array([u0, v0])).astype(np.int32)
    cv2.fillConvexPoly(tmp, pts_i, 1)
    upd = (tmp > 0) & (zm < depth_buf[v0:v1, u0:u1])
    if np.any(upd):
        depth_buf[v0:v1, u0:u1][upd] = zm
        label_buf[v0:v1, u0:u1][upd] = label

def _draw_box_depth(label_buf, depth_buf, T, mn, mx, label):
    c = np.array([
        [mn[0], mn[1], mn[2]], [mx[0], mn[1], mn[2]], [mx[0], mx[1], mn[2]], [mn[0], mx[1], mn[2]],
        [mn[0], mn[1], mx[2]], [mx[0], mn[1], mx[2]], [mx[0], mx[1], mx[2]], [mn[0], mx[1], mx[2]],
    ], dtype=np.float64)
    pw = c @ T[:3, :3].T + T[:3, 3]
    uv, zc = project_pts(pw)
    for fi in ((0,1,2,3),(4,5,6,7),(0,1,5,4),(2,3,7,6),(0,3,7,4),(1,2,6,5)):
        idx = list(fi)
        _raster_poly_depth(label_buf, depth_buf, uv[idx], zc[idx], label)

def _draw_cyl_x_depth(label_buf, depth_buf, x0, x1, y, z, r, label):
    ring0 = np.stack([np.full(20, x0), y + r * _CYL_C, z + r * _CYL_S], axis=1)
    ring1 = np.stack([np.full(20, x1), y + r * _CYL_C, z + r * _CYL_S], axis=1)
    uv0, z0 = project_pts(ring0)
    uv1, z1 = project_pts(ring1)
    _raster_poly_depth(label_buf, depth_buf, uv0, z0, label)
    _raster_poly_depth(label_buf, depth_buf, uv1, z1, label)
    for k in range(20):
        k2 = (k + 1) % 20
        _raster_poly_depth(
            label_buf, depth_buf,
            np.array([uv0[k], uv0[k2], uv1[k2], uv1[k]]),
            np.array([z0[k], z0[k2], z1[k2], z1[k]]),
            label,
        )

def render_band_mask(A, B, j_deg, g_deg):
    label_buf = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    depth_buf = np.full((IMG_H, IMG_W), 1e9, dtype=np.float32)

    N = len(A)
    uvA, zA = project_pts(A)
    uvB, zB = project_pts(B)
    for i in range(N):
        j = (i + 1) % N
        _raster_poly_depth(
            label_buf, depth_buf,
            np.array([uvA[i], uvA[j], uvB[j], uvB[i]]),
            np.array([zA[i], zA[j], zB[j], zB[i]]),
            1,
        )

    for i in range(3):
        xb, xcb, xct = PILLAR_XBASE[i], PILLAR_XCB[i], PILLAR_XCT[i]
        py, pz = PILLAR_YZ[i, 0], PILLAR_YZ[i, 1]
        _draw_cyl_x_depth(label_buf, depth_buf, xcb, xb, py, pz, PILLAR_SHAFT_R, 2)
        _draw_cyl_x_depth(label_buf, depth_buf, xct, xcb, py, pz, PILLAR_CAP_R, 2)

    F = so101_frames(j_deg)
    _draw_box_depth(label_buf, depth_buf, F['lift'],  [-0.014, -0.025, -0.015], [0.042, 0.025, 0.125], 3)
    _draw_box_depth(label_buf, depth_buf, F['elbow'], [-0.014, -0.024, -0.016], [0.138, 0.024, 0.024], 3)
    _draw_box_depth(label_buf, depth_buf, F['wflex'], [-0.015, -0.025, -0.022], [0.065, 0.025, 0.030], 3)
    _draw_box_depth(label_buf, depth_buf, F['wroll'], [-0.004, -0.028,  0.032], [0.052, 0.028, 0.058], 3)
    Tf, Tm = jaw_transforms(F['wroll'], g_deg)
    _draw_box_depth(label_buf, depth_buf, Tf, [0.0,  0.0,   -0.011], [0.076,  0.012, 0.011], 3)
    _draw_box_depth(label_buf, depth_buf, Tm, [0.0, -0.012, -0.011], [0.076,  0.0,   0.011], 3)

    return label_buf == 1

# ---------------------------------------------------------------------------
# MuJoCo EGL 3D video renderer (lazy-imported only when --render is passed)
# ---------------------------------------------------------------------------
class SceneRenderer:
    def __init__(self, width=IMG_W, height=IMG_H, z_floor=Z_FLOOR):
        os.environ.setdefault('MUJOCO_GL', 'egl')
        import mujoco
        self.mujoco = mujoco
        self.w = width
        self.h = height

        p_xml = []
        for i in range(3):
            xb = float(PILLAR_XBASE[i])
            py, pz = float(PILLAR_YZ[i, 0]), float(PILLAR_YZ[i, 1])
            xs_c = xb - 0.5 * PILLAR_SHAFT_LEN
            xc_c = xb - PILLAR_SHAFT_LEN - 0.5 * PILLAR_CAP_H
            p_xml.append(
                f'<geom name="p{i}_s" type="cylinder" pos="{xs_c:.5f} {py:.5f} {pz:.5f}" '
                f'quat="0.7071068 0 0.7071068 0" size="{PILLAR_SHAFT_R:.5f} {0.5*PILLAR_SHAFT_LEN:.5f}" rgba="0.11 0.68 0.30 1"/>'
                f'<geom name="p{i}_c" type="cylinder" pos="{xc_c:.5f} {py:.5f} {pz:.5f}" '
                f'quat="0.7071068 0 0.7071068 0" size="{PILLAR_CAP_R:.5f} {0.5*PILLAR_CAP_H:.5f}" rgba="0.13 0.74 0.34 1"/>'
            )

        z_t = float(z_floor)
        wx_axis = -WALL_N
        wy_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        wy_axis -= np.dot(wy_axis, wx_axis) * wx_axis
        wy_axis /= np.linalg.norm(wy_axis)
        wz_axis = np.cross(wx_axis, wy_axis)
        Rw = np.column_stack([wx_axis, wy_axis, wz_axis])
        qw = np.zeros(4)
        mujoco.mju_mat2Quat(qw, Rw.ravel())
        qw_s = f'{qw[0]:.6f} {qw[1]:.6f} {qw[2]:.6f} {qw[3]:.6f}'
        wall_center = np.array([WALL_X0 + WALL_DZ * (z_t + 0.115), 0.0, z_t + 0.115]) + wx_axis * 0.004

        decor = [
            f'<geom type="box" pos="0.180 0.0 {z_t + 0.0002:.5f}" size="0.185 0.0012 0.0003" rgba="0.06 0.06 0.07 1" contype="0" conaffinity="0"/>',
            f'<geom type="box" pos="0.190 0.0 {z_t + 0.0002:.5f}" size="0.0012 0.175 0.0003" rgba="0.06 0.06 0.07 1" contype="0" conaffinity="0"/>',
        ]
        for sy in (-0.11, -0.09, -0.07, -0.05, 0.05, 0.07, 0.09, 0.11):
            decor.append(f'<geom type="cylinder" pos="0.196 {sy:.4f} {z_t + 0.0010:.5f}" size="0.0038 0.001" rgba="0.85 0.87 0.90 1" contype="0" conaffinity="0"/>')
        for sy in (-0.04, -0.02, 0.02, 0.04):
            decor.append(f'<geom type="cylinder" pos="0.006 {sy:.4f} {z_t + 0.0010:.5f}" size="0.0038 0.001" rgba="0.85 0.87 0.90 1" contype="0" conaffinity="0"/>')

        wall_decor = [
            '<geom type="box" pos="-0.0042 0.0 0.0" size="0.0004 0.0014 0.118" rgba="0.04 0.04 0.05 1" contype="0" conaffinity="0"/>'
        ]
        for hy in np.linspace(-0.145, 0.145, 11):
            if abs(hy) < 0.012:
                continue
            for hz in np.linspace(-0.085, 0.085, 7):
                wall_decor.append(
                    f'<geom type="cylinder" pos="-0.0041 {hy:.4f} {hz:.4f}" '
                    f'quat="0.7071068 0 0.7071068 0" size="0.0020 0.0004" rgba="0.03 0.03 0.04 1" contype="0" conaffinity="0"/>'
                )

        xml = f"""
        <mujoco model="elastic_band_scene">
          <option gravity="0 0 0"/>
          <visual>
            <headlight ambient="0.38 0.38 0.38" diffuse="0.45 0.45 0.45" specular="0.15 0.15 0.15"/>
            <global offwidth="{width}" offheight="{height}"/>
            <quality shadowsize="2048"/>
          </visual>
          <asset>
            <texture name="sky" type="skybox" builtin="gradient" width="64" height="64" rgb1="0.86 0.84 0.80" rgb2="0.62 0.64 0.68"/>
            <material name="mat_wood" rgba="0.72 0.63 0.49 1" reflectance="0.02" shininess="0.15" specular="0.10"/>
            <material name="mat_board" rgba="0.15 0.165 0.18 1" reflectance="0.04" shininess="0.35" specular="0.22"/>
            <material name="mat_wall" rgba="0.11 0.12 0.13 1" reflectance="0.02" shininess="0.25" specular="0.18"/>
            <material name="mat_purple" rgba="0.42 0.28 0.88 1" shininess="0.45" specular="0.35"/>
            <material name="mat_dark" rgba="0.10 0.11 0.12 1" shininess="0.5" specular="0.3"/>
            <material name="mat_white" rgba="0.95 0.96 0.97 1" shininess="0.2" specular="0.1"/>
          </asset>
          <worldbody>
            <light pos="0.10 -0.15 0.78" dir="0.15 0.10 -1" diffuse="0.52 0.52 0.52" castshadow="true"/>
            <light pos="0.40 0.25 0.55" dir="-0.25 -0.25 -1" diffuse="0.26 0.26 0.26" castshadow="false"/>
            <geom name="table" type="box" pos="0.20 0.0 {z_t - 0.006:.5f}" size="0.55 0.55 0.004" material="mat_wood"/>
            <geom name="board" type="box" pos="0.180 0.0 {z_t - 0.001:.5f}" size="0.185 0.175 0.001" material="mat_board"/>
            <body name="wall_body" pos="{wall_center[0]:.5f} {wall_center[1]:.5f} {wall_center[2]:.5f}" quat="{qw_s}">
              <geom name="wall" type="box" pos="0 0 0" size="0.004 0.175 0.118" material="mat_wall"/>
              {''.join(wall_decor)}
            </body>
            {''.join(decor)}
            {''.join(p_xml)}
            <body name="b_base" mocap="true"><geom type="box" pos="0.012 0 -0.034" size="0.042 0.036 0.034" material="mat_purple"/></body>
            <body name="b_pan" mocap="true"><geom type="box" pos="0.012 0 0.058" size="0.030 0.026 0.058" material="mat_purple"/></body>
            <body name="b_lift" mocap="true">
              <geom type="box" pos="0.014 0 0.055" size="0.024 0.022 0.068" material="mat_purple"/>
              <geom type="box" pos="0.014 0 0.012" size="0.018 0.025 0.016" material="mat_dark"/>
            </body>
            <body name="b_elbow" mocap="true">
              <geom type="box" pos="0.064 0 0.004" size="0.070 0.021 0.018" material="mat_purple"/>
              <geom type="box" pos="0.012 0 0.004" size="0.016 0.024 0.016" material="mat_dark"/>
            </body>
            <body name="b_wflex" mocap="true">
              <geom type="box" pos="0.025 0 0.004" size="0.036 0.022 0.023" material="mat_purple"/>
              <geom type="box" pos="0.026 0 0.0" size="0.016 0.025 0.015" material="mat_dark"/>
            </body>
            <body name="b_wroll" mocap="true">
              <geom type="box" pos="0.024 0 0.045" size="0.028 0.028 0.012" material="mat_purple"/>
              <geom type="box" pos="0.006 0 0.058" size="0.008 0.008 0.003" material="mat_white"/>
              <geom type="box" pos="0.028 -0.014 0.058" size="0.006 0.003 0.003" material="mat_purple"/>
              <geom type="box" pos="0.028  0.014 0.058" size="0.006 0.003 0.003" material="mat_purple"/>
              <geom type="cylinder" pos="0.022 0 0.028" size="0.008 0.006" material="mat_dark"/>
            </body>
            <body name="b_fjaw" mocap="true"><geom type="box" pos="0.042 0.003 0" size="0.043 0.003 0.011" material="mat_purple"/></body>
            <body name="b_mjaw" mocap="true"><geom type="box" pos="0.042 -0.003 0" size="0.043 0.003 0.011" material="mat_purple"/></body>
            <camera name="cam_main" pos="0 0 0.5" quat="1 0 0 0" fovy="45"/>
            <camera name="cam_novel" pos="0 0 0.5" quat="1 0 0 0" fovy="48"/>
          </worldbody>
        </mujoco>
        """
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height, width)

        self._set_cam('cam_main', CAM_CPOS, CAM_R, CAM_FL)
        Rn, _ = _make_camera_basis(np.array([0.02, -0.43, 0.25]), np.array([0.26, 0.00, -0.01]))
        self._set_cam('cam_novel', np.array([0.02, -0.43, 0.25]), Rn, 510.0)

        self.mocap_ids = {
            name: self.model.body(f'b_{name}').mocapid[0]
            for name in ('base', 'pan', 'lift', 'elbow', 'wflex', 'wroll', 'fjaw', 'mjaw')
        }
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        xn = (xx - CAM_CX) / CAM_FL
        yn = (yy - CAM_CY) / CAM_FL
        r2 = xn * xn + yn * yn
        s = np.ones_like(r2)
        for _ in range(4):
            num = s * (1.0 + CAM_K1 * s * s * r2) - 1.0
            den = 1.0 + 3.0 * CAM_K1 * s * s * r2
            s -= num / den
        self.map_x = (xn * s * CAM_FL + CAM_CX).astype(np.float32)
        self.map_y = (yn * s * CAM_FL + CAM_CY).astype(np.float32)

    def _set_cam(self, name, cpos, R_cv, fl):
        R_mj = np.column_stack([R_cv[0], -R_cv[1], -R_cv[2]])
        quat = np.zeros(4)
        self.mujoco.mju_mat2Quat(quat, R_mj.ravel())
        cid = self.model.camera(name).id
        self.model.cam_pos[cid] = cpos
        self.model.cam_quat[cid] = quat
        self.model.cam_fovy[cid] = float(np.degrees(2.0 * np.arctan((self.h / 2.0) / fl)))

    def _set_mocap(self, name, T):
        mid = self.mocap_ids[name]
        self.data.mocap_pos[mid] = T[:3, 3]
        quat = np.zeros(4)
        self.mujoco.mju_mat2Quat(quat, T[:3, :3].ravel())
        self.data.mocap_quat[mid] = quat

    def render_frame(self, A, B, j_deg, g_deg, camera='cam_main', distort=False):
        mujoco = self.mujoco
        F = so101_frames(j_deg)
        for name in ('base', 'pan', 'lift', 'elbow', 'wflex', 'wroll'):
            self._set_mocap(name, F[name])
        Tf, Tm = jaw_transforms(F['wroll'], g_deg)
        self._set_mocap('fjaw', Tf)
        self._set_mocap('mjaw', Tm)
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera=camera)

        scn = self.renderer.scene
        N = len(A)
        rgba = np.array([0.96, 0.97, 0.98, 1.0], dtype=np.float32)
        for i in range(N):
            if scn.ngeom >= scn.maxgeom:
                break
            j = (i + 1) % N
            p00, p10, p01, p11 = A[i], A[j], B[i], B[j]
            center = 0.25 * (p00 + p10 + p01 + p11)
            ex = 0.5 * ((p10 - p00) + (p11 - p01))
            ey = 0.5 * ((p01 - p00) + (p11 - p10))
            lx = float(np.linalg.norm(ex))
            ly = float(np.linalg.norm(ey))
            if lx < 1e-6 or ly < 1e-6:
                continue
            ux = ex / lx
            uy = ey - np.dot(ey, ux) * ux
            uyl = float(np.linalg.norm(uy))
            if uyl < 1e-6:
                continue
            uy /= uyl
            uz = np.cross(ux, uy)
            R = np.column_stack([ux, uy, uz])
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g, mujoco.mjtGeom.mjGEOM_BOX,
                np.array([0.55 * lx, 0.52 * ly, 0.0014], dtype=np.float64),
                center.astype(np.float64),
                R.ravel().astype(np.float64),
                rgba,
            )
            scn.ngeom += 1

        rgb = self.renderer.render()
        if distort:
            rgb = cv2.remap(rgb, self.map_x, self.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return rgb

def write_video_rgb(path, frames_rgb, fps=10):
    import imageio_ffmpeg
    writer = imageio_ffmpeg.write_frames(
        path, (IMG_W, IMG_H), fps=fps, codec='libx264', pix_fmt_out='yuv420p',
        macro_block_size=1, ffmpeg_log_level='error',
    )
    writer.send(None)
    for fr in frames_rgb:
        writer.send(np.ascontiguousarray(fr))
    writer.close()

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def run_sim(in_dir, out_dir, render=False, params=None):
    os.makedirs(out_dir, exist_ok=True)
    robot = np.load(os.path.join(in_dir, 'robot.npz'))
    joints = robot['joints'].astype(np.float64)
    gripper = robot['gripper'].astype(np.float64)
    t_arr = robot['t'].astype(np.float64)
    T = len(t_arr)

    mask0 = cv2.imread(os.path.join(in_dir, 'mask_band.png'), cv2.IMREAD_GRAYSCALE)
    if mask0 is None:
        raise FileNotFoundError(f'Missing mask_band.png in {in_dir}')
    mask0 = (mask0 > 127).astype(np.uint8)

    width = params['width'] if params and 'width' in params else BAND_WIDTH
    p0 = init_band_state(mask0, n_pts=BAND_N, width=width, z_table=Z_TABLE)
    sim = CosseratLoopSim(p0, params=params)

    pred_masks = np.zeros((T, IMG_H, IMG_W), dtype=bool)
    hist_A = []
    hist_B = []

    for f in range(T):
        if f > 0:
            dt_f = float(t_arr[f] - t_arr[f - 1])
            sim.step_frame(joints[f - 1], joints[f], gripper[f - 1], gripper[f], dt_f=dt_f)
        A, B = sim.get_AB()
        pred_masks[f] = render_band_mask(A, B, joints[f], gripper[f])
        if render:
            hist_A.append(A.copy())
            hist_B.append(B.copy())

    np.savez_compressed(os.path.join(out_dir, 'masks.npz'), band=pred_masks)

    if render:
        renderer = SceneRenderer(width=IMG_W, height=IMG_H, z_floor=sim.p['z_floor'])
        cam_frames = [renderer.render_frame(hist_A[f], hist_B[f], joints[f], gripper[f], camera='cam_main', distort=True)
                      for f in range(T)]
        write_video_rgb(os.path.join(out_dir, 'camera.mp4'), cam_frames, fps=10)
        novel_frames = [renderer.render_frame(hist_A[f], hist_B[f], joints[f], gripper[f], camera='cam_novel', distort=False)
                        for f in range(T)]
        write_video_rgb(os.path.join(out_dir, 'novel.mp4'), novel_frames, fps=10)
        renderer.renderer.close()

    return pred_masks

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('in_dir')
    ap.add_argument('out_dir')
    ap.add_argument('--render', action='store_true')
    args = ap.parse_args()
    t0 = time.time()
    run_sim(args.in_dir, args.out_dir, render=args.render)
    print(f'Done in {time.time() - t0:.2f}s', flush=True)

if __name__ == '__main__':
    main()
