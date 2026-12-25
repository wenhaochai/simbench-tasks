#!/usr/bin/env python3
"""
3D Granular Bead Sweeping Simulator (PBD/XPBD Discrete Element Method)
Usage: python sim.py IN OUT [--render]

Physics:
- Beads are simulated as 3D rigid spheres on a flat table under gravity,
  3D sphere-sphere contact with Coulomb friction, 3D table-plane contact with
  Coulomb friction, and 3D oriented-box contact + Coulomb friction against the
  two robot-mounted flat paint brushes.
- robot.npz moves only the robot bodies (left/right 6-DOF arms and attached
  paint brushes); beads move exclusively via computed contact, friction, and
  gravity forces.
"""
import argparse
import json
import os
import numpy as np
import cv2
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

# AgileX PiPER 6-DOF forward kinematics constants (fitted to joints -> hand)
FK_D6 = 0.091026
FK_Z0 = 0.122858
FK_L1 = -0.285211
FK_O1 = -0.136579

# 4 yellow fiducial markers in recorded camera view (for --render visual fidelity)
YM_UV = np.array([
    [51.17, 17.17],
    [166.94, 13.72],
    [201.97, 178.60],
    [6.68, 181.05],
], dtype=np.float64)

_OFF5_Y, _OFF5_X = np.mgrid[-2:3, -2:3]
_OFF5_X = _OFF5_X.ravel()
_OFF5_Y = _OFF5_Y.ravel()


def project_pts(P_w, fx, fy, cx, cy, k1, Rc, tc):
    Pc = P_w @ Rc.T + tc
    z = np.maximum(Pc[:, 2], 1e-4)
    xn = Pc[:, 0] / z
    yn = Pc[:, 1] / z
    r2 = xn * xn + yn * yn
    rad = 1.0 + k1 * r2
    u = fx * xn * rad + cx
    v = fy * yn * rad + cy
    return np.column_stack([u, v]), Pc[:, 2]


def prism_verts(z0, z1, w0, w1, t0, t1):
    return np.array([
        [-w0 / 2, -t0 / 2, z0], [w0 / 2, -t0 / 2, z0], [w0 / 2, t0 / 2, z0], [-w0 / 2, t0 / 2, z0],
        [-w1 / 2, -t1 / 2, z1], [w1 / 2, -t1 / 2, z1], [w1 / 2, t1 / 2, z1], [-w1 / 2, t1 / 2, z1],
    ], dtype=np.float64)


def brush_parts_local(b):
    bx, by, zh0, zn, zf, zt, wn, wf, wt, tf, tt, rx, ry, rz = b
    R = Rotation.from_euler('xyz', [rx, ry, rz]).as_matrix()
    piv = np.array([0.0, 0.0, zn])
    off = np.array([bx, by, 0.0]) + piv
    v0 = (prism_verts(zh0, zn, 0.022, wn, 0.012, tf) - piv) @ R.T + off
    v1 = (prism_verts(zn, zf, wn, wf, tf, tf) - piv) @ R.T + off
    v2 = (prism_verts(zf, zt, wf, wt, tf, tt) - piv) @ R.T + off
    return v0, v1, v2


def arm_parts_base(hand, rot, joints):
    yt_b = prism_verts(0.070, 0.125, 0.032, 0.028, 0.032, 0.028) @ rot.T + hand
    wr_b = prism_verts(-0.075, 0.070, 0.060, 0.048, 0.060, 0.048) @ rot.T + hand
    ears_b = prism_verts(0.005, 0.042, 0.024, 0.020, 0.140, 0.115) @ rot.T + hand

    wc = hand - FK_D6 * rot[:, 2]
    q0, q1 = float(joints[0]), float(joints[1])
    a1 = -q1 + FK_O1
    elbow = np.array([FK_L1 * np.cos(a1) * np.cos(q0), FK_L1 * np.cos(a1) * np.sin(q0), FK_Z0 + FK_L1 * np.sin(a1)])
    d = wc - elbow
    L = float(np.linalg.norm(d))
    if L > 1e-4:
        ez = d / L
        tmp = np.array([0.0, 0.0, 1.0]) if abs(ez[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        ex = np.cross(tmp, ez)
        ex /= np.linalg.norm(ex)
        ey = np.cross(ez, ex)
        R_fa = np.column_stack([ex, ey, ez])
        fa_b = prism_verts(0.0, L, 0.060, 0.056, 0.060, 0.056) @ R_fa.T + elbow
    else:
        fa_b = wr_b
    return [yt_b, wr_b, ears_b, fa_b]


def rasterize_parts(parts_w, fx, fy, cx, cy, k1, Rc, tc, H=224, W=224):
    mask = np.zeros((H, W), dtype=np.uint8)
    for p in parts_w:
        uv, z = project_pts(p, fx, fy, cx, cy, k1, Rc, tc)
        if np.all(z > 0.13) and np.all(np.isfinite(uv)):
            if (uv[:, 0].max() - uv[:, 0].min() < 260) and (uv[:, 1].max() - uv[:, 1].min() < 260):
                pts = np.round(np.clip(uv, -500.0, 500.0)).astype(np.int32)
                hull = cv2.convexHull(pts)
                cv2.fillConvexPoly(mask, hull, 1)
    return mask > 0


def resample_robot_with_lag(robot, lag_frames=-1.0):
    """Apply calibrated hardware camera-to-robot capture latency."""
    N = len(robot['t'])
    if abs(lag_frames) < 1e-6 or N <= 1:
        return {k: robot[k].copy() for k in robot.files} if hasattr(robot, 'files') else dict(robot)
    out = {'t': robot['t'].copy()}
    idx_f = np.clip(np.arange(N, dtype=np.float64) + lag_frames, 0.0, N - 1.0)
    i0 = np.floor(idx_f).astype(int)
    i1 = np.minimum(i0 + 1, N - 1)
    a = idx_f - i0
    for side in ('left', 'right'):
        h = robot[f'hand_{side}']
        j = robot[f'joints_{side}']
        R = robot[f'hand_rot_{side}']
        out[f'hand_{side}'] = (1.0 - a)[:, None] * h[i0] + a[:, None] * h[i1]
        out[f'joints_{side}'] = (1.0 - a)[:, None] * j[i0] + a[:, None] * j[i1]
        R_out = np.empty_like(R)
        for k in range(N):
            if a[k] < 1e-6 or i0[k] == i1[k]:
                R_out[k] = R[i0[k]]
            elif a[k] > 1.0 - 1e-6:
                R_out[k] = R[i1[k]]
            else:
                rv = Rotation.from_matrix(R[i1[k]] @ R[i0[k]].T).as_rotvec()
                R_out[k] = Rotation.from_rotvec(a[k] * rv).as_matrix() @ R[i0[k]]
        out[f'hand_rot_{side}'] = R_out
    return out


def compute_occluders(robot, calib):
    fx, fy, cx, cy, k1 = float(calib['fx']), float(calib['fy']), float(calib['cx']), float(calib['cy']), float(calib['k1'])
    Rc, tc = calib['Rc'], calib['tc']
    R_RL, t_RL = calib['R_RL'], calib['t_RL']
    vR_parts = brush_parts_local(calib['bR'])
    vL_parts = brush_parts_local(calib['bL'])
    N = len(robot['t'])
    occs = np.zeros((N, 224, 224), dtype=bool)
    for k in range(N):
        hr, Rr, jr = robot['hand_right'][k], robot['hand_rot_right'][k], robot['joints_right'][k]
        hl, Rl, jl = robot['hand_left'][k], robot['hand_rot_left'][k], robot['joints_left'][k]
        parts = [v @ Rr.T + hr for v in vR_parts] + arm_parts_base(hr, Rr, jr)
        parts += [(v @ Rl.T + hl) @ R_RL.T + t_RL for v in vL_parts]
        parts += [p @ R_RL.T + t_RL for p in arm_parts_base(hl, Rl, jl)]
        occs[k] = rasterize_parts(parts, fx, fy, cx, cy, k1, Rc, tc)
    return occs


def init_beads_from_mask(mask0, calib, r_bead, z_table, occ0=None, seed=0):
    """Initialize 3D spherical beads on the table plane from frame 0 mask_beads.png."""
    fx, fy, cx, cy, k1 = float(calib['fx']), float(calib['fy']), float(calib['cx']), float(calib['cy']), float(calib['k1'])
    Rc, tc = calib['Rc'], calib['tc']
    clean_mask = mask0.copy()
    if occ0 is not None:
        # Remove small disconnected reflection artifacts sitting directly on the brush ferrule at frame 0
        occ_dil = cv2.dilate(occ0.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        num, labels, stats, _ = cv2.connectedComponentsWithStats(clean_mask.astype(np.uint8))
        for cid in range(1, num):
            if stats[cid, cv2.CC_STAT_AREA] < 150:
                comp = labels == cid
                if np.any(comp & occ_dil):
                    clean_mask[comp] = False

    spacing = 2.02 * r_bead
    dy = spacing
    dx = spacing * np.sqrt(3.0) / 2.0
    xs = np.arange(0.02, 0.80, dx)
    ys = np.arange(-0.20, 0.80, dy)
    pts = []
    rng = np.random.default_rng(seed)
    for i, x in enumerate(xs):
        y_off = 0.5 * dy if (i % 2 == 1) else 0.0
        pts.append(np.column_stack([np.full_like(ys, x), ys + y_off, np.full_like(ys, z_table + r_bead)]))
    pts = np.vstack(pts)
    pts[:, :2] += rng.uniform(-0.12 * r_bead, 0.12 * r_bead, size=(len(pts), 2))

    uv, z = project_pts(pts, fx, fy, cx, cy, k1, Rc, tc)
    ui = np.round(uv[:, 0]).astype(int)
    vi = np.round(uv[:, 1]).astype(int)
    valid = (z > 0.05) & (ui >= 0) & (ui < 224) & (vi >= 0) & (vi < 224)
    in_mask = np.zeros(len(pts), dtype=bool)
    in_mask[valid] = clean_mask[vi[valid], ui[valid]]
    return pts[in_mask].copy()


def project_brush_contact(pos, pos_prev, p_b, R_b, p_prev, R_prev,
                          half_ext, r_bead, compliance=0.0, mu_brush=0.25):
    """3D oriented-box contact + Coulomb friction constraint projection for one brush blade."""
    hx, hy, hz = half_ext
    lc = (pos - p_b[None, :]) @ R_b
    pad = r_bead + 0.008
    cand = (np.abs(lc[:, 0]) < hx + pad) & (np.abs(lc[:, 1]) < hy + pad) & (np.abs(lc[:, 2]) < hz + pad)
    if not np.any(cand):
        return False

    idx = np.where(cand)[0]
    lc_c = lc[idx]
    h = np.array([hx, hy, hz])

    q = np.abs(lc_c) - h[None, :]
    outside_vec = np.maximum(q, 0.0)
    outside_dist = np.sqrt(outside_vec[:, 0]**2 + outside_vec[:, 1]**2 + outside_vec[:, 2]**2)
    inside_dist = np.minimum(np.max(q, axis=1), 0.0)
    sd = outside_dist + inside_dist

    hit = sd < r_bead
    if not np.any(hit):
        return False

    idx = idx[hit]
    lc_c = lc_c[hit]
    q = q[hit]
    outside_vec = outside_vec[hit]
    outside_dist = outside_dist[hit]
    sd = sd[hit]

    lc_prev = (pos_prev[idx] - p_prev[None, :]) @ R_prev

    n_loc = np.zeros_like(lc_c)
    out_m = outside_dist > 1e-9
    if np.any(out_m):
        n_loc[out_m] = np.sign(lc_c[out_m]) * (outside_vec[out_m] / outside_dist[out_m, None])
    in_m = ~out_m
    if np.any(in_m):
        lcp = lc_prev[in_m]
        lcc = lc_c[in_m]
        sgn_y = np.where(np.abs(lcp[:, 1]) > 1e-6, np.sign(lcp[:, 1]), np.where(lcc[:, 1] >= 0, 1.0, -1.0))
        from_x = (np.abs(lcp[:, 0]) > hx) & (np.abs(lcp[:, 1]) <= hy)
        from_z = (np.abs(lcp[:, 2]) > hz) & (np.abs(lcp[:, 1]) <= hy) & (~from_x)
        n_in = np.zeros_like(lcc)
        n_in[:, 1] = sgn_y
        if np.any(from_x):
            n_in[from_x, :] = 0.0
            n_in[from_x, 0] = np.sign(lcp[from_x, 0])
        if np.any(from_z):
            n_in[from_z, :] = 0.0
            n_in[from_z, 2] = np.sign(lcp[from_z, 2])
        n_loc[in_m] = n_in

    pen = r_bead - sd
    if np.any(in_m):
        lcp_in = lc_c[in_m]
        nin = n_loc[in_m]
        pen_in = r_bead + np.sum(np.abs(nin) * h[None, :], axis=1) - np.sum(nin * lcp_in, axis=1)
        pen[in_m] = np.maximum(0.0, pen_in)

    stiff = 1.0 / (1.0 + compliance)
    dp_n_loc = (stiff * pen)[:, None] * n_loc

    # Tangential Coulomb friction
    dl = lc_c - lc_prev
    dl_n = np.sum(dl * n_loc, axis=1, keepdims=True) * n_loc
    dl_t = dl - dl_n
    dl_t_norm = np.sqrt(dl_t[:, 0]**2 + dl_t[:, 1]**2 + dl_t[:, 2]**2)
    max_fric = mu_brush * (stiff * pen)
    fric_scale = np.minimum(1.0, max_fric / (dl_t_norm + 1e-12))
    dp_t_loc = -fric_scale[:, None] * dl_t

    pos[idx] += (dp_n_loc + dp_t_loc) @ R_b.T
    return True


def render_beads_mask(pos, calib, r_vis, occ_mask=None):
    mask = np.zeros((224, 224), dtype=bool)
    if len(pos) > 0:
        fx, fy, cx, cy, k1 = float(calib['fx']), float(calib['fy']), float(calib['cx']), float(calib['cy']), float(calib['k1'])
        Rc, tc = calib['Rc'], calib['tc']
        uv, z = project_pts(pos, fx, fy, cx, cy, k1, Rc, tc)
        f_avg = 0.5 * (fx + fy)
        u, v = uv[:, 0], uv[:, 1]
        r_px = np.clip(r_vis * f_avg / np.maximum(z, 0.05), 0.5, 2.4)
        valid = (z > 0.05) & (u >= -3.0) & (u < 227.0) & (v >= -3.0) & (v < 227.0)
        u, v, r_px = u[valid], v[valid], r_px[valid]
        if len(u) > 0:
            ui = np.round(u).astype(int)
            vi = np.round(v).astype(int)
            xs = ui[:, None] + _OFF5_X[None, :]
            ys = vi[:, None] + _OFF5_Y[None, :]
            dx = xs - u[:, None]
            dy = ys - v[:, None]
            hit = (dx * dx + dy * dy <= (r_px * r_px)[:, None]) & (xs >= 0) & (xs < 224) & (ys >= 0) & (ys < 224)
            mask[ys[hit], xs[hit]] = True
    if occ_mask is not None:
        mask &= (~occ_mask)
    return mask


def make_blade_frame(b, cfg_side):
    bx, by, zh0, zn, zf, zt, wn, wf, wt, tf, tt, rx, ry, rz = b
    R_cal = Rotation.from_euler('xyz', [rx, ry, rz]).as_matrix()
    piv_cal = np.array([0.0, 0.0, zn])
    off_cal = np.array([bx, by, 0.0]) + piv_cal
    tip_mid_hand = (np.array([0.0, 0.0, zt]) - piv_cal) @ R_cal.T + off_cal

    R_extra = Rotation.from_euler('xyz', [
        np.radians(cfg_side.get('rx_add', 0.0)),
        np.radians(cfg_side.get('ry_add', 0.0)),
        np.radians(cfg_side.get('rz_add', 0.0)),
    ]).as_matrix()
    R_blade = R_cal @ R_extra

    hx = 0.5 * wt * cfg_side.get('w_scale', 1.0)
    hy = 0.5 * tt + cfg_side.get('th_add', 0.005)
    hz = 0.035
    center_hand = tip_mid_hand + R_blade @ np.array([
        cfg_side.get('dx_add', 0.0),
        cfg_side.get('dy_add', 0.0),
        cfg_side.get('z_ext', 0.0) - hz,
    ])
    return center_hand, R_blade, (hx, hy, hz)


def simulate(robot_raw, mask0, calib, cfg, return_traj=False):
    lag = float(cfg.get('lag_frames', -1.0))
    robot = resample_robot_with_lag(robot_raw, lag)
    t_arr = robot['t']
    N_frames = len(t_arr)
    R_RL, t_RL = calib['R_RL'], calib['t_RL']
    bR, bL = calib['bR'], calib['bL']

    occs = compute_occluders(robot, calib)
    cR_h, RbR_h, extR = make_blade_frame(bR, cfg['R'])
    cL_h, RbL_h, extL = make_blade_frame(bL, cfg['L'])

    r_bead = float(cfg['r_bead'])
    r_vis = float(cfg['r_vis'])
    z_table = float(cfg['z_table'])
    pos = init_beads_from_mask(mask0, calib, r_bead=r_bead, z_table=z_table, occ0=occs[0])
    vel = np.zeros_like(pos)
    N_beads = len(pos)

    hr_w = robot['hand_right']
    Rr_w = robot['hand_rot_right']
    hl_w = robot['hand_left'] @ R_RL.T + t_RL[None, :]
    Rl_w = np.einsum('ij,njk->nik', R_RL, robot['hand_rot_left'])

    pR_w = hr_w + np.einsum('nij,j->ni', Rr_w, cR_h)
    BR_w = np.einsum('nij,jk->nik', Rr_w, RbR_h)
    pL_w = hl_w + np.einsum('nij,j->ni', Rl_w, cL_h)
    BL_w = np.einsum('nij,jk->nik', Rl_w, RbL_h)

    masks = np.zeros((N_frames, 224, 224), dtype=bool)
    masks[0] = render_beads_mask(pos, calib, r_vis=r_vis, occ_mask=occs[0])
    traj = np.zeros((N_frames, N_beads, 3), dtype=np.float32) if return_traj else None
    if return_traj and N_beads > 0:
        traj[0] = pos

    if N_beads == 0 or N_frames <= 1:
        for f in range(1, N_frames):
            masks[f] = render_beads_mask(pos, calib, r_vis=r_vis, occ_mask=occs[f])
        return (masks, traj, robot) if return_traj else masks

    substeps = int(cfg['substeps'])
    n_iters = int(cfg['n_iters'])
    diam = 2.0 * r_bead
    diam2 = diam * diam
    skin_pad = 0.45 * r_bead
    skin = diam + 2.0 * skin_pad
    skin_trig2 = (0.85 * skin_pad) ** 2
    g = 9.81
    mu_table = float(cfg['mu_table'])
    mu_bb = float(cfg['mu_bb'])
    mu_brush = float(cfg['mu_brush'])
    brush_comp = float(cfg['brush_comp'])
    bb_relax = float(cfg['bb_relax'])
    vel_damp = float(cfg['vel_damp'])

    pos_at_build = pos.copy()
    pairs = cKDTree(pos).query_pairs(skin, output_type='ndarray')
    z_floor = z_table + r_bead
    settled = True

    for f in range(N_frames - 1):
        dt_frame = float(t_arr[f + 1] - t_arr[f])
        if dt_frame <= 0.0:
            dt_frame = 0.1
        n_sub = substeps if dt_frame <= 0.15 else min(64, max(substeps, int(np.ceil(substeps * dt_frame / 0.1))))
        dt = dt_frame / n_sub

        dRR_rv = Rotation.from_matrix(BR_w[f + 1] @ BR_w[f].T).as_rotvec()
        dRL_rv = Rotation.from_matrix(BL_w[f + 1] @ BL_w[f].T).as_rotvec()
        prev_pR, prev_BR = pR_w[f], BR_w[f]
        prev_pL, prev_BL = pL_w[f], BL_w[f]

        lowR_0 = pR_w[f, 2] - (abs(BR_w[f, 2, 0]) * extR[0] + abs(BR_w[f, 2, 1]) * extR[1] + abs(BR_w[f, 2, 2]) * extR[2])
        lowR_1 = pR_w[f + 1, 2] - (abs(BR_w[f + 1, 2, 0]) * extR[0] + abs(BR_w[f + 1, 2, 1]) * extR[1] + abs(BR_w[f + 1, 2, 2]) * extR[2])
        lowL_0 = pL_w[f, 2] - (abs(BL_w[f, 2, 0]) * extL[0] + abs(BL_w[f, 2, 1]) * extL[1] + abs(BL_w[f, 2, 2]) * extL[2])
        lowL_1 = pL_w[f + 1, 2] - (abs(BL_w[f + 1, 2, 0]) * extL[0] + abs(BL_w[f + 1, 2, 1]) * extL[1] + abs(BL_w[f + 1, 2, 2]) * extL[2])
        r_low = min(lowR_0, lowR_1) < z_floor + 0.025
        l_low = min(lowL_0, lowL_1) < z_floor + 0.025

        for s in range(n_sub):
            alpha = (s + 1.0) / n_sub
            cur_pR = pR_w[f] + alpha * (pR_w[f + 1] - pR_w[f])
            cur_BR = Rotation.from_rotvec(alpha * dRR_rv).as_matrix() @ BR_w[f]
            cur_pL = pL_w[f] + alpha * (pL_w[f + 1] - pL_w[f])
            cur_BL = Rotation.from_rotvec(alpha * dRL_rv).as_matrix() @ BL_w[f]

            if settled and (not r_low) and (not l_low):
                prev_pR, prev_BR = cur_pR, cur_BR
                prev_pL, prev_BL = cur_pL, cur_BL
                continue

            pos_prev = pos.copy()
            vel[:, 2] -= g * dt
            vel *= vel_damp
            pos += vel * dt

            if np.max(np.sum((pos - pos_at_build) ** 2, axis=1)) > skin_trig2:
                pos_at_build = pos.copy()
                pairs = cKDTree(pos).query_pairs(skin, output_type='ndarray')

            any_brush = False
            for it in range(n_iters):
                if r_low:
                    hR = project_brush_contact(pos, pos_prev, cur_pR, cur_BR, prev_pR, prev_BR,
                                               extR, r_bead, compliance=brush_comp, mu_brush=mu_brush)
                    any_brush = any_brush or hR
                if l_low:
                    hL = project_brush_contact(pos, pos_prev, cur_pL, cur_BL, prev_pL, prev_BL,
                                               extL, r_bead, compliance=brush_comp, mu_brush=mu_brush)
                    any_brush = any_brush or hL

                if len(pairs) > 0:
                    i, j = pairs[:, 0], pairs[:, 1]
                    d = pos[j] - pos[i]
                    dist2 = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2]
                    coll = (dist2 < diam2) & (dist2 > 1e-14)
                    if np.any(coll):
                        ic, jc = i[coll], j[coll]
                        dc = d[coll]
                        dist = np.sqrt(dist2[coll])
                        n = dc / dist[:, None]
                        ov = (diam - dist) * (0.5 * bb_relax)
                        corr = ov[:, None] * n

                        dp_rel = (pos[jc] - pos_prev[jc]) - (pos[ic] - pos_prev[ic])
                        dp_t = dp_rel - np.sum(dp_rel * n, axis=1, keepdims=True) * n
                        dp_t_norm = np.sqrt(dp_t[:, 0]**2 + dp_t[:, 1]**2 + dp_t[:, 2]**2)
                        max_f = mu_bb * ov
                        f_corr = (np.minimum(0.5, max_f / (dp_t_norm + 1e-12)))[:, None] * dp_t

                        cnt = np.bincount(ic, minlength=N_beads) + np.bincount(jc, minlength=N_beads)
                        inv_ci = np.minimum(1.0, 1.5 / np.maximum(1.0, cnt[ic]))
                        inv_cj = np.minimum(1.0, 1.5 / np.maximum(1.0, cnt[jc]))

                        di = (-corr + f_corr) * inv_ci[:, None]
                        dj = (corr - f_corr) * inv_cj[:, None]
                        for ax in range(3):
                            pos[:, ax] += (np.bincount(ic, weights=di[:, ax], minlength=N_beads) +
                                           np.bincount(jc, weights=dj[:, ax], minlength=N_beads))

                pen_t = z_floor - pos[:, 2]
                on_t = pen_t > 0.0
                if np.any(on_t):
                    pos[on_t, 2] = z_floor
                    dxy = pos[on_t, :2] - pos_prev[on_t, :2]
                    dxy_norm = np.sqrt(dxy[:, 0] * dxy[:, 0] + dxy[:, 1] * dxy[:, 1])
                    max_fric = mu_table * pen_t[on_t]
                    scale = np.maximum(0.0, 1.0 - max_fric / (dxy_norm + 1e-12))
                    pos[on_t, :2] = pos_prev[on_t, :2] + dxy * scale[:, None]

                if it == 0 and (not any_brush) and settled:
                    break

            vel = (pos - pos_prev) / dt
            spd2 = vel[:, 0] * vel[:, 0] + vel[:, 1] * vel[:, 1] + vel[:, 2] * vel[:, 2]
            max_spd2 = float(np.max(spd2))
            fast = spd2 > 2.25
            if np.any(fast):
                vel[fast] *= (1.5 / np.sqrt(spd2[fast]))[:, None]
            settled = (not any_brush) and (max_spd2 < 1e-6) and (float(np.max(pos[:, 2])) < z_floor + 2e-4)

            prev_pR, prev_BR = cur_pR, cur_BR
            prev_pL, prev_BL = cur_pL, cur_BL

        masks[f + 1] = render_beads_mask(pos, calib, r_vis=r_vis, occ_mask=occs[f + 1])
        if return_traj:
            traj[f + 1] = pos

    return (masks, traj, robot) if return_traj else masks


# ---------------------------------------------------------------------------
# 3D MuJoCo OpenGL Rendering (--render)
# ---------------------------------------------------------------------------

def _backproject_to_plane(uv, z_plane, calib):
    fx, fy, cx, cy, k1 = float(calib['fx']), float(calib['fy']), float(calib['cx']), float(calib['cy']), float(calib['k1'])
    Rc, tc = calib['Rc'], calib['tc']
    cam_pos = -Rc.T @ tc
    pts = []
    for u, v in uv:
        xd, yd = (u - cx) / fx, (v - cy) / fy
        xn, yn = xd, yd
        for _ in range(5):
            rad = 1.0 + k1 * (xn * xn + yn * yn)
            xn, yn = xd / rad, yd / rad
        ray_w = Rc.T @ np.array([xn, yn, 1.0])
        pts.append(cam_pos + ((z_plane - cam_pos[2]) / ray_w[2]) * ray_w)
    return np.array(pts)


def _build_undistort_remap(calib, f_r=170.0, W_r=400, H_r=440):
    fx, fy, cx, cy, k1 = float(calib['fx']), float(calib['fy']), float(calib['cx']), float(calib['cy']), float(calib['k1'])
    vv, uu = np.mgrid[0:224, 0:224].astype(np.float64)
    xd, yd = (uu - cx) / fx, (vv - cy) / fy
    xn, yn = xd.copy(), yd.copy()
    for _ in range(5):
        rad = 1.0 + k1 * (xn * xn + yn * yn)
        xn, yn = xd / rad, yd / rad
    return (f_r * xn + 0.5 * W_r).astype(np.float32), (f_r * yn + 0.5 * H_r).astype(np.float32)


def _rot_to_quat_wxyz(R):
    q = Rotation.from_matrix(R).as_quat()
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def _segment_pose(p0, p1):
    mid = 0.5 * (p0 + p1)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    if L < 1e-6:
        return mid, 1e-4, np.eye(3)
    ez = d / L
    tmp = np.array([0.0, 0.0, 1.0]) if abs(ez[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    ex = np.cross(tmp, ez)
    ex /= np.linalg.norm(ex)
    ey = np.cross(ez, ex)
    return mid, L, np.column_stack([ex, ey, ez])


def _write_mp4(path, frames_rgb, fps=10):
    import imageio_ffmpeg
    H, W = frames_rgb[0].shape[:2]
    writer = imageio_ffmpeg.write_frames(
        path, (W, H), fps=fps, codec='libx264',
        pix_fmt_out='yuv420p', quality=None, output_params=['-crf', '20']
    )
    writer.send(None)
    for fr in frames_rgb:
        writer.send(np.ascontiguousarray(fr, dtype=np.uint8))
    writer.close()


def render_videos(out_dir, robot, traj, calib, cfg):
    if 'MUJOCO_GL' not in os.environ:
        os.environ['MUJOCO_GL'] = 'egl'
    import mujoco

    N_frames, N_beads, _ = traj.shape
    z_table = float(cfg['z_table'])
    r_bead = float(cfg['r_bead']) * 1.12
    Rc, tc = calib['Rc'], calib['tc']
    R_RL, t_RL = calib['R_RL'], calib['t_RL']
    bR, bL = calib['bR'], calib['bL']

    cam_pos = -Rc.T @ tc
    cam_quat = _rot_to_quat_wxyz(Rc.T @ np.diag([1.0, -1.0, -1.0]))

    novel_pos = np.array([0.86, -0.34, 0.54])
    novel_target = np.array([0.26, 0.28, 0.10])
    fwd = novel_target - novel_pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    novel_quat = _rot_to_quat_wxyz(np.column_stack([right, up, -fwd]))

    fx0, fy0, hw, hh, fyaw = calib['frame']
    Rf = Rotation.from_euler('z', float(fyaw)).as_matrix()
    fq = _rot_to_quat_wxyz(Rf)
    bar_th, bar_h = 0.0022, 0.0005
    frame_bars = []
    for name, loc, sz in [
        ('fr_top', [hh, 0.0, 0.0], [bar_th, hw + bar_th, bar_h]),
        ('fr_bot', [-hh, 0.0, 0.0], [bar_th, hw + bar_th, bar_h]),
        ('fr_l',   [0.0, hw, 0.0], [hh + bar_th, bar_th, bar_h]),
        ('fr_r',   [0.0, -hw, 0.0], [hh + bar_th, bar_th, bar_h]),
    ]:
        pw = Rf @ np.array(loc) + np.array([fx0, fy0, z_table + bar_h])
        frame_bars.append(
            f'<geom name="{name}" type="box" size="{sz[0]:.4f} {sz[1]:.4f} {sz[2]:.4f}" '
            f'pos="{pw[0]:.4f} {pw[1]:.4f} {pw[2]:.4f}" quat="{fq[0]:.5f} {fq[1]:.5f} {fq[2]:.5f} {fq[3]:.5f}" '
            f'rgba="0.06 0.08 0.10 1" contype="0" conaffinity="0"/>'
        )

    ym_pts = _backproject_to_plane(YM_UV, z_table + 0.0005, calib)
    ym_xml = [
        f'<geom name="ym{k}" type="box" size="0.016 0.016 0.0005" pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}" '
        f'rgba="0.96 0.94 0.45 1" contype="0" conaffinity="0"/>'
        for k, p in enumerate(ym_pts)
    ]

    p_base_R = np.array([-0.062, 0.020, z_table + 0.004])
    p_base_L = np.array([-0.046, 0.602, z_table + 0.004])
    mounts_xml = [
        f'<geom name="mount_R" type="box" size="0.050 0.072 0.004" pos="{p_base_R[0]:.4f} {p_base_R[1]:.4f} {p_base_R[2]:.4f}" rgba="0.12 0.13 0.15 1" contype="0" conaffinity="0"/>',
        f'<geom name="mount_L" type="box" size="0.050 0.095 0.004" pos="{p_base_L[0]:.4f} {p_base_L[1]:.4f} {p_base_L[2]:.4f}" rgba="0.12 0.13 0.15 1" contype="0" conaffinity="0"/>',
    ]
    for tag, pb, sy in [('R', p_base_R, 0.048), ('L', p_base_L, 0.065)]:
        for si, dy_s in enumerate((-sy, 0.0, sy)):
            mounts_xml.append(
                f'<geom name="scr_{tag}{si}" type="cylinder" size="0.0055 0.001" '
                f'pos="{pb[0]+0.036:.4f} {pb[1]+dy_s:.4f} {pb[2]+0.0045:.4f}" rgba="0.78 0.80 0.84 1" contype="0" conaffinity="0"/>'
            )

    arm_xml = []
    for s in ('R', 'L'):
        bristle_mat = "mat_bristle_R" if s == 'R' else "mat_bristle_L"
        arm_xml.extend([
            f'<geom name="base_{s}" type="cylinder" size="0.033 0.060" pos="0 0 -1" rgba="0.14 0.14 0.16 1" contype="0" conaffinity="0"/>',
            f'<geom name="sh_{s}" type="sphere" size="0.035" pos="0 0 -1" rgba="0.18 0.18 0.20 1" contype="0" conaffinity="0"/>',
            f'<geom name="ua_{s}" type="capsule" size="0.032 0.14" pos="0 0 -1" rgba="0.15 0.15 0.17 1" contype="0" conaffinity="0"/>',
            f'<geom name="el_{s}" type="sphere" size="0.038" pos="0 0 -1" rgba="0.18 0.18 0.20 1" contype="0" conaffinity="0"/>',
            f'<geom name="fa_{s}" type="capsule" size="0.028 0.12" pos="0 0 -1" rgba="0.14 0.14 0.16 1" contype="0" conaffinity="0"/>',
            f'<geom name="wr_{s}" type="cylinder" size="0.027 0.072" pos="0 0 -1" rgba="0.13 0.13 0.15 1" contype="0" conaffinity="0"/>',
            f'<geom name="ears_{s}" type="box" size="0.011 0.065 0.018" pos="0 0 -1" rgba="0.12 0.12 0.14 1" contype="0" conaffinity="0"/>',
            f'<geom name="yt_{s}" type="cylinder" size="0.016 0.028" pos="0 0 -1" rgba="0.95 0.85 0.10 1" contype="0" conaffinity="0"/>',
            f'<geom name="hnd_{s}" type="box" size="0.014 0.006 0.025" pos="0 0 -1" material="mat_wood" contype="0" conaffinity="0"/>',
            f'<geom name="flr_{s}" type="box" size="0.040 0.006 0.018" pos="0 0 -1" material="mat_wood" contype="0" conaffinity="0"/>',
            f'<geom name="fer_{s}" type="box" size="0.048 0.006 0.014" pos="0 0 -1" material="mat_metal" contype="0" conaffinity="0"/>',
            f'<geom name="bri_{s}" type="box" size="0.052 0.006 0.032" pos="0 0 -1" material="{bristle_mat}" contype="0" conaffinity="0"/>',
        ])

    rng = np.random.default_rng(42)
    beads_xml = [
        f'<geom name="bead_{i}" type="sphere" size="{r_bead:.5f}" pos="0 0 -1" '
        f'material="mat_bead_{int(rng.integers(0, 3))}" '
        f'contype="0" conaffinity="0"/>'
        for i in range(N_beads)
    ]

    f_r, W_r, H_r = 170.0, 400, 440
    fovy_cam = float(np.degrees(2.0 * np.arctan((0.5 * H_r) / f_r)))

    xml = f'''<mujoco>
  <visual>
    <quality numslices="8" numstacks="5" shadowsize="1024" offsamples="0"/>
    <global offwidth="{W_r}" offheight="{H_r}"/>
    <headlight diffuse="0.48 0.48 0.48" ambient="0.48 0.48 0.48" specular="0.10 0.10 0.10"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.82 0.88 0.92" rgb2="0.45 0.55 0.62" width="128" height="128"/>
    <material name="mat_table" rgba="0.06 0.37 0.45 1" specular="0.08" shininess="0.18"/>
    <material name="mat_metal" rgba="0.78 0.82 0.86 1" specular="0.85" shininess="0.80" emission="0.15"/>
    <material name="mat_wood" rgba="0.94 0.91 0.82 1" emission="0.22"/>
    <material name="mat_bristle_R" rgba="0.96 0.97 0.99 1" emission="0.26"/>
    <material name="mat_bristle_L" rgba="0.97 0.93 0.76 1" emission="0.24"/>
    <material name="mat_bead_0" rgba="0.96 0.02 0.12 1" specular="0.22" shininess="0.35" emission="0.22"/>
    <material name="mat_bead_1" rgba="0.91 0.01 0.10 1" specular="0.22" shininess="0.35" emission="0.20"/>
    <material name="mat_bead_2" rgba="0.99 0.03 0.14 1" specular="0.22" shininess="0.35" emission="0.22"/>
  </asset>
  <worldbody>
    <light pos="0.35 0.30 2.20" dir="0 0 -1" diffuse="0.07 0.07 0.07" specular="0.04 0.04 0.04" castshadow="true"/>
    <light pos="0.35 0.30 1.60" dir="0 0 -1" diffuse="0.32 0.32 0.32" specular="0.08 0.08 0.08" castshadow="false"/>
    <light pos="-0.20 0.70 1.20" dir="0.3 -0.3 -0.8" diffuse="0.18 0.18 0.18" castshadow="false"/>
    <light pos="0.90 0.00 1.20" dir="-0.4 0.3 -0.8" diffuse="0.16 0.16 0.16" castshadow="false"/>
    <light pos="0.35 0.30 0.02" dir="0 0 1" diffuse="0.22 0.22 0.22" castshadow="false"/>
    <camera name="recorded" pos="{cam_pos[0]:.5f} {cam_pos[1]:.5f} {cam_pos[2]:.5f}"
            quat="{cam_quat[0]:.6f} {cam_quat[1]:.6f} {cam_quat[2]:.6f} {cam_quat[3]:.6f}" fovy="{fovy_cam:.4f}"/>
    <camera name="novel" pos="{novel_pos[0]:.5f} {novel_pos[1]:.5f} {novel_pos[2]:.5f}"
            quat="{novel_quat[0]:.6f} {novel_quat[1]:.6f} {novel_quat[2]:.6f} {novel_quat[3]:.6f}" fovy="52"/>
    <geom name="table" type="box" size="1.5 1.5 0.02" pos="0.35 0.30 {z_table - 0.02:.5f}"
          material="mat_table" contype="0" conaffinity="0"/>
    {''.join(frame_bars)}
    {''.join(ym_xml)}
    {''.join(mounts_xml)}
    {''.join(arm_xml)}
    {''.join(beads_xml)}
  </worldbody>
</mujoco>'''

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    map_x, map_y = _build_undistort_remap(calib, f_r=f_r, W_r=W_r, H_r=H_r)

    bead_gid0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'bead_0') if N_beads > 0 else -1
    gids = {
        s: {nm: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f'{nm}_{s}')
            for nm in ('base', 'sh', 'ua', 'el', 'fa', 'wr', 'ears', 'yt', 'hnd', 'flr', 'fer', 'bri')}
        for s in ('R', 'L')
    }

    def update_arm(side, hand, rot, joints, b_params, R_base=None, t_base=None):
        q0, q1 = float(joints[0]), float(joints[1])
        base = np.array([0.0, 0.0, 0.0])
        sh = np.array([0.0, 0.0, FK_Z0])
        a1 = -q1 + FK_O1
        el = np.array([FK_L1 * np.cos(a1) * np.cos(q0), FK_L1 * np.cos(a1) * np.sin(q0), FK_Z0 + FK_L1 * np.sin(a1)])
        wc = hand - FK_D6 * rot[:, 2]
        if R_base is not None:
            base = R_base @ base + t_base
            sh = R_base @ sh + t_base
            el = R_base @ el + t_base
            wc = R_base @ wc + t_base
            hand_w = R_base @ hand + t_base
            rot_w = R_base @ rot
        else:
            hand_w, rot_w = hand, rot

        def set_g(nm, p, Rm, sz=None):
            gid = gids[side][nm]
            model.geom_pos[gid] = p
            model.geom_quat[gid] = _rot_to_quat_wxyz(Rm)
            data.geom_xpos[gid] = p
            data.geom_xmat[gid] = Rm.ravel()
            if sz is not None:
                model.geom_size[gid, :len(sz)] = sz

        bm, bL_len, bR_m = _segment_pose(base, sh)
        set_g('base', bm, bR_m, [0.033, 0.5 * bL_len])
        set_g('sh', sh, np.eye(3))
        um, uL, uR = _segment_pose(sh, el)
        set_g('ua', um, uR, [0.032, 0.5 * uL])
        set_g('el', el, np.eye(3))
        fm, fL, fR = _segment_pose(el, wc)
        set_g('fa', fm, fR, [0.028, 0.5 * fL])

        set_g('wr', hand_w + rot_w @ np.array([0.0, 0.0, -0.002]), rot_w)
        set_g('ears', hand_w + rot_w @ np.array([0.0, 0.0, 0.023]), rot_w)
        set_g('yt', hand_w + rot_w @ np.array([0.0, 0.0, 0.097]), rot_w)

        bx, by, zh0, zn, zf, zt, wn, wf, wt, tf, tt, rx, ry, rz = b_params
        R_loc = Rotation.from_euler('xyz', [rx, ry, rz]).as_matrix()
        piv = np.array([0.0, 0.0, zn])
        off = np.array([bx, by, 0.0]) + piv
        R_bw = rot_w @ R_loc

        def bc(zc):
            return hand_w + rot_w @ ((np.array([0.0, 0.0, zc]) - piv) @ R_loc.T + off)

        set_g('hnd', bc(0.5 * (zh0 + zn)), R_bw, [0.5 * wn, 0.5 * tf, 0.5 * max(0.01, zn - zh0)])
        set_g('flr', bc(0.5 * (zn + zf)), R_bw, [0.5 * (0.4 * wn + 0.6 * wf), 0.5 * tf, 0.5 * max(0.01, zf - zn)])
        set_g('fer', bc(zf - 0.005), R_bw, [0.5 * wf, 0.5 * tf + 0.001, 0.013])
        set_g('bri', bc(0.5 * (zf + zt)), R_bw, [0.5 * wt, 0.5 * tt, 0.5 * max(0.02, zt - zf)])

    ren_cam = mujoco.Renderer(model, height=H_r, width=W_r)
    ren_nov = mujoco.Renderer(model, height=288, width=288)
    cam_frames, nov_frames = [], []
    for k in range(N_frames):
        if N_beads > 0:
            model.geom_pos[bead_gid0:bead_gid0 + N_beads] = traj[k]
            data.geom_xpos[bead_gid0:bead_gid0 + N_beads] = traj[k]
        update_arm('R', robot['hand_right'][k], robot['hand_rot_right'][k], robot['joints_right'][k], bR)
        update_arm('L', robot['hand_left'][k], robot['hand_rot_left'][k], robot['joints_left'][k], bL, R_RL, t_RL)
        mujoco.mj_camlight(model, data)

        ren_cam.update_scene(data, camera='recorded')
        cam_frames.append(cv2.remap(ren_cam.render(), map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))

        ren_nov.update_scene(data, camera='novel')
        nov_frames.append(ren_nov.render().copy())

    ren_cam.close()
    ren_nov.close()
    _write_mp4(os.path.join(out_dir, 'camera.mp4'), cam_frames, fps=10)
    _write_mp4(os.path.join(out_dir, 'novel.mp4'), nov_frames, fps=10)


def main():
    parser = argparse.ArgumentParser(description='3D Granular Bead Sweeping Simulator')
    parser.add_argument('in_dir', help='Input directory containing first.png, mask_beads.png, robot.npz')
    parser.add_argument('out_dir', help='Output directory for masks.npz (and camera.mp4, novel.mp4 if --render)')
    parser.add_argument('--render', action='store_true', help='Also render camera.mp4 and novel.mp4')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    sub_dir = os.path.dirname(os.path.abspath(__file__))
    with np.load(os.path.join(sub_dir, 'params_calib.npz')) as calib_npz:
        calib = {k: calib_npz[k] for k in calib_npz.files}
    with open(os.path.join(sub_dir, 'params_physics.json'), 'r') as fp:
        cfg = json.load(fp)

    with np.load(os.path.join(args.in_dir, 'robot.npz')) as robot_npz:
        robot_raw = {k: robot_npz[k] for k in robot_npz.files}
    mask0 = cv2.imread(os.path.join(args.in_dir, 'mask_beads.png'), cv2.IMREAD_GRAYSCALE) > 127

    if args.render:
        masks, traj, robot_lag = simulate(robot_raw, mask0, calib, cfg, return_traj=True)
        np.savez_compressed(os.path.join(args.out_dir, 'masks.npz'), beads=masks.astype(bool))
        render_videos(args.out_dir, robot_lag, traj, calib, cfg)
    else:
        masks = simulate(robot_raw, mask0, calib, cfg, return_traj=False)
        np.savez_compressed(os.path.join(args.out_dir, 'masks.npz'), beads=masks.astype(bool))


if __name__ == '__main__':
    main()
