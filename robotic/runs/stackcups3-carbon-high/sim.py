"""Physics-based 3D MuJoCo simulator of the AgileX Piper cup-stacking scene.

Usage:
    python sim.py IN OUT [--render]
"""
import argparse
import os
import cv2
import imageio.v2 as iio
import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R


# Physical & geometric constants of the inverted disposable plastic cup (in metres)
RB_0 = 0.0428       # bottom contact radius at z = 0
RB_LIP = 0.0433     # rolled rim outer radius at z = 2.2 mm
H_LIP = 0.0022
RT_0 = 0.0298       # top radius below bevel
RT_BEV = 0.0292     # top beveled radius at z = H_CUP
H_CUP = 0.1031      # total cup height

# Precomputed circle table for fast 2D silhouette fitting
_ANGS48 = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
_CA48 = np.cos(_ANGS48)
_SA48 = np.sin(_ANGS48)


def _load_assets():
    here = os.path.dirname(os.path.abspath(__file__))
    return np.load(os.path.join(here, "assets.npz"))


def _project_points(Xw, fx, fy, cx, cy, R_wc, cam_pos):
    Xc = (Xw - cam_pos[None, :]) @ R_wc.T
    z = np.maximum(1e-4, Xc[:, 2])
    u = fx * (Xc[:, 0] / z) + cx - 0.5
    v = fy * (Xc[:, 1] / z) + cy - 0.5
    return np.column_stack([u, v])


def _backproject_to_z(u, v, z_world, fx, fy, cx, cy, R_wc, cam_pos):
    dc = np.array([(u + 0.5 - cx) / fx, (v + 0.5 - cy) / fy, 1.0])
    dw = R_wc.T @ dc
    s = (z_world - cam_pos[2]) / dw[2]
    return cam_pos + s * dw


def _render_cup_silhouette_2d(xc, yc, fx, fy, cx, cy, R_wc, cam_pos, z0=0.0):
    Xw = np.vstack([
        np.column_stack([xc + RB_LIP * _CA48, yc + RB_LIP * _SA48, np.full(48, z0)]),
        np.column_stack([xc + RT_0 * _CA48, yc + RT_0 * _SA48, np.full(48, z0 + H_CUP)]),
    ])
    uv = _project_points(Xw, fx, fy, cx, cy, R_wc, cam_pos).astype(np.float32)
    hull = cv2.convexHull(uv)
    mask = np.zeros((480, 640), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(hull).astype(np.int32), 1)
    return mask > 0


def estimate_initial_cups(first_bgr, mask_cups_bool, fx, fy, cx, cy, R_wc, cam_pos):
    """Fit 3D (x, y) positions of the three standing inverted cups on z = 0 to frame 0."""
    mc = mask_cups_bool.astype(bool)
    if not mc.any():
        return np.array([[0.35, 0.17], [0.28, 0.13], [0.35, 0.08]], dtype=np.float64)

    gray = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_blur = cv2.GaussianBlur(np.hypot(gx, gy), (5, 5), 1.2)

    ys, xs = np.nonzero(mc)
    step_px = max(1, len(xs) // 400)
    seed_3d = np.array([
        _backproject_to_z(u, v, 0.45 * H_CUP, fx, fy, cx, cy, R_wc, cam_pos)[:2]
        for u, v in zip(xs[::step_px], ys[::step_px])
    ])

    cells = set()
    for sx, sy in seed_3d:
        ix, iy = int(round(sx / 0.010)), int(round(sy / 0.010))
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                gx_c, gy_c = (ix + dx) * 0.010, (iy + dy) * 0.010
                if 0.05 <= gx_c <= 0.65 and -0.38 <= gy_c <= 0.38:
                    cells.add((ix + dx, iy + dy))

    cands = []
    for ix, iy in sorted(cells):
        x, y = ix * 0.010, iy * 0.010
        m = _render_cup_silhouette_2d(x, y, fx, fy, cx, cy, R_wc, cam_pos)
        area = int(m.sum())
        if area < 400:
            continue
        inter = int((m & mc).sum())
        if inter / area < 0.72:
            continue
        uv_top = _project_points(
            np.column_stack([x + RT_0 * _CA48, y + RT_0 * _SA48, np.full(48, H_CUP)]),
            fx, fy, cx, cy, R_wc, cam_pos,
        )
        tu = np.clip(np.round(uv_top[:, 0]).astype(int), 0, 639)
        tv = np.clip(np.round(uv_top[:, 1]).astype(int), 0, 479)
        rim_edge = float(grad_blur[tv, tu].mean())
        score_1 = inter - 2.5 * (area - inter) + 20.0 * rim_edge
        cands.append((score_1, x, y, m))

    cands.sort(key=lambda t: -t[0])
    nms = []
    for sc, x, y, m in cands:
        if all(np.hypot(x - nx, y - ny) > 0.042 for (_, nx, ny, _) in nms):
            nms.append((sc, x, y, m))
            if len(nms) >= 20:
                break

    rem = mc.copy()
    greedy_seeds = []
    for _ in range(3):
        best_g = None
        best_g_sc = -1e18
        for sc, x, y, m in cands:
            if any(np.hypot(x - gx0, y - gy0) < 2.0 * RB_LIP - 0.012 for (gx0, gy0) in greedy_seeds):
                continue
            gain = int((m & rem).sum()) - 2.0 * int((m & ~mc).sum())
            if gain > best_g_sc:
                best_g_sc = gain
                best_g = (sc, x, y, m)
        if best_g is not None:
            greedy_seeds.append((best_g[1], best_g[2]))
            rem = rem & (~best_g[3])
            if all(np.hypot(best_g[1] - nx, best_g[2] - ny) > 0.015 for (_, nx, ny, _) in nms):
                nms.append(best_g)

    best_iou = -1.0
    best_triple = None
    for min_dist in (2.0 * RB_LIP - 0.006, 2.0 * RB_LIP - 0.015, 0.045):
        n_nms = len(nms)
        for i in range(n_nms):
            _, xi, yi, mi = nms[i]
            for j in range(i + 1, n_nms):
                _, xj, yj, mj = nms[j]
                if np.hypot(xi - xj, yi - yj) < min_dist:
                    continue
                mij = mi | mj
                for k in range(j + 1, n_nms):
                    _, xk, yk, mk = nms[k]
                    if np.hypot(xi - xk, yi - yk) < min_dist or np.hypot(xj - xk, yj - yk) < min_dist:
                        continue
                    m_u = mij | mk
                    inter = int((m_u & mc).sum())
                    union = int(m_u.sum()) + int(mc.sum()) - inter
                    iou = inter / max(1, union)
                    if iou > best_iou:
                        best_iou = iou
                        best_triple = np.array([[xi, yi], [xj, yj], [xk, yk]], dtype=np.float64)
        if best_triple is not None:
            break

    if best_triple is None:
        while len(greedy_seeds) < 3:
            greedy_seeds.append((0.30 + 0.09 * len(greedy_seeds), 0.12))
        best_triple = np.array(greedy_seeds[:3], dtype=np.float64)

    dt_out = cv2.distanceTransform((~mc).astype(np.uint8), cv2.DIST_L2, 5)
    dt_in = cv2.distanceTransform(mc.astype(np.uint8), cv2.DIST_L2, 5)

    def cost_fn(xy_flat):
        xys = xy_flat.reshape(3, 2)
        mu = np.zeros((480, 640), dtype=bool)
        rim_bonus = 0.0
        for c_i in range(3):
            xc, yc = xys[c_i]
            mu |= _render_cup_silhouette_2d(xc, yc, fx, fy, cx, cy, R_wc, cam_pos)
            uv_top = _project_points(
                np.column_stack([xc + RT_0 * _CA48, yc + RT_0 * _SA48, np.full(48, H_CUP)]),
                fx, fy, cx, cy, R_wc, cam_pos,
            )
            tu = np.clip(np.round(uv_top[:, 0]).astype(int), 0, 639)
            tv = np.clip(np.round(uv_top[:, 1]).astype(int), 0, 479)
            rim_bonus += float(grad_blur[tv, tu].mean())
        xor_o = mu & (~mc)
        xor_i = mc & (~mu)
        loss = (
            float(dt_out[xor_o].sum() + dt_in[xor_i].sum())
            + 0.5 * float(xor_o.sum() + xor_i.sum())
            - 2.5 * rim_bonus
        )
        for a in range(3):
            for b in range(a + 1, 3):
                d = np.hypot(xys[a, 0] - xys[b, 0], xys[a, 1] - xys[b, 1])
                if d < 2.0 * RB_LIP - 0.001:
                    loss += 5e5 * (2.0 * RB_LIP - 0.001 - d) ** 2
        return loss

    res = minimize(
        cost_fn,
        best_triple.ravel(),
        method="Powell",
        options={"xtol": 1.5e-4, "ftol": 0.5, "maxiter": 35},
    )
    return res.x.reshape(3, 2)


def _build_clean_background(first_bgr, mask_cups_bool, fx, fy, cx, cy, R_wc, cam_pos):
    """Remove initial cups from first.png while preserving cloth grain, black frame, and floor edge."""
    mc = mask_cups_bool.astype(np.uint8)
    gray = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    is_dark_tape = gray < 75.0

    xs_e = np.linspace(-0.05, 0.60, 100)
    Xw_e = np.column_stack([xs_e, np.full_like(xs_e, 0.2734), np.zeros_like(xs_e)])
    uv_e = _project_points(Xw_e, fx, fy, cx, cy, R_wc, cam_pos)
    ab = np.polyfit(uv_e[:, 1], uv_e[:, 0], 1)
    vv, uu = np.mgrid[0:480, 0:640]
    off_table = uu > (ab[0] * vv + ab[1] - 1.5)

    hole = cv2.dilate(mc, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    hole = cv2.morphologyEx(hole, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)))
    inv = (1 - hole).astype(np.uint8)
    num, lbl, stats, _ = cv2.connectedComponentsWithStats(inv)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] < 5000:
            hole[lbl == i] = 1

    tape_guard = cv2.dilate(is_dark_tape.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0
    halo = cv2.dilate(hole, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))) > 0
    hole_full = ((hole > 0) | (halo & (~tape_guard))).astype(np.uint8)
    hole_full[off_table] = 0
    mc_3 = cv2.dilate(mc, np.ones((5, 5), np.uint8)) > 0
    hole_full[is_dark_tape & (~mc_3)] = 0

    cloth_mask = (hole_full == 0) & (~is_dark_tape) & (~off_table)
    med_bgr = (
        np.median(first_bgr[cloth_mask], axis=0).astype(np.uint8)
        if cloth_mask.any()
        else np.array([150, 152, 152], dtype=np.uint8)
    )
    src = first_bgr.copy()
    src[off_table] = med_bgr
    if (mc_3 & is_dark_tape).sum() < 80:
        src[is_dark_tape] = med_bgr
    inp = cv2.inpaint(src, hole_full, 15, cv2.INPAINT_TELEA)
    inp[hole_full == 0] = first_bgr[hole_full == 0]

    best_patch, best_std = None, 1e9
    for y0 in range(40, 380, 32):
        for x0 in range(20, 460, 32):
            if cloth_mask[y0 : y0 + 96, x0 : x0 + 96].mean() > 0.99:
                s = float(gray[y0 : y0 + 96, x0 : x0 + 96].std())
                if s < best_std:
                    best_std = s
                    best_patch = first_bgr[y0 : y0 + 96, x0 : x0 + 96].astype(np.float32)

    if best_patch is None:
        best_patch = np.full((96, 96, 3), med_bgr, dtype=np.float32)
        return inp, best_patch.astype(np.uint8)

    hi_patch = best_patch - cv2.GaussianBlur(best_patch, (17, 17), 4.5)
    hp_h = np.hstack([hi_patch, hi_patch[:, ::-1, :]])
    hp_hv = np.vstack([hp_h, hp_h[::-1, :, :]])
    tiled_hi = np.tile(hp_hv, (4, 5, 1))[:480, :640, :]

    alpha = cv2.GaussianBlur(hole_full.astype(np.float32), (13, 13), 3.0)[:, :, None]
    alpha[off_table] = 0.0
    low_inp = cv2.GaussianBlur(inp.astype(np.float32), (19, 19), 4.5)
    grain_w = np.clip((cv2.cvtColor(inp, cv2.COLOR_BGR2GRAY).astype(np.float32) - 65.0) / 30.0, 0.0, 1.0)[:, :, None]
    out = (1.0 - alpha) * first_bgr.astype(np.float32) + alpha * (low_inp + grain_w * tiled_hi)
    return np.clip(out, 0, 255).astype(np.uint8), best_patch.astype(np.uint8)


def _build_scene_textures(clean_bgr, patch_bgr, fx, fy, cx, cy, R_wc, cam_pos):
    """Project clean_bgr onto 3D table quad [-0.28, 0.68] x [-0.48, 0.2715] and generate floor tile texture."""
    X0, X1 = -0.28, 0.68
    Y0, Y1 = -0.48, 0.2715
    tex_sz = 1024

    ss = (np.arange(tex_sz) + 0.5) / tex_sz
    ts = (np.arange(tex_sz) + 0.5) / tex_sz
    TT, SS = np.meshgrid(ts, ss, indexing="ij")
    Xw = np.column_stack([(X0 + TT * (X1 - X0)).ravel(), (Y0 + SS * (Y1 - Y0)).ravel(), np.zeros(tex_sz * tex_sz)])
    uv = _project_points(Xw, fx, fy, cx, cy, R_wc, cam_pos)
    u_img = uv[:, 0].reshape(tex_sz, tex_sz).astype(np.float32)
    v_img = uv[:, 1].reshape(tex_sz, tex_sz).astype(np.float32)
    warped = cv2.remap(clean_bgr, u_img, v_img, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    ph_h = np.hstack([patch_bgr, patch_bgr[:, ::-1, :]])
    ph_hv = np.vstack([ph_h, ph_h[::-1, :, :]])
    canvas_bgr = np.tile(ph_hv, (7, 7, 1))[:tex_sz, :tex_sz, :].copy()
    ref_mean = clean_bgr[40:160, 30:180].astype(np.float32).mean(axis=(0, 1))
    canvas_bgr = np.clip(
        canvas_bgr.astype(np.float32) + (ref_mean - canvas_bgr.astype(np.float32).mean(axis=(0, 1))),
        0,
        255,
    ).astype(np.uint8)

    w_u = np.clip(np.minimum(u_img / 24.0, (639.5 - u_img) / 4.0), 0.0, 1.0)
    w_v = np.clip(np.minimum(v_img / 16.0, (479.5 - v_img) / 2.5), 0.0, 1.0)
    w_in = (w_u * w_v)[:, :, None]
    warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    base_dark = (v_img < 28.0) & (warped_gray < 75)
    base_dark_f = cv2.GaussianBlur(base_dark.astype(np.float32), (9, 9), 2.0)[:, :, None]
    w_in = w_in * (1.0 - base_dark_f)

    tbl_bgr = np.clip((1.0 - w_in) * canvas_bgr.astype(np.float32) + w_in * warped.astype(np.float32), 0, 255).astype(np.uint8)
    tbl_rgb = cv2.cvtColor(tbl_bgr, cv2.COLOR_BGR2RGB)

    strip = clean_bgr[:250, 585:]
    s_gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    tile_med_bgr = np.median(strip[s_gray > 110], axis=0) if (s_gray > 110).sum() > 20 else np.array([138, 148, 158])
    fl_rgb = np.ones((512, 512, 3), dtype=np.float32) * tile_med_bgr[::-1].astype(np.float32)[None, None, :]
    rng = np.random.RandomState(42)
    noise = cv2.GaussianBlur(rng.randn(512, 512).astype(np.float32) * 6.0, (15, 15), 4.0)
    fl_rgb = np.clip(fl_rgb + noise[:, :, None], 0, 255)
    for g in range(0, 512, 128):
        fl_rgb[max(0, g - 2) : min(512, g + 2), :, :] *= 0.42
        fl_rgb[:, max(0, g - 2) : min(512, g + 2), :] *= 0.42

    return tbl_rgb, fl_rgb.astype(np.uint8)


def _verts_to_str(verts):
    return " ".join(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}" for v in verts)


def _make_frustum_str(rings, n_sides=48):
    angs = np.linspace(0.0, 2.0 * np.pi, n_sides, endpoint=False)
    ca, sa = np.cos(angs), np.sin(angs)
    verts = np.vstack([np.column_stack([rv * ca, rv * sa, np.full(n_sides, zv)]) for zv, rv in rings])
    return _verts_to_str(verts)


def build_mjcf(cup_xys, assets):
    z2, x3, z3, x4, z4, xh, zh, ang4, ang6, r0_y = assets["fk_params"]
    p_cam = assets["cam_params"]
    fx, fy, cx, cy = p_cam[:4]
    R_wc = R.from_rotvec(p_cam[4:7]).as_matrix()
    cam_pos = p_cam[7:10]
    P1_b, P2_b = p_cam[10:13], p_cam[13:16]

    cam_x, cam_y = R_wc[0], -R_wc[1]
    px, py = 320.0 - cx, 240.0 - cy

    R0_mat = np.array([
        [np.sin(r0_y), 0.0, np.cos(r0_y)],
        [0.0, 1.0, 0.0],
        [-np.cos(r0_y), 0.0, np.sin(r0_y)],
    ])
    qx, qy, qz, qw = R.from_matrix(R0_mat).as_quat()
    hand_quat = f"{qw:.8f} {qx:.8f} {qy:.8f} {qz:.8f}"
    w4_str = f"{np.cos(ang4):.8f} 0 {np.sin(ang4):.8f}"
    w6_str = f"{np.cos(ang6):.8f} 0 {np.sin(ang6):.8f}"

    # Novel viewpoint (front-left 3/4 view clearly separating both bottom stacked cups, top cup, and full arm)
    nov_pos = np.array([0.80, -0.46, 0.42])
    nov_tgt = np.array([0.28, 0.03, 0.11])
    nov_fwd = nov_tgt - nov_pos
    nov_fwd /= np.linalg.norm(nov_fwd)
    nov_right = np.cross(nov_fwd, np.array([0.0, 0.0, 1.0]))
    nov_right /= np.linalg.norm(nov_right)
    nov_up = np.cross(nov_right, nov_fwd)

    # Cup outer geometry and two-zone radial wall compliance (stiff top closed base vs flexible thin lower skirt)
    z_crown = 0.060
    r_crown = RB_LIP + (RT_0 - RB_LIP) * ((z_crown - H_LIP) / (H_CUP - 0.0006 - H_LIP))
    cup_full_str = _make_frustum_str([(0.0, RB_0), (H_LIP, RB_LIP), (H_CUP - 0.0006, RT_0), (H_CUP, RT_BEV)], 48)
    crown_str = _make_frustum_str([(z_crown, r_crown), (H_CUP - 0.0006, RT_0), (H_CUP, RT_BEV)], 36)
    skirt_str = _make_frustum_str([(0.0, RB_0), (H_LIP, RB_LIP), (z_crown, r_crown)], 36)

    # Gripper pad & beveled lower tip geometry
    pad_x, pad_z, pad_sz_z = -0.005, 0.101, 0.019
    tip_bevel = 0.0010
    tip_z0 = pad_z + pad_sz_z
    tip_z1 = 0.1375
    tip_zc = 0.5 * (tip_z0 + tip_z1)
    tip_zh = 0.5 * (tip_z1 - tip_z0)

    b1_p = P1_b + np.array([-0.022, 0.0, -0.004])
    b2_p = P2_b + np.array([-0.022, 0.0, -0.004])
    X0, X1, Y0, Y1 = -0.28, 0.68, -0.48, 0.2715

    cup_bodies = ""
    for idx, (xc, yc) in enumerate(cup_xys):
        cup_bodies += f"""
        <body name="cup_{idx}" pos="{xc:.6f} {yc:.6f} 0.00005">
          <freejoint name="cup_{idx}_fj"/>
          <inertial pos="0 0 0.053" mass="0.010" diaginertia="1.55e-5 1.55e-5 1.30e-5"/>
          <geom name="cup_{idx}_vis" group="0" type="mesh" mesh="cup_full" material="cup_mat"
                contype="1" conaffinity="1" condim="6" friction="0.300 0.006 0.001" solref="0.006 1.0" solimp="0.90 0.98 0.002"/>
          <geom name="cup_{idx}_crown" group="3" type="mesh" mesh="cup_crown" rgba="1 1 1 0"
                contype="2" conaffinity="2" condim="6" friction="1.50 0.025 0.005" solref="0.006 1.0" solimp="0.85 0.97 0.003"/>
          <geom name="cup_{idx}_skirt" group="3" type="mesh" mesh="cup_skirt" rgba="1 1 1 0"
                contype="2" conaffinity="2" condim="6" friction="1.45 0.020 0.004" solref="0.026 1.0" solimp="0.55 0.85 0.010"/>
        </body>"""

    xml = f"""<mujoco model="agilex_piper_cups">
      <statistic center="0.26 0.0 0.12" extent="0.85"/>
      <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="25" noslip_iterations="3"/>
      <visual>
        <global offwidth="640" offheight="480"/>
        <quality shadowsize="4096"/>
        <map znear="0.04" zfar="6.0" shadowclip="1.0"/>
        <headlight ambient="0.0 0.0 0.0" diffuse="0.0 0.0 0.0" specular="0.0 0.0 0.0"/>
      </visual>
      <asset>
        <texture name="sky" type="skybox" builtin="gradient" rgb1="0.76 0.77 0.78" rgb2="0.62 0.63 0.64" width="256" height="256"/>
        <texture name="tbl_tex" type="2d" builtin="flat" rgb1="0.60 0.60 0.60" width="1024" height="1024"/>
        <texture name="fl_tex"  type="2d" builtin="flat" rgb1="0.58 0.56 0.53" width="512"  height="512"/>
        <material name="tbl_mat" texture="tbl_tex" emission="0.50" specular="0.02" shininess="0.05" reflectance="0.0"/>
        <material name="fl_mat"  texture="fl_tex"  texrepeat="10 10" emission="0.46" specular="0.06" shininess="0.2" reflectance="0.0"/>
        <material name="cup_mat" rgba="0.96 0.96 0.95 1" emission="0.32" specular="0.08" shininess="0.20"/>
        <material name="rob_blk" rgba="0.12 0.12 0.13 1" emission="0.02" specular="0.22" shininess="0.35"/>
        <material name="rs_silv" rgba="0.80 0.82 0.84 1" emission="0.16" specular="0.40" shininess="0.55"/>
        <mesh name="table_quad" inertia="shell"
              vertex="{X0} {Y0} -0.0003  {X0} {Y1} -0.0003  {X1} {Y1} -0.0003  {X1} {Y0} -0.0003"
              texcoord="0 0  1 0  1 1  0 1"
              face="0 3 2  0 2 1"/>
        <mesh name="cup_full"  vertex="{cup_full_str}"/>
        <mesh name="cup_crown" vertex="{crown_str}"/>
        <mesh name="cup_skirt" vertex="{skirt_str}"/>
        <mesh name="rs_mesh"   vertex="{_verts_to_str(assets['rs_verts'])}"/>
        <mesh name="usb_mesh"  vertex="{_verts_to_str(assets['usb_verts'])}"/>
        <mesh name="brk_mesh"  vertex="{_verts_to_str(assets['brk_verts'])}"/>
        <mesh name="lf_mesh"   vertex="{_verts_to_str(assets['lf_verts'])}"/>
        <mesh name="rf_mesh"   vertex="{_verts_to_str(assets['rf_verts'])}"/>
      </asset>
      <worldbody>
        <light pos="0.25 -0.05 1.55" dir="0.04 0.03 -1" diffuse="0.14 0.14 0.14" ambient="0.38 0.38 0.38" specular="0.12 0.12 0.12" castshadow="true"/>
        <light pos="0.75  0.35 1.15" dir="-0.3 -0.2 -1" diffuse="0.26 0.26 0.26" ambient="0.0 0.0 0.0" specular="0.08 0.08 0.08" castshadow="false"/>
        <light pos="0.55 -0.45 1.05" dir="-0.2  0.3 -1" diffuse="0.24 0.24 0.24" ambient="0.0 0.0 0.0" specular="0.08 0.08 0.08" castshadow="false"/>

        <camera name="main_cam" pos="{cam_pos[0]:.6f} {cam_pos[1]:.6f} {cam_pos[2]:.6f}"
                xyaxes="{cam_x[0]:.8f} {cam_x[1]:.8f} {cam_x[2]:.8f} {cam_y[0]:.8f} {cam_y[1]:.8f} {cam_y[2]:.8f}"
                resolution="640 480" sensorsize="640 480" focalpixel="{fx:.4f} {fy:.4f}" principalpixel="{px:.4f} {py:.4f}"/>
        <camera name="novel_cam" pos="{nov_pos[0]:.4f} {nov_pos[1]:.4f} {nov_pos[2]:.4f}"
                xyaxes="{nov_right[0]:.6f} {nov_right[1]:.6f} {nov_right[2]:.6f} {nov_up[0]:.6f} {nov_up[1]:.6f} {nov_up[2]:.6f}"
                fovy="48"/>

        <!-- Analytic table collision plane at z = 0 -->
        <geom name="table_col" group="3" type="plane" size="1.5 1.5 0.05" rgba="0.5 0.5 0.5 0"
              contype="1" conaffinity="1" condim="6" friction="0.180 0.005 0.001" solref="0.006 1.0" solimp="0.90 0.98 0.002"/>

        <!-- Visual 3D environment: textured table top, slab, legs, tiled floor -->
        <geom name="floor_vis"  group="0" type="plane" pos="0.25 0 -0.72" size="5.0 5.0 0.05" material="fl_mat" contype="0" conaffinity="0"/>
        <geom name="table_vis"  group="0" type="mesh" mesh="table_quad" material="tbl_mat" contype="0" conaffinity="0"/>
        <geom name="table_slab" group="0" type="box" pos="{0.5*(X0+X1):.4f} {0.5*(Y0+Y1):.4f} -0.022"
              size="{0.5*(X1-X0)-0.001:.4f} {0.5*(Y1-Y0)-0.001:.4f} 0.021" rgba="0.52 0.52 0.51 1" contype="0" conaffinity="0"/>
        <geom name="leg1" group="0" type="cylinder" pos="-0.22 -0.42 -0.37" size="0.022 0.35" rgba="0.22 0.22 0.23 1" contype="0" conaffinity="0"/>
        <geom name="leg2" group="0" type="cylinder" pos="-0.22  0.22 -0.37" size="0.022 0.35" rgba="0.22 0.22 0.23 1" contype="0" conaffinity="0"/>
        <geom name="leg3" group="0" type="cylinder" pos=" 0.62 -0.42 -0.37" size="0.022 0.35" rgba="0.22 0.22 0.23 1" contype="0" conaffinity="0"/>
        <geom name="leg4" group="0" type="cylinder" pos=" 0.62  0.22 -0.37" size="0.022 0.35" rgba="0.22 0.22 0.23 1" contype="0" conaffinity="0"/>

        <!-- Robot base plate -->
        <geom name="base_plate" group="0" type="box" pos="0.004 0.003 0.007" size="0.048 0.088 0.007" material="rob_blk" contype="0" conaffinity="0"/>
        <geom name="base_bolt"  group="0" type="cylinder" pos="0.042 0.015 0.015" size="0.0035 0.002" material="rs_silv" contype="0" conaffinity="0"/>
        <geom name="base_cyl"   group="0" type="cylinder" pos="0 0 0.055" size="0.041 0.045" material="rob_blk" contype="0" conaffinity="0"/>

        <!-- 6-DOF AgileX Piper Arm -->
        <body name="link1" pos="0 0 0" gravcomp="1">
          <inertial pos="0 0 0.06" mass="0.5" diaginertia="0.005 0.005 0.005"/>
          <joint name="j1" type="hinge" axis="0 0 1" armature="0.02" damping="2.0"/>
          <geom name="l1_vis" group="0" type="cylinder" pos="0 0 0.098" size="0.038 0.038" material="rob_blk" contype="0" conaffinity="0"/>
          <body name="link2" pos="0 0 {z2:.6f}" gravcomp="1">
            <inertial pos="-0.14 0 0.02" mass="0.5" diaginertia="0.005 0.005 0.005"/>
            <joint name="j2" type="hinge" axis="0 1 0" armature="0.02" damping="2.0"/>
            <geom name="j2_hub" group="0" type="cylinder" pos="0 0 0" euler="1.5708 0 0" size="0.041 0.039" material="rob_blk" contype="0" conaffinity="0"/>
            <geom name="l2_vis" group="0" type="capsule" fromto="0 0 0 {x3:.6f} 0 {z3:.6f}" size="0.034" material="rob_blk" contype="0" conaffinity="0"/>
            <body name="link3" pos="{x3:.6f} 0 {z3:.6f}" gravcomp="1">
              <inertial pos="0.12 0 0.02" mass="0.4" diaginertia="0.004 0.004 0.004"/>
              <joint name="j3" type="hinge" axis="0 1 0" armature="0.02" damping="2.0"/>
              <geom name="j3_hub" group="0" type="cylinder" pos="0 0 0" euler="1.5708 0 0" size="0.036 0.035" material="rob_blk" contype="0" conaffinity="0"/>
              <geom name="l3_vis" group="0" type="capsule" fromto="0 0 0 {x4:.6f} 0 {z4:.6f}" size="0.029" material="rob_blk" contype="0" conaffinity="0"/>
              <geom name="l3_col" group="3" type="capsule" fromto="0 0 0 {x4:.6f} 0 {z4:.6f}" size="0.026" rgba="0 0 0 0" contype="1" conaffinity="1"/>
              <body name="link4" pos="{x4:.6f} 0 {z4:.6f}" gravcomp="1">
                <inertial pos="0 0 0" mass="0.3" diaginertia="0.003 0.003 0.003"/>
                <joint name="j4" type="hinge" axis="{w4_str}" armature="0.01" damping="1.0"/>
                <body name="link5" pos="0 0 0" gravcomp="1">
                  <inertial pos="0 0 0" mass="0.3" diaginertia="0.003 0.003 0.003"/>
                  <joint name="j5" type="hinge" axis="0 1 0" armature="0.01" damping="1.0"/>
                  <geom name="l5_vis" group="0" type="cylinder" pos="0 0 0" euler="1.5708 0 0" size="0.031 0.031" material="rob_blk" contype="0" conaffinity="0"/>
                  <geom name="l5_led" group="0" type="sphere" pos="0.025 0.024 0.015" size="0.0022" rgba="0.2 0.95 0.35 1" contype="0" conaffinity="0"/>
                  <body name="link6" pos="0 0 0" gravcomp="1">
                    <inertial pos="0.04 0 0" mass="0.3" diaginertia="0.003 0.003 0.003"/>
                    <joint name="j6" type="hinge" axis="{w6_str}" armature="0.01" damping="1.0"/>
                    <body name="hand" pos="{xh:.6f} 0 {zh:.6f}" quat="{hand_quat}" gravcomp="1">
                      <geom name="l6_cyl"    group="0" type="cylinder" pos="0 0 -0.028" size="0.0305 0.042" material="rob_blk" contype="0" conaffinity="0"/>
                      <geom name="l6_label"  group="0" type="cylinder" pos="0 0 -0.008" size="0.0310 0.007" rgba="0.90 0.91 0.92 1" contype="0" conaffinity="0"/>
                      <geom name="grip_rail" group="0" type="box" pos="0 0 0.059" size="0.018 0.066 0.007" material="rob_blk" contype="0" conaffinity="0"/>
                      <geom name="rail_col"  group="3" type="box" pos="0 0 0.059" size="0.016 0.062 0.006" rgba="0 0 0 0" contype="1" conaffinity="1"/>
                      <geom name="cam_brk"   group="0" type="mesh" mesh="brk_mesh" material="rob_blk" contype="0" conaffinity="0"/>
                      <geom name="rs_cam"    group="0" type="mesh" mesh="rs_mesh"  material="rs_silv" contype="0" conaffinity="0"/>
                      <geom name="rs_col"    group="3" type="box" pos="-0.090 -0.028 0.005" size="0.014 0.042 0.014" rgba="0 0 0 0" contype="1" conaffinity="1"/>
                      <geom name="usb_plug"  group="0" type="mesh" mesh="usb_mesh" material="rob_blk" contype="0" conaffinity="0"/>
                      <geom name="bolt1"     group="0" type="cylinder" pos="{b1_p[0]:.4f} {b1_p[1]:.4f} {b1_p[2]:.4f}" euler="0 1.45 0" size="0.0060 0.0020" material="rs_silv" contype="0" conaffinity="0"/>
                      <geom name="bolt2"     group="0" type="cylinder" pos="{b2_p[0]:.4f} {b2_p[1]:.4f} {b2_p[2]:.4f}" euler="0 1.45 0" size="0.0060 0.0020" material="rs_silv" contype="0" conaffinity="0"/>

                      <body name="left_finger" pos="0 0 0" gravcomp="1">
                        <inertial pos="-0.004 -0.03 0.11" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
                        <joint name="jf_left" type="slide" axis="0 -1 0" range="0.0 0.06" armature="0.02" damping="12.0"/>
                        <geom name="lf_vis" group="0" type="mesh" mesh="lf_mesh" material="rob_blk" contype="0" conaffinity="0"/>
                        <geom name="lf_pad" group="3" type="box" pos="{pad_x:.4f} -0.003 {pad_z:.4f}" size="0.013 0.003 {pad_sz_z:.4f}" rgba="0 0 0 0"
                              contype="2" conaffinity="2" condim="6" friction="1.50 0.025 0.005" solref="0.006 1.0" solimp="0.85 0.97 0.003"/>
                        <geom name="lf_tip" group="3" type="box" pos="{pad_x:.4f} {-0.002-tip_bevel:.4f} {tip_zc:.4f}" size="0.008 0.002 {tip_zh:.4f}" rgba="0 0 0 0"
                              contype="2" conaffinity="2" condim="6" friction="1.60 0.025 0.005" solref="0.010 1.0" solimp="0.80 0.96 0.004"/>
                      </body>

                      <body name="right_finger" pos="0 0 0" gravcomp="1">
                        <inertial pos="-0.004 0.03 0.11" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
                        <joint name="jf_right" type="slide" axis="0 1 0" range="0.0 0.06" armature="0.02" damping="12.0"/>
                        <geom name="rf_vis" group="0" type="mesh" mesh="rf_mesh" material="rob_blk" contype="0" conaffinity="0"/>
                        <geom name="rf_pad" group="3" type="box" pos="{pad_x:.4f} 0.003 {pad_z:.4f}" size="0.013 0.003 {pad_sz_z:.4f}" rgba="0 0 0 0"
                              contype="2" conaffinity="2" condim="6" friction="1.50 0.025 0.005" solref="0.006 1.0" solimp="0.85 0.97 0.003"/>
                        <geom name="rf_tip" group="3" type="box" pos="{pad_x:.4f} {0.002+tip_bevel:.4f} {tip_zc:.4f}" size="0.008 0.002 {tip_zh:.4f}" rgba="0 0 0 0"
                              contype="2" conaffinity="2" condim="6" friction="1.60 0.025 0.005" solref="0.010 1.0" solimp="0.80 0.96 0.004"/>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>

        {cup_bodies}
      </worldbody>

      <actuator>
        <position name="act_j1" joint="j1" kp="25000" kv="250"/>
        <position name="act_j2" joint="j2" kp="25000" kv="250"/>
        <position name="act_j3" joint="j3" kp="25000" kv="250"/>
        <position name="act_j4" joint="j4" kp="15000" kv="150"/>
        <position name="act_j5" joint="j5" kp="15000" kv="150"/>
        <position name="act_j6" joint="j6" kp="12000" kv="120"/>
        <position name="act_fl" joint="jf_left"  kp="1700" kv="35" forcerange="-20 20"/>
        <position name="act_fr" joint="jf_right" kp="1700" kv="35" forcerange="-20 20"/>
      </actuator>
    </mujoco>"""
    return xml


def simulate(in_dir, out_dir, do_render=False):
    assets = _load_assets()
    p_cam = assets["cam_params"]
    fx, fy, cx, cy = p_cam[:4]
    R_wc = R.from_rotvec(p_cam[4:7]).as_matrix()
    cam_pos = p_cam[7:10]

    first_bgr = cv2.imread(os.path.join(in_dir, "first.png"), cv2.IMREAD_COLOR)
    mask_gray = cv2.imread(os.path.join(in_dir, "mask_cups.png"), cv2.IMREAD_GRAYSCALE)
    if first_bgr is None or mask_gray is None:
        raise FileNotFoundError(f"Missing first.png or mask_cups.png in {in_dir}")
    mask_cups = mask_gray > 127

    rob = np.load(os.path.join(in_dir, "robot.npz"))
    t_arr = rob["t"].astype(np.float64)
    joints = rob["joints"].astype(np.float64)
    gripper = rob["gripper"].astype(np.float64)
    n_frames = len(t_arr)

    cup_xys = estimate_initial_cups(first_bgr, mask_cups, fx, fy, cx, cy, R_wc, cam_pos)
    xml = build_mjcf(cup_xys, assets)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    if do_render:
        clean_bgr, patch_bgr = _build_clean_background(first_bgr, mask_cups, fx, fy, cx, cy, R_wc, cam_pos)
        tbl_rgb, fl_rgb = _build_scene_textures(clean_bgr, patch_bgr, fx, fy, cx, cy, R_wc, cam_pos)
        for tname, arr in (("tbl_tex", tbl_rgb), ("fl_tex", fl_rgb)):
            tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, tname)
            adr = int(model.tex_adr[tid])
            model.tex_data[adr : adr + arr.size] = arr.ravel()

    data.qpos[:6] = joints[0]
    g0 = float(np.clip(gripper[0], 0.0, 0.11)) * 0.5
    data.qpos[6:8] = g0
    data.ctrl[:6] = joints[0]
    data.ctrl[6:8] = g0
    mujoco.mj_forward(model, data)
    for _ in range(30):
        mujoco.mj_step(model, data)

    cup_geom_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"cup_{i}_vis") for i in range(3)]

    os.makedirs(out_dir, exist_ok=True)

    seg_renderer = mujoco.Renderer(model, height=480, width=640)
    seg_renderer.enable_segmentation_rendering()
    rgb_renderer = mujoco.Renderer(model, height=480, width=640) if do_render else None

    scene_opt = mujoco.MjvOption()
    scene_opt.geomgroup[:] = 0
    scene_opt.geomgroup[0] = 1

    cam_writer = None
    nov_writer = None
    if do_render:
        cam_writer = iio.get_writer(
            os.path.join(out_dir, "camera.mp4"),
            fps=10,
            codec="libx264",
            quality=8,
            pixelformat="yuv420p",
            macro_block_size=1,
        )
        nov_writer = iio.get_writer(
            os.path.join(out_dir, "novel.mp4"),
            fps=10,
            codec="libx264",
            quality=8,
            pixelformat="yuv420p",
            macro_block_size=1,
        )

    masks = np.zeros((n_frames, 480, 640), dtype=bool)
    geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)
    dt_sim = model.opt.timestep
    kv_kp = np.array([252.0 / 25000.0, 252.0 / 25000.0, 252.0 / 25000.0, 151.0 / 15000.0, 151.0 / 15000.0, 121.0 / 12000.0])

    if n_frames > 1:
        j_interp = PchipInterpolator(t_arr, joints, axis=0)
        g_interp = PchipInterpolator(t_arr, gripper)
        jd_interp = j_interp.derivative()
    else:
        j_interp = g_interp = jd_interp = None

    def capture_frame(idx):
        seg_renderer.update_scene(data, camera="main_cam", scene_option=scene_opt)
        seg = seg_renderer.render()
        masks[idx] = (seg[:, :, 1] == geom_type) & np.isin(seg[:, :, 0], cup_geom_ids)
        if do_render:
            rgb_renderer.update_scene(data, camera="main_cam", scene_option=scene_opt)
            cam_writer.append_data(rgb_renderer.render().copy())
            rgb_renderer.update_scene(data, camera="novel_cam", scene_option=scene_opt)
            nov_writer.append_data(rgb_renderer.render().copy())

    capture_frame(0)
    cur_t = float(t_arr[0])

    for f_idx in range(1, n_frames):
        target_t = float(t_arr[f_idx])
        if target_t > cur_t:
            n_steps = max(1, int(round((target_t - cur_t) / dt_sim)))
            for s in range(1, n_steps + 1):
                ts = cur_t + (target_t - cur_t) * (s / n_steps)
                data.ctrl[:6] = j_interp(ts) + kv_kp * jd_interp(ts)
                gd = float(np.clip(g_interp(ts), 0.0, 0.11)) * 0.5
                data.ctrl[6:8] = gd
                mujoco.mj_step(model, data)
            cur_t = target_t
        capture_frame(f_idx)

    seg_renderer.close()
    if do_render:
        rgb_renderer.close()
        cam_writer.close()
        nov_writer.close()

    np.savez_compressed(os.path.join(out_dir, "masks.npz"), cups=masks)


def main():
    parser = argparse.ArgumentParser(description="Simulate AgileX Piper cup stacking.")
    parser.add_argument("in_dir", help="Input directory with first.png, mask_cups.png, robot.npz")
    parser.add_argument("out_dir", help="Output directory for masks.npz (and camera.mp4, novel.mp4)")
    parser.add_argument("--render", action="store_true", help="Render camera.mp4 and novel.mp4")
    args = parser.parse_args()
    simulate(args.in_dir, args.out_dir, do_render=args.render)


if __name__ == "__main__":
    main()
