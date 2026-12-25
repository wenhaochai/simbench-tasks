"""Physical MuJoCo simulator for the YAM robot pea-scooping scene.

Usage:
    python sim.py IN OUT [--render]
"""
import argparse
import os

# Force single-thread execution and headless EGL rendering before importing libraries
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MESA_SHADER_CACHE_DISABLE", "true")
os.environ["LP_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import cv2
import imageio_ffmpeg
import mujoco
import numpy as np


# Calibrated pinhole camera (640x480) in the YAM arm base frame (meters, Z=0 is robot mounting plane)
F_CAM = 510.078
CX_CAM = 320.0
CY_CAM = 240.0
RC_CAM = np.array([
    [-0.03466,  0.99912, -0.02384],
    [ 0.89094,  0.02008, -0.45369],
    [-0.45281, -0.03696, -0.89084],
], dtype=np.float64)
CAM_POS = np.array([0.71475, 0.26385, 0.52114], dtype=np.float64)
TC_CAM = -RC_CAM @ CAM_POS

# Calibrated 5-vertex symmetric kite-pyramid scoop in the robot hand frame (at gripper=0)
# 0: tip (front spout), 1: negY (left wing), 2: posY (right wing), 3: bot (deep apex), 4: back (rear mount)
V5_SCOOP = np.array([
    [ 0.15132,  0.00400, -0.02693],
    [ 0.03522, -0.05969, -0.02878],
    [ 0.03511,  0.06712, -0.03408],
    [ 0.03470,  0.00137, -0.08748],
    [-0.02017,  0.00358, -0.03357],
], dtype=np.float64)

# Reference Case 1 region centroids (u, v) in pixels for automatic per-video container translation
BOX_REF_UV = np.array([82.5, 155.1], dtype=np.float64)
TRAY_REF_UV = np.array([312.0, 167.0], dtype=np.float64)


def px_to_z(u, v, z_plane):
    """Back-project pixel (u, v) onto horizontal plane Z = z_plane in robot base frame."""
    dc = np.array([(u - CX_CAM) / F_CAM, (v - CY_CAM) / F_CAM, 1.0], dtype=np.float64)
    dw = RC_CAM.T @ dc
    t = (z_plane - CAM_POS[2]) / dw[2]
    return CAM_POS + t * dw


def proj_world(pts_w):
    """Project 3D points (N, 3) in robot base frame to pixel coordinates (N, 2)."""
    pts_w = np.atleast_2d(pts_w)
    vc = (pts_w @ RC_CAM.T) + TC_CAM[None, :]
    u = F_CAM * (vc[:, 0] / vc[:, 2]) + CX_CAM
    v = F_CAM * (vc[:, 1] / vc[:, 2]) + CY_CAM
    return np.stack([u, v], axis=1)


def split_regions(region_bool):
    """Split region.png into (box_mask, tray_mask) and their pixel centroids."""
    nl, lbl, stats, centroids = cv2.connectedComponentsWithStats(region_bool.astype(np.uint8))
    if nl <= 2:
        # Fallback left/right split at u = 200
        box_m = region_bool.copy()
        box_m[:, 200:] = False
        tray_m = region_bool.copy()
        tray_m[:, :200] = False
        ys_b, xs_b = np.where(box_m)
        ys_t, xs_t = np.where(tray_m)
        b_uv = np.array([xs_b.mean(), ys_b.mean()]) if len(xs_b) else BOX_REF_UV.copy()
        t_uv = np.array([xs_t.mean(), ys_t.mean()]) if len(xs_t) else TRAY_REF_UV.copy()
        return box_m, tray_m, b_uv, t_uv

    # Pick the two largest foreground components
    areas = stats[1:, cv2.CC_STAT_AREA]
    top2 = 1 + np.argsort(areas)[-2:]
    c_a, c_b = top2[0], top2[1]
    if centroids[c_a, 0] < centroids[c_b, 0]:
        b_id, t_id = c_a, c_b
    else:
        b_id, t_id = c_b, c_a
    return (lbl == b_id), (lbl == t_id), centroids[b_id], centroids[t_id]


def make_birch_texture_png(first_bgr):
    """Extract a clean birch plywood texture from first.png in memory (PNG bytes)."""
    # Use knot-free birch veneer strip from center-bottom of first.png
    patch = first_bgr[270:390, 295:435].copy()
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (25, 25), 0)
    spots = (np.abs(gray.astype(np.float32) - blur.astype(np.float32)) > 9.0).astype(np.uint8) * 255
    spots = cv2.dilate(spots, np.ones((7, 7), np.uint8))
    clean = cv2.inpaint(patch, spots, 7, cv2.INPAINT_TELEA)
    top = np.hstack([clean, cv2.flip(clean, 1)])
    tiled = np.vstack([top, cv2.flip(top, 0)])
    tex_bgr = cv2.resize(tiled, (512, 512), interpolation=cv2.INTER_LINEAR)
    tex_bgr = np.clip(tex_bgr.astype(np.float32) * 1.03, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", tex_bgr)
    return buf.tobytes() if ok else None


def plan_initial_peas(box_mask, tray_mask, mask_peas, db_xy, dt_xy, r_mean=0.00728, seed=42):
    """Fit the initial 3D particle set to first-frame mask_peas.png."""
    rng = np.random.default_rng(seed)
    bx0, bx1 = 0.226 + db_xy[0], 0.468 + db_xy[0]
    by0, by1 = -0.114 + db_xy[1], 0.046 + db_xy[1]
    bz_flr = -0.042

    tx0, tx1 = 0.242 + dt_xy[0], 0.439 + dt_xy[0]
    ty0, ty1 = 0.153 + dt_xy[1], 0.296 + dt_xy[1]
    tz_flr = -0.020

    # Determine initial box fill level from mask_peas inside box_mask
    box_area = max(1, int(box_mask.sum()))
    box_pea_px = int((mask_peas & box_mask).sum())
    box_fill_frac = box_pea_px / box_area

    # Standard full box has 10 layers (settles to z_98 ~ +0.038 m); scale if box starts noticeably depleted
    if box_fill_frac < 0.02:
        n_layers = 0
    elif box_fill_frac >= 0.90:
        n_layers = 10
    else:
        n_layers = max(4, int(round(10 * (0.4 + 0.6 * box_fill_frac))))

    r_max = r_mean * 1.08
    sp = 2.0 * r_max + 0.0004
    margin = r_max + 0.0018
    xs0 = np.arange(bx0 + margin, bx1 - margin, sp)
    ys0 = np.arange(by0 + margin, by1 - margin, sp)

    pts, rads, quats = [], [], []
    for iz in range(n_layers):
        z = bz_flr + r_max + 0.001 + iz * (sp * 0.88)
        ox = 0.45 * sp if (iz % 2) else 0.0
        oy = 0.45 * sp if (iz % 2) else 0.0
        for y in ys0:
            for x in xs0:
                px = x + ox + rng.uniform(-0.00015, 0.00015)
                py = y + oy + rng.uniform(-0.00015, 0.00015)
                if px > bx1 - margin or py > by1 - margin:
                    continue
                pts.append([px, py, z])
                rads.append(rng.uniform(r_mean * 0.92, r_mean * 1.08))
                q = rng.normal(size=4)
                q /= np.linalg.norm(q)
                quats.append(q)

    # Also support test cases that start with peas already in the Red Tray!
    tray_peas_mask = mask_peas & tray_mask
    n_tray_px = int(tray_peas_mask.sum())
    if n_tray_px > 80:
        n_tray_layers = 2 if n_tray_px >= 5500 else 1
        txs = np.arange(tx0 + margin, tx1 - margin, sp)
        tys = np.arange(ty0 + margin, ty1 - margin, sp)
        dil = cv2.dilate(tray_peas_mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        for tl in range(n_tray_layers):
            zc = tz_flr + r_mean + tl * (sp * 0.86)
            ox = 0.45 * sp if tl else 0.0
            cand = np.array([[x + ox, y + ox, zc] for y in tys for x in txs
                             if (x + ox <= tx1 - margin and y + ox <= ty1 - margin)], dtype=np.float64)
            if len(cand) > 0:
                uv = np.round(proj_world(cand)).astype(int)
                in_img = (uv[:, 0] >= 0) & (uv[:, 0] < 640) & (uv[:, 1] >= 0) & (uv[:, 1] < 480)
                for idx_c, ok_c in enumerate(in_img):
                    if ok_c and dil[uv[idx_c, 1], uv[idx_c, 0]]:
                        pts.append(cand[idx_c].tolist())
                        rads.append(rng.uniform(r_mean * 0.92, r_mean * 1.08))
                        q = rng.normal(size=4)
                        q /= np.linalg.norm(q)
                        quats.append(q)

    return (
        np.array(pts, dtype=np.float64).reshape(-1, 3),
        np.array(rads, dtype=np.float64).reshape(-1),
        np.array(quats, dtype=np.float64).reshape(-1, 4),
    )


def build_scene_xml(db_xy, dt_xy, pts, rads, quats, has_tex=False, do_render=False,
                    rho_solid=1255.0, ecc=0.150, mu_pea=0.46, scoop_mu=0.190,
                    tray_mu=0.22, dt_phys=0.005):
    """Construct MuJoCo XML for the YAM robot, hollow 4-wall scoop, containers, props, and peas."""
    fovy_deg = 2.0 * np.rad2deg(np.arctan(240.0 / F_CAM))
    x_ax = RC_CAM[0]
    y_ax = -RC_CAM[1]

    # Hollow 4-triangle pyramid scoop with beveled leading edges (1.2mm rim, 3.8mm base)
    v_thick = {0: 0.0012, 1: 0.0014, 2: 0.0014, 3: 0.0038, 4: 0.0032}
    mouth_center = 0.25 * (V5_SCOOP[0] + V5_SCOOP[1] + V5_SCOOP[2] + V5_SCOOP[4])
    wall_defs = [
        ("wall_fl", 3, 1, 0),
        ("wall_fr", 3, 0, 2),
        ("wall_bl", 3, 4, 1),
        ("wall_br", 3, 2, 4),
    ]
    mesh_assets, scoop_geoms, out_normals = [], [], {}
    for wname, ia, ib, ic in wall_defs:
        A, B, C = V5_SCOOP[ia], V5_SCOOP[ib], V5_SCOOP[ic]
        n = np.cross(B - A, C - A)
        n /= np.linalg.norm(n)
        if np.dot(n, mouth_center - A) > 0:
            n = -n
        out_normals[wname] = n
        A2, B2, C2 = A + v_thick[ia] * n, B + v_thick[ib] * n, C + v_thick[ic] * n
        v_str = " ".join(f"{x:.6f}" for x in np.vstack([A, B, C, A2, B2, C2]).ravel())
        mesh_assets.append(f'<mesh name="{wname}" vertex="{v_str}"/>')
        scoop_geoms.append(
            f'<geom name="{wname}_g" type="mesh" mesh="{wname}" rgba="0.13 0.17 0.16 1" '
            f'priority="1" condim="3" friction="{scoop_mu}" solref="0.014 1.0" solimp="0.95 0.99 0.001"/>'
        )

    seams = [
        (3, 0, "wall_fl", "wall_fr"),
        (3, 1, "wall_fl", "wall_bl"),
        (3, 2, "wall_fr", "wall_br"),
        (3, 4, "wall_bl", "wall_br"),
    ]
    for ia, ib, w1, w2 in seams:
        nb = out_normals[w1] + out_normals[w2]
        nb /= np.linalg.norm(nb)
        r_s = 0.0011 if ib == 0 else 0.0015
        p1, p2 = V5_SCOOP[ia] + r_s * nb, V5_SCOOP[ib] + r_s * nb
        scoop_geoms.append(
            f'<geom type="capsule" fromto="{p1[0]:.5f} {p1[1]:.5f} {p1[2]:.5f} {p2[0]:.5f} {p2[1]:.5f} {p2[2]:.5f}" '
            f'size="{r_s:.4f}" rgba="0.13 0.17 0.16 1" priority="1" condim="3" friction="{scoop_mu}"/>'
        )
    vb = V5_SCOOP[4]
    # Single white curved gripper finger adapter + 2 bolts clamping the scoop tab
    scoop_geoms.append(
        f'<geom name="wrist_tab" type="box" pos="{vb[0]-0.018:.5f} {vb[1]:.5f} {vb[2]+0.016:.5f}" '
        f'size="0.020 0.012 0.016" rgba="0.90 0.90 0.92 1" priority="1" condim="3" friction="{scoop_mu}"/>'
    )
    scoop_geoms.append(
        f'<geom type="cylinder" pos="{vb[0]-0.010:.5f} {vb[1]:.5f} {vb[2]+0.010:.5f}" euler="0 90 0" '
        f'size="0.0035 0.014" rgba="0.72 0.74 0.76 1" group="1" contype="0" conaffinity="0"/>'
    )

    # White Box 3D coordinates
    bx0, bx1 = 0.226 + db_xy[0], 0.468 + db_xy[0]
    by0, by1 = -0.114 + db_xy[1], 0.046 + db_xy[1]
    bz_flr, bz_top = -0.042, 0.068
    bcx, bcy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
    bhx, bhy = 0.5 * (bx1 - bx0), 0.5 * (by1 - by0)
    bhz, bcz = 0.5 * (bz_top - bz_flr), 0.5 * (bz_top + bz_flr)
    tw_b = 0.006

    # Red Tray 3D coordinates (sloped inner walls)
    tx0, tx1 = 0.242 + dt_xy[0], 0.439 + dt_xy[0]
    ty0, ty1 = 0.153 + dt_xy[1], 0.296 + dt_xy[1]
    tz_flr, tz_top = -0.020, 0.010
    tcx, tcy = 0.5 * (tx0 + tx1), 0.5 * (ty0 + ty1)
    thx, thy = 0.5 * (tx1 - tx0), 0.5 * (ty1 - ty0)
    thz, tcz = 0.5 * (tz_top - tz_flr), 0.5 * (tz_top + tz_flr)
    tw_t = 0.004

    # Slightly oval capsule peas (eccentricity 0.15 -> ~1.30:1 aspect ratio, volume equal to sphere of radius r)
    pea_xmls = []
    vol_scale = (1.0 / (1.0 + 1.5 * ecc)) ** (1.0 / 3.0)
    for i, ((px, py, pz), r, q) in enumerate(zip(pts, rads, quats)):
        mass = rho_solid * (4.0 / 3.0) * np.pi * (r ** 3)
        iner = 0.4 * mass * (r ** 2)
        hl = ecc * r
        rc = r * vol_scale
        r_vis = rc * 1.15
        g_col = 0.61 + 0.08 * ((i * 37) % 11) / 10.0
        r_col = 0.82 + 0.08 * ((i * 53) % 11) / 10.0
        b_col = 0.30 + 0.06 * ((i * 29) % 11) / 10.0
        pea_xmls.append(
            f'<body name="pea_{i}" pos="{px:.5f} {py:.5f} {pz:.5f}" quat="{q[0]:.4f} {q[1]:.4f} {q[2]:.4f} {q[3]:.4f}" sleep="auto">'
            f'<freejoint/>'
            f'<inertial pos="0 0 0" mass="{mass:.7f}" diaginertia="{iner:.9e} {iner:.9e} {iner:.9e}"/>'
            f'<geom name="pcol_{i}" type="capsule" fromto="{-hl:.5f} 0 0 {hl:.5f} 0 0" size="{rc:.5f}" group="2" '
            f'condim="3" friction="{mu_pea}" solref="0.014 1.0" solimp="0.94 0.99 0.001"/>'
            f'<geom name="pvis_{i}" type="capsule" fromto="{-hl:.5f} 0 0 {hl:.5f} 0 0" size="{r_vis:.5f}" group="0" '
            f'contype="0" conaffinity="0" rgba="{r_col:.2f} {g_col:.2f} {b_col:.2f} 1"/>'
            f'</body>'
        )

    tex_asset = ""
    table_mat_attr = 'rgba="0.72 0.57 0.46 1"'
    if has_tex:
        tex_asset = (
            '<texture name="wood_tex" type="2d" file="birch.png"/>'
            '<material name="wood_mat" texture="wood_tex" texrepeat="2 2" specular="0.06" shininess="0.2"/>'
        )
        table_mat_attr = 'material="wood_mat"'

    shadow_sz = 512 if do_render else 64
    cast_sh = "true" if do_render else "false"

    xml = f"""
    <mujoco model="yam_pea_sim">
      <option timestep="{dt_phys}" gravity="0 0 -9.81" integrator="implicitfast"
              solver="PGS" cone="elliptic" iterations="15">
        <flag sleep="enable"/>
      </option>
      <visual>
        <headlight ambient="0.38 0.37 0.35" diffuse="0.52 0.50 0.47" specular="0.10 0.10 0.10"/>
        <global offwidth="640" offheight="480"/>
        <quality offsamples="0" shadowsize="{shadow_sz}" numslices="14" numstacks="6"/>
      </visual>
      <asset>
        {tex_asset}
        {"".join(mesh_assets)}
      </asset>
      <worldbody>
        <light pos="0.34 0.22 0.88" dir="-0.05 -0.08 -0.99" diffuse="0.62 0.59 0.54" specular="0.12 0.12 0.12" castshadow="{cast_sh}"/>
        <camera name="rec" pos="{CAM_POS[0]:.6f} {CAM_POS[1]:.6f} {CAM_POS[2]:.6f}"
                xyaxes="{x_ax[0]:.6f} {x_ax[1]:.6f} {x_ax[2]:.6f} {y_ax[0]:.6f} {y_ax[1]:.6f} {y_ax[2]:.6f}"
                fovy="{fovy_deg:.6f}"/>
        <!-- Elevated 3/4 side-front novel view keeping arm, scoop, white box, red tray, and pouring arc fully framed -->
        <camera name="novel" pos="0.700 0.640 0.415"
                xyaxes="-0.75176 0.65944 0.00000 -0.25845 -0.29463 0.92000" fovy="53"/>

        <!-- Dark optical table base & Birch plywood workspace board -->
        <geom type="box" pos="0.30 0.15 -0.066" size="1.80 1.80 0.008" rgba="0.11 0.12 0.11 1" group="1" contype="0" conaffinity="0"/>
        <geom name="table" type="box" pos="0.335 0.185 -0.053" size="0.285 0.345 0.005"
              {table_mat_attr} condim="3" friction="0.45"/>
        <!-- Corrugated cardboard front trim of plywood board -->
        <geom type="box" pos="0.622 0.185 -0.054" size="0.003 0.345 0.005" rgba="0.34 0.25 0.17 1" group="1" contype="0" conaffinity="0"/>

        <!-- Back & front 80/20 silver aluminum extrusion rails -->
        <geom type="box" pos="0.015 0.06 -0.024" size="0.024 0.27 0.024" rgba="0.62 0.64 0.66 1" group="1" contype="0" conaffinity="0"/>
        <geom type="box" pos="0.015 0.00 -0.002" size="0.045 0.065 0.003" rgba="0.12 0.12 0.13 1" group="1" contype="0" conaffinity="0"/>
        <geom type="box" pos="0.695 0.05 -0.050" size="0.018 0.26 0.012" rgba="0.64 0.66 0.68 1" group="1" contype="0" conaffinity="0"/>

        <!-- Static lab props on right side of workspace (HX711 scale electronics cardboard box, wires, weight discs) -->
        <geom type="box" pos="0.31 0.44 -0.016" size="0.105 0.055 0.032" euler="0 0 -4" rgba="0.54 0.44 0.32 1" group="1" contype="0" conaffinity="0"/>
        <geom type="cylinder" pos="0.14 0.42 -0.044" size="0.068 0.005" rgba="0.16 0.18 0.15 1" group="1" contype="0" conaffinity="0"/>
        <geom type="cylinder" pos="0.50 0.48 -0.043" size="0.082 0.006" rgba="0.15 0.17 0.14 1" group="1" contype="0" conaffinity="0"/>
        <geom type="cylinder" pos="0.50 0.48 -0.036" size="0.014 0.002" rgba="0.68 0.55 0.44 1" group="1" contype="0" conaffinity="0"/>
        <geom type="capsule" fromto="{tcx:.3f} {ty1:.3f} -0.038 0.32 0.385 -0.025" size="0.0015" rgba="0.22 0.22 0.24 1" group="1" contype="0" conaffinity="0"/>
        <geom type="capsule" fromto="{tcx+0.02:.3f} {ty1:.3f} -0.038 0.34 0.385 -0.027" size="0.0015" rgba="0.35 0.32 0.30 1" group="1" contype="0" conaffinity="0"/>

        <!-- White Box + temporary drop collar (disabled after settling) -->
        <body name="white_box" pos="0 0 0">
          <geom type="box" pos="{bcx:.5f} {bcy:.5f} {bz_flr-tw_b:.5f}" size="{bhx+tw_b:.5f} {bhy+tw_b:.5f} {tw_b}"
                rgba="0.82 0.80 0.78 1" priority="1" condim="3" friction="0.35" solref="0.014 1.0" solimp="0.95 0.99 0.001"/>
          <geom type="box" pos="{bx0-tw_b:.5f} {bcy:.5f} {bcz:.5f}" size="{tw_b} {bhy+tw_b:.5f} {bhz:.5f}"
                rgba="0.82 0.80 0.78 1" priority="1" condim="3" friction="0.18"/>
          <geom type="box" pos="{bx1+tw_b:.5f} {bcy:.5f} {bcz:.5f}" size="{tw_b} {bhy+tw_b:.5f} {bhz:.5f}"
                rgba="0.82 0.80 0.78 1" priority="1" condim="3" friction="0.18"/>
          <geom type="box" pos="{bcx:.5f} {by0-tw_b:.5f} {bcz:.5f}" size="{bhx:.5f} {tw_b} {bhz:.5f}"
                rgba="0.82 0.80 0.78 1" priority="1" condim="3" friction="0.18"/>
          <geom type="box" pos="{bcx:.5f} {by1+tw_b:.5f} {bcz:.5f}" size="{bhx:.5f} {tw_b} {bhz:.5f}"
                rgba="0.82 0.80 0.78 1" priority="1" condim="3" friction="0.18"/>
          <!-- Side label sticker on right outer face of white box -->
          <geom type="box" pos="{bcx+0.01:.5f} {by1+tw_b*2+0.0005:.5f} {bcz:.5f}" size="0.028 0.0005 0.022"
                rgba="0.34 0.33 0.31 1" group="1" contype="0" conaffinity="0"/>
          <geom name="col0" type="box" pos="{bx0-tw_b:.5f} {bcy:.5f} 0.12" size="{tw_b} {bhy+tw_b:.5f} 0.06" group="2" condim="3" friction="0.1"/>
          <geom name="col1" type="box" pos="{bx1+tw_b:.5f} {bcy:.5f} 0.12" size="{tw_b} {bhy+tw_b:.5f} 0.06" group="2" condim="3" friction="0.1"/>
          <geom name="col2" type="box" pos="{bcx:.5f} {by0-tw_b:.5f} 0.12" size="{bhx:.5f} {tw_b} 0.06" group="2" condim="3" friction="0.1"/>
          <geom name="col3" type="box" pos="{bcx:.5f} {by1+tw_b:.5f} 0.12" size="{bhx:.5f} {tw_b} 0.06" group="2" condim="3" friction="0.1"/>
        </body>

        <!-- Red Tray on load-cell pedestal -->
        <body name="red_tray" pos="0 0 0">
          <geom type="box" pos="{tcx:.5f} {tcy:.5f} -0.036" size="0.055 0.048 0.011"
                rgba="0.22 0.22 0.24 1" group="1" contype="0" conaffinity="0"/>
          <geom name="tray_floor" type="box" pos="{tcx:.5f} {tcy:.5f} {tz_flr-tw_t:.5f}" size="{thx+0.008:.5f} {thy+0.008:.5f} {tw_t}"
                rgba="0.72 0.18 0.15 1" priority="1" condim="3" friction="{tray_mu}" solref="0.014 1.0" solimp="0.94 0.99 0.001"/>
          <geom type="box" pos="{tx0-0.003:.5f} {tcy:.5f} {tcz:.5f}" euler="0 14 0" size="{tw_t} {thy+0.006:.5f} {thz+0.004:.5f}"
                rgba="0.70 0.17 0.14 1" priority="1" condim="3" friction="{tray_mu}"/>
          <geom type="box" pos="{tx1+0.003:.5f} {tcy:.5f} {tcz:.5f}" euler="0 -14 0" size="{tw_t} {thy+0.006:.5f} {thz+0.004:.5f}"
                rgba="0.70 0.17 0.14 1" priority="1" condim="3" friction="{tray_mu}"/>
          <geom type="box" pos="{tcx:.5f} {ty0-0.003:.5f} {tcz:.5f}" euler="-14 0 0" size="{thx+0.006:.5f} {tw_t} {thz+0.004:.5f}"
                rgba="0.70 0.17 0.14 1" priority="1" condim="3" friction="{tray_mu}"/>
          <geom type="box" pos="{tcx:.5f} {ty1+0.003:.5f} {tcz:.5f}" euler="14 0 0" size="{thx+0.006:.5f} {tw_t} {thz+0.004:.5f}"
                rgba="0.70 0.17 0.14 1" priority="1" condim="3" friction="{tray_mu}"/>
          <!-- Front and back red tray tab handles -->
          <geom type="box" pos="{tx0-0.012:.5f} {tcy:.5f} {tz_top-0.002:.5f}" size="0.006 0.016 0.003" rgba="0.70 0.17 0.14 1" group="1" contype="0" conaffinity="0"/>
          <geom type="box" pos="{tx1+0.012:.5f} {tcy:.5f} {tz_top-0.002:.5f}" size="0.006 0.016 0.003" rgba="0.70 0.17 0.14 1" group="1" contype="0" conaffinity="0"/>
        </body>

        <!-- YAM 6-DOF Robot Arm + Parallel-Jaw Slider + Hollow Scoop (sleep="never" and gravcomp="1" for exact servo tracking) -->
        <body name="link0" pos="0 0 0" sleep="never" gravcomp="1">
          <inertial pos="0 0 0.05" mass="0.2" diaginertia="0.002 0.002 0.002"/>
          <joint name="j0" type="hinge" pos="0 0 0" axis="0 0 1" armature="0.08" damping="12"/>
          <geom type="cylinder" fromto="0 0 0 0 0 0.075" size="0.036" rgba="0.14 0.14 0.15 1" group="1" contype="0" conaffinity="0"/>
          <geom type="capsule" fromto="0 0 0.065 0.020 0 0.104" size="0.026" rgba="0.88 0.88 0.90 1" group="1" contype="0" conaffinity="0"/>
          <body name="link1" pos="0.020 0 0.104" gravcomp="1">
            <inertial pos="-0.13 0 0" mass="0.2" diaginertia="0.002 0.002 0.002"/>
            <joint name="j1" type="hinge" pos="0 0 0" axis="0 1 0" armature="0.08" damping="12"/>
            <geom type="cylinder" pos="0 0 0" euler="90 0 0" size="0.034 0.032" rgba="0.14 0.14 0.15 1" group="1" contype="0" conaffinity="0"/>
            <geom type="capsule" fromto="0 0 0 -0.264 0 0" size="0.022" rgba="0.88 0.88 0.90 1" group="1" contype="0" conaffinity="0"/>
            <body name="link2" pos="-0.264 0 0" gravcomp="1">
              <inertial pos="0.12 0 0.03" mass="0.15" diaginertia="0.0015 0.0015 0.0015"/>
              <joint name="j2" type="hinge" pos="0 0 0" axis="0 -1 0" armature="0.06" damping="10"/>
              <geom type="cylinder" pos="0 0 0" euler="90 0 0" size="0.030 0.028" rgba="0.14 0.14 0.15 1" group="1" contype="0" conaffinity="0"/>
              <geom type="capsule" fromto="0 0 0 0.245 0 0.060" size="0.020" rgba="0.88 0.88 0.90 1" group="1" contype="0" conaffinity="0"/>
              <body name="link3" pos="0.245 0 0.060" gravcomp="1">
                <inertial pos="0.037 0 0" mass="0.1" diaginertia="0.001 0.001 0.001"/>
                <joint name="j3" type="hinge" pos="0 0 0" axis="0 -1 0" armature="0.05" damping="8"/>
                <geom type="cylinder" pos="0 0 0" euler="90 0 0" size="0.026 0.024" rgba="0.14 0.14 0.15 1" group="1" contype="0" conaffinity="0"/>
                <geom type="capsule" fromto="0 0 0 0.074 0 0" size="0.017" rgba="0.88 0.88 0.90 1" group="1" contype="0" conaffinity="0"/>
                <body name="link4" pos="0.074 0 0" gravcomp="1">
                  <inertial pos="0.085 0 0" mass="0.08" diaginertia="0.0008 0.0008 0.0008"/>
                  <joint name="j4" type="hinge" pos="0 0 0" axis="0 0 -1" armature="0.04" damping="6"/>
                  <geom type="cylinder" pos="0 0 0" size="0.025 0.022" rgba="0.14 0.14 0.15 1" group="1" contype="0" conaffinity="0"/>
                  <geom type="capsule" fromto="0 0 0 0.135 0 0" size="0.016" rgba="0.88 0.88 0.90 1" group="0" contype="0" conaffinity="0"/>
                  <body name="hand" pos="0.170 0 0" gravcomp="1">
                    <inertial pos="0 0 0" mass="0.06" diaginertia="0.0006 0.0006 0.0006"/>
                    <joint name="j5" type="hinge" pos="0 0 0" axis="1 0 0" armature="0.03" damping="5"/>
                    <!-- Parallel gripper body & motor housing -->
                    <geom type="cylinder" pos="-0.032 0 0" euler="0 90 0" size="0.024 0.018" rgba="0.14 0.14 0.15 1" group="0" contype="0" conaffinity="0"/>
                    <geom type="box" pos="-0.014 0 0.006" size="0.014 0.038 0.014" rgba="0.15 0.15 0.17 1" group="0" contype="0" conaffinity="0"/>
                    <body name="jaw" pos="0 0 0" gravcomp="1">
                      <inertial pos="0.04 0 -0.03" mass="0.05" diaginertia="0.0005 0.0005 0.0005"/>
                      <joint name="jgrip" type="slide" pos="0 0 0" axis="0 -1 0" armature="0.03" damping="8"/>
                      {"".join(scoop_geoms)}
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>

        {"".join(pea_xmls)}
      </worldbody>
      <actuator>
        <position name="a0" joint="j0" kp="2500"/>
        <position name="a1" joint="j1" kp="2500"/>
        <position name="a2" joint="j2" kp="2200"/>
        <position name="a3" joint="j3" kp="1800"/>
        <position name="a4" joint="j4" kp="1500"/>
        <position name="a5" joint="j5" kp="1200"/>
        <position name="ag" joint="jgrip" kp="1800"/>
      </actuator>
    </mujoco>
    """
    return xml, (tx0, tx1, ty0, ty1, tz_flr, tz_top)


def open_mp4_writer(path, fps=10):
    writer = imageio_ffmpeg.write_frames(
        path,
        (640, 480),
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        fps=fps,
        quality=7,
        codec="libx264",
        output_params=["-threads", "1", "-preset", "veryfast"],
    )
    writer.send(None)
    return writer


def simulate(in_dir, out_dir, do_render=False):
    os.makedirs(out_dir, exist_ok=True)

    first_bgr = cv2.imread(os.path.join(in_dir, "first.png"), cv2.IMREAD_COLOR)
    mask_peas = cv2.imread(os.path.join(in_dir, "mask_peas.png"), cv2.IMREAD_GRAYSCALE) > 0
    region = cv2.imread(os.path.join(in_dir, "region.png"), cv2.IMREAD_GRAYSCALE) > 0
    rob = np.load(os.path.join(in_dir, "robot.npz"))

    t_arr = rob["t"].astype(np.float64)
    j_arr = rob["joints"].astype(np.float64)
    g_arr = rob["gripper"].astype(np.float64)
    n_frames = len(t_arr)

    box_mask, tray_mask, b_uv, t_uv = split_regions(region)
    box_ref_w = px_to_z(BOX_REF_UV[0], BOX_REF_UV[1], 0.030)
    tray_ref_w = px_to_z(TRAY_REF_UV[0], TRAY_REF_UV[1], -0.020)
    db_xy = (px_to_z(b_uv[0], b_uv[1], 0.030) - box_ref_w)[:2]
    dt_xy = (px_to_z(t_uv[0], t_uv[1], -0.020) - tray_ref_w)[:2]

    pts, rads, quats = plan_initial_peas(box_mask, tray_mask, mask_peas, db_xy, dt_xy)
    n_peas = len(pts)

    assets = {}
    has_tex = False
    if do_render and first_bgr is not None:
        tex_bytes = make_birch_texture_png(first_bgr)
        if tex_bytes is not None:
            assets["birch.png"] = tex_bytes
            has_tex = True

    dt_phys = 0.005
    xml, tray_bounds = build_scene_xml(
        db_xy, dt_xy, pts, rads, quats, has_tex=has_tex, do_render=do_render, dt_phys=dt_phys
    )
    model = mujoco.MjModel.from_xml_string(xml, assets=assets) if assets else mujoco.MjModel.from_xml_string(xml)

    # Apply mild viscous damping so settled piles come to rest cleanly for island sleeping
    for i in range(n_peas):
        adr = 7 + 6 * i
        model.dof_damping[adr : adr + 3] = 0.0035
        model.dof_damping[adr + 3 : adr + 6] = 1.3e-6
    model.opt.sleep_tolerance = 0.085

    data = mujoco.MjData(model)

    # Settle initial pea bed with robot lifted clear, then smoothly move robot to frame-0 pose
    q_high = np.array([0.0, 0.35, 0.55, -0.20, 0.10, 0.0, 0.0], dtype=np.float64)
    q_init = np.append(j_arr[0], 0.025 * g_arr[0])
    data.qpos[:7] = q_high
    data.ctrl[:7] = q_high
    mujoco.mj_forward(model, data)

    # 1. Settle initial pea bed for 120 steps with robot lifted clear (temporary collar prevents rim spillage)
    for _ in range(120):
        data.ctrl[:7] = q_high
        mujoco.mj_step(model, data)

    # 2. Disable temporary settling collar above White Box rim, then smoothly lower robot to exact frame-0 pose
    for k in range(4):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"col{k}")
        model.geom_contype[gid] = 0
        model.geom_conaffinity[gid] = 0

    for s in range(90):
        a = min(1.0, (s + 1) / 45.0)
        data.ctrl[:7] = (1.0 - a) * q_high + a * q_init
        mujoco.mj_step(model, data)

    pea_bids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"pea_{i}") for i in range(n_peas)], dtype=np.int32)
    pvis_gids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"pvis_{i}") for i in range(n_peas)], dtype=np.int32)
    is_pea_gid = np.zeros(model.ngeom + 1, dtype=bool)
    is_pea_gid[pvis_gids] = True
    pea_masses_g = model.body_mass[pea_bids] * 1000.0
    tx0, tx1, ty0, ty1, tz_flr, tz_top = tray_bounds

    renderer = mujoco.Renderer(model, 480, 640)
    vopt_seg = mujoco.MjvOption()
    vopt_seg.geomgroup[0] = 1
    vopt_seg.geomgroup[1] = 0
    vopt_seg.geomgroup[2] = 0

    vopt_rgb = mujoco.MjvOption()
    vopt_rgb.geomgroup[0] = 1
    vopt_rgb.geomgroup[1] = 1
    vopt_rgb.geomgroup[2] = 0

    cam_writer = open_mp4_writer(os.path.join(out_dir, "camera.mp4"), fps=10) if do_render else None
    nov_writer = open_mp4_writer(os.path.join(out_dir, "novel.mp4"), fps=10) if do_render else None

    masks = np.zeros((n_frames, 480, 640), dtype=bool)
    grams = np.zeros(n_frames, dtype=np.float64)
    mj_geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)

    try:
        for fi in range(n_frames):
            if fi > 0:
                dt_f = max(1e-4, float(t_arr[fi] - t_arr[fi - 1]))
                n_sub = max(1, int(round(dt_f / dt_phys)))
                q0 = np.append(j_arr[fi - 1], 0.025 * g_arr[fi - 1])
                q1 = np.append(j_arr[fi], 0.025 * g_arr[fi])
                for s in range(1, n_sub + 1):
                    a = s / n_sub
                    data.ctrl[:7] = (1.0 - a) * q0 + a * q1
                    mujoco.mj_step(model, data)

            # 1. Exact OpenGL z-buffered pea silhouette inside region.png
            renderer.enable_segmentation_rendering()
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            renderer.update_scene(data, camera="rec", scene_option=vopt_seg)
            seg = renderer.render()
            gid_map = seg[:, :, 0]
            vg = (seg[:, :, 1] == mj_geom_type) & (gid_map >= 0) & (gid_map < len(is_pea_gid))
            pea_px = np.zeros((480, 640), dtype=bool)
            pea_px[vg] = is_pea_gid[gid_map[vg]]
            masks[fi] = pea_px & region

            # 2. Scale reading: mass (grams) of simulated peas resting in the Red Tray
            p_xyz = data.xpos[pea_bids]
            in_tray = (
                (p_xyz[:, 0] > tx0 - 0.014) & (p_xyz[:, 0] < tx1 + 0.014) &
                (p_xyz[:, 1] > ty0 - 0.014) & (p_xyz[:, 1] < ty1 + 0.014) &
                (p_xyz[:, 2] > tz_flr - 0.012) & (p_xyz[:, 2] < tz_top + 0.016)
            )
            grams[fi] = float(pea_masses_g[in_tray].sum())

            # 3. Optional RGB video rendering (recorded camera + novel 3D viewpoint)
            if do_render:
                renderer.disable_segmentation_rendering()
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
                renderer.update_scene(data, camera="rec", scene_option=vopt_rgb)
                cam_writer.send(np.ascontiguousarray(renderer.render()))
                renderer.update_scene(data, camera="novel", scene_option=vopt_rgb)
                nov_writer.send(np.ascontiguousarray(renderer.render()))
    finally:
        if cam_writer is not None:
            cam_writer.close()
        if nov_writer is not None:
            nov_writer.close()
        renderer.close()

    np.savez_compressed(os.path.join(out_dir, "masks.npz"), peas=masks)
    np.savez(os.path.join(out_dir, "scale.npz"), grams=grams)


def main():
    parser = argparse.ArgumentParser(description="YAM pea-scooping physical simulator")
    parser.add_argument("in_dir", help="Input case directory containing first.png, mask_peas.png, region.png, robot.npz")
    parser.add_argument("out_dir", help="Output directory for masks.npz, scale.npz, and optional videos")
    parser.add_argument("--render", action="store_true", help="Also render OUT/camera.mp4 and OUT/novel.mp4")
    args = parser.parse_args()
    simulate(args.in_dir, args.out_dir, do_render=args.render)


if __name__ == "__main__":
    main()
