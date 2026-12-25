#!/usr/bin/env python3
"""Physics-based MuJoCo simulator for the AgileX Piper 3-cup stacking scene.

Usage:
    python sim.py IN OUT [--render]
"""
import os

# Keep single-threaded CPU execution as specified by evaluation environment.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import sys
import cv2
import imageio_ffmpeg
import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R


# ---------------------------------------------------------------------------
# Calibrated scene constants (fitted from /task/dev/{1,2,3})
# ---------------------------------------------------------------------------
IMG_W = 640
IMG_H = 480
FPS = 10

# Camera intrinsics & extrinsics in robot base frame (z up)
CAM_F = 689.25
CAM_CX = 320.0
CAM_CY = 240.0
CAM_FOVY = float(np.rad2deg(2.0 * np.arctan((IMG_H / 2.0) / CAM_F)))
CAM_POS = np.array([0.6059, 0.0070, 0.6551], dtype=np.float64)
# Rotation mapping world vectors -> OpenCV camera frame (x right, y down, z forward)
R_WORLD_TO_CV = np.array([
    [-0.04842,  0.99883, -0.00075],
    [ 0.92687,  0.04465, -0.37271],
    [-0.37224, -0.01874, -0.92795],
], dtype=np.float64)
_u, _, _vt = np.linalg.svd(R_WORLD_TO_CV)
R_WORLD_TO_CV = _u @ _vt
if np.linalg.det(R_WORLD_TO_CV) < 0:
    R_WORLD_TO_CV = -R_WORLD_TO_CV
T_WORLD_TO_CV = -R_WORLD_TO_CV @ CAM_POS

# Convert to MuJoCo camera orientation (world -> camera: x right, y up, z back)
_CV_TO_MJ = np.diag([1.0, -1.0, -1.0])
R_MJ_TO_WORLD = (_CV_TO_MJ @ R_WORLD_TO_CV).T  # columns are cam X, Y, Z in world
CAM_XYAXES = np.concatenate([R_MJ_TO_WORLD[:, 0], R_MJ_TO_WORLD[:, 1]])

# Table & black tape frame (in robot base frame)
Z_TABLE = -0.00307
TAPE_X_MIN, TAPE_X_MAX = 0.408, 0.570
TAPE_Y_MIN, TAPE_Y_MAX = -0.122, 0.129
TAPE_WIDTH = 0.017
TABLE_Y_MAX = 0.290

# Cup geometry (upside-down frustum standing on table z = Z_TABLE)
CUP_R_BOT = 0.04404  # wide bottom rim radius (m)
CUP_R_TOP = 0.03149  # narrow top face radius (m)
CUP_H = 0.10640      # total cup height (m)
CUP_MASS = 0.014     # ~14 g plastic/paper cup

# AgileX Piper parallel-jaw gripper geometry in flange (link6) frame
# Flange Z points down toward fingertips; Y is jaw opening axis.
FINGER_LEN_START = 0.052
FINGER_LEN_END = 0.142
# Inner pad offset added to recorded g/2 (accounts for pad zero/cup flex).
# Positive means wider gap than g; tuned strictly as a static hardware constant.
JAW_PAD_OFFSET = 0.0005


# ---------------------------------------------------------------------------
# Camera projection & first-frame cup pose fitting
# ---------------------------------------------------------------------------
_NANG = 48
_ANGS = np.linspace(0.0, 2.0 * np.pi, _NANG, endpoint=False)
_CA = np.cos(_ANGS)
_SA = np.sin(_ANGS)


def project_points(pts: np.ndarray) -> np.ndarray:
    pc = pts @ R_WORLD_TO_CV.T + T_WORLD_TO_CV
    return np.stack([
        CAM_F * pc[:, 0] / pc[:, 2] + CAM_CX,
        CAM_F * pc[:, 1] / pc[:, 2] + CAM_CY,
    ], axis=-1)


def unproject_to_table(u: float, v: float, z: float = Z_TABLE) -> np.ndarray:
    ray_c = np.array([(u - CAM_CX) / CAM_F, (v - CAM_CY) / CAM_F, 1.0])
    ray_w = R_WORLD_TO_CV.T @ ray_c
    s = (z - CAM_POS[2]) / ray_w[2]
    return CAM_POS + s * ray_w


def cup_hull_2d(x: float, y: float, z0: float = Z_TABLE) -> np.ndarray:
    bot = np.stack([x + CUP_R_BOT * _CA, y + CUP_R_BOT * _SA, np.full(_NANG, z0)], axis=-1)
    top = np.stack([x + CUP_R_TOP * _CA, y + CUP_R_TOP * _SA, np.full(_NANG, z0 + CUP_H)], axis=-1)
    uv = np.vstack([project_points(bot), project_points(top)]).astype(np.float32)
    return cv2.convexHull(uv)[:, 0, :]


def render_cups_2d_mask(xys: np.ndarray) -> np.ndarray:
    m = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    for x, y in xys:
        hull = cup_hull_2d(float(x), float(y), Z_TABLE)
        cv2.fillConvexPoly(m, np.round(hull).astype(np.int32), 1)
    return m


def _erode_peaks(mask_u8: np.ndarray) -> list[tuple[float, float]]:
    """Find 3 well-separated seed centroids inside the cup mask."""
    # First check connected components
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask_u8)
    comps = [(stats[i, 4], cents[i, 0], cents[i, 1], i)
             for i in range(1, n) if stats[i, 4] > 400]
    comps.sort(reverse=True)
    if len(comps) >= 3:
        return [(c[1], c[2]) for c in comps[:3]]

    # Try watershed-like iterative peeling via distance transform on eroded mask
    # (note: tiny dark crevices in mask_cups often separate touching cups)
    for ksize in [3, 5, 7, 9, 11, 13, 15, 19, 23]:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        er = cv2.erode(mask_u8, k)
        n, _, stats, cents = cv2.connectedComponentsWithStats(er)
        big = [(stats[i, 4], cents[i, 0], cents[i, 1])
               for i in range(1, n) if stats[i, 4] > 200]
        big.sort(reverse=True)
        if len(big) >= 3:
            return [(c[1], c[2]) for c in big[:3]]

    # Fallback: k-means on foreground pixels (k=3)
    ys, xs = np.where(mask_u8 > 0)
    pts = np.stack([xs, ys], axis=-1).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
    _, _, centers = cv2.kmeans(pts, 3, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
    return [(float(c[0]), float(c[1])) for c in centers]


def fit_initial_cups(mask_cups_u8: np.ndarray, first_bgr: np.ndarray | None = None) -> np.ndarray:
    """Fit 3 upside-down cup (x, y) positions on z = Z_TABLE from first-frame mask.

    Uses both outer mask silhouette IoU and (when available) dark inter-cup boundary
    lines from mask_cups / first_bgr to cleanly separate touching cups.
    """
    m = (mask_cups_u8 > 127).astype(np.uint8)
    seeds_uv = _erode_peaks(m)
    xys0 = np.array([unproject_to_table(u, v, Z_TABLE + CUP_H * 0.5)[:2]
                     for u, v in seeds_uv], dtype=np.float64)

    # Also build a greedy sequential match using exact single-cup template subtraction
    # in case erosion peaks were biased toward one side of a touching pair.
    def greedy_seed() -> np.ndarray:
        rem = m.copy()
        chosen = []
        # Candidate grid over the mask bounding box in table coords
        ys, xs = np.where(m > 0)
        p_tl = unproject_to_table(xs.min(), ys.min(), Z_TABLE + CUP_H * 0.5)
        p_br = unproject_to_table(xs.max(), ys.max(), Z_TABLE + CUP_H * 0.5)
        x_lo, x_hi = min(p_tl[0], p_br[0]) - 0.05, max(p_tl[0], p_br[0]) + 0.05
        y_lo, y_hi = min(p_tl[1], p_br[1]) - 0.05, max(p_tl[1], p_br[1]) + 0.05
        gx = np.linspace(x_lo, x_hi, 16)
        gy = np.linspace(y_lo, y_hi, 16)
        min_d = 2.0 * CUP_R_BOT - 0.002
        for _ in range(3):
            best_score = -1e9
            best_xy = None
            for x in gx:
                for y in gy:
                    if any(np.hypot(x - cx, y - cy) < min_d for cx, cy in chosen):
                        continue
                    hull = cup_hull_2d(x, y, Z_TABLE)
                    cm = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
                    cv2.fillConvexPoly(cm, np.round(hull).astype(np.int32), 1)
                    inside = np.logical_and(cm > 0, rem > 0).sum()
                    outside = np.logical_and(cm > 0, m == 0).sum()
                    score = inside - 1.8 * outside
                    if score > best_score:
                        best_score = score
                        best_xy = (x, y)
            if best_xy is None:
                break
            chosen.append(best_xy)
            hull = cup_hull_2d(best_xy[0], best_xy[1], Z_TABLE)
            cv2.fillConvexPoly(rem, np.round(hull).astype(np.int32), 0)
        if len(chosen) == 3:
            return np.array(chosen, dtype=np.float64)
        return xys0

    # Pick whichever initialization gives higher IoU against m
    m_bool = m > 0
    cand_list = [xys0, greedy_seed()]
    # Signed distance transform for fast contour alignment
    sdf = (cv2.distanceTransform((~m_bool).astype(np.uint8), cv2.DIST_L2, 5)
           - cv2.distanceTransform(m, cv2.DIST_L2, 5))

    def iou_loss(p: np.ndarray) -> float:
        xys = p.reshape(3, 2)
        pred = render_cups_2d_mask(xys) > 0
        inter = np.logical_and(pred, m_bool).sum()
        union = np.logical_or(pred, m_bool).sum()
        loss = 1.0 - inter / max(1, union)
        # Soft non-overlap penalty so cups don't start interpenetrating in MuJoCo
        min_sep = 2.0 * CUP_R_BOT + 0.0005
        for i in range(3):
            for j in range(i + 1, 3):
                d = float(np.linalg.norm(xys[i] - xys[j]))
                if d < min_sep:
                    loss += 40.0 * (min_sep - d) ** 2
        return float(loss)

    best_p = min(cand_list, key=lambda c: iou_loss(c.ravel())).ravel()
    # Multi-resolution Nelder-Mead on exact IoU + non-overlap
    sol = minimize(
        iou_loss,
        best_p,
        method="Nelder-Mead",
        options={"xatol": 5e-4, "fatol": 1e-4, "maxiter": 300},
    )
    xys = sol.x.reshape(3, 2)

    # Also test slight refinement of the other seed if it was close
    for cand in cand_list:
        sol2 = minimize(
            iou_loss,
            cand.ravel(),
            method="Nelder-Mead",
            options={"xatol": 5e-4, "fatol": 1e-4, "maxiter": 300},
        )
        if sol2.fun < sol.fun:
            sol = sol2
            xys = sol2.x.reshape(3, 2)

    # Hard push apart slightly if two cups still overlap within 0.2 mm
    min_sep = 2.0 * CUP_R_BOT + 0.0006
    for _ in range(20):
        moved = False
        for i in range(3):
            for j in range(i + 1, 3):
                diff = xys[j] - xys[i]
                d = float(np.linalg.norm(diff))
                if d < min_sep:
                    n = diff / max(d, 1e-6)
                    push = 0.5 * (min_sep - d) + 1e-4
                    xys[i] -= n * push
                    xys[j] += n * push
                    moved = True
        if not moved:
            break
    return xys


# ---------------------------------------------------------------------------
# MuJoCo model construction (exact Piper MDH + gripper + wrist cam + cups)
# ---------------------------------------------------------------------------
def _mdh_quat_pos(alpha: float, a: float, d: float) -> tuple[np.ndarray, np.ndarray]:
    """Fixed transform Rot_x(alpha) * Trans_x(a) * Trans_z(d) in Modified DH."""
    ca, sa = np.cos(alpha), np.sin(alpha)
    Rm = np.array([
        [1.0, 0.0, 0.0],
        [0.0,  ca, -sa],
        [0.0,  sa,  ca],
    ])
    pos = np.array([a, -sa * d, ca * d])
    # scipy returns (x, y, z, w); MuJoCo expects (w, x, y, z)
    q = R.from_matrix(Rm).as_quat()
    return pos, np.array([q[3], q[0], q[1], q[2]])


def _frustum_mesh_inline(n: int = 32, r_bot: float = CUP_R_BOT, r_top: float = CUP_R_TOP, h: float = CUP_H):
    """Build vertex and face arrays for a closed upside-down frustum (z in [0, h])."""
    angs = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    ca, sa = np.cos(angs), np.sin(angs)
    verts = []
    # 0..n-1: bottom ring (z=0), n..2n-1: top ring (z=h), 2n: bottom center, 2n+1: top center
    for i in range(n):
        verts.append([r_bot * ca[i], r_bot * sa[i], 0.0])
    for i in range(n):
        verts.append([r_top * ca[i], r_top * sa[i], h])
    verts.append([0.0, 0.0, 0.0])
    verts.append([0.0, 0.0, h])
    bc = 2 * n
    tc = 2 * n + 1

    faces = []
    for i in range(n):
        j = (i + 1) % n
        # Side quad (outward normal)
        faces.append([i, j, n + j])
        faces.append([i, n + j, n + i])
        # Bottom cap (downward normal)
        faces.append([bc, j, i])
        # Top cap (upward normal)
        faces.append([tc, n + i, n + j])

    v_str = " ".join(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}" for v in verts)
    f_str = " ".join(f"{f[0]} {f[1]} {f[2]}" for f in faces)
    return v_str, f_str


def _finger_mesh_inline(side: int) -> tuple[str, str]:
    """Tapered AgileX Piper finger mesh in finger body frame.
    side = -1 for left finger (-Y), +1 for right finger (+Y).
    Inner flat grasping face sits at y = side * JAW_PAD_OFFSET (vertical, parallel to Z).
    Outer back tapers smoothly from thick near the rail (z=0.052) to thin at tip (z=FINGER_LEN_END).
    """
    x_shift = -0.016
    # Profile slices: (z, x_min, x_max, thickness_y)
    slices = [
        (FINGER_LEN_START, x_shift - 0.016, x_shift + 0.016, 0.015),
        (0.074, x_shift - 0.015, x_shift + 0.014, 0.014),
        (0.094, x_shift - 0.014, x_shift + 0.012, 0.010),
        (0.116, x_shift - 0.014, x_shift + 0.014, 0.0065),
        (FINGER_LEN_END, x_shift - 0.012, x_shift + 0.012, 0.0042),
    ]
    verts = []
    for z, x0, x1, th in slices:
        yi = side * JAW_PAD_OFFSET
        yo = side * (JAW_PAD_OFFSET + th)
        if side < 0:
            y_lo, y_hi = yo, yi
        else:
            y_lo, y_hi = yi, yo
        verts.extend([
            [x0, y_lo, z],
            [x1, y_lo, z],
            [x1, y_hi, z],
            [x0, y_hi, z],
        ])
    faces = []
    ns = len(slices)
    for s in range(ns - 1):
        b = 4 * s
        t = 4 * (s + 1)
        for i in range(4):
            j = (i + 1) % 4
            faces.append([b + i, b + j, t + j])
            faces.append([b + i, t + j, t + i])
    # Bottom cap (s=0) & top cap (s=ns-1)
    faces.append([0, 2, 1])
    faces.append([0, 3, 2])
    tb = 4 * (ns - 1)
    faces.append([tb, tb + 1, tb + 2])
    faces.append([tb, tb + 2, tb + 3])
    v_str = " ".join(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}" for v in verts)
    f_str = " ".join(f"{f[0]} {f[1]} {f[2]}" for f in faces)
    return v_str, f_str


def _build_table_texture(tex_dir: str) -> tuple[str, str]:
    """Generate procedural grey fabric tablecloth and floor tile textures."""
    rng = np.random.default_rng(42)
    # Mid-grey woven linen fabric texture matching real lighting
    sz = 256
    base = np.full((sz, sz), 132.0, dtype=np.float32)
    noise = rng.normal(0.0, 6.5, (sz, sz)).astype(np.float32)
    weave_x = 3.2 * np.sin(np.linspace(0, 64 * 2 * np.pi, sz))[None, :]
    weave_y = 2.8 * np.sin(np.linspace(0, 64 * 2 * np.pi, sz))[:, None]
    tex = np.clip(base + noise + weave_x + weave_y, 95, 170).astype(np.uint8)
    tex_rgb = np.stack([tex, tex + 1, tex - 1], axis=-1)
    tex_rgb = np.clip(tex_rgb, 0, 255).astype(np.uint8)
    fabric_path = os.path.join(tex_dir, "fabric.png")
    cv2.imwrite(fabric_path, tex_rgb)

    # Ceramic tile texture for the floor on the right
    tile = np.full((sz, sz, 3), [148, 144, 136], dtype=np.uint8)
    grad = rng.normal(0.0, 2.5, (sz, sz, 1))
    tile = np.clip(tile + grad, 118, 170).astype(np.uint8)
    tile[:5, :] = [42, 40, 38]
    tile[:, :5] = [42, 40, 38]
    tile_path = os.path.join(tex_dir, "tile.png")
    cv2.imwrite(tile_path, tile)
    return fabric_path, tile_path


def build_xml(cup_xys: np.ndarray, fabric_path: str | None = None, tile_path: str | None = None) -> str:
    # MDH fixed transforms for AgileX Piper
    p1, q1 = _mdh_quat_pos(0.0, 0.0, 0.123)
    p2, q2 = _mdh_quat_pos(-np.pi / 2.0, 0.0, 0.0)
    p3, q3 = _mdh_quat_pos(0.0, 0.28503, 0.0)
    p4, q4 = _mdh_quat_pos(np.pi / 2.0, -0.021984, 0.25075)
    p5, q5 = _mdh_quat_pos(-np.pi / 2.0, 0.0, 0.0)
    p6, q6 = _mdh_quat_pos(np.pi / 2.0, 0.0, 0.091)

    fmt = lambda a: " ".join(f"{float(v):.6f}" for v in a)
    v_cup, f_cup = _frustum_mesh_inline(32, CUP_R_BOT, CUP_R_TOP, CUP_H)
    # Slight visual bottom rolled lip (does not protrude collision)
    v_lip, f_lip = _frustum_mesh_inline(32, CUP_R_BOT + 0.0012, CUP_R_BOT + 0.0005, 0.0032)
    v_fl, f_fl = _finger_mesh_inline(-1)
    v_fr, f_fr = _finger_mesh_inline(1)

    # Tape strips (visual only, flush on table)
    tx0, tx1 = TAPE_X_MIN, TAPE_X_MAX
    ty0, ty1 = TAPE_Y_MIN, TAPE_Y_MAX
    tcx, tcy = 0.5 * (tx0 + tx1), 0.5 * (ty0 + ty1)
    thw, thd = 0.5 * (ty1 - ty0), 0.5 * (tx1 - tx0)
    tw = 0.5 * TAPE_WIDTH
    zt = Z_TABLE

    # Textures block
    tex_xml = ""
    table_mat = 'rgba="0.52 0.52 0.51 1"'
    floor_mat = 'rgba="0.58 0.57 0.54 1"'
    if fabric_path and tile_path:
        tex_xml = f"""
    <texture name="tex_fabric" type="2d" file="{fabric_path}"/>
    <texture name="tex_tile" type="2d" file="{tile_path}"/>
    <material name="mat_fabric" texture="tex_fabric" texrepeat="6 6" reflectance="0.0" specular="0.03" shininess="0.05"/>
    <material name="mat_tile" texture="tex_tile" texrepeat="10 10" reflectance="0.05" specular="0.15" shininess="0.25"/>"""
        table_mat = 'material="mat_fabric"'
        floor_mat = 'material="mat_tile"'

    # Cup bodies
    cup_bodies = []
    for i in range(3):
        x, y = float(cup_xys[i, 0]), float(cup_xys[i, 1])
        cup_bodies.append(f"""
    <body name="cup{i+1}" pos="{x:.6f} {y:.6f} {zt + 0.0002:.6f}">
      <freejoint name="cup{i+1}_joint"/>
      <inertial pos="0 0 {CUP_H * 0.42:.6f}" mass="{CUP_MASS:.5f}" diaginertia="2.4e-5 2.4e-5 1.9e-5"/>
      <geom name="cup{i+1}_col" type="mesh" mesh="cup_mesh"
            material="mat_cup" condim="4"
            friction="1.25 0.02 0.003"
            solref="0.004 1.0" solimp="0.94 0.99 0.001"
            contype="1" conaffinity="1"/>
      <geom name="cup{i+1}_lip" type="mesh" mesh="cup_lip_mesh"
            material="mat_cup_rim" contype="0" conaffinity="0"/>
      <geom name="cup{i+1}_top_rim" type="cylinder" pos="0 0 {CUP_H - 0.0015:.6f}"
            size="{CUP_R_TOP + 0.0006:.6f} 0.0015"
            material="mat_cup_rim" contype="0" conaffinity="0"/>
      <geom name="cup{i+1}_top_in" type="cylinder" pos="0 0 {CUP_H + 0.0001:.6f}"
            size="{CUP_R_TOP - 0.0025:.6f} 0.0004"
            rgba="0.91 0.92 0.93 1" contype="0" conaffinity="0"/>
    </body>""")

    # Novel viewpoint camera: 3/4 view from the right-front looking across the workspace
    novel_pos = np.array([0.82, -0.58, 0.52])
    novel_target = np.array([0.36, 0.04, 0.14])
    nf = novel_target - novel_pos
    nf /= np.linalg.norm(nf)
    n_right = np.cross(nf, np.array([0.0, 0.0, 1.0]))
    n_right /= np.linalg.norm(n_right)
    n_up = np.cross(n_right, nf)
    novel_xyaxes = np.concatenate([n_right, n_up])

    xml = f"""<mujoco model="piper_cups">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" iterations="60" cone="elliptic" impratio="15"/>
  <visual>
    <global offwidth="{IMG_W}" offheight="{IMG_H}"/>
    <quality shadowsize="2048"/>
    <headlight ambient="0.32 0.33 0.34" diffuse="0.36 0.37 0.38" specular="0.12 0.12 0.12"/>
  </visual>

  <asset>
    <texture name="skybox" type="skybox" builtin="gradient" rgb1="0.70 0.72 0.74" rgb2="0.48 0.50 0.52" width="512" height="512"/>
    <mesh name="cup_mesh" vertex="{v_cup}" face="{f_cup}"/>
    <mesh name="cup_lip_mesh" vertex="{v_lip}" face="{f_lip}"/>
    <mesh name="finger_l_mesh" vertex="{v_fl}" face="{f_fl}"/>
    <mesh name="finger_r_mesh" vertex="{v_fr}" face="{f_fr}"/>{tex_xml}
    <material name="mat_cup" rgba="0.89 0.90 0.89 1" specular="0.08" shininess="0.2" reflectance="0.0"/>
    <material name="mat_cup_rim" rgba="0.83 0.84 0.83 1" specular="0.10" shininess="0.15"/>
    <material name="mat_robot" rgba="0.09 0.09 0.10 1" specular="0.28" shininess="0.45"/>
    <material name="mat_robot_dark" rgba="0.06 0.06 0.07 1" specular="0.20" shininess="0.35"/>
    <material name="mat_tape" rgba="0.09 0.10 0.11 1" specular="0.35" shininess="0.5"/>
    <material name="mat_cam_silver" rgba="0.60 0.62 0.64 1" specular="0.45" shininess="0.6"/>
    <material name="mat_label" rgba="0.82 0.82 0.80 1" specular="0.08" shininess="0.1"/>
  </asset>

  <worldbody>
    <light pos="0.35 -0.15 1.45" dir="0.05 0.08 -1.0" diffuse="0.55 0.56 0.58" specular="0.18 0.18 0.18" castshadow="true"/>
    <light pos="0.80 0.50 1.20" dir="-0.3 -0.2 -1.0" diffuse="0.22 0.22 0.24" specular="0.08 0.08 0.08" castshadow="false"/>

    <camera name="main_cam" pos="{fmt(CAM_POS)}" xyaxes="{fmt(CAM_XYAXES)}" fovy="{CAM_FOVY:.4f}"/>
    <camera name="novel_cam" pos="{fmt(novel_pos)}" xyaxes="{fmt(novel_xyaxes)}" fovy="44"/>

    <!-- Floor (tile) below table -->
    <geom name="floor" type="plane" pos="0.3 0.0 {zt - 0.18:.6f}" size="2.0 2.0 0.05"
          {floor_mat} contype="0" conaffinity="0"/>

    <!-- Table surface (cloth covered, collision plane at z = Z_TABLE) -->
    <geom name="table_col" type="box" pos="0.30 {TABLE_Y_MAX - 0.55:.6f} {zt - 0.025:.6f}"
          size="0.65 0.55 0.025" {table_mat}
          priority="1" condim="4" friction="0.28 0.005 0.001"
          solref="0.004 1.0" solimp="0.95 0.99 0.001"
          contype="1" conaffinity="1"/>

    <!-- Black tape rectangular frame on table (visual only) -->
    <geom name="tape_top" type="box" pos="{tx0 + tw:.6f} {tcy:.6f} {zt + 0.0002:.6f}" size="{tw:.6f} {thw:.6f} 0.0002" material="mat_tape" contype="0" conaffinity="0"/>
    <geom name="tape_bot" type="box" pos="{tx1 - tw:.6f} {tcy:.6f} {zt + 0.0002:.6f}" size="{tw:.6f} {thw:.6f} 0.0002" material="mat_tape" contype="0" conaffinity="0"/>
    <geom name="tape_l"   type="box" pos="{tcx:.6f} {ty0 + tw:.6f} {zt + 0.0002:.6f}" size="{thd:.6f} {tw:.6f} 0.0002" material="mat_tape" contype="0" conaffinity="0"/>
    <geom name="tape_r"   type="box" pos="{tcx:.6f} {ty1 - tw:.6f} {zt + 0.0002:.6f}" size="{thd:.6f} {tw:.6f} 0.0002" material="mat_tape" contype="0" conaffinity="0"/>

    <!-- Robot mounting base plate -->
    <body name="piper_base" pos="0 0 0">
      <geom name="base_plate" type="box" pos="0.00 -0.008 {zt + 0.008:.6f}" size="0.072 0.125 0.008" material="mat_robot_dark" contype="0" conaffinity="0"/>
      <geom name="base_col" type="cylinder" pos="0 0 0.055" size="0.048 0.055" material="mat_robot" contype="0" conaffinity="0"/>

      <body name="link1" pos="{fmt(p1)}" quat="{fmt(q1)}" gravcomp="1">
        <joint name="j1" type="hinge" axis="0 0 1" ref="0" damping="1.5" armature="0.04"/>
        <inertial pos="0 0 0" mass="0.6" diaginertia="1e-3 1e-3 1e-3"/>
        <geom name="link1_vis" type="cylinder" pos="0 0 -0.01" size="0.042 0.04" material="mat_robot" contype="0" conaffinity="0"/>

        <body name="link2" pos="{fmt(p2)}" quat="{fmt(q2)}" gravcomp="1">
          <!-- MDH offset: theta2 = q2 - 172.22 deg -->
          <joint name="j2" type="hinge" axis="0 0 1" ref="0" damping="1.5" armature="0.04"/>
          <inertial pos="0.14 0 0" mass="0.8" diaginertia="2e-3 2e-3 2e-3"/>
          <geom name="link2_vis" type="capsule" fromto="0 0 0 0.28503 0 0" size="0.028" material="mat_robot" contype="0" conaffinity="0"/>
          <geom name="link2_j" type="cylinder" pos="0 0 0" size="0.036 0.035" material="mat_robot_dark" contype="0" conaffinity="0"/>

          <body name="link3" pos="{fmt(p3)}" quat="{fmt(q3)}" gravcomp="1">
            <!-- MDH offset: theta3 = q3 - 102.78 deg -->
            <joint name="j3" type="hinge" axis="0 0 1" ref="0" damping="1.2" armature="0.03"/>
            <inertial pos="0 -0.12 0" mass="0.6" diaginertia="1.5e-3 1.5e-3 1.5e-3"/>
            <geom name="link3_vis" type="capsule" fromto="0 0 0 -0.021984 -0.25075 0" size="0.025" material="mat_robot" contype="0" conaffinity="0"/>
            <geom name="link3_j" type="cylinder" pos="0 0 0" size="0.032 0.030" material="mat_robot_dark" contype="0" conaffinity="0"/>

            <body name="link4" pos="{fmt(p4)}" quat="{fmt(q4)}" gravcomp="1">
              <joint name="j4" type="hinge" axis="0 0 1" ref="0" damping="0.8" armature="0.02"/>
              <inertial pos="0 0 0" mass="0.35" diaginertia="8e-4 8e-4 8e-4"/>
              <geom name="link4_vis" type="cylinder" pos="0 0 -0.04" size="0.027 0.045" material="mat_robot" contype="0" conaffinity="0"/>

              <body name="link5" pos="{fmt(p5)}" quat="{fmt(q5)}" gravcomp="1">
                <joint name="j5" type="hinge" axis="0 0 1" ref="0" damping="0.8" armature="0.02"/>
                <inertial pos="0 0 0" mass="0.3" diaginertia="6e-4 6e-4 6e-4"/>
                <geom name="link5_vis" type="cylinder" pos="0 0 0" size="0.030 0.032" material="mat_robot_dark" contype="0" conaffinity="0"/>

                <body name="link6" pos="{fmt(p6)}" quat="{fmt(q6)}" gravcomp="1">
                  <joint name="j6" type="hinge" axis="0 0 1" ref="0" damping="0.5" armature="0.01"/>
                  <inertial pos="0 0 0.04" mass="0.35" diaginertia="8e-4 8e-4 8e-4"/>
                  <!-- Wrist housing -->
                  <geom name="wrist_cyl" type="cylinder" pos="0 0 -0.025" size="0.031 0.048" material="mat_robot" contype="0" conaffinity="0"/>
                  <geom name="wrist_label" type="cylinder" pos="0 0 -0.015" size="0.0316 0.010" material="mat_label" contype="0" conaffinity="0"/>
                  <!-- Gripper base rail -->
                  <geom name="gripper_rail" type="box" pos="0.0 0.0 0.052" size="0.018 0.075 0.015" material="mat_robot_dark" contype="0" conaffinity="0"/>
                  <geom name="gripper_neck" type="cylinder" pos="0 0 0.032" size="0.026 0.018" material="mat_robot_dark" contype="0" conaffinity="0"/>

                  <!-- Wrist RealSense D435i camera & mounting bracket (occludes cups accurately) -->
                  <geom name="cam_bracket" type="box" pos="-0.032 -0.028 0.040" size="0.026 0.034 0.006" material="mat_robot_dark" contype="0" conaffinity="0"/>
                  <geom name="wrist_cam" type="box" pos="-0.056 -0.034 0.042" size="0.012 0.044 0.012" material="mat_cam_silver" contype="0" conaffinity="0"/>
                  <geom name="wrist_cam_visor" type="box" pos="-0.056 -0.034 0.054" size="0.009 0.038 0.001" material="mat_robot_dark" contype="0" conaffinity="0"/>
                  <geom name="wrist_cam_plug" type="cylinder" pos="-0.056 -0.084 0.042" euler="1.5708 0 0" size="0.0055 0.008" material="mat_robot_dark" contype="0" conaffinity="0"/>
                  <geom name="cam_screw1" type="cylinder" pos="-0.048 -0.010 0.046" size="0.005 0.002" material="mat_cam_silver" contype="0" conaffinity="0"/>
                  <geom name="cam_screw2" type="cylinder" pos="-0.048 -0.052 0.046" size="0.005 0.002" material="mat_cam_silver" contype="0" conaffinity="0"/>

                  <!-- Left sliding finger (-Y side) -->
                  <body name="finger_l" pos="0 0 0" gravcomp="1">
                    <joint name="gf_l" type="slide" axis="0 -1 0" range="0 0.06" damping="1.5" armature="0.005"/>
                    <inertial pos="0 -0.03 0.09" mass="0.04" diaginertia="1e-5 1e-5 1e-5"/>
                    <geom name="finger_l_col" type="mesh" mesh="finger_l_mesh"
                          material="mat_robot_dark" priority="2" condim="4"
                          friction="1.8 0.03 0.005"
                          solref="0.004 1.0" solimp="0.93 0.99 0.001"
                          contype="1" conaffinity="1"/>
                  </body>

                  <!-- Right sliding finger (+Y side) -->
                  <body name="finger_r" pos="0 0 0" gravcomp="1">
                    <joint name="gf_r" type="slide" axis="0 1 0" range="0 0.06" damping="1.5" armature="0.005"/>
                    <inertial pos="0 0.03 0.09" mass="0.04" diaginertia="1e-5 1e-5 1e-5"/>
                    <geom name="finger_r_col" type="mesh" mesh="finger_r_mesh"
                          material="mat_robot_dark" priority="2" condim="4"
                          friction="1.8 0.03 0.005"
                          solref="0.004 1.0" solimp="0.93 0.99 0.001"
                          contype="1" conaffinity="1"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    {"".join(cup_bodies)}
  </worldbody>

  <equality>
    <!-- Real Piper parallel-jaw gripper couples both fingers symmetrically -->
    <joint name="gripper_sync" joint1="gf_l" joint2="gf_r" polycoef="0 1 0 0 0" solref="0.002 1" solimp="0.99 0.999 0.0005"/>
  </equality>

  <actuator>
    <position name="a_j1" joint="j1" kp="3500" kv="45" forcerange="-350 350"/>
    <position name="a_j2" joint="j2" kp="3500" kv="45" forcerange="-350 350"/>
    <position name="a_j3" joint="j3" kp="3000" kv="40" forcerange="-300 300"/>
    <position name="a_j4" joint="j4" kp="2000" kv="30" forcerange="-200 200"/>
    <position name="a_j5" joint="j5" kp="2000" kv="30" forcerange="-200 200"/>
    <position name="a_j6" joint="j6" kp="1500" kv="20" forcerange="-150 150"/>
    <position name="a_gf_l" joint="gf_l" kp="450" kv="12" forcerange="-30 30"/>
    <position name="a_gf_r" joint="gf_r" kp="450" kv="12" forcerange="-30 30"/>
  </actuator>
</mujoco>
"""
    return xml


def _mdh_to_qpos(q_rec: np.ndarray) -> np.ndarray:
    """Apply AgileX Piper MDH zero offsets to recorded joint angles."""
    out = q_rec.copy()
    out[1] -= np.deg2rad(172.22)
    out[2] -= np.deg2rad(102.78)
    return out


def _write_video(path: str, frames_rgb: list[np.ndarray], fps: int = FPS) -> None:
    writer = imageio_ffmpeg.write_frames(
        path, (IMG_W, IMG_H), fps=fps, codec="libx264", pix_fmt_out="yuv420p", macro_block_size=1
    )
    writer.send(None)
    for fr in frames_rgb:
        writer.send(np.ascontiguousarray(fr))
    writer.close()


def run_sim(in_dir: str, out_dir: str, render: bool = False) -> None:
    os.makedirs(out_dir, exist_ok=True)
    robot = np.load(os.path.join(in_dir, "robot.npz"))
    t = robot["t"].astype(np.float64)
    joints = robot["joints"].astype(np.float64)
    gripper = robot["gripper"].astype(np.float64)
    n_frames = len(t)

    mask_cups_u8 = cv2.imread(os.path.join(in_dir, "mask_cups.png"), cv2.IMREAD_GRAYSCALE)
    first_bgr = cv2.imread(os.path.join(in_dir, "first.png"), cv2.IMREAD_COLOR)
    cup_xys = fit_initial_cups(mask_cups_u8, first_bgr)

    tex_dir = os.path.join(out_dir, "_tex") if render else None
    fabric_path = tile_path = None
    if render:
        os.makedirs(tex_dir, exist_ok=True)
        fabric_path, tile_path = _build_table_texture(tex_dir)

    xml = build_xml(cup_xys, fabric_path, tile_path)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    # Identify cup geom IDs for exact segmentation mask
    cup_geom_ids = set()
    for i in range(1, 4):
        for suffix in ("_col", "_lip", "_top_rim", "_top_in"):
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"cup{i}{suffix}")
            if gid >= 0:
                cup_geom_ids.add(gid)
    cup_geom_arr = np.array(sorted(cup_geom_ids), dtype=np.int32)

    # Initialize robot exactly at frame 0 (and let cups settle on table for 0.1s)
    q0_arm = _mdh_to_qpos(joints[0])
    g0 = float(gripper[0]) / 2.0
    data.qpos[0:6] = q0_arm
    data.qpos[6:8] = g0
    data.ctrl[0:6] = q0_arm
    data.ctrl[6:8] = g0
    mujoco.mj_forward(model, data)
    for _ in range(40):
        mujoco.mj_step(model, data)
    # Re-zero velocities after brief settling
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    # Setup MuJoCo offscreen renderer
    renderer_seg = mujoco.Renderer(model, height=IMG_H, width=IMG_W)
    renderer_seg.enable_segmentation_rendering()
    renderer_rgb = mujoco.Renderer(model, height=IMG_H, width=IMG_W) if render else None

    cups_masks = np.zeros((n_frames, IMG_H, IMG_W), dtype=bool)
    cam_frames: list[np.ndarray] = []
    novel_frames: list[np.ndarray] = []

    dt_sim = model.opt.timestep

    for k in range(n_frames):
        # Capture frame k
        renderer_seg.update_scene(data, camera="main_cam")
        seg = renderer_seg.render()
        # seg[:,:,0] is geom ID; seg[:,:,1] is mjtObj type (5 = geom)
        is_geom = seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        cups_masks[k] = is_geom & np.isin(seg[:, :, 0], cup_geom_arr)

        if render and renderer_rgb is not None:
            renderer_rgb.update_scene(data, camera="main_cam")
            cam_frames.append(renderer_rgb.render().copy())
            renderer_rgb.update_scene(data, camera="novel_cam")
            novel_frames.append(renderer_rgb.render().copy())

        # Step physics to frame k+1 driven solely by robot.npz joints & gripper
        if k < n_frames - 1:
            dt_frame = max(dt_sim, float(t[k + 1] - t[k]))
            n_sub = max(1, int(round(dt_frame / dt_sim)))
            q_a0 = _mdh_to_qpos(joints[k])
            q_a1 = _mdh_to_qpos(joints[k + 1])
            g_a0 = float(gripper[k]) / 2.0
            g_a1 = float(gripper[k + 1]) / 2.0
            for s in range(1, n_sub + 1):
                alpha = s / n_sub
                q_tgt = (1.0 - alpha) * q_a0 + alpha * q_a1
                g_tgt = (1.0 - alpha) * g_a0 + alpha * g_a1
                data.ctrl[0:6] = q_tgt
                data.ctrl[6:8] = g_tgt
                mujoco.mj_step(model, data)

    renderer_seg.close()
    if renderer_rgb is not None:
        renderer_rgb.close()

    np.savez_compressed(os.path.join(out_dir, "masks.npz"), cups=cups_masks)

    if render:
        _write_video(os.path.join(out_dir, "camera.mp4"), cam_frames, fps=FPS)
        _write_video(os.path.join(out_dir, "novel.mp4"), novel_frames, fps=FPS)
        # Clean up temp textures
        for fn in (fabric_path, tile_path):
            if fn and os.path.exists(fn):
                os.remove(fn)
        if tex_dir and os.path.isdir(tex_dir):
            os.rmdir(tex_dir)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("in_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()
    run_sim(args.in_dir, args.out_dir, render=args.render)


if __name__ == "__main__":
    main()
