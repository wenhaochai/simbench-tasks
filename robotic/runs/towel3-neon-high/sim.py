"""Physics-based bimanual YAM towel-folding simulator.

Usage:
    python sim.py IN OUT [--render]

Reads IN/first.png, IN/mask_towel.png, IN/robot.npz.
Writes OUT/masks.npz (key 'towel', bool (len(t), 480, 640)).
With --render, also writes OUT/camera.mp4 and OUT/novel.mp4 (640x480, 10 fps).
"""

import argparse
import ctypes
import os
import tempfile

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

cv2.setNumThreads(1)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Physical material & simulation parameters (fitted on dev/1..3)
# ---------------------------------------------------------------------------
SIM_CFG = {
    "nx": 47,
    "ny": 33,
    "substeps": 20,
    "iters": 10,
    "mass": 0.16,             # kg (waffle-weave cotton dish towel)
    "thickness": 0.0028,      # m (2.8 mm)
    "comp_stretch": 5.0e-6,   # XPBD in-plane stretch compliance
    "comp_shear": 1.0e-5,     # XPBD in-plane shear compliance
    "comp_bend": 50000.0,     # XPBD dihedral bending compliance (k_bend ~ 2e-5 Nm/rad)
    "bend_2hop_comp": 0.0,
    "drag": 8.0,              # s^-1 (air drag & fabric internal velocity damping)
    "mu_table_s": 0.70,       # static friction: cotton towel on laminate table
    "mu_table_k": 0.55,       # kinetic friction: cotton towel on laminate table
    "mu_cloth": 0.85,         # cloth-cloth self-collision friction
    "self_dist": 0.009,       # m (folded double-layer separation distance)
    "gravity": 9.81,          # m/s^2
    "z_table": 0.0,
    "k_pad": 5000.0,          # N/m (rubber finger pad + compressed fabric stiffness)
    "f_clamp_max": 15.0,      # N (max clamping normal force per vertex)
    "grip_inflate": 0.0028,   # m (finger contact half-thickness)
    "finger_tip_ext": 0.004,  # m (rubber finger tip reach beyond TCP)
    "mu_grip_s": 1.6,         # static friction: rubber inner gripper pad on towel
    "mu_grip_k": 1.3,         # kinetic friction: rubber inner gripper pad on towel
    "mu_outer": 0.18,         # smooth plastic outer shell friction of links/fingers
}


# ---------------------------------------------------------------------------
# C++ XPBD Cloth Engine ctypes bindings
# ---------------------------------------------------------------------------
class OBB(ctypes.Structure):
    _fields_ = [
        ("c", ctypes.c_double * 3),
        ("c_prev", ctypes.c_double * 3),
        ("R", ctypes.c_double * 9),
        ("R_prev", ctypes.c_double * 9),
        ("half", ctypes.c_double * 3),
        ("inflate", ctypes.c_double),
        ("mu_s", ctypes.c_double),
        ("mu_k", ctypes.c_double),
        ("mu_outer", ctypes.c_double),
        ("inner_y_sign", ctypes.c_int),
    ]


class SimParams(ctypes.Structure):
    _fields_ = [
        ("nx", ctypes.c_int),
        ("ny", ctypes.c_int),
        ("substeps", ctypes.c_int),
        ("iters", ctypes.c_int),
        ("mass", ctypes.c_double),
        ("thickness", ctypes.c_double),
        ("comp_stretch", ctypes.c_double),
        ("comp_shear", ctypes.c_double),
        ("comp_bend", ctypes.c_double),
        ("drag", ctypes.c_double),
        ("mu_table_s", ctypes.c_double),
        ("mu_table_k", ctypes.c_double),
        ("mu_cloth", ctypes.c_double),
        ("self_dist", ctypes.c_double),
        ("gravity", ctypes.c_double),
        ("z_table", ctypes.c_double),
        ("bend_2hop_comp", ctypes.c_double),
        ("k_pad", ctypes.c_double),
        ("f_clamp_max", ctypes.c_double),
    ]


def load_cloth_lib():
    lib_path = os.path.join(SCRIPT_DIR, "libcloth.so")
    lib = ctypes.CDLL(lib_path)
    lib.sim_create.argtypes = [ctypes.POINTER(SimParams), ctypes.POINTER(ctypes.c_double)]
    lib.sim_create.restype = ctypes.c_void_p
    lib.sim_destroy.argtypes = [ctypes.c_void_p]
    lib.sim_step_substep.argtypes = [
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.POINTER(OBB),
        ctypes.c_int,
    ]
    lib.sim_get_pos.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
    lib.rasterize_visible_towel.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(OBB),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    return lib


# ---------------------------------------------------------------------------
# Exact YAM 6-DOF Forward Kinematics & Robot Rigid-Body Geometry
# ---------------------------------------------------------------------------
def _rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def yam_fk(q):
    """Compute exact link frames of the 6-DOF YAM arm in its base frame."""
    p0 = np.zeros(3, dtype=np.float64)
    R0 = _rot_z(q[0])
    p1 = p0 + R0 @ np.array([0.020, 0.0, 0.104])
    R1 = R0 @ _rot_y(q[1])
    p2 = p1 + R1 @ np.array([-0.264, 0.0, 0.0])
    R2 = R1 @ _rot_y(-q[2])
    p3 = p2 + R2 @ np.array([0.245, 0.0, 0.060])
    R3 = R2 @ _rot_y(-q[3])
    p4 = p3 + R3 @ np.array([0.074, 0.0, 0.0])
    R4 = R3 @ _rot_z(-q[4])
    R5 = R4 @ _rot_x(q[5])
    return p0, p1, p2, p3, p4, R0, R1, R2, R3, R4, R5


def build_arm_obbs(q, g, R_b, t_b, ho, cfg):
    """Build world-frame oriented bounding boxes for all links of one YAM arm."""
    p0, p1, p2, p3, p4, R0, R1, R2, R3, R4, R5 = yam_fk(q)
    mu_s = cfg["mu_grip_s"]
    mu_k = cfg["mu_grip_k"]
    mu_o = cfg["mu_outer"]
    g_inf = cfg["grip_inflate"]
    tip_ext = cfg["finger_tip_ext"]

    out = []

    def add(p_base, R_loc, loc_c, hs, inflate, ms, mk, mo, isgn):
        c_b = p_base + R_loc @ np.asarray(loc_c, dtype=np.float64)
        c_w = R_b @ c_b + t_b
        R_w = R_b @ R_loc
        out.append((c_w, R_w, np.asarray(hs, dtype=np.float64), inflate, ms, mk, mo, isgn))

    # Parallel-jaw gripper fingers (inner rubber pads face +/-Y toward gap)
    h = ho * (1.0 - float(g))
    fx_start = 0.098
    fx_end = 0.170 + tip_ext
    fx_c = 0.5 * (fx_start + fx_end)
    fx_h = 0.5 * (fx_end - fx_start)
    add(p4, R5, [fx_c, +(h + 0.005), 0.0], [fx_h, 0.005, 0.013], g_inf, mu_s, mu_k, mu_o, +1)
    add(p4, R5, [fx_c, -(h + 0.005), 0.0], [fx_h, 0.005, 0.013], g_inf, mu_s, mu_k, mu_o, -1)
    # Gripper linear rail and arm links
    add(p4, R5, [0.080, 0.0, 0.0], [0.020, 0.056, 0.022], 0.002, mu_o, mu_o, mu_o, 0)
    add(p0, R0, [0.0, 0.0, 0.045], [0.042, 0.042, 0.045], 0.002, mu_o, mu_o, mu_o, 0)
    add(p1, R1, [-0.01, 0.0, 0.0], [0.040, 0.042, 0.042], 0.002, mu_o, mu_o, mu_o, 0)
    add(p1, R1, [-0.125, 0.0, -0.012], [0.105, 0.032, 0.032], 0.002, mu_o, mu_o, mu_o, 0)
    add(p2, R1, [-0.015, 0.0, -0.005], [0.052, 0.044, 0.045], 0.002, mu_o, mu_o, mu_o, 0)
    add(p2, R2, [-0.005, 0.0, 0.042], [0.048, 0.044, 0.048], 0.002, mu_o, mu_o, mu_o, 0)
    add(p2, R2, [0.125, 0.0, 0.064], [0.105, 0.032, 0.028], 0.002, mu_o, mu_o, mu_o, 0)
    add(p3, R3, [0.035, 0.0, 0.005], [0.040, 0.028, 0.028], 0.002, mu_o, mu_o, mu_o, 0)
    add(p4, R4, [0.005, 0.0, 0.058], [0.035, 0.032, 0.052], 0.002, mu_o, mu_o, mu_o, 0)
    add(p4, R5, [0.035, 0.0, 0.0], [0.035, 0.026, 0.026], 0.002, mu_o, mu_o, mu_o, 0)
    add(p4, R5, [0.088, 0.0, 0.046], [0.022, 0.022, 0.026], 0.002, mu_o, mu_o, mu_o, 0)
    add(p4, R5, [0.105, 0.0, 0.076], [0.024, 0.026, 0.016], 0.002, mu_o, mu_o, mu_o, 0)
    return out


def pack_obbs(list_prev, list_curr):
    n = len(list_curr)
    arr = (OBB * n)()
    for i, (bp, bc) in enumerate(zip(list_prev, list_curr)):
        arr[i].c[:] = bc[0]
        arr[i].c_prev[:] = bp[0]
        arr[i].R[:] = bc[1].ravel()
        arr[i].R_prev[:] = bp[1].ravel()
        arr[i].half[:] = bc[2]
        arr[i].inflate = bc[3]
        arr[i].mu_s = bc[4]
        arr[i].mu_k = bc[5]
        arr[i].mu_outer = bc[6]
        arr[i].inner_y_sign = bc[7]
    return arr, n


# ---------------------------------------------------------------------------
# Initial Towel Start-State Fitting from First Frame Mask
# ---------------------------------------------------------------------------
def unproject_to_z(uv, z_plane, f, cx, cy, k1, R_cw, cam_pos):
    xd = (uv[0] - cx) / f
    yd = (uv[1] - cy) / f
    x, y = xd, yd
    for _ in range(5):
        sc = 1.0 + k1 * (x * x + y * y)
        x = xd / sc
        y = yd / sc
    ray_w = R_cw.T @ np.array([x, y, 1.0], dtype=np.float64)
    return cam_pos + ((z_plane - cam_pos[2]) / ray_w[2]) * ray_w


def fit_initial_towel_mesh(mask_path, nx, ny, z_init, calib):
    """Fit a smooth Coons-patch cloth grid on z=z_init to mask_towel.png (rotation-invariant)."""
    m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) > 127
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)[:, 0, :].astype(np.float64)

    f, cx, cy, k1 = float(calib["f"]), float(calib["cx"]), float(calib["cy"]), float(calib["k1"])
    R_cw, cam_pos = calib["R_cw"], calib["cam_pos"]

    # Unproject entire contour onto table plane z=z_init and fit metric minimum-area box
    pw = np.array([unproject_to_z(uv, z_init, f, cx, cy, k1, R_cw, cam_pos) for uv in cnt])
    rect = cv2.minAreaRect(pw[:, :2].astype(np.float32))
    box = cv2.boxPoints(rect)
    c_idxs = [int(np.argmin(np.linalg.norm(pw[:, :2] - b, axis=1))) for b in box]

    # Order corners consistently in world space: TL (+X,+Y), TR (+X,-Y), BR (-X,-Y), BL (-X,+Y)
    # Sort by world X descending -> far pair (top), near pair (bottom); then Y descending -> left, right
    order_x = np.argsort(-pw[c_idxs, 0])
    top2 = [c_idxs[order_x[0]], c_idxs[order_x[1]]]
    bot2 = [c_idxs[order_x[2]], c_idxs[order_x[3]]]
    i_tl, i_tr = sorted(top2, key=lambda idx: -pw[idx, 1])
    i_bl, i_br = sorted(bot2, key=lambda idx: -pw[idx, 1])

    n_c = len(cnt)

    def get_arc_3d(i0, i1, n_pts):
        d_fwd = (i1 - i0) % n_c
        d_bwd = (i0 - i1) % n_c
        if d_fwd <= d_bwd:
            idxs = [(i0 + k) % n_c for k in range(d_fwd + 1)]
        else:
            idxs = [(i0 - k) % n_c for k in range(d_bwd + 1)]
        arc = cnt[idxs]
        ds = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(arc, axis=0), axis=1))])
        s_uni = np.linspace(0.0, ds[-1], n_pts)
        uv_res = np.column_stack([np.interp(s_uni, ds, arc[:, 0]), np.interp(s_uni, ds, arc[:, 1])])
        if n_pts > 5:
            sm = uv_res.copy()
            for _ in range(2):
                sm[1:-1] = 0.25 * sm[:-2] + 0.5 * sm[1:-1] + 0.25 * sm[2:]
            uv_res = sm
        return np.array([unproject_to_z(uv, z_init, f, cx, cy, k1, R_cw, cam_pos) for uv in uv_res])

    top = get_arc_3d(i_tl, i_tr, nx)
    bot = get_arc_3d(i_bl, i_br, nx)
    lft = get_arc_3d(i_tl, i_bl, ny)
    rgt = get_arc_3d(i_tr, i_br, ny)

    u = np.linspace(0.0, 1.0, nx)[None, :, None]
    v = np.linspace(0.0, 1.0, ny)[:, None, None]
    grid = (
        ((1.0 - v) * top[None, :, :] + v * bot[None, :, :])
        + ((1.0 - u) * lft[:, None, :] + u * rgt[:, None, :])
        - (
            (1.0 - v) * (1.0 - u) * top[0]
            + (1.0 - v) * u * top[-1]
            + v * (1.0 - u) * bot[0]
            + v * u * bot[-1]
        )
    )
    grid[:, :, 2] = z_init
    return np.ascontiguousarray(grid.reshape(-1, 3), dtype=np.float64)


# ---------------------------------------------------------------------------
# MuJoCo Dual-View Photorealistic Renderer (--render)
# ---------------------------------------------------------------------------
def _mat_to_mjquat(R):
    q = Rotation.from_matrix(R).as_quat()
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def _extract_towel_texture(first_png, mask_png, init_pos, nx, ny, calib, tex_size=512):
    im = cv2.imread(first_png)
    mask = cv2.imread(mask_png, cv2.IMREAD_GRAYSCALE) > 127
    filled = im.copy()
    m_cur = mask.copy()
    kernel = np.ones((5, 5), np.uint8)
    for _ in range(12):
        m_dil = cv2.dilate(m_cur.astype(np.uint8), kernel) > 0
        ring = m_dil & (~m_cur)
        if not ring.any():
            break
        num = cv2.blur((filled * m_cur[:, :, None]).astype(np.float32), (5, 5))
        den = cv2.blur(m_cur.astype(np.float32), (5, 5))[:, :, None]
        filled[ring] = np.clip(num[ring] / np.maximum(den[ring], 1e-5), 0, 255).astype(np.uint8)
        m_cur = m_dil

    grid = init_pos.reshape(ny, nx, 3)
    pts_hi = np.zeros((tex_size, tex_size, 3), dtype=np.float64)
    for c in range(3):
        pts_hi[:, :, c] = cv2.resize(grid[:, :, c], (tex_size, tex_size), interpolation=cv2.INTER_LINEAR)

    R_cw, t_cw = calib["R_cw"], calib["t_cw"]
    f, cx, cy, k1 = float(calib["f"]), float(calib["cx"]), float(calib["cy"]), float(calib["k1"])
    pc = pts_hi @ R_cw.T + t_cw[None, None, :]
    x = pc[:, :, 0] / pc[:, :, 2]
    y = pc[:, :, 1] / pc[:, :, 2]
    sc = 1.0 + k1 * (x * x + y * y)
    map_x = (f * x * sc + cx).astype(np.float32)
    map_y = (f * y * sc + cy).astype(np.float32)
    tex_bgr = cv2.remap(filled, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return tex_bgr[:, :, ::-1]


def _compute_cloth_shell(pos, nx, ny, half_thick=0.0014):
    grid = pos.reshape(ny, nx, 3)
    dx = np.empty_like(grid)
    dx[:, 1:-1] = grid[:, 2:] - grid[:, :-2]
    dx[:, 0] = grid[:, 1] - grid[:, 0]
    dx[:, -1] = grid[:, -1] - grid[:, -2]
    dy = np.empty_like(grid)
    dy[1:-1, :] = grid[2:, :] - grid[:-2, :]
    dy[0, :] = grid[1, :] - grid[0, :]
    dy[-1, :] = grid[-1, :] - grid[-2, :]
    n = np.cross(dy, dx)
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-8)
    n_flat = n.reshape(-1, 3)
    return (
        np.vstack([pos + half_thick * n_flat, pos - half_thick * n_flat]).astype(np.float32),
        np.vstack([n_flat, -n_flat]).astype(np.float32),
    )


def _write_finger_obj(path, sgn):
    pts = [
        [-0.036, 0.0, -0.013],
        [+0.036, 0.0, -0.012],
        [+0.036, sgn * 0.006, -0.012],
        [-0.036, sgn * 0.024, -0.013],
        [-0.036, 0.0, +0.013],
        [+0.036, 0.0, +0.012],
        [+0.036, sgn * 0.006, +0.012],
        [-0.036, sgn * 0.024, +0.013],
    ]
    faces = [
        (0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6),
        (0, 4, 5), (0, 5, 1), (1, 5, 6), (1, 6, 2),
        (2, 6, 7), (2, 7, 3), (3, 7, 4), (3, 4, 0),
    ]
    with open(path, "w") as f_obj:
        for pt in pts:
            f_obj.write(f"v {pt[0]:.5f} {pt[1]:.5f} {pt[2]:.5f}\n")
        for a, b, c in faces:
            if sgn > 0:
                f_obj.write(f"f {a+1} {b+1} {c+1}\n")
            else:
                f_obj.write(f"f {a+1} {c+1} {b+1}\n")


def render_videos(traj_pos, nx, ny, robot, calib, in_dir, out_dir):
    import imageio_ffmpeg
    import mujoco

    first_png = os.path.join(in_dir, "first.png")
    mask_png = os.path.join(in_dir, "mask_towel.png")
    qL, gL = robot["joints_left"], robot["gripper_left"]
    qR, gR = robot["joints_right"], robot["gripper_right"]
    R_L, t_L, R_R, t_R = calib["R_L"], calib["t_L"], calib["R_R"], calib["t_R"]
    ho = float(calib["ho"])

    with tempfile.TemporaryDirectory() as td:
        tex_rgb = _extract_towel_texture(first_png, mask_png, traj_pos[0], nx, ny, calib)
        cv2.imwrite(os.path.join(td, "towel.png"), tex_rgb[:, :, ::-1])
        _write_finger_obj(os.path.join(td, "finger_p.obj"), +1.0)
        _write_finger_obj(os.path.join(td, "finger_m.obj"), -1.0)

        verts0, _ = _compute_cloth_shell(traj_pos[0], nx, ny, half_thick=0.0014)
        N = nx * ny
        u_tc, v_tc = np.meshgrid(np.linspace(0.005, 0.995, nx), np.linspace(0.005, 0.995, ny))
        tcs = np.vstack([np.stack([u_tc.ravel(), 1.0 - v_tc.ravel()], axis=1)] * 2)
        faces = []
        for iy in range(ny - 1):
            for ix in range(nx - 1):
                i00 = iy * nx + ix
                i01 = i00 + 1
                i10 = i00 + nx
                i11 = i10 + 1
                faces.append([i00, i10, i11])
                faces.append([i00, i11, i01])
                faces.append([N + i00, N + i11, N + i10])
                faces.append([N + i00, N + i01, N + i11])
        for ix in range(nx - 1):
            a, b = ix, ix + 1
            faces.append([a, b, N + b]); faces.append([a, N + b, N + a])
            a, b = (ny - 1) * nx + ix, (ny - 1) * nx + ix + 1
            faces.append([a, N + b, b]); faces.append([a, N + a, N + b])
        for iy in range(ny - 1):
            a, b = iy * nx, (iy + 1) * nx
            faces.append([a, N + b, b]); faces.append([a, N + a, N + b])
            a, b = iy * nx + (nx - 1), (iy + 1) * nx + (nx - 1)
            faces.append([a, b, N + b]); faces.append([a, N + b, N + a])

        with open(os.path.join(td, "towel.obj"), "w") as f_obj:
            for v in verts0:
                f_obj.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            for t in tcs:
                f_obj.write(f"vt {t[0]:.5f} {t[1]:.5f}\n")
            for fc in faces:
                f_obj.write(f"f {fc[0]+1}/{fc[0]+1} {fc[1]+1}/{fc[1]+1} {fc[2]+1}/{fc[2]+1}\n")

        R_cw, cam_pos = calib["R_cw"], calib["cam_pos"]
        R_mjcam = R_cw.T @ np.diag([1.0, -1.0, -1.0])
        cam_quat = _mat_to_mjquat(R_mjcam)
        f_cal = float(calib["f"])
        H_ren, W_ren = 576, 768
        fovy_cam = float(np.degrees(2.0 * np.arctan((H_ren * 0.5) / f_cal)))

        # Clearly different elevated front-right 3/4 viewpoint showing both arms & unobstructed 3D fold
        nov_pos = np.array([1.14, -0.60, 0.64])
        nov_target = np.array([0.36, 0.00, 0.10])
        z_nov = nov_pos - nov_target
        z_nov /= np.linalg.norm(z_nov)
        x_nov = np.cross(np.array([0.0, 0.0, 1.0]), z_nov)
        x_nov /= np.linalg.norm(x_nov)
        y_nov = np.cross(z_nov, x_nov)
        nov_quat = _mat_to_mjquat(np.column_stack([x_nov, y_nov, z_nov]))

        def arm_xml(prefix, led=False):
            led_g = (
                '<geom type="sphere" size="0.0035" pos="0.025 0.035 0.004" material="led_mat" contype="0" conaffinity="0"/>'
                '<geom type="sphere" size="0.003" pos="-0.005 0.033 0.075" material="led_mat" contype="0" conaffinity="0"/>'
                if led
                else ""
            )
            return f"""
            <body name="{prefix}_l0" mocap="true">
              <geom type="cylinder" size="0.044 0.045" pos="0 0 0.045" material="dark_mat" contype="0" conaffinity="0"/>
              <geom type="box" size="0.044 0.046 0.038" pos="0.008 0 0.088" material="dark_mat" contype="0" conaffinity="0"/>
            </body>
            <body name="{prefix}_l1" mocap="true">
              <geom type="cylinder" size="0.042 0.044" pos="0 0 0" quat="0.7071 0.7071 0 0" material="dark_mat" contype="0" conaffinity="0"/>
              <geom type="box" size="0.105 0.032 0.029" pos="-0.125 0 -0.008" material="white_mat" contype="0" conaffinity="0"/>
              <geom type="box" size="0.050 0.043 0.042" pos="-0.264 0 -0.005" material="dark_mat" contype="0" conaffinity="0"/>
              <geom type="cylinder" size="0.044 0.045" pos="-0.264 0 0" quat="0.7071 0.7071 0 0" material="dark_mat" contype="0" conaffinity="0"/>
            </body>
            <body name="{prefix}_l2" mocap="true">
              <geom type="box" size="0.045 0.044 0.045" pos="-0.005 0 0.040" material="dark_mat" contype="0" conaffinity="0"/>
              <geom type="box" size="0.105 0.031 0.026" pos="0.122 0 0.064" material="white_mat" contype="0" conaffinity="0"/>
              <geom type="cylinder" size="0.028 0.030" pos="0.245 0 0.060" quat="0.7071 0.7071 0 0" material="dark_mat" contype="0" conaffinity="0"/>
            </body>
            <body name="{prefix}_l3" mocap="true">
              <geom type="box" size="0.038 0.027 0.027" pos="0.036 0 0.004" material="dark_mat" contype="0" conaffinity="0"/>
            </body>
            <body name="{prefix}_l4" mocap="true">
              <geom type="box" size="0.034 0.031 0.050" pos="0.005 0 0.058" material="dark_mat" contype="0" conaffinity="0"/>
              <geom type="cylinder" size="0.025 0.036" pos="0.036 0 0" quat="0.7071 0 0.7071 0" material="dark_mat" contype="0" conaffinity="0"/>
            </body>
            <body name="{prefix}_l5" mocap="true">
              <geom type="box" size="0.020 0.056 0.020" pos="0.080 0 0" material="dark_mat" contype="0" conaffinity="0"/>
              <geom type="box" size="0.020 0.018 0.025" pos="0.088 0 0.044" material="dark_mat" contype="0" conaffinity="0"/>
              <geom type="box" size="0.023 0.025 0.015" pos="0.105 0 0.075" material="silver_mat" contype="0" conaffinity="0"/>
              <geom type="box" size="0.003 0.018 0.010" pos="0.128 0 0.075" rgba="0.05 0.05 0.06 1" contype="0" conaffinity="0"/>
              {led_g}
            </body>
            <body name="{prefix}_fp" mocap="true">
              <geom type="mesh" mesh="finger_p_mesh" material="dark_mat" contype="0" conaffinity="0"/>
              <geom type="box" size="0.035 0.0012 0.012" pos="0.0 0.0005 0.0" material="rubber_mat" contype="0" conaffinity="0"/>
            </body>
            <body name="{prefix}_fm" mocap="true">
              <geom type="mesh" mesh="finger_m_mesh" material="dark_mat" contype="0" conaffinity="0"/>
              <geom type="box" size="0.035 0.0012 0.012" pos="0.0 -0.0005 0.0" material="rubber_mat" contype="0" conaffinity="0"/>
            </body>
            """

        xml = f"""
        <mujoco>
          <visual>
            <global offwidth="{W_ren}" offheight="{H_ren}"/>
            <quality shadowsize="2048"/>
            <headlight ambient="0.34 0.34 0.34" diffuse="0.16 0.16 0.16" specular="0.04 0.04 0.04"/>
          </visual>
          <asset>
            <texture type="skybox" builtin="gradient" rgb1="0.86 0.88 0.90" rgb2="0.58 0.60 0.63" width="256" height="256"/>
            <texture name="towel_tex" type="2d" file="{os.path.join(td, 'towel.png')}"/>
            <material name="towel_mat" texture="towel_tex" specular="0.03" shininess="0.05" reflectance="0.0"/>
            <material name="table_mat" rgba="0.74 0.75 0.73 1" specular="0.35" shininess="0.45"/>
            <material name="seam_mat" rgba="0.24 0.25 0.24 1" specular="0.1" shininess="0.1"/>
            <material name="white_mat" rgba="0.86 0.88 0.92 1" specular="0.30" shininess="0.35"/>
            <material name="dark_mat" rgba="0.11 0.12 0.13 1" specular="0.25" shininess="0.30"/>
            <material name="rubber_mat" rgba="0.06 0.06 0.07 1" specular="0.05" shininess="0.05"/>
            <material name="silver_mat" rgba="0.78 0.80 0.83 1" specular="0.65" shininess="0.65"/>
            <material name="led_mat" rgba="0.2 1.0 0.35 1" emission="0.9"/>
            <mesh name="towel_mesh" file="{os.path.join(td, 'towel.obj')}"/>
            <mesh name="finger_p_mesh" file="{os.path.join(td, 'finger_p.obj')}"/>
            <mesh name="finger_m_mesh" file="{os.path.join(td, 'finger_m.obj')}"/>
          </asset>
          <worldbody>
            <light pos="0.20 -0.30 3.00" dir="0.08 0.10 -1" cutoff="75" diffuse="0.50 0.50 0.48" specular="0.35 0.35 0.35" castshadow="true"/>
            <light pos="0.90 0.50 2.50" dir="-0.20 -0.15 -1" cutoff="80" diffuse="0.22 0.22 0.22" specular="0.08 0.08 0.08" castshadow="false"/>
            <camera name="recorded" pos="{cam_pos[0]:.5f} {cam_pos[1]:.5f} {cam_pos[2]:.5f}" quat="{cam_quat[0]:.6f} {cam_quat[1]:.6f} {cam_quat[2]:.6f} {cam_quat[3]:.6f}" fovy="{fovy_cam:.4f}"/>
            <camera name="novel" pos="{nov_pos[0]:.5f} {nov_pos[1]:.5f} {nov_pos[2]:.5f}" quat="{nov_quat[0]:.6f} {nov_quat[1]:.6f} {nov_quat[2]:.6f} {nov_quat[3]:.6f}" fovy="46.0"/>

            <geom type="plane" size="2.2 2.2 0.1" material="table_mat" contype="0" conaffinity="0"/>
            <geom type="box" size="0.65 0.0018 0.0003" pos="0.65 0.015 0.0002" material="seam_mat" contype="0" conaffinity="0"/>
            <geom type="box" size="0.022 0.46 0.020" pos="-0.005 0.0 0.018" material="dark_mat" contype="0" conaffinity="0"/>
            <geom name="towel_g" type="mesh" mesh="towel_mesh" material="towel_mat" contype="0" conaffinity="0"/>
            {arm_xml("L", led=False)}
            {arm_xml("R", led=True)}
          </worldbody>
        </mujoco>
        """
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        towel_mesh_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MESH, "towel_mesh")
        # Reset MuJoCo's automatic mesh inertia centering/rotation so mesh_vert is in exact world coordinates!
        towel_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "towel_g")
        m.geom_pos[towel_gid] = [0.0, 0.0, 0.0]
        m.geom_quat[towel_gid] = [1.0, 0.0, 0.0, 0.0]

        # Cache mocap IDs for fast per-frame updates
        mocap_ids = {}
        for pref in ("L", "R"):
            for part in ("l0", "l1", "l2", "l3", "l4", "l5", "fp", "fm"):
                bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{pref}_{part}")
                mocap_ids[(pref, part)] = m.body_mocapid[bid]

        # Precompute exact distortion/principal-point remap for recorded camera
        cx, cy, k1 = float(calib["cx"]), float(calib["cy"]), float(calib["k1"])
        uu, vv = np.meshgrid(np.arange(640, dtype=np.float64), np.arange(480, dtype=np.float64))
        xd = (uu - cx) / f_cal
        yd = (vv - cy) / f_cal
        x, y = xd.copy(), yd.copy()
        for _ in range(5):
            sc = 1.0 + k1 * (x * x + y * y)
            x = xd / sc
            y = yd / sc
        map_x = (f_cal * x + W_ren * 0.5).astype(np.float32)
        map_y = (f_cal * y + H_ren * 0.5).astype(np.float32)

        # Use a SINGLE Renderer/EGL context so mjr_uploadMesh updates both recorded & novel cameras cleanly!
        ren = mujoco.Renderer(m, height=H_ren, width=W_ren)

        w_cam = imageio_ffmpeg.write_frames(
            os.path.join(out_dir, "camera.mp4"),
            (640, 480),
            fps=10,
            codec="libx264",
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
        )
        w_nov = imageio_ffmpeg.write_frames(
            os.path.join(out_dir, "novel.mp4"),
            (640, 480),
            fps=10,
            codec="libx264",
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
        )
        w_cam.send(None)
        w_nov.send(None)

        def set_arm(pref, q, g, R_b, t_b):
            p0, p1, p2, p3, p4, R0, R1, R2, R3, R4, R5 = yam_fk(q)
            h = ho * (1.0 - float(g))
            fx_c = 0.136
            poses = [
                ("l0", p0, R0),
                ("l1", p1, R1),
                ("l2", p2, R2),
                ("l3", p3, R3),
                ("l4", p4, R4),
                ("l5", p4, R5),
                ("fp", p4 + R5 @ np.array([fx_c, +h, 0.0]), R5),
                ("fm", p4 + R5 @ np.array([fx_c, -h, 0.0]), R5),
            ]
            for part, pl, Rl in poses:
                mid = mocap_ids[(pref, part)]
                d.mocap_pos[mid] = R_b @ pl + t_b
                d.mocap_quat[mid] = _mat_to_mjquat(R_b @ Rl)

        v_adr = int(m.mesh_vertadr[towel_mesh_id])
        v_num = int(m.mesh_vertnum[towel_mesh_id])
        n_adr = int(m.mesh_normaladr[towel_mesh_id])
        n_num = int(m.mesh_normalnum[towel_mesh_id])

        try:
            for fr in range(len(traj_pos)):
                verts, norms = _compute_cloth_shell(traj_pos[fr], nx, ny, half_thick=0.0014)
                m.mesh_vert[v_adr : v_adr + v_num] = verts
                m.mesh_normal[n_adr : n_adr + n_num] = norms
                mujoco.mjr_uploadMesh(m, ren._mjr_context, towel_mesh_id)

                set_arm("L", qL[fr], gL[fr], R_L, t_L)
                set_arm("R", qR[fr], gR[fr], R_R, t_R)
                mujoco.mj_forward(m, d)

                ren.update_scene(d, camera="recorded")
                im_cam = cv2.remap(ren.render(), map_x, map_y, interpolation=cv2.INTER_LINEAR)
                w_cam.send(np.ascontiguousarray(im_cam).tobytes())

                ren.update_scene(d, camera="novel")
                im_nov = cv2.resize(ren.render(), (640, 480), interpolation=cv2.INTER_AREA)
                w_nov.send(np.ascontiguousarray(im_nov).tobytes())
        finally:
            w_cam.close()
            w_nov.close()
            ren.close()


# ---------------------------------------------------------------------------
# Main Simulation Pipeline
# ---------------------------------------------------------------------------
def run_simulation(in_dir, out_dir, render=False):
    os.makedirs(out_dir, exist_ok=True)
    lib = load_cloth_lib()
    calib = np.load(os.path.join(SCRIPT_DIR, "calib.npz"))
    robot = np.load(os.path.join(in_dir, "robot.npz"))

    t_arr = robot["t"]
    n_frames = len(t_arr)
    qL, gL = robot["joints_left"], robot["gripper_left"]
    qR, gR = robot["joints_right"], robot["gripper_right"]

    cfg = SIM_CFG
    p = SimParams()
    p.nx = cfg["nx"]
    p.ny = cfg["ny"]
    p.substeps = cfg["substeps"]
    p.iters = cfg["iters"]
    p.mass = cfg["mass"]
    p.thickness = cfg["thickness"]
    p.comp_stretch = cfg["comp_stretch"]
    p.comp_shear = cfg["comp_shear"]
    p.comp_bend = cfg["comp_bend"]
    p.bend_2hop_comp = cfg["bend_2hop_comp"]
    p.drag = cfg["drag"]
    p.mu_table_s = cfg["mu_table_s"]
    p.mu_table_k = cfg["mu_table_k"]
    p.mu_cloth = cfg["mu_cloth"]
    p.self_dist = cfg["self_dist"]
    p.gravity = cfg["gravity"]
    p.z_table = cfg["z_table"]
    p.k_pad = cfg["k_pad"]
    p.f_clamp_max = cfg["f_clamp_max"]

    mask_path = os.path.join(in_dir, "mask_towel.png")
    init_pos = fit_initial_towel_mesh(mask_path, p.nx, p.ny, p.z_table + 0.5 * p.thickness, calib)

    sim = lib.sim_create(ctypes.byref(p), init_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

    R_L, t_L = calib["R_L"], calib["t_L"]
    R_R, t_R = calib["R_R"], calib["t_R"]
    R_cw = np.ascontiguousarray(calib["R_cw"], dtype=np.float64)
    t_cw = np.ascontiguousarray(calib["t_cw"], dtype=np.float64)
    f, cx, cy, k1 = float(calib["f"]), float(calib["cx"]), float(calib["cy"]), float(calib["k1"])
    ho = float(calib["ho"])

    masks = np.zeros((n_frames, 480, 640), dtype=np.uint8)
    pos_buf = np.zeros((p.nx * p.ny, 3), dtype=np.float64)
    traj_pos = np.zeros((n_frames, p.nx * p.ny, 3), dtype=np.float64) if render else None

    try:
        # Frame 0
        lib.sim_get_pos(sim, pos_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        if render:
            traj_pos[0] = pos_buf
        vis0 = build_arm_obbs(qL[0], gL[0], R_L, t_L, ho, cfg) + build_arm_obbs(qR[0], gR[0], R_R, t_R, ho, cfg)
        av, nv = pack_obbs(vis0, vis0)
        lib.rasterize_visible_towel(
            pos_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            p.nx, p.ny, av, nv,
            R_cw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            t_cw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            f, cx, cy, k1, 640, 480,
            masks[0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )

        prev_obbs = vis0

        for fr in range(1, n_frames):
            dt_frame = float(t_arr[fr] - t_arr[fr - 1])
            if dt_frame <= 0.0:
                dt_frame = 0.1
            n_sub = max(1, int(round(p.substeps * (dt_frame / 0.1))))
            dt_sub = dt_frame / n_sub

            for s in range(1, n_sub + 1):
                a = s / n_sub
                qL_s = (1.0 - a) * qL[fr - 1] + a * qL[fr]
                gL_s = (1.0 - a) * gL[fr - 1] + a * gL[fr]
                qR_s = (1.0 - a) * qR[fr - 1] + a * qR[fr]
                gR_s = (1.0 - a) * gR[fr - 1] + a * gR[fr]
                curr_obbs = (
                    build_arm_obbs(qL_s, gL_s, R_L, t_L, ho, cfg)
                    + build_arm_obbs(qR_s, gR_s, R_R, t_R, ho, cfg)
                )
                ap, np_ = pack_obbs(prev_obbs, curr_obbs)
                lib.sim_step_substep(sim, dt_sub, ap, np_)
                prev_obbs = curr_obbs

            lib.sim_get_pos(sim, pos_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
            if render:
                traj_pos[fr] = pos_buf
            av, nv = pack_obbs(prev_obbs, prev_obbs)
            lib.rasterize_visible_towel(
                pos_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                p.nx, p.ny, av, nv,
                R_cw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                t_cw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                f, cx, cy, k1, 640, 480,
                masks[fr].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
    finally:
        lib.sim_destroy(sim)

    np.savez_compressed(os.path.join(out_dir, "masks.npz"), towel=masks.astype(bool))

    if render:
        render_videos(traj_pos, p.nx, p.ny, robot, calib, in_dir, out_dir)


def main():
    ap = argparse.ArgumentParser(description="YAM bimanual towel-folding physics simulator")
    ap.add_argument("in_dir", help="Input directory containing first.png, mask_towel.png, robot.npz")
    ap.add_argument("out_dir", help="Output directory for masks.npz (and mp4s with --render)")
    ap.add_argument("--render", action="store_true", help="Render camera.mp4 and novel.mp4")
    args = ap.parse_args()
    run_simulation(args.in_dir, args.out_dir, render=args.render)


if __name__ == "__main__":
    main()
