#!/usr/bin/env python3
"""Physics-based two-arm YAM robot towel-folding simulator (MuJoCo 4.2 flexcomp).

Usage:
    python sim.py IN OUT [--render]
"""
import argparse
import os
import sys
import time
import cv2
import imageio_ffmpeg
import mujoco
import numpy as np

# Ensure single-threaded predictable execution if caller didn't set it
os.environ.setdefault("MUJOCO_GL", "egl")

# ---------------------------------------------------------------------------
# Calibrated scene parameters (fitted on /task/dev/1..3 robot silhouettes &
# towel geometry; world frame: z=0 is the table surface, +x forward away
# from camera/rail, +y left, +z up).
# ---------------------------------------------------------------------------
DEFAULT_CFG = {
    # Camera intrinsics & extrinsics (640x480)
    "fx": 430.85,
    "fy": 430.85,
    "cx": 320.0,
    "cy": 240.0,
    "cam_pos": np.array([-0.0311, -0.0041, 0.5393], dtype=float),
    "cam_pitch": 0.59376,   # rad forward tilt from straight down
    "cam_yaw": 0.03513,     # rad around world +z
    "cam_roll": 0.01661,    # rad around optical axis

    # Robot base poses in world frame (z=0 is table plane)
    "left_base": np.array([-0.0006, 0.2765, 0.0125], dtype=float),
    "left_yaw": 0.0000,
    "right_base": np.array([0.0000, -0.2735, 0.0125], dtype=float),
    "right_yaw": -0.0005,

    # Cloth grid & material properties
    "grid_u": 17,              # columns along towel width (left-right)
    "grid_v": 13,              # rows along towel depth (front-back)
    "towel_mass": 0.11,        # kg
    "towel_radius": 0.0060,    # m collision thickness half-margin (fluffy microfiber)
    "towel_thickness": 0.0012, # m shell bending thickness
    "towel_young": 2.2e5,      # Pa (membrane + bending via elastic2d="both")
    "towel_poisson": 0.30,
    "towel_damping": 0.08,

    # Friction & contact
    "mu_table": 0.45,          # table-cloth Coulomb friction
    "mu_towel": 0.70,          # cloth self-friction
    "mu_jaw": 3.00,            # rubber jaw pad - cloth Coulomb friction
    "jaw_open_half": 0.044,    # m half-gap between jaw inner faces when open
    "jaw_pad_thick": 0.005,    # m half-thickness of jaw pad along y
    "jaw_pad_len": 0.032,      # m half-length of jaw pad along x
    "jaw_pad_height": 0.024,   # m half-height of jaw pad along z
    "jaw_x_off": 0.010,        # m offset from hand TCP along approach x
    "jaw_force": 22.0,         # N max clamping force per jaw
    "jaw_kp": 400.0,           # N/m

    # Simulation stepping
    "timestep": 0.002,         # s (50 steps per 10 Hz frame)
    "iterations": 30,
    "noslip_iter": 0,
    "impratio": 10.0,
    "arm_kp": 2500.0,          # joint position gain (tracks recorded joints tightly)
    "arm_torque": 150.0,       # Nm max torque
    "arm_damping": 5.0,
}


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def camera_rotation_wc(pitch, yaw, roll):
    """Returns R_wc whose columns are camera axes (X right, Y down, Z forward) in world frame."""
    r0 = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    return rot_z(yaw) @ rot_y(-pitch) @ r0 @ rot_z(roll)


def mujoco_cam_xyaxes(R_wc):
    """MuJoCo camera looks along -Z_cam with +X_cam right, +Y_cam up."""
    x_ax = R_wc[:, 0]
    y_ax = -R_wc[:, 1]
    return np.concatenate([x_ax, y_ax])


def backproject_to_table(uv, cfg, z_plane=0.0):
    R_wc = camera_rotation_wc(cfg["cam_pitch"], cfg["cam_yaw"], cfg["cam_roll"])
    t_wc = cfg["cam_pos"]
    xn = (uv[:, 0] - cfg["cx"]) / cfg["fx"]
    yn = (uv[:, 1] - cfg["cy"]) / cfg["fy"]
    rays_c = np.stack([xn, yn, np.ones(len(uv))], axis=1)
    rays_w = rays_c @ R_wc.T
    s = (z_plane - t_wc[2]) / rays_w[:, 2]
    return t_wc + rays_w * s[:, None]


def fit_towel_quad(mask_img, cfg, z_plane):
    """Extract subpixel 4 corners (TL, TR, BR, BL) of the towel mask and backproject onto z=z_plane."""
    mask = (mask_img > 127).astype(np.uint8)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        raise ValueError("Empty towel mask in first frame")
    cnt = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(float)

    # Initial extreme corners
    tl = cnt[np.argmin(cnt[:, 0] + cnt[:, 1])]
    br = cnt[np.argmax(cnt[:, 0] + cnt[:, 1])]
    tr = cnt[np.argmax(cnt[:, 0] - cnt[:, 1])]
    bl = cnt[np.argmin(cnt[:, 0] - cnt[:, 1])]

    def fit_side(p1, p2):
        v = p2 - p1
        L = np.linalg.norm(v)
        if L < 1e-3:
            return np.array([0.0, 1.0, -p1[1]])
        u = v / L
        d = cnt - p1
        proj = d @ u
        perp = np.abs(d[:, 0] * u[1] - d[:, 1] * u[0])
        sel = (proj > 0.12 * L) & (proj < 0.88 * L) & (perp < 10.0)
        pts = cnt[sel] if sel.sum() >= 10 else np.vstack([p1, p2])
        vx, vy, x0, y0 = cv2.fitLine(pts.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).flatten()
        return np.array([vy, -vx, -(vy * x0 - vx * y0)], dtype=float)

    def intersect(l1, l2):
        p = np.cross(l1, l2)
        if abs(p[2]) < 1e-9:
            return 0.5 * (tl + br)
        return p[:2] / p[2]

    lt = fit_side(tl, tr)
    lr = fit_side(tr, br)
    lb = fit_side(br, bl)
    ll = fit_side(bl, tl)
    quad_uv = np.array([
        intersect(lt, ll),  # TL (back-left: +x, +y)
        intersect(lt, lr),  # TR (back-right: +x, -y)
        intersect(lb, lr),  # BR (front-right: -x, -y)
        intersect(lb, ll),  # BL (front-left: -x, +y)
    ], dtype=float)
    quad_3d = backproject_to_table(quad_uv, cfg, z_plane=z_plane)
    return quad_uv, quad_3d


def build_towel_texture(first_bgr, quad_uv, out_path, tex_w=256, tex_h=256):
    """Warp the first-frame towel appearance onto a clean rectangular UV texture."""
    dst = np.array([[0, 0], [tex_w - 1, 0], [tex_w - 1, tex_h - 1], [0, tex_h - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(quad_uv.astype(np.float32), dst)
    tex = cv2.warpPerspective(first_bgr, H, (tex_w, tex_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # MuJoCo PNG texture coordinates have v=0 at bottom or top depending on flip; save RGB PNG
    cv2.imwrite(out_path, tex)


def generate_towel_grid(quad_3d, nu, nv):
    """Bilinearly interpolate quad (TL, TR, BR, BL) into (nu*nv, 3) vertices, (ntri, 3) faces, (nu*nv, 2) texcoords."""
    tl, tr, br, bl = quad_3d
    verts = []
    texcoords = []
    for j in range(nv):
        v = j / (nv - 1)  # 0 = top (back, TL->TR), 1 = bottom (front, BL->BR)
        for i in range(nu):
            u = i / (nu - 1)  # 0 = left (TL->BL), 1 = right (TR->BR)
            p = (1 - u) * (1 - v) * tl + u * (1 - v) * tr + u * v * br + (1 - u) * v * bl
            verts.append(p)
            # Standard image UV (u left->right, v top->bottom)
            texcoords.append([u, v])
    faces = []
    for j in range(nv - 1):
        for i in range(nu - 1):
            a = j * nu + i
            b = a + 1
            c = a + nu
            d = c + 1
            if (i + j) % 2 == 0:
                faces.append([a, c, b])
                faces.append([b, c, d])
            else:
                faces.append([a, c, d])
                faces.append([a, d, b])
    return np.array(verts, dtype=float), np.array(faces, dtype=int), np.array(texcoords, dtype=float)


def arm_xml(name, base_pos, base_yaw, cfg):
    """Generate XML for one 6-DOF + parallel-jaw YAM arm matching the exact FK chain."""
    hw = cfg["jaw_open_half"]
    pt = cfg["jaw_pad_thick"]
    pl = cfg["jaw_pad_len"]
    ph = cfg["jaw_pad_height"]
    jx = cfg["jaw_x_off"]
    mu_j = cfg["mu_jaw"]
    # Initial offset so inner face sits at +-hw from y=0
    y_init = hw + pt
    # Visual/collision arm styling: white links, dark motors/jaws, silver wrist cam
    # contype=1 conaffinity=1 for jaws (table & towel), contype=2 conaffinity=2? Keep towel conaffinity=1
    return f"""
    <body name="{name}_base" pos="{base_pos[0]:.5f} {base_pos[1]:.5f} {base_pos[2]:.5f}" euler="0 0 {base_yaw:.5f}" gravcomp="1">
      <geom name="{name}_pedestal" type="cylinder" fromto="0 0 -0.02 0 0 0.055" size="0.036" rgba="0.12 0.12 0.13 1" contype="0" conaffinity="0"/>
      <body name="{name}_l1" pos="0 0 0" gravcomp="1">
        <joint name="{name}_j0" type="hinge" axis="0 0 1" damping="{cfg['arm_damping']:.2f}" armature="0.05"/>
        <geom name="{name}_sh_blk" type="box" pos="0.01 0 0.075" size="0.032 0.032 0.035" rgba="0.12 0.12 0.13 1" mass="0.5" contype="0" conaffinity="0"/>
        <body name="{name}_l2" pos="0.020 0 0.104" gravcomp="1">
          <joint name="{name}_j1" type="hinge" axis="0 1 0" damping="{cfg['arm_damping']:.2f}" armature="0.05"/>
          <geom name="{name}_upper" type="box" fromto="0 0 0 -0.264 0 0" size="0.026 0.030" rgba="0.90 0.91 0.92 1" mass="0.8" contype="0" conaffinity="0"/>
          <geom name="{name}_upper_cap" type="cylinder" pos="0 0 0" euler="1.5708 0 0" size="0.034 0.038" rgba="0.13 0.13 0.14 1" contype="0" conaffinity="0"/>
          <body name="{name}_l3" pos="-0.264 0 0" gravcomp="1">
            <joint name="{name}_j2" type="hinge" axis="0 -1 0" damping="{cfg['arm_damping']:.2f}" armature="0.04"/>
            <geom name="{name}_elbow" type="box" pos="-0.005 0 0.025" size="0.042 0.040 0.052" rgba="0.12 0.12 0.13 1" mass="0.6" contype="0" conaffinity="0"/>
            <geom name="{name}_forearm" type="box" fromto="0.005 0 0.060 0.245 0 0.060" size="0.022 0.026" rgba="0.90 0.91 0.92 1" mass="0.5" contype="0" conaffinity="0"/>
            <body name="{name}_l4" pos="0.245 0 0.060" gravcomp="1">
              <joint name="{name}_j3" type="hinge" axis="0 -1 0" damping="{cfg['arm_damping']:.2f}" armature="0.02"/>
              <geom name="{name}_wmot" type="box" pos="0.015 0 0.036" size="0.026 0.024 0.038" rgba="0.11 0.11 0.12 1" mass="0.2" contype="0" conaffinity="0"/>
              <geom name="{name}_wlink" type="cylinder" fromto="0 0 0 0.074 0 0" size="0.022" rgba="0.16 0.16 0.17 1" mass="0.2" contype="0" conaffinity="0"/>
              <body name="{name}_l5" pos="0.074 0 0" gravcomp="1">
                <joint name="{name}_j4" type="hinge" axis="0 0 -1" damping="{cfg['arm_damping']:.2f}" armature="0.015"/>
                <geom name="{name}_wyaw" type="cylinder" fromto="0 0 0 0.058 0 0" size="0.022" rgba="0.14 0.14 0.15 1" mass="0.15" contype="0" conaffinity="0"/>
                <body name="{name}_l6" pos="0.060 0 0" gravcomp="1">
                  <joint name="{name}_j5" type="hinge" axis="-1 0 0" damping="{cfg['arm_damping']:.2f}" armature="0.01"/>
                  <geom name="{name}_gbase" type="box" pos="0.012 0 0" size="0.016 0.054 0.020" rgba="0.12 0.12 0.13 1" mass="0.15" contype="0" conaffinity="0"/>
                  <geom name="{name}_wcam" type="box" pos="0.018 0.022 0.034" size="0.014 0.030 0.014" rgba="0.72 0.74 0.76 1" contype="0" conaffinity="0"/>
                  <body name="{name}_hand" pos="0.110 0 0" gravcomp="1">
                    <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
                    <body name="{name}_jaw_l" pos="{jx:.5f} {y_init:.5f} 0" gravcomp="1">
                      <joint name="{name}_jl" type="slide" axis="0 -1 0" range="0 {hw:.5f}" damping="1.0" armature="0.005"/>
                      <geom name="{name}_jl_pad" type="box" size="{pl:.5f} {pt:.5f} {ph:.5f}" mass="0.04"
                            priority="2" friction="{mu_j:.2f} 0.01 0.001" condim="3" solref="0.003 1"
                            rgba="0.10 0.10 0.11 1"/>
                      <geom name="{name}_jl_vis" type="box" pos="-0.052 0.006 0" size="0.036 0.005 0.016"
                            rgba="0.15 0.15 0.16 1" contype="0" conaffinity="0"/>
                    </body>
                    <body name="{name}_jaw_r" pos="{jx:.5f} {-y_init:.5f} 0" gravcomp="1">
                      <joint name="{name}_jr" type="slide" axis="0 1 0" range="0 {hw:.5f}" damping="1.0" armature="0.005"/>
                      <geom name="{name}_jr_pad" type="box" size="{pl:.5f} {pt:.5f} {ph:.5f}" mass="0.04"
                            priority="2" friction="{mu_j:.2f} 0.01 0.001" condim="3" solref="0.003 1"
                            rgba="0.10 0.10 0.11 1"/>
                      <geom name="{name}_jr_vis" type="box" pos="-0.052 -0.006 0" size="0.036 0.005 0.016"
                            rgba="0.15 0.15 0.16 1" contype="0" conaffinity="0"/>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>"""


def arm_actuators_xml(name, cfg):
    kp = cfg["arm_kp"]
    trq = cfg["arm_torque"]
    jkp = cfg["jaw_kp"]
    jf = cfg["jaw_force"]
    hw = cfg["jaw_open_half"]
    lines = []
    for k in range(6):
        lines.append(
            f'    <position name="{name}_a{k}" joint="{name}_j{k}" kp="{kp:.1f}" '
            f'dampratio="1" forcerange="-{trq:.1f} {trq:.1f}"/>'
        )
    lines.append(
        f'    <position name="{name}_al" joint="{name}_jl" kp="{jkp:.1f}" '
        f'dampratio="1" forcerange="-{jf:.1f} {jf:.1f}" ctrlrange="0 {hw:.5f}"/>'
    )
    lines.append(
        f'    <position name="{name}_ar" joint="{name}_jr" kp="{jkp:.1f}" '
        f'dampratio="1" forcerange="-{jf:.1f} {jf:.1f}" ctrlrange="0 {hw:.5f}"/>'
    )
    return "\n".join(lines)


def build_xml(verts, faces, texcoords, cfg, tex_path=None):
    R_wc = camera_rotation_wc(cfg["cam_pitch"], cfg["cam_yaw"], cfg["cam_roll"])
    cam_pos = cfg["cam_pos"]
    xyaxes = mujoco_cam_xyaxes(R_wc)
    fovy = np.degrees(2.0 * np.arctan(240.0 / cfg["fy"]))

    # Novel viewpoint: elevated 3/4 side view clearly showing 3D lifting, pinching, and fold layering
    novel_pos = np.array([0.05, -0.78, 0.58])
    novel_target = np.array([0.48, 0.02, 0.05])
    nfwd = novel_target - novel_pos
    nfwd /= np.linalg.norm(nfwd)
    nup_ref = np.array([0.0, 0.0, 1.0])
    nright = np.cross(nfwd, nup_ref)
    nright /= np.linalg.norm(nright)
    nup = np.cross(nright, nfwd)
    novel_xy = np.concatenate([nright, nup])

    point_str = " ".join(f"{v[0]:.5f} {v[1]:.5f} {v[2]:.5f}" for v in verts)
    elem_str = " ".join(f"{f[0]} {f[1]} {f[2]}" for f in faces)
    tex_str = " ".join(f"{tc[0]:.5f} {tc[1]:.5f}" for tc in texcoords)

    if tex_path is not None:
        asset_xml = f"""
    <texture name="towel_tex" type="2d" file="{tex_path}"/>
    <material name="towel_mat" texture="towel_tex" specular="0.05" shininess="0.1" reflectance="0.0"/>
    <texture name="table_tex" type="2d" builtin="flat" width="64" height="64" rgb1="0.76 0.76 0.74" rgb2="0.76 0.76 0.74"/>
    <material name="table_mat" texture="table_tex" specular="0.35" shininess="0.4" reflectance="0.05"/>"""
    else:
        asset_xml = """
    <material name="towel_mat" rgba="0.96 0.62 0.30 1" specular="0.05" shininess="0.1"/>
    <material name="table_mat" rgba="0.76 0.76 0.74 1" specular="0.35" shininess="0.4"/>"""

    xml = f"""<mujoco model="yam_towel_fold">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{cfg['timestep']:.5f}" integrator="discrete" gravity="0 0 -9.81"
          iterations="{cfg['iterations']}" noslip_iterations="{cfg['noslip_iter']}" impratio="{cfg['impratio']:.1f}"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <quality shadowsize="2048"/>
    <headlight ambient="0.32 0.32 0.32" diffuse="0.30 0.30 0.30" specular="0.08 0.08 0.08"/>
  </visual>
  <asset>
    <texture name="sky_tex" type="skybox" builtin="gradient" rgb1="0.88 0.88 0.86" rgb2="0.62 0.65 0.68" width="64" height="64"/>{asset_xml}
  </asset>
  <worldbody>
    <light pos="0.45 -0.10 1.4" dir="0 0 -1" diffuse="0.38 0.38 0.37" specular="0.22 0.22 0.22" castshadow="true"/>
    <light pos="0.10 0.30 1.2" dir="0.2 -0.1 -1" diffuse="0.14 0.14 0.15" castshadow="false"/>
    <camera name="main" pos="{cam_pos[0]:.5f} {cam_pos[1]:.5f} {cam_pos[2]:.5f}"
            xyaxes="{' '.join(f'{x:.6f}' for x in xyaxes)}" fovy="{fovy:.4f}"/>
    <camera name="novel" pos="{novel_pos[0]:.5f} {novel_pos[1]:.5f} {novel_pos[2]:.5f}"
            xyaxes="{' '.join(f'{x:.6f}' for x in novel_xy)}" fovy="48"/>

    <!-- Table surface at z = 0 -->
    <geom name="table" type="plane" size="2.0 2.0 0.1" material="table_mat"
          priority="1" friction="{cfg['mu_table']:.3f} 0.005 0.0001" condim="3" solref="0.004 1"/>
    <!-- Subtle table seam line -->
    <geom name="seam" type="box" pos="0.55 0.0 0.0002" size="0.9 0.0015 0.0002"
          rgba="0.30 0.30 0.28 1" contype="0" conaffinity="0"/>
    <!-- Bottom mounting rail -->
    <geom name="rail" type="box" pos="0.0 0.0 0.005" size="0.025 0.45 0.015"
          rgba="0.12 0.12 0.13 1" contype="0" conaffinity="0"/>

    <!-- Deformable towel -->
    <flexcomp name="towel" type="direct" dim="2" mass="{cfg['towel_mass']:.4f}" radius="{cfg['towel_radius']:.5f}"
              point="{point_str}" element="{elem_str}" texcoord="{tex_str}" material="towel_mat">
      <contact condim="3" selfcollide="auto" friction="{cfg['mu_towel']:.3f} 0.005 0.0001" solref="0.004 1"/>
      <elasticity young="{cfg['towel_young']:.1f}" poisson="{cfg['towel_poisson']:.3f}"
                  damping="{cfg['towel_damping']:.4f}" thickness="{cfg['towel_thickness']:.5f}" elastic2d="both"/>
    </flexcomp>

{arm_xml("left", cfg["left_base"], cfg["left_yaw"], cfg)}
{arm_xml("right", cfg["right_base"], cfg["right_yaw"], cfg)}
  </worldbody>
  <actuator>
{arm_actuators_xml("left", cfg)}
{arm_actuators_xml("right", cfg)}
  </actuator>
</mujoco>"""
    return xml


def run_sim(in_dir, out_dir, render=False, cfg=None, save_debug_frames=None):
    if cfg is None:
        cfg = DEFAULT_CFG
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()

    first_bgr = cv2.imread(os.path.join(in_dir, "first.png"))
    mask0 = cv2.imread(os.path.join(in_dir, "mask_towel.png"), cv2.IMREAD_GRAYSCALE)
    robot = np.load(os.path.join(in_dir, "robot.npz"))
    t_arr = robot["t"]
    jl = robot["joints_left"]
    gl = robot["gripper_left"]
    jr = robot["joints_right"]
    gr = robot["gripper_right"]
    n_frames = len(t_arr)

    z_init = cfg["towel_radius"] + 0.0005
    quad_uv, quad_3d = fit_towel_quad(mask0, cfg, z_plane=z_init)
    verts, faces, texcoords = generate_towel_grid(quad_3d, cfg["grid_u"], cfg["grid_v"])

    tex_path = None
    if render:
        tex_path = os.path.join(out_dir, "_towel_tex.png")
        build_towel_texture(first_bgr, quad_uv, tex_path)

    cam_writer = None
    nov_writer = None
    renderer = None
    try:
        xml = build_xml(verts, faces, texcoords, cfg, tex_path=tex_path)
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)

        # Set initial robot arm joint positions & actuators to frame 0
        hw = cfg["jaw_open_half"]
        def set_ctrl(jl_t, gl_t, jr_t, gr_t):
            data.ctrl[0:6] = jl_t
            data.ctrl[6] = np.clip(gl_t, 0.0, 1.0) * hw
            data.ctrl[7] = np.clip(gl_t, 0.0, 1.0) * hw
            data.ctrl[8:14] = jr_t
            data.ctrl[14] = np.clip(gr_t, 0.0, 1.0) * hw
            data.ctrl[15] = np.clip(gr_t, 0.0, 1.0) * hw

        for k in range(6):
            data.qpos[model.joint(f"left_j{k}").qposadr[0]] = jl[0, k]
            data.qpos[model.joint(f"right_j{k}").qposadr[0]] = jr[0, k]
        for s, g0 in [("left", gl[0]), ("right", gr[0])]:
            data.qpos[model.joint(f"{s}_jl").qposadr[0]] = np.clip(g0, 0.0, 1.0) * hw
            data.qpos[model.joint(f"{s}_jr").qposadr[0]] = np.clip(g0, 0.0, 1.0) * hw
        set_ctrl(jl[0], gl[0], jr[0], gr[0])
        mujoco.mj_forward(model, data)

        # Renderer for segmentation mask (+ optional RGB videos)
        renderer = mujoco.Renderer(model, height=480, width=640)
        towel_flex_type = mujoco.mjtObj.mjOBJ_FLEX
        towel_flex_id = mujoco.mj_name2id(model, towel_flex_type, "towel")

        masks = np.zeros((n_frames, 480, 640), dtype=bool)
        if render:
            cam_writer = imageio_ffmpeg.write_frames(
                os.path.join(out_dir, "camera.mp4"), (640, 480), fps=10,
                codec="libx264", pix_fmt_out="yuv420p", macro_block_size=1
            )
            cam_writer.send(None)
            nov_writer = imageio_ffmpeg.write_frames(
                os.path.join(out_dir, "novel.mp4"), (640, 480), fps=10,
                codec="libx264", pix_fmt_out="yuv420p", macro_block_size=1
            )
            nov_writer.send(None)

        towel_keys = set()

        def render_frame(f_idx):
            nonlocal towel_keys
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera="main")
            seg = renderer.render()
            if f_idx == 0:
                obj_types = seg[:, :, 0]
                obj_ids = seg[:, :, 1]
                uniq = set(zip(obj_types.ravel().tolist(), obj_ids.ravel().tolist()))
                towel_keys = {
                    (t, oid) for (t, oid) in uniq
                    if t == int(towel_flex_type) and oid == towel_flex_id
                }
                if not towel_keys:
                    m0_b = mask0 > 127
                    for (t, oid) in uniq:
                        if t < 0:
                            continue
                        sel = (obj_types == t) & (obj_ids == oid)
                        if sel.any() and (sel & m0_b).sum() > 0.5 * sel.sum() and sel.sum() > 1000:
                            towel_keys.add((t, oid))
            tmask = np.zeros((480, 640), dtype=bool)
            for (t, oid) in towel_keys:
                tmask |= (seg[:, :, 0] == t) & (seg[:, :, 1] == oid)
            masks[f_idx] = tmask
            renderer.disable_segmentation_rendering()

            if render:
                renderer.update_scene(data, camera="main")
                rgb_cam = renderer.render()
                cam_writer.send(np.ascontiguousarray(rgb_cam))
                renderer.update_scene(data, camera="novel")
                rgb_nov = renderer.render()
                nov_writer.send(np.ascontiguousarray(rgb_nov))
                if save_debug_frames and f_idx in save_debug_frames:
                    cv2.imwrite(os.path.join(out_dir, f"dbg_cam_{f_idx:03d}.png"), cv2.cvtColor(rgb_cam, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(os.path.join(out_dir, f"dbg_nov_{f_idx:03d}.png"), cv2.cvtColor(rgb_nov, cv2.COLOR_RGB2BGR))

        dt = cfg["timestep"]
        render_frame(0)
        for f in range(n_frames - 1):
            t0 = float(t_arr[f])
            t1 = float(t_arr[f + 1])
            span = max(t1 - t0, dt)
            n_sub = max(1, int(round(span / dt)))
            for s in range(1, n_sub + 1):
                a = s / n_sub
                set_ctrl(
                    (1.0 - a) * jl[f] + a * jl[f + 1],
                    (1.0 - a) * gl[f] + a * gl[f + 1],
                    (1.0 - a) * jr[f] + a * jr[f + 1],
                    (1.0 - a) * gr[f] + a * gr[f + 1],
                )
                mujoco.mj_step(model, data)
            render_frame(f + 1)
    finally:
        if renderer is not None:
            renderer.close()
        if cam_writer is not None:
            cam_writer.close()
        if nov_writer is not None:
            nov_writer.close()
        if tex_path is not None and os.path.exists(tex_path):
            os.remove(tex_path)

    np.savez_compressed(os.path.join(out_dir, "masks.npz"), towel=masks)
    return time.time() - t_start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("in_dir")
    parser.add_argument("out_dir")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    elapsed = run_sim(args.in_dir, args.out_dir, render=args.render)
    print(f"Simulated {args.in_dir} -> {args.out_dir} in {elapsed:.2f}s (render={args.render})")


if __name__ == "__main__":
    main()
