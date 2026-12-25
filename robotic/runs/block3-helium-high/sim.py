"""Physics-based MuJoCo simulator for the red hexagonal block grasping scene.

Usage:
    python sim.py IN OUT [--render]

IN contains:
    first.png       (224x224 BGR/RGB initial camera frame)
    mask_block.png  (224x224 binary mask of the block in the first frame)
    robot.npz       (t: (T,) timestamps in s, state: (T, 7) x,y,z,rx,ry,rz,g)

OUT receives:
    masks.npz       (block: bool (T, 224, 224), visible silhouette of the block)
    camera.mp4      (with --render: 224x224 5 fps from calibrated camera)
    novel.mp4       (with --render: 224x224 5 fps from elevated 3/4 side view)
"""

import os
import sys
import subprocess
import argparse
import numpy as np
import cv2
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

# Ensure headless GL backend before importing mujoco
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402


# ---------------------------------------------------------------------------
# Calibrated scene & robot constants (world frame: meters, table at z = 0)
# ---------------------------------------------------------------------------
IMG_W = 224
IMG_H = 224
FPS = 5

ROBOT_SCALE = 0.1  # 1 robot xyz unit = 0.1 m (decimeters)
G_SCALE = 0.005    # 1 gripper opening unit = 0.01 m full gap => 0.005 m half-gap
T_PAD = 0.0020     # rubber finger pad thickness / compliance preload (m)

# Calibrated pinhole camera (OpenCV convention: X right, Y down, Z forward)
R_CAM = np.array([
    [ 0.99982,  0.01908,  0.00017],
    [ 0.00889, -0.45788, -0.88897],
    [-0.01689,  0.88881, -0.45797],
], dtype=np.float64)
T_HOUSING = np.array([-4.236, -0.92676, 10.30924], dtype=np.float64)
HOUSING_OFFSET_ROBOT = np.array([0.020, 0.0, 1.210], dtype=np.float64)
FX = FY = 392.77
CX0 = CY0 = 112.0
FOVY_DEG = float(2.0 * np.degrees(np.arctan((IMG_H / 2.0) / FY)))

# Physical block parameters (regular hexagonal prism)
BLOCK_RAD = 0.0197   # circumradius (m); flat-to-flat width = rad * sqrt(3) = 0.0341 m
BLOCK_H = 0.0400     # height (m)
BLOCK_MASS = 0.050   # mass (kg)
BLOCK_YAW0 = np.pi / 6.0  # flat vertical faces aligned with ±X

# Physical contact & gripper parameters
MU_TABLE = 0.48
MU_GRIP = 0.65
F_HALF_X = 0.0030    # finger half-thickness (m)
F_HALF_Y = 0.0090    # finger half-depth front-to-back (m)
F_HALF_Z = 0.0230    # finger pad half-height (m)
Z_TIP_CLOSED = -0.010  # finger tip z relative to TCP when holding block (g=3.40)
Z_TIP_OPEN = 0.006     # finger tip z relative to TCP when wide open (g=7.96)
G_KP = 2000.0
G_KV = 30.0
G_FORCE = 20.0

# Derived 4-bar linkage slope mapping horizontal half-opening to vertical lift
DX_SPAN = 0.0398 - 0.0170
DZ_SPAN = Z_TIP_OPEN - Z_TIP_CLOSED
LINK_SLOPE = DZ_SPAN / DX_SPAN
Z_TIP_REF = Z_TIP_CLOSED - (0.0170 / DX_SPAN) * DZ_SPAN


def get_camera_params():
    """Return camera position (m), MuJoCo camera rotation matrix, and OpenCV t (m)."""
    t_m = (T_HOUSING - R_CAM @ HOUSING_OFFSET_ROBOT) * ROBOT_SCALE
    cam_pos = -R_CAM.T @ t_m
    # MuJoCo camera frame: X right, Y up, Z backward (opposite optical axis)
    R_mj = np.vstack([R_CAM[0], -R_CAM[1], -R_CAM[2]]).T
    return cam_pos, R_mj, t_m


def lookat_xyaxes(cam_pos, target, up=np.array([0.0, 0.0, 1.0])):
    """Compute MuJoCo camera xyaxes string looking from cam_pos toward target."""
    fwd = np.asarray(target, float) - np.asarray(cam_pos, float)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, fwd)
    return " ".join(f"{v:.6f}" for v in np.concatenate([right, cam_up]))


def project_points(X_m, t_m):
    Xc = (R_CAM @ np.atleast_2d(X_m).T).T + t_m
    return np.c_[FX * Xc[:, 0] / Xc[:, 2] + CX0, FY * Xc[:, 1] / Xc[:, 2] + CY0]


def hex_verts_local(rad=BLOCK_RAD, h=BLOCK_H, yaw=BLOCK_YAW0):
    ang = np.arange(6) * (np.pi / 3.0) + yaw
    c, s = np.cos(ang), np.sin(ang)
    bot = np.c_[rad * c, rad * s, np.full(6, -h / 2.0)]
    top = np.c_[rad * c, rad * s, np.full(6,  h / 2.0)]
    return np.vstack([bot, top])


def build_hex_mesh_xml(rad=BLOCK_RAD, h=BLOCK_H, yaw=BLOCK_YAW0):
    """Build explicit closed triangular mesh for the hexagonal prism (clean normals)."""
    ang = np.arange(6) * (np.pi / 3.0) + yaw
    c, s = np.cos(ang), np.sin(ang)
    verts = []
    # 0..5 bottom ring, 6..11 top ring
    for i in range(6):
        verts.append((rad * c[i], rad * s[i], -h / 2.0))
    for i in range(6):
        verts.append((rad * c[i], rad * s[i],  h / 2.0))
    faces = []
    for i in range(6):
        j = (i + 1) % 6
        # side quad (two triangles, outward winding)
        faces.append((i, j, j + 6))
        faces.append((i, j + 6, i + 6))
    for i in range(1, 5):
        # top fan (+Z)
        faces.append((6, 6 + i, 6 + i + 1))
        # bottom fan (-Z)
        faces.append((0, i + 1, i))
    vstr = " ".join(f"{x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts)
    fstr = " ".join(f"{a} {b} {cc}" for a, b, cc in faces)
    return vstr, fstr


def build_housing_mesh_xml():
    """Create a clean rounded-trapezoid white xArm gripper housing mesh."""
    # Profile in (x, z) matching the real UFactory xArm gripper white shell
    profile = [
        (-0.044, -0.044),
        (-0.050, -0.036),
        (-0.053, -0.015),
        (-0.052,  0.015),
        (-0.046,  0.038),
        (-0.038,  0.046),
        ( 0.038,  0.046),
        ( 0.046,  0.038),
        ( 0.052,  0.015),
        ( 0.053, -0.015),
        ( 0.050, -0.036),
        ( 0.044, -0.044),
    ]
    hy = 0.029
    n = len(profile)
    verts = [(x, -hy, z) for x, z in profile] + [(x, hy, z) for x, z in profile]
    faces = []
    # Side walls
    for i in range(n):
        j = (i + 1) % n
        faces.append((i, j, n + j))
        faces.append((i, n + j, n + i))
    # Front (-Y) and back (+Y) caps
    for i in range(1, n - 1):
        faces.append((0, i + 1, i))
        faces.append((n, n + i, n + i + 1))
    vstr = " ".join(f"{x:.5f} {y:.5f} {z:.5f}" for x, y, z in verts)
    fstr = " ".join(f"{a} {b} {c}" for a, b, c in faces)
    return vstr, fstr


def make_curtain_texture(path, w=512, h=256):
    """Generate a subtle pleated dark-charcoal studio curtain texture."""
    x = np.linspace(0, 1, w)[None, :]
    y = np.linspace(0, 1, h)[:, None]
    folds = (
        0.55 * np.sin(2 * np.pi * x * 5.0 + 0.4)
        + 0.25 * np.sin(2 * np.pi * x * 11.0 + 1.1)
        + 0.20 * np.cos(2 * np.pi * x * 3.0 - 0.5)
    )
    val = 54.0 + 9.0 * folds - 14.0 * (1.0 - y) * 0.4
    # Slight horizontal seam/fold like real fabric
    val += 4.0 * np.sin(2 * np.pi * y * 2.5 + 0.3)
    val = np.clip(val, 24, 92).astype(np.uint8)
    img = np.stack([val, val + 1, val - 1], axis=-1)
    cv2.imwrite(path, img)


def make_table_texture(path, w=512, h=512):
    """Generate a subtle dark matte table texture with soft center sheen."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xx / w) - 0.45
    yn = (yy / h) - 0.55
    sheen = np.exp(-(xn ** 2 / 0.12 + yn ** 2 / 0.16))
    val = 26.0 + 22.0 * sheen
    val = np.clip(val, 16, 70).astype(np.uint8)
    img = np.stack([val, val + 1, val + 1], axis=-1)
    cv2.imwrite(path, img)


def ori_to_rel_euler(ori):
    """Convert robot orientation (rx, ry, rz in 100-deg units) to local relative XYZ Euler (rad).

    Default robot orientation [±1.8, 0.0, 0.9] corresponds to (180°, 0°, 90°), i.e. pointing
    straight down with gripper jaws aligned along world X.
    """
    rpy_deg = np.asarray(ori, dtype=np.float64) * 100.0
    R_cur = Rotation.from_euler("xyz", rpy_deg, degrees=True).as_matrix()
    R_ref = Rotation.from_euler("xyz", [180.0, 0.0, 90.0], degrees=True).as_matrix()
    R_rel = R_cur @ R_ref.T
    return Rotation.from_matrix(R_rel).as_euler("xyz", degrees=False)


def ori_to_rel_quat(ori):
    """Convert robot orientation to relative quaternion (w, x, y, z) for smooth slerp."""
    rpy_deg = np.asarray(ori, dtype=np.float64) * 100.0
    R_cur = Rotation.from_euler("xyz", rpy_deg, degrees=True).as_matrix()
    R_ref = Rotation.from_euler("xyz", [180.0, 0.0, 90.0], degrees=True).as_matrix()
    R_rel = R_cur @ R_ref.T
    q = Rotation.from_matrix(R_rel).as_quat()  # xyzw
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def estimate_block_start(first_bgr, raw_mask, cam_pos, t_m):
    """Fit initial block (x, y) on the table plane z = 0 from the first frame."""
    m = raw_mask.astype(bool)
    # Exclude faint dark-red reflection on the glossy table when fitting geometry
    r = first_bgr[:, :, 2].astype(int)
    b = first_bgr[:, :, 0].astype(int)
    clean = m & (r > 150) & ((r - b) > 80)
    if clean.sum() < 100:
        clean = m
    ys, xs = np.where(clean)
    ray = R_CAM.T @ np.array([(xs.mean() - CX0) / FX, (ys.mean() - CY0) / FY, 1.0])
    xy_init = cam_pos + ((BLOCK_H / 2.0 - cam_pos[2]) / ray[2]) * ray
    v_loc = hex_verts_local(BLOCK_RAD, BLOCK_H, BLOCK_YAW0)

    def loss(xy):
        uv = project_points(v_loc + np.array([xy[0], xy[1], BLOCK_H / 2.0]), t_m).astype(np.float32)
        hull = cv2.convexHull(uv).round().astype(np.int32)
        pm = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
        cv2.fillConvexPoly(pm, hull, 1)
        pmb = pm.astype(bool)
        return 1.0 - (pmb & clean).sum() / max(1, (pmb | clean).sum())

    res = minimize(loss, xy_init[:2], method="Nelder-Mead", options={"xatol": 1e-4, "maxiter": 200})
    return res.x


def build_model_xml(cam_pos, R_mj, tmp_dir=None, visual=False):
    """Construct the MuJoCo XML for physics (and rich visuals when visual=True)."""
    v_hex, f_hex = build_hex_mesh_xml(BLOCK_RAD, BLOCK_H, BLOCK_YAW0)
    v_hsg, f_hsg = build_housing_mesh_xml()
    xyaxes_cam = " ".join(f"{v:.6f}" for v in np.concatenate([R_mj[:, 0], R_mj[:, 1]]))
    cam_pos_str = " ".join(f"{v:.6f}" for v in cam_pos)

    # Novel viewpoint: elevated 3/4 view from front-right keeping full lift in frame
    novel_pos = np.array([0.88, -0.54, 0.42], dtype=np.float64)
    novel_target = np.array([0.38, -0.15, 0.09], dtype=np.float64)
    novel_pos_str = " ".join(f"{v:.6f}" for v in novel_pos)
    novel_xyaxes = lookat_xyaxes(novel_pos, novel_target)

    textures_xml = ""
    if visual and tmp_dir is not None:
        curt_path = os.path.join(tmp_dir, "curtain.png")
        tabl_path = os.path.join(tmp_dir, "table.png")
        make_curtain_texture(curt_path)
        make_table_texture(tabl_path)
        textures_xml = f"""
    <texture name="tex_curtain" type="2d" file="{curt_path}"/>
    <material name="mat_curtain" texture="tex_curtain" reflectance="0.01" specular="0.03" shininess="0.05"/>
    <texture name="tex_table" type="2d" file="{tabl_path}"/>
    <material name="mat_table" texture="tex_table" reflectance="0.035" specular="0.22" shininess="0.30"/>
"""
    table_mat = 'material="mat_table"' if (visual and tmp_dir) else 'rgba="0.11 0.11 0.11 1"'
    curtain_mat = 'material="mat_curtain"' if (visual and tmp_dir) else 'rgba="0.20 0.20 0.20 1"'

    # Screw hole markers on the white housing front (-Y)
    screws_xml = []
    for sx in (-0.036, 0.036):
        for sz, xo in [(-0.028, 0.0), (0.002, 0.003), (0.024, -0.002)]:
            xp = sx + (xo if sx > 0 else -xo)
            screws_xml.append(
                f'<geom type="cylinder" pos="{xp:.4f} -0.0298 {0.119 + sz:.4f}" '
                f'euler="90 0 0" size="0.0020 0.001" rgba="0.18 0.18 0.19 1" '
                f'contype="0" conaffinity="0" group="1"/>'
            )
    screws_str = "\n        ".join(screws_xml)

    # Static table landmarks (blue painter's tape + target square, visual only)
    landmarks_xml = """
    <geom name="tape_tl" type="box" pos="0.245 0.025 0.0004" euler="0 0 -37" size="0.013 0.034 0.0004"
          rgba="0.10 0.56 0.90 1" contype="0" conaffinity="0" group="1"/>
    <geom name="tape_bl" type="box" pos="0.243 -0.304 0.0004" euler="0 0 -42" size="0.037 0.015 0.0004"
          rgba="0.10 0.56 0.90 1" contype="0" conaffinity="0" group="1"/>
    <geom name="tape_br" type="box" pos="0.592 -0.324 0.0004" euler="0 0 -54" size="0.015 0.033 0.0004"
          rgba="0.10 0.56 0.90 1" contype="0" conaffinity="0" group="1"/>
    <geom name="target_outer" type="box" pos="0.534 -0.154 0.0003" size="0.060 0.052 0.0003"
          rgba="0.10 0.56 0.90 1" contype="0" conaffinity="0" group="1"/>
    <geom name="target_inner" type="box" pos="0.534 -0.154 0.0006" size="0.044 0.038 0.0003"
          rgba="0.58 0.88 0.98 1" contype="0" conaffinity="0" group="1"/>
    <geom name="backdrop" type="box" pos="0.40 0.14 0.28" size="0.90 0.01 0.34"
          """ + curtain_mat + """ contype="0" conaffinity="0" group="1"/>
"""

    # Top face slightly brighter orange-red visual cap (massless, included in block seg mask)
    block_top_vis = (
        f'<geom name="block_top_vis" type="cylinder" pos="0 0 {BLOCK_H/2 + 0.0002:.5f}" '
        f'size="{BLOCK_RAD*0.86:.5f} 0.0003" rgba="0.98 0.40 0.16 1" '
        f'mass="0" contype="0" conaffinity="0" group="1"/>'
    ) if visual else ""

    xml = f"""
<mujoco model="red_hex_grasp">
  <compiler angle="degree"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"
          iterations="60" noslip_iterations="5"/>
  <visual>
    <global offwidth="{IMG_W}" offheight="{IMG_H}"/>
    <quality shadowsize="2048"/>
    <headlight ambient="0.38 0.38 0.38" diffuse="0.36 0.36 0.35" specular="0.14 0.14 0.14"/>
    <rgba haze="0.12 0.12 0.13 1"/>
  </visual>
  <default>
    <geom condim="4" solref="0.004 1.0" solimp="0.95 0.99 0.001" margin="0.0"/>
  </default>
  <asset>
    <mesh name="hex_block" vertex="{v_hex}" face="{f_hex}"/>
    <mesh name="gripper_housing" vertex="{v_hsg}" face="{f_hsg}"/>{textures_xml}
    <material name="mat_block" rgba="0.96 0.17 0.07 1" specular="0.22" shininess="0.30"/>
    <material name="mat_white" rgba="0.95 0.95 0.94 1" specular="0.18" shininess="0.28"/>
    <material name="mat_silver" rgba="0.74 0.76 0.78 1" specular="0.75" shininess="0.80"/>
    <material name="mat_black" rgba="0.12 0.12 0.13 1" specular="0.22" shininess="0.30"/>
  </asset>
  <worldbody>
    <light name="key" pos="0.38 -0.20 1.25" dir="0.02 0.08 -0.99" diffuse="0.68 0.67 0.65"
           specular="0.24 0.24 0.24" castshadow="true"/>
    <light name="fill" pos="0.70 -0.75 0.65" dir="-0.4 0.6 -0.6" diffuse="0.34 0.35 0.37"
           specular="0.12 0.12 0.12" castshadow="false"/>

    <camera name="recorded" pos="{cam_pos_str}" xyaxes="{xyaxes_cam}" fovy="{FOVY_DEG:.4f}"/>
    <camera name="novel" pos="{novel_pos_str}" xyaxes="{novel_xyaxes}" fovy="40.0"/>

    <geom name="table" type="plane" size="2 2 0.05" pos="0 0 0"
          friction="{MU_TABLE} 0.005 0.0001" {table_mat}/>
    {landmarks_xml}

    <!-- Robot wrist / gripper assembly (driven strictly by robot.npz) -->
    <body name="gripper" pos="0 0 0" gravcomp="1">
      <inertial pos="0 0 0.08" mass="1.0" diaginertia="0.002 0.002 0.002"/>
      <joint name="wx" type="slide" axis="1 0 0" damping="20"/>
      <joint name="wy" type="slide" axis="0 1 0" damping="20"/>
      <joint name="wz" type="slide" axis="0 0 1" damping="20"/>
      <joint name="wrx" type="hinge" axis="1 0 0" damping="2"/>
      <joint name="wry" type="hinge" axis="0 1 0" damping="2"/>
      <joint name="wrz" type="hinge" axis="0 0 1" damping="2"/>

      <!-- Visual-only xArm wrist, silver flange, white shell, and screw details -->
      <geom name="housing_vis" type="mesh" mesh="gripper_housing" pos="0 0 0.119"
            material="mat_white" contype="0" conaffinity="0" group="1"/>
      <geom name="housing_base" type="box" pos="0 0 0.070" size="0.036 0.022 0.008"
            material="mat_black" contype="0" conaffinity="0" group="1"/>
      <geom name="wrist_ring" type="cylinder" pos="0 0 0.167" size="0.039 0.004"
            material="mat_black" contype="0" conaffinity="0" group="1"/>
      <geom name="wrist_collar" type="cylinder" pos="0 0 0.197" size="0.039 0.027"
            material="mat_silver" contype="0" conaffinity="0" group="1"/>
      <geom name="wrist_conn" type="cylinder" pos="-0.044 0.0 0.205" euler="0 90 0"
            size="0.009 0.010" material="mat_silver" contype="0" conaffinity="0" group="1"/>
      <geom name="wrist_cable" type="cylinder" pos="-0.056 0.0 0.205" euler="0 90 0"
            size="0.006 0.006" material="mat_black" contype="0" conaffinity="0" group="1"/>
      <geom name="arm_link" type="capsule" fromto="0 0 0.224 -0.005 0.005 0.278"
            size="0.037" material="mat_white" contype="0" conaffinity="0" group="1"/>
      <geom name="arm_elbow" type="capsule" fromto="-0.005 0.005 0.278 -0.105 0.045 0.310"
            size="0.036" material="mat_white" contype="0" conaffinity="0" group="1"/>
      {screws_str}

      <!-- Left finger (4-bar vertical lift + force-limited horizontal clamping slide) -->
      <body name="lift_L" pos="0 0 {Z_TIP_REF + F_HALF_Z:.6f}" gravcomp="1">
        <inertial pos="0 0 0" mass="0.03" diaginertia="1e-5 1e-5 1e-5"/>
        <joint name="jz_L" type="slide" axis="0 0 1" range="0 0.05" damping="5.0"/>
        <body name="finger_L" pos="{-F_HALF_X:.6f} 0 0" gravcomp="1">
          <joint name="jx_L" type="slide" axis="-1 0 0" range="0 0.06" damping="0.5"/>
          <geom name="g_L" type="box" size="{F_HALF_X:.6f} {F_HALF_Y:.6f} {F_HALF_Z:.6f}"
                mass="0.03" friction="{MU_GRIP} 0.01 0.001" material="mat_black"/>
          <geom name="g_L_trim" type="box" pos="-0.0012 {-F_HALF_Y - 0.0005:.5f} 0.002"
                size="0.0018 0.0008 {F_HALF_Z - 0.003:.5f}" material="mat_silver"
                contype="0" conaffinity="0" group="1"/>
          <geom name="g_L_pivot" type="cylinder" pos="-0.004 {-F_HALF_Y - 0.002:.5f} 0.018"
                euler="90 0 0" size="0.0032 0.0015" material="mat_silver"
                contype="0" conaffinity="0" group="1"/>
        </body>
      </body>

      <!-- Right finger -->
      <body name="lift_R" pos="0 0 {Z_TIP_REF + F_HALF_Z:.6f}" gravcomp="1">
        <inertial pos="0 0 0" mass="0.03" diaginertia="1e-5 1e-5 1e-5"/>
        <joint name="jz_R" type="slide" axis="0 0 1" range="0 0.05" damping="5.0"/>
        <body name="finger_R" pos="{F_HALF_X:.6f} 0 0" gravcomp="1">
          <joint name="jx_R" type="slide" axis="1 0 0" range="0 0.06" damping="0.5"/>
          <geom name="g_R" type="box" size="{F_HALF_X:.6f} {F_HALF_Y:.6f} {F_HALF_Z:.6f}"
                mass="0.03" friction="{MU_GRIP} 0.01 0.001" material="mat_black"/>
          <geom name="g_R_trim" type="box" pos="0.0012 {-F_HALF_Y - 0.0005:.5f} 0.002"
                size="0.0018 0.0008 {F_HALF_Z - 0.003:.5f}" material="mat_silver"
                contype="0" conaffinity="0" group="1"/>
          <geom name="g_R_pivot" type="cylinder" pos="0.004 {-F_HALF_Y - 0.002:.5f} 0.018"
                euler="90 0 0" size="0.0032 0.0015" material="mat_silver"
                contype="0" conaffinity="0" group="1"/>
        </body>
      </body>

      <!-- Visual 4-bar linkage bars (updated dynamically via mocap/geom poses in render) -->
      <geom name="bar_L_vis" type="capsule" fromto="-0.034 -0.012 0.072 -0.022 -0.012 0.044"
            size="0.006" material="mat_black" contype="0" conaffinity="0" group="1"/>
      <geom name="bar_R_vis" type="capsule" fromto="0.034 -0.012 0.072 0.022 -0.012 0.044"
            size="0.006" material="mat_black" contype="0" conaffinity="0" group="1"/>
      <geom name="piv_L_top" type="cylinder" pos="-0.034 -0.018 0.072" euler="90 0 0"
            size="0.0030 0.0015" material="mat_silver" contype="0" conaffinity="0" group="1"/>
      <geom name="piv_R_top" type="cylinder" pos="0.034 -0.018 0.072" euler="90 0 0"
            size="0.0030 0.0015" material="mat_silver" contype="0" conaffinity="0" group="1"/>
    </body>

    <!-- Free rigid red hexagonal prism block -->
    <body name="block" pos="0.4 -0.1 {BLOCK_H/2.0:.6f}">
      <freejoint name="block_j"/>
      <geom name="block_g" type="mesh" mesh="hex_block" mass="{BLOCK_MASS}"
            friction="{MU_TABLE} 0.005 0.0001" material="mat_block"/>
      {block_top_vis}
    </body>
  </worldbody>

  <actuator>
    <position name="act_wx"  joint="wx"   kp="50000" kv="500" forcerange="-500 500"/>
    <position name="act_wy"  joint="wy"   kp="50000" kv="500" forcerange="-500 500"/>
    <position name="act_wz"  joint="wz"   kp="50000" kv="500" forcerange="-500 500"/>
    <position name="act_wrx" joint="wrx"  kp="500"   kv="20"  forcerange="-50 50"/>
    <position name="act_wry" joint="wry"  kp="500"   kv="20"  forcerange="-50 50"/>
    <position name="act_wrz" joint="wrz"  kp="500"   kv="20"  forcerange="-50 50"/>
    <position name="act_xL"  joint="jx_L" kp="{G_KP}" kv="{G_KV}" forcerange="{-G_FORCE} {G_FORCE}"/>
    <position name="act_xR"  joint="jx_R" kp="{G_KP}" kv="{G_KV}" forcerange="{-G_FORCE} {G_FORCE}"/>
    <position name="act_zL"  joint="jz_L" kp="8000"  kv="80"  forcerange="-80 80"/>
    <position name="act_zR"  joint="jz_R" kp="8000"  kv="80"  forcerange="-80 80"/>
  </actuator>
</mujoco>
"""
    return xml


def update_linkage_visuals(model, data, bar_L_id, bar_R_id):
    """Align the two visual linkage bars between the upper housing pivots and finger tops."""
    # Update capsule endpoints in local gripper frame via geom_pos & geom_quat
    j_zL = float(data.qpos[6])
    j_xL = float(data.qpos[7])
    j_zR = float(data.qpos[8])
    j_xR = float(data.qpos[9])
    z_base = Z_TIP_REF + F_HALF_Z
    for gid, sign, jx, jz in [(bar_L_id, -1.0, j_xL, j_zL), (bar_R_id, 1.0, j_xR, j_zR)]:
        if gid < 0:
            continue
        p0 = np.array([sign * 0.034, -0.012, 0.072])
        p1 = np.array([sign * (F_HALF_X + jx + 0.003), -0.012, z_base + jz + 0.018])
        mid = 0.5 * (p0 + p1)
        vec = p1 - p0
        length = float(np.linalg.norm(vec))
        if length < 1e-6:
            continue
        z_dir = vec / length
        # Quaternion rotating local +Z to z_dir
        v_ref = np.array([0.0, 0.0, 1.0])
        dot = float(np.clip(np.dot(v_ref, z_dir), -1.0, 1.0))
        axis = np.cross(v_ref, z_dir)
        an = np.linalg.norm(axis)
        if an < 1e-8:
            q = np.array([1.0, 0.0, 0.0, 0.0]) if dot > 0 else np.array([0.0, 1.0, 0.0, 0.0])
        else:
            axis /= an
            half = 0.5 * np.arccos(dot)
            q = np.array([np.cos(half), *(np.sin(half) * axis)])
        model.geom_pos[gid] = mid
        model.geom_quat[gid] = q
        model.geom_size[gid, 1] = 0.5 * length


def write_mp4(frames_rgb, out_path, fps=FPS):
    """Encode an RGB uint8 sequence (T, H, W, 3) to H.264 MP4 via imageio-ffmpeg."""
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    h, w = frames_rgb[0].shape[:2]
    cmd = [
        ffmpeg, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "20", "-preset", "veryfast", "-movflags", "+faststart",
        out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    for fr in frames_rgb:
        proc.stdin.write(np.ascontiguousarray(fr).tobytes())
    proc.stdin.close()
    err = proc.stderr.read()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed ({ret}): {err.decode('utf-8', 'ignore')}")


def g_to_targets(g):
    """Map recorded gripper opening g to target horizontal slide (m) and linkage lift (m)."""
    gx = max(0.0, float(g) * G_SCALE - T_PAD)
    gz = max(0.0, LINK_SLOPE * gx)
    return gx, gz


def analytical_block_mask(pos, quat, v_loc, t_m):
    """Fallback silhouette projection when offscreen GL rendering is unavailable."""
    Rb = np.zeros(9)
    mujoco.mju_quat2Mat(Rb, quat)
    Rb = Rb.reshape(3, 3)
    uv = project_points((Rb @ v_loc.T).T + pos, t_m).astype(np.float32)
    hull = cv2.convexHull(uv).round().astype(np.int32)
    m = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    cv2.fillConvexPoly(m, hull, 1)
    return m.astype(bool)


def run(in_dir, out_dir, render=False):
    os.makedirs(out_dir, exist_ok=True)
    first_bgr = cv2.imread(os.path.join(in_dir, "first.png"))
    if first_bgr is None:
        raise FileNotFoundError(f"Could not read {in_dir}/first.png")
    raw_mask = cv2.imread(os.path.join(in_dir, "mask_block.png"), cv2.IMREAD_GRAYSCALE) > 127
    rob = np.load(os.path.join(in_dir, "robot.npz"))
    t_arr = np.asarray(rob["t"], dtype=np.float64)
    S = np.asarray(rob["state"], dtype=np.float64)
    n_frames = len(t_arr)

    cam_pos, R_mj, t_m = get_camera_params()
    xy0 = estimate_block_start(first_bgr, raw_mask, cam_pos, t_m)

    # Create temp dir inside out_dir for textures when rendering
    tex_dir = os.path.join(out_dir, "_tex_tmp") if render else None
    if tex_dir:
        os.makedirs(tex_dir, exist_ok=True)

    xml = build_model_xml(cam_pos, R_mj, tmp_dir=tex_dir, visual=render)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    block_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "block_g")
    block_top_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "block_top_vis")
    block_seg_ids = [block_geom_id] + ([block_top_id] if block_top_id >= 0 else [])
    bar_L_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "bar_L_vis")
    bar_R_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "bar_R_vis")

    # Initialize robot and block state from frame 0
    e0 = ori_to_rel_euler(S[0, 3:6])
    x0, z0 = g_to_targets(S[0, 6])
    data.qpos[0:3] = S[0, :3] * ROBOT_SCALE
    data.qpos[3:6] = e0
    data.qpos[6] = z0
    data.qpos[7] = x0
    data.qpos[8] = z0
    data.qpos[9] = x0
    data.qpos[10:13] = [xy0[0], xy0[1], BLOCK_H / 2.0]
    data.qpos[13:17] = [1.0, 0.0, 0.0, 0.0]

    data.ctrl[0:3] = S[0, :3] * ROBOT_SCALE
    data.ctrl[3:6] = e0
    data.ctrl[6] = x0
    data.ctrl[7] = x0
    data.ctrl[8] = z0
    data.ctrl[9] = z0
    mujoco.mj_forward(model, data)

    # Set up offscreen MuJoCo renderer for visible-block masks (and MP4s if --render)
    renderer = None
    try:
        renderer = mujoco.Renderer(model, height=IMG_H, width=IMG_W)
    except Exception:
        renderer = None

    v_loc = hex_verts_local(BLOCK_RAD, BLOCK_H, BLOCK_YAW0)
    masks = np.zeros((n_frames, IMG_H, IMG_W), dtype=bool)
    cam_frames = [] if render else None
    novel_frames = [] if render else None
    dt = float(model.opt.timestep)

    for k in range(n_frames):
        update_linkage_visuals(model, data, bar_L_id, bar_R_id)
        mujoco.mj_forward(model, data)

        if renderer is not None:
            # Visible block mask (with real occlusion by the robot fingers & gripper)
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera="recorded")
            seg = renderer.render()
            renderer.disable_segmentation_rendering()
            # seg[:, :, 0] is object id, seg[:, :, 1] is mjtObj type (5 == geom)
            masks[k] = (seg[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM) & np.isin(seg[:, :, 0], block_seg_ids)

            if render:
                renderer.update_scene(data, camera="recorded")
                cam_frames.append(renderer.render().copy())
                renderer.update_scene(data, camera="novel")
                novel_frames.append(renderer.render().copy())
        else:
            masks[k] = analytical_block_mask(data.qpos[10:13], data.qpos[13:17], v_loc, t_m)
            if render:
                raise RuntimeError("Offscreen GL renderer unavailable for --render")

        if k == n_frames - 1:
            break

        p0, p1 = S[k, :3] * ROBOT_SCALE, S[k + 1, :3] * ROBOT_SCALE
        # Unwrap relative orientation across consecutive frames cleanly
        q0 = ori_to_rel_quat(S[k, 3:6])
        q1 = ori_to_rel_quat(S[k + 1, 3:6])
        if np.dot(q0, q1) < 0.0:
            q1 = -q1
        gx0, gz0 = g_to_targets(S[k, 6])
        gx1, gz1 = g_to_targets(S[k + 1, 6])
        steps = max(1, int(round((t_arr[k + 1] - t_arr[k]) / dt)))

        for si in range(1, steps + 1):
            a = si / steps
            data.ctrl[0:3] = (1.0 - a) * p0 + a * p1
            qq = (1.0 - a) * q0 + a * q1
            qq /= np.linalg.norm(qq)
            eu = Rotation.from_quat([qq[1], qq[2], qq[3], qq[0]]).as_euler("xyz", degrees=False)
            data.ctrl[3:6] = eu
            gx = (1.0 - a) * gx0 + a * gx1
            gz = (1.0 - a) * gz0 + a * gz1
            data.ctrl[6] = gx
            data.ctrl[7] = gx
            data.ctrl[8] = gz
            data.ctrl[9] = gz
            mujoco.mj_step(model, data)

    if renderer is not None:
        renderer.close()

    np.savez_compressed(os.path.join(out_dir, "masks.npz"), block=masks)

    if render:
        write_mp4(cam_frames, os.path.join(out_dir, "camera.mp4"), fps=FPS)
        write_mp4(novel_frames, os.path.join(out_dir, "novel.mp4"), fps=FPS)
        if tex_dir and os.path.isdir(tex_dir):
            for fn in os.listdir(tex_dir):
                try:
                    os.remove(os.path.join(tex_dir, fn))
                except OSError:
                    pass
            try:
                os.rmdir(tex_dir)
            except OSError:
                pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("in_dir")
    parser.add_argument("out_dir")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    run(args.in_dir, args.out_dir, render=args.render)


if __name__ == "__main__":
    main()
