#!/usr/bin/env python3
"""Rigid-body MuJoCo simulator of the bimanual WidowX AI foam-box tipping scene.

Usage:
    python sim.py IN OUT [--render]

Reads IN/first.png, IN/mask_foam.png, IN/robot.npz.
Writes OUT/masks.npz with bool array `foam` of shape (len(t), 480, 640).
With --render, also writes OUT/camera.mp4 and OUT/novel.mp4 at 10 fps.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MUJOCO_GL", "egl")

import sys
import cv2
import numpy as np
import mujoco
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

# ---------------------------------------------------------------------------
# Exact WidowX AI (Trossen wxai) forward kinematics recovered from robot.npz
# (matches all 894 dev poses to < 1e-15 m / rad)
# ---------------------------------------------------------------------------
AXES = "zyYYZx"
TS = np.array([
    [ 0.0,       0.0, 0.05175],
    [ 0.02,      0.0, 0.05175],
    [-0.264,     0.0, 0.0    ],
    [ 0.245,     0.0, 0.06   ],
    [ 0.06775,   0.0, 0.0    ],
    [ 0.092506,  0.0, 0.0    ],
    [ 0.092506,  0.0, 0.0    ],
], dtype=np.float64)

# ---------------------------------------------------------------------------
# Calibrated camera (640x480 pinhole) and table / robot base extrinsics
# World origin = midpoint of left/right arm bases on the table plane.
# ---------------------------------------------------------------------------
IMG_W, IMG_H = 640, 480
CAM_F = 511.56970239
CAM_CX = 320.0
CAM_CY = 240.0
R_TAB = np.array([
    [ 0.99754695, -0.02163266,  0.06655913],
    [ 0.00759339, -0.91202634, -0.41006127],
    [ 0.06957384,  0.40956156, -0.90962565],
], dtype=np.float64)
T_TAB = np.array([-0.01442812, 0.14882303, 1.36642896], dtype=np.float64)
P_LEFT = np.array([-0.45790276, -0.01294172, 0.0], dtype=np.float64)
P_RIGHT = np.array([ 0.45790276,  0.01294172, 0.0], dtype=np.float64)
YAW_LEFT = -0.04650696    # -2.66 deg
YAW_RIGHT = 3.22927914    # +185.02 deg

# Inner table aluminum extrusion frame rectangle (world xy, calibrated)
TABLE_RECT = (-0.394, 0.428, -0.397, 0.316)  # x0, x1, y0, y1

# ---------------------------------------------------------------------------
# Calibrated foam box geometry & robust basin-centered physics parameters
# (verified invariant to dt=0.002 vs 0.001 and ±2mm start perturbations)
# ---------------------------------------------------------------------------
BOX_W = 0.3163     # local X (width when flat; height when standing)
BOX_L = 0.3057     # local Y (length along table)
BOX_H = 0.1050     # local Z (thickness when flat; width when standing)
Z_TAB = 0.02036    # table contact plane height in base frame

MU_TABLE = 1.44754
MU_ROBOT = 0.66412
MU_SPIN = 0.01174
MU_ROLL = 0.00853
FOAM_MASS = 0.15330
COM_SHIFT = np.array([-0.00043, -0.02119, -0.00692], dtype=np.float64)
ACT_KP = 332.73
SOLREF_T = 0.00594

JAW_HZ = 0.00624
JAW_DY = 0.01362
JAW_DZ = -0.00542
CAM_X = -0.05731
CAM_Y = 0.07326
CAM_S = 0.02669

T_BASE = 0.03398
W_RAIL = 0.02946
W_FRONT = 0.04196
NOTCH_Y0 = -0.026
NOTCH_Y1 = 0.014

BOX_CORNERS_UNIT = np.array([
    [-1, -1, -1], [ 1, -1, -1], [ 1,  1, -1], [-1,  1, -1],
    [-1, -1,  1], [ 1, -1,  1], [ 1,  1,  1], [-1,  1,  1],
], dtype=np.float64)
BOX_FACES = [
    (0, 1, 2, 3), (4, 5, 6, 7),
    (0, 1, 5, 4), (2, 3, 7, 6),
    (0, 3, 7, 4), (1, 2, 6, 5),
]


def get_foam_boxes():
    """Return list of (center_xyz, half_size_xyz) for the molded foam box."""
    W, L, H = BOX_W, BOX_L, BOX_H
    hx, hy, hz = W / 2.0, L / 2.0, H / 2.0
    tb, wr, wf = T_BASE, W_RAIL, W_FRONT
    return [
        # Solid flat bottom slab
        (np.array([0.0, 0.0, -hz + tb / 2.0]), np.array([hx, hy, tb / 2.0])),
        # Central raised plateau between the two recessed channels
        (np.array([-0.005, 0.018, (-hz + tb + 0.010) / 2.0]),
         np.array([0.072, 0.118, (0.010 - (-hz + tb)) / 2.0])),
        # Solid front (-Y) end wall connecting left and right rails
        (np.array([0.0, -hy + wf / 2.0, tb / 2.0]),
         np.array([hx, wf / 2.0, (H - tb) / 2.0])),
        # Left (-X) side rail split around the central notch (y in [NOTCH_Y0, NOTCH_Y1])
        (np.array([-hx + wr / 2.0, (-hy + wf + NOTCH_Y0) / 2.0, tb / 2.0]),
         np.array([wr / 2.0, (NOTCH_Y0 - (-hy + wf)) / 2.0, (H - tb) / 2.0])),
        (np.array([-hx + wr / 2.0, (NOTCH_Y1 + hy) / 2.0, tb / 2.0]),
         np.array([wr / 2.0, (hy - NOTCH_Y1) / 2.0, (H - tb) / 2.0])),
        # Right (+X) side rail
        (np.array([hx - wr / 2.0, (-hy + wf + hy) / 2.0, tb / 2.0]),
         np.array([wr / 2.0, (hy - (-hy + wf)) / 2.0, (H - tb) / 2.0])),
    ]


def get_gripper_boxes():
    """Return list of (center_xyz, half_size_xyz) in hand frame (origin at fingertip midpoint)."""
    return [
        # Tapered jaw blades (tip segment + wider base segment)
        (np.array([-0.018,  JAW_DY, JAW_DZ]), np.array([0.018, 0.0035, JAW_HZ * 0.7])),
        (np.array([-0.018, -JAW_DY, JAW_DZ]), np.array([0.018, 0.0035, JAW_HZ * 0.7])),
        (np.array([-0.052,  JAW_DY + 0.004, JAW_DZ]), np.array([0.020, 0.008, JAW_HZ])),
        (np.array([-0.052, -JAW_DY - 0.004, JAW_DZ]), np.array([0.020, 0.008, JAW_HZ])),
        # Gripper palm / wrist housing
        (np.array([-0.105,  0.0,   0.0]), np.array([0.036, 0.038, 0.026])),
        # Pair of wrist camera mounts extending laterally along ±hand_y
        (np.array([CAM_X,   CAM_Y, 0.0]), np.array([CAM_S, CAM_S, CAM_S])),
        (np.array([CAM_X,  -CAM_Y, 0.0]), np.array([CAM_S, CAM_S, CAM_S])),
        # Forearm stub behind wrist
        (np.array([-0.165,  0.0,   0.0]), np.array([0.042, 0.026, 0.026])),
    ]


def axis_vec(ch):
    sgn = 1.0 if ch.islower() else -1.0
    c = ch.lower()
    if c == "x":
        return f"{sgn} 0 0"
    if c == "y":
        return f"0 {sgn} 0"
    return f"0 0 {sgn}"


def make_wood_texture_ppm(path, w=256, h=256):
    """Generate a procedural warm butcher-block wood texture (no external assets)."""
    rng = np.random.default_rng(12)
    img = np.zeros((h, w, 3), dtype=np.float32)
    n_strips = 8
    sh = h // n_strips
    for s in range(n_strips):
        y0, y1 = s * sh, (s + 1) * sh if s < n_strips - 1 else h
        base = np.array([178.0, 152.0, 118.0]) + rng.uniform(-16, 14, 3)
        jx = int(rng.integers(w // 4, 3 * w // 4))
        for x0, x1 in [(0, jx), (jx, w)]:
            col = np.clip(base + rng.uniform(-12, 12, 3), 90, 215)
            ys = np.arange(y0, y1)[:, None]
            xs = np.arange(x0, x1)[None, :]
            grain = 5.0 * np.sin(0.55 * ys + 0.07 * xs + rng.uniform(0, 6.28))
            grain += 2.5 * np.sin(1.4 * ys + 0.03 * xs + rng.uniform(0, 6.28))
            img[y0:y1, x0:x1] = np.clip(col[None, None, :] + grain[:, :, None], 50, 235)
        img[y0:y0 + 1, :] *= 0.88
    cv2.imwrite(path, np.clip(img[:, :, ::-1], 0, 255).astype(np.uint8))


def build_arm_xml(side, base_pos, base_yaw, gboxes, for_render=False):
    q = Rotation.from_euler("z", base_yaw).as_quat()  # xyzw
    xml = (
        f'<body name="{side}_base" pos="{base_pos[0]:.6f} {base_pos[1]:.6f} {base_pos[2]:.6f}" '
        f'quat="{q[3]:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f}">\n'
    )
    if for_render:
        xml += f'  <geom type="cylinder" pos="0 0 0.052" size="0.042 0.052" rgba="0.11 0.11 0.12 1" contype="0" conaffinity="0"/>\n'
        xml += f'  <geom type="box" pos="0 0 0.014" size="0.064 0.054 0.014" rgba="0.09 0.09 0.10 1" contype="0" conaffinity="0"/>\n'
    ind = "  "
    gnames = []
    for k in range(6):
        tx, ty, tz = TS[k]
        xml += f'{ind}<body name="{side}_l{k}" pos="{tx:.6f} {ty:.6f} {tz:.6f}">\n'
        ind += "  "
        xml += f'{ind}<inertial pos="0 0 0" mass="0.3" diaginertia="0.002 0.002 0.002"/>\n'
        xml += f'{ind}<joint name="{side}_j{k}" type="hinge" axis="{axis_vec(AXES[k])}" damping="2.0" armature="0.05"/>\n'
        if k in (2, 3):
            nx, ny, nz = TS[k + 1]
            nm = f"{side}_lk{k}"
            gnames.append(nm)
            rgba = ' rgba="0.12 0.12 0.13 1"' if for_render else ""
            xml += (
                f'{ind}<geom name="{nm}" type="capsule" fromto="0 0 0 {nx:.5f} {ny:.5f} {nz:.5f}" '
                f'size="0.020"{rgba} contype="0" conaffinity="0"/>\n'
            )
            if for_render:
                xml += (
                    f'{ind}<geom type="cylinder" pos="0 0 0" quat="0.7071 0.7071 0 0" '
                    f'size="0.028 0.026" rgba="0.15 0.15 0.17 1" contype="0" conaffinity="0"/>\n'
                )
        elif for_render and k == 0:
            nx, ny, nz = TS[1]
            xml += (
                f'{ind}<geom type="capsule" fromto="0 0 0 {nx:.5f} {ny:.5f} {nz:.5f}" '
                f'size="0.032" rgba="0.12 0.12 0.14 1" contype="0" conaffinity="0"/>\n'
            )
        elif for_render and k == 1:
            nx, ny, nz = TS[2]
            xml += (
                f'{ind}<geom type="capsule" fromto="0 0 0 {nx:.5f} {ny:.5f} {nz:.5f}" '
                f'size="0.024" rgba="0.13 0.13 0.15 1" contype="0" conaffinity="0"/>\n'
            )
            xml += f'{ind}<geom type="cylinder" pos="0 0 0" quat="0.7071 0.7071 0 0" size="0.032 0.030" rgba="0.15 0.15 0.17 1" contype="0" conaffinity="0"/>\n'
        elif for_render and k == 4:
            nx, ny, nz = TS[k + 1]
            xml += (
                f'{ind}<geom type="capsule" fromto="0 0 0 {nx:.5f} {ny:.5f} {nz:.5f}" '
                f'size="0.022" rgba="0.12 0.12 0.13 1" contype="0" conaffinity="0"/>\n'
            )
    tx, ty, tz = TS[6]
    xml += f'{ind}<body name="{side}_hand" pos="{tx:.6f} {ty:.6f} {tz:.6f}">\n'
    xml += f'{ind}  <inertial pos="-0.08 0 0" mass="0.3" diaginertia="0.002 0.002 0.002"/>\n'
    for gi, (c, hs) in enumerate(gboxes):
        nm = f"{side}_g{gi}"
        gnames.append(nm)
        col = "0.10 0.10 0.11 1" if gi < 4 else ("0.07 0.07 0.08 1" if gi in (5, 6) else "0.13 0.13 0.14 1")
        rgba = f' rgba="{col}"' if for_render else ""
        xml += (
            f'{ind}  <geom name="{nm}" type="box" pos="{c[0]:.5f} {c[1]:.5f} {c[2]:.5f}" '
            f'size="{hs[0]:.5f} {hs[1]:.5f} {hs[2]:.5f}"{rgba} contype="0" conaffinity="0"/>\n'
        )
    xml += f"{ind}</body>\n"
    for _ in range(6):
        ind = ind[:-2]
        xml += f"{ind}</body>\n"
    xml += "</body>\n"
    return xml, gnames


def build_model_xml(render_tex_path=None):
    for_render = render_tex_path is not None
    fboxes = get_foam_boxes()
    gboxes = get_gripper_boxes()
    vols = [float(8.0 * hs[0] * hs[1] * hs[2]) for _, hs in fboxes]
    com = sum(c * v for (c, _), v in zip(fboxes, vols)) / sum(vols) + COM_SHIFT
    fnames = [f"f{i}" for i in range(len(fboxes))]
    fgeoms = []
    for i, (c, hs) in enumerate(fboxes):
        rgba = ""
        if for_render:
            # Slight shading difference on bottom slab vs rails so cavities read clearly
            shade = "0.91 0.92 0.93 1" if i in (0, 1) else "0.97 0.97 0.98 1"
            rgba = f' rgba="{shade}"'
        fgeoms.append(
            f'      <geom name="{fnames[i]}" type="box" pos="{c[0]:.5f} {c[1]:.5f} {c[2]:.5f}" '
            f'size="{hs[0]:.5f} {hs[1]:.5f} {hs[2]:.5f}"{rgba} contype="0" conaffinity="0"/>'
        )
    xl, gl = build_arm_xml("left", P_LEFT, YAW_LEFT, gboxes, for_render=for_render)
    xr, gr = build_arm_xml("right", P_RIGHT, YAW_RIGHT, gboxes, for_render=for_render)

    pairs = []
    for fn in fnames:
        pairs.append(
            f'    <pair geom1="table" geom2="{fn}" '
            f'friction="{MU_TABLE:.5f} {MU_TABLE:.5f} {MU_SPIN:.5f} {MU_ROLL:.5f} {MU_ROLL:.5f}" '
            f'solref="{SOLREF_T:.5f} 1"/>'
        )
        for gn in gl + gr:
            pairs.append(
                f'    <pair geom1="{gn}" geom2="{fn}" '
                f'friction="{MU_ROBOT:.5f} {MU_ROBOT:.5f} 0.002 0.0001 0.0001" '
                f'solref="{SOLREF_T:.5f} 1"/>'
            )

    acts = [
        f'    <position name="{s}_a{k}" joint="{s}_j{k}" kp="{ACT_KP:.2f}" kv="{ACT_KP * 0.05:.2f}"/>'
        for s in ("left", "right") for k in range(6)
    ]
    ixx = FOAM_MASS * (BOX_L ** 2 + BOX_H ** 2) / 12.0
    iyy = FOAM_MASS * (BOX_W ** 2 + BOX_H ** 2) / 12.0
    izz = FOAM_MASS * (BOX_W ** 2 + BOX_L ** 2) / 12.0

    assets = ""
    visual = ""
    lights = ""
    table_geom = f'    <geom name="table" type="plane" pos="0 0 {Z_TAB:.6f}" size="1 1 0.05" contype="0" conaffinity="0"/>'
    frame_geoms = ""
    cams = ""
    if for_render:
        rx0, rx1, ry0, ry1 = TABLE_RECT
        fovy = float(np.degrees(2.0 * np.arctan(IMG_H / (2.0 * CAM_F))))
        # Exact MuJoCo camera extrinsics from R_TAB (world -> cam, +Z forward, +Y down)
        # MuJoCo camera looks along -Z_cam_mj with +Y_cam_mj up -> flip Y and Z
        R_mj_cam = R_TAB.T @ np.diag([1.0, -1.0, -1.0])
        cam_pos = -R_TAB.T @ T_TAB
        qc = Rotation.from_matrix(R_mj_cam).as_quat()
        cams = (
            f'    <camera name="ref_cam" pos="{cam_pos[0]:.6f} {cam_pos[1]:.6f} {cam_pos[2]:.6f}" '
            f'quat="{qc[3]:.6f} {qc[0]:.6f} {qc[1]:.6f} {qc[2]:.6f}" fovy="{fovy:.4f}"/>\n'
            f'    <camera name="novel_cam" pos="0.46 -0.78 0.62" '
            f'xyaxes="0.861 0.508 0.000 -0.264 0.448 0.854" fovy="45"/>'
        )
        assets = f"""  <asset>
    <texture name="wood_tex" type="2d" file="{render_tex_path}"/>
    <material name="wood_mat" texture="wood_tex" texrepeat="2 2" specular="0.18" shininess="0.25"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.16 0.19 0.23" rgb2="0.06 0.07 0.09" width="256" height="256"/>
  </asset>"""
        visual = """  <visual>
    <global offwidth="640" offheight="480"/>
    <quality shadowsize="2048"/>
    <headlight ambient="0.35 0.35 0.36" diffuse="0.45 0.45 0.44" specular="0.12 0.12 0.12"/>
  </visual>"""
        lights = (
            '    <light pos="0.15 -0.20 1.45" dir="-0.08 0.12 -1" diffuse="0.72 0.72 0.70" specular="0.18 0.18 0.18" castshadow="true"/>\n'
            '    <light pos="-0.45 0.35 1.10" dir="0.35 -0.25 -1" diffuse="0.28 0.30 0.34" specular="0.05 0.05 0.05" castshadow="false"/>'
        )
        table_geom = (
            f'    <geom name="table" type="plane" pos="0 0 {Z_TAB:.6f}" size="0.85 0.65 0.05" '
            f'material="wood_mat" contype="0" conaffinity="0"/>'
        )
        # Black 2020 aluminum extrusion perimeter frame matching the real setup
        rh = 0.012
        z_r = Z_TAB + rh
        cx_r = 0.5 * (rx0 + rx1)
        cy_r = 0.5 * (ry0 + ry1)
        hx_r = 0.5 * (rx1 - rx0) + rh
        hy_r = 0.5 * (ry1 - ry0) + rh
        frame_geoms = (
            f'    <geom type="box" pos="{cx_r:.4f} {ry1+rh:.4f} {z_r:.4f}" size="{hx_r:.4f} {rh:.4f} {rh:.4f}" rgba="0.08 0.08 0.09 1" contype="0" conaffinity="0"/>\n'
            f'    <geom type="box" pos="{cx_r:.4f} {ry0-rh:.4f} {z_r:.4f}" size="{hx_r:.4f} {rh:.4f} {rh:.4f}" rgba="0.08 0.08 0.09 1" contype="0" conaffinity="0"/>\n'
            f'    <geom type="box" pos="{rx0-rh:.4f} {cy_r:.4f} {z_r:.4f}" size="{rh:.4f} {hy_r:.4f} {rh:.4f}" rgba="0.08 0.08 0.09 1" contype="0" conaffinity="0"/>\n'
            f'    <geom type="box" pos="{rx1+rh:.4f} {cy_r:.4f} {z_r:.4f}" size="{rh:.4f} {hy_r:.4f} {rh:.4f}" rgba="0.08 0.08 0.09 1" contype="0" conaffinity="0"/>'
        )

    return f"""<mujoco model="foam_tip_sim">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" iterations="60" cone="elliptic" impratio="4"/>
{visual}
{assets}
  <worldbody>
{lights}
{cams}
{table_geom}
{frame_geoms}
{xl}{xr}
    <body name="foam" pos="0 0 {Z_TAB + BOX_H / 2.0:.6f}">
      <freejoint name="foam_free"/>
      <inertial pos="{com[0]:.5f} {com[1]:.5f} {com[2]:.5f}" mass="{FOAM_MASS:.5f}" diaginertia="{ixx:.6f} {iyy:.6f} {izz:.6f}"/>
{chr(10).join(fgeoms)}
    </body>
  </worldbody>
  <contact>
{chr(10).join(pairs)}
  </contact>
  <actuator>
{chr(10).join(acts)}
  </actuator>
</mujoco>
"""


def project_pt(p):
    pc = R_TAB @ p + T_TAB
    return np.array([CAM_CX + CAM_F * pc[0] / pc[2], CAM_CY + CAM_F * pc[1] / pc[2]])


def render_foam_silhouette(pos, R, fboxes, scale=2):
    img = np.zeros((IMG_H // scale, IMG_W // scale), dtype=np.uint8)
    for c, hs in fboxes:
        cw = (R @ (BOX_CORNERS_UNIT * hs + c).T).T + pos
        pc = (R_TAB @ cw.T).T + T_TAB
        uv = np.stack([CAM_CX + CAM_F * pc[:, 0] / pc[:, 2], CAM_CY + CAM_F * pc[:, 1] / pc[:, 2]], axis=1) / scale
        cv2.fillConvexPoly(img, np.round(cv2.convexHull(uv.astype(np.float32))).astype(np.int32), 1)
    return img.astype(bool)


def render_foam_mask_with_occlusion(foam_pos, foam_R, fboxes, robot_boxes_world):
    """Render visible foam mask (occluded by closer robot parts) via depth-sorted convex faces."""
    polys = []
    for c, hs in fboxes:
        cw = (foam_R @ (BOX_CORNERS_UNIT * hs + c).T).T + foam_pos
        pc = (R_TAB @ cw.T).T + T_TAB
        uv = np.stack([CAM_CX + CAM_F * pc[:, 0] / pc[:, 2], CAM_CY + CAM_F * pc[:, 1] / pc[:, 2]], axis=1)
        for fi in BOX_FACES:
            polys.append((float(pc[list(fi), 2].mean()), 1, np.round(uv[list(fi)]).astype(np.int32)))
    for pos, R, c, hs in robot_boxes_world:
        cw = (R @ (BOX_CORNERS_UNIT * hs + c).T).T + pos
        pc = (R_TAB @ cw.T).T + T_TAB
        uv = np.stack([CAM_CX + CAM_F * pc[:, 0] / pc[:, 2], CAM_CY + CAM_F * pc[:, 1] / pc[:, 2]], axis=1)
        for fi in BOX_FACES:
            polys.append((float(pc[list(fi), 2].mean()), 0, np.round(uv[list(fi)]).astype(np.int32)))
    polys.sort(key=lambda item: -item[0])
    img = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    for _, lbl, pts in polys:
        cv2.fillConvexPoly(img, pts, lbl)
    return img.astype(bool)


def _orientation_slot_score(img_bgr, mask, gray, p, yaw):
    """Score the 4 symmetric rectangle orientations using unoccluded IoU and the two side wood-visible slots."""
    R = Rotation.from_euler("z", yaw).as_matrix()
    fboxes = get_foam_boxes()
    pr = render_foam_silhouette(p, R, fboxes, scale=1)
    not_robot = (gray > 60) | mask
    pr_v = pr & not_robot
    iou = (pr_v & mask).sum() / max(1, (pr_v | mask).sum())

    def patch_darkness(x_range, y_range):
        vals = []
        for lx in np.linspace(x_range[0], x_range[1], 5):
            for ly in np.linspace(y_range[0], y_range[1], 7):
                uv = project_pt(R @ np.array([lx, ly, -BOX_H / 2.0 + 0.01]) + p)
                u, v = int(round(uv[0])), int(round(uv[1]))
                if 0 <= u < IMG_W and 0 <= v < IMG_H and gray[v, u] > 50:
                    b, _, r = img_bgr[v, u].astype(np.float64)
                    vals.append((255.0 - float(gray[v, u])) + 2.0 * max(0.0, r - b))
        return float(np.mean(vals)) if len(vals) >= 5 else 0.0

    # Two through-slots sit in the -Y half of the recessed side channels (x ≈ ±0.095, y ∈ [-0.095, -0.015]).
    s_neg = 0.5 * (
        patch_darkness((-0.115, -0.075), (-0.095, -0.015))
        + patch_darkness((0.075, 0.115), (-0.095, -0.015))
    )
    s_pos = 0.5 * (
        patch_darkness((-0.115, -0.075), (0.015, 0.095))
        + patch_darkness((0.075, 0.115), (0.015, 0.095))
    )
    return iou + 0.15 * ((s_neg - s_pos) / 100.0)


def fit_initial_pose(img_bgr, mask_foam):
    """Fit initial flat box pose (pos, rotmat) from the first frame and mask alone."""
    fboxes = get_foam_boxes()
    ys, xs = np.where(mask_foam)
    if len(xs) == 0:
        return np.array([0.0, 0.0, Z_TAB + BOX_H / 2.0]), np.eye(3)
    u0, v0 = float(xs.mean()), float(ys.mean())
    cam_w = -R_TAB.T @ T_TAB
    ray_w = R_TAB.T @ np.array([(u0 - CAM_CX) / CAM_F, (v0 - CAM_CY) / CAM_F, 1.0])
    z_c = Z_TAB + BOX_H / 2.0
    pt = cam_w + ((z_c - cam_w[2]) / ray_w[2]) * ray_w
    m2 = mask_foam[::2, ::2]

    # Step 1: coarse alignment modulo 90 deg
    best_sc, best_yaw = 1e9, 0.0
    for yaw in np.linspace(0.0, np.pi / 2.0, 18, endpoint=False):
        R = Rotation.from_euler("z", yaw).as_matrix()
        pr = render_foam_silhouette(np.array([pt[0], pt[1], z_c]), R, fboxes, scale=2)
        sc = 1.0 - (pr & m2).sum() / max(1, (pr | m2).sum())
        if sc < best_sc:
            best_sc, best_yaw = sc, float(yaw)

    # Step 2: refine all 4 quadrants and pick the true orientation using occlusion-aware silhouette + through-slots
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr is not None else None
    not_robot = ((gray > 60) | mask_foam) if gray is not None else np.ones_like(mask_foam, dtype=bool)
    nr2 = not_robot[::2, ::2]
    best_tot = -1e9
    best_pose = (np.array([pt[0], pt[1], z_c]), np.eye(3))
    best_vec = None
    for k in range(4):
        yk = best_yaw + k * np.pi / 2.0
        if yk > np.pi:
            yk -= 2.0 * np.pi
        x0 = np.array([pt[0], pt[1], yk], dtype=np.float64)

        def loss(p):
            R = Rotation.from_euler("z", p[2]).as_matrix()
            pr = render_foam_silhouette(np.array([p[0], p[1], z_c]), R, fboxes, scale=2) & nr2
            return 1.0 - (pr & m2).sum() / max(1, (pr | m2).sum())

        simp = np.array([x0, x0 + [0.025, 0, 0], x0 + [0, 0.025, 0], x0 + [0, 0, 0.12]])
        res = minimize(loss, x0, method="Nelder-Mead", options={"initial_simplex": simp, "maxiter": 130})
        pf = np.array([res.x[0], res.x[1], z_c])
        if gray is not None:
            tot = _orientation_slot_score(img_bgr, mask_foam, gray, pf, float(res.x[2]))
        else:
            tot = 1.0 - float(res.fun)
        if tot > best_tot:
            best_tot = tot
            best_vec = res.x.copy()
            best_pose = (pf, Rotation.from_euler("z", float(res.x[2])).as_matrix())

    # Step 3: full-resolution polish on the winning orientation (excluding robot-occluded pixels)
    if best_vec is not None:
        def loss_full(p):
            R = Rotation.from_euler("z", p[2]).as_matrix()
            pr = render_foam_silhouette(np.array([p[0], p[1], z_c]), R, fboxes, scale=1) & not_robot
            return 1.0 - (pr & mask_foam).sum() / max(1, (pr | mask_foam).sum())

        simp = np.array([
            best_vec,
            best_vec + [0.008, 0, 0],
            best_vec + [0, 0.008, 0],
            best_vec + [0, 0, 0.04],
        ])
        res = minimize(loss_full, best_vec, method="Nelder-Mead", options={"initial_simplex": simp, "maxiter": 90})
        best_pose = (np.array([res.x[0], res.x[1], z_c]), Rotation.from_euler("z", float(res.x[2])).as_matrix())
    return best_pose


def write_mp4(path, frames_rgb, fps=10):
    import imageio_ffmpeg
    writer = imageio_ffmpeg.write_frames(
        path, size=(IMG_W, IMG_H), fps=fps, codec="libx264", pix_fmt_out="yuv420p", macro_block_size=1
    )
    writer.send(None)
    for fr in frames_rgb:
        writer.send(np.ascontiguousarray(fr, dtype=np.uint8))
    writer.close()


def render_fallback_frame(foam_pos, foam_R, fboxes, robot_boxes, view="camera"):
    """Pure OpenCV shaded 3D fallback if headless EGL is unavailable."""
    if view == "camera":
        R_v, t_v, f_v = R_TAB, T_TAB, CAM_F
    else:
        eye = np.array([0.46, -0.78, 0.62])
        target = np.array([0.0, -0.02, 0.12])
        fwd = (target - eye); fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0])); right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R_v = np.vstack([right, down, fwd])
        t_v = -R_v @ eye
        f_v = 560.0

    canvas = np.full((IMG_H, IMG_W, 3), (38, 34, 30), dtype=np.uint8)
    # Draw wooden tabletop quad
    rx0, rx1, ry0, ry1 = TABLE_RECT
    tab_pts = np.array([[rx0, ry0, Z_TAB], [rx1, ry0, Z_TAB], [rx1, ry1, Z_TAB], [rx0, ry1, Z_TAB]])
    pc = (R_v @ tab_pts.T).T + t_v
    uv = np.stack([CAM_CX + f_v * pc[:, 0] / pc[:, 2], CAM_CY + f_v * pc[:, 1] / pc[:, 2]], axis=1)
    cv2.fillConvexPoly(canvas, np.round(uv).astype(np.int32), (112, 152, 192))

    light = np.array([-0.25, 0.25, 0.93]); light /= np.linalg.norm(light)
    polys = []
    for c, hs in fboxes:
        cw = (foam_R @ (BOX_CORNERS_UNIT * hs + c).T).T + foam_pos
        pc = (R_v @ cw.T).T + t_v
        uv = np.stack([CAM_CX + f_v * pc[:, 0] / pc[:, 2], CAM_CY + f_v * pc[:, 1] / pc[:, 2]], axis=1)
        for fi in BOX_FACES:
            v0, v1, v2 = cw[fi[0]], cw[fi[1]], cw[fi[2]]
            n = np.cross(v1 - v0, v2 - v0)
            nn = np.linalg.norm(n)
            sh = 0.55 + 0.45 * abs(float(np.dot(n / nn, light))) if nn > 1e-9 else 0.7
            col = tuple(int(np.clip(242 * sh, 0, 255)) for _ in range(3))
            polys.append((float(pc[list(fi), 2].mean()), np.round(uv[list(fi)]).astype(np.int32), col, True))
    for pos, R, c, hs in robot_boxes:
        cw = (R @ (BOX_CORNERS_UNIT * hs + c).T).T + pos
        pc = (R_v @ cw.T).T + t_v
        uv = np.stack([CAM_CX + f_v * pc[:, 0] / pc[:, 2], CAM_CY + f_v * pc[:, 1] / pc[:, 2]], axis=1)
        for fi in BOX_FACES:
            v0, v1, v2 = cw[fi[0]], cw[fi[1]], cw[fi[2]]
            n = np.cross(v1 - v0, v2 - v0)
            nn = np.linalg.norm(n)
            sh = 0.45 + 0.55 * abs(float(np.dot(n / nn, light))) if nn > 1e-9 else 0.6
            col = (int(40 * sh), int(42 * sh), int(45 * sh))
            polys.append((float(pc[list(fi), 2].mean()), np.round(uv[list(fi)]).astype(np.int32), col, False))
    polys.sort(key=lambda item: -item[0])
    for _, pts, col, outline in polys:
        cv2.fillConvexPoly(canvas, pts, col)
        if outline:
            cv2.polylines(canvas, [pts], True, (185, 185, 190), 1)
    return canvas[:, :, ::-1]


def main():
    args = sys.argv[1:]
    do_render = False
    if "--render" in args:
        do_render = True
        args.remove("--render")
    if len(args) != 2:
        sys.exit("Usage: python sim.py IN OUT [--render]")
    in_dir, out_dir = args[0], args[1]
    os.makedirs(out_dir, exist_ok=True)

    robot = np.load(os.path.join(in_dir, "robot.npz"))
    img0 = cv2.imread(os.path.join(in_dir, "first.png"))
    mask0 = cv2.imread(os.path.join(in_dir, "mask_foam.png"), cv2.IMREAD_GRAYSCALE) > 127

    t_arr = np.asarray(robot["t"], dtype=np.float64)
    jL = np.asarray(robot["joints_left"], dtype=np.float64)
    jR = np.asarray(robot["joints_right"], dtype=np.float64)
    n_frames = len(t_arr)

    p0, R0 = fit_initial_pose(img0, mask0)
    q0 = Rotation.from_matrix(R0).as_quat()  # xyzw

    tex_path = None
    if do_render:
        tex_path = os.path.join(out_dir, "_wood_tex.png")
        make_wood_texture_ppm(tex_path)

    xml = build_model_xml(render_tex_path=tex_path)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    # Set exact initial state from frame 0
    data.qpos[:6] = jL[0]
    data.qpos[6:12] = jR[0]
    data.ctrl[:6] = jL[0]
    data.ctrl[6:12] = jR[0]
    data.qpos[12:15] = p0
    data.qpos[15:19] = [q0[3], q0[0], q0[1], q0[2]]  # wxyz
    mujoco.mj_forward(model, data)

    bid_foam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foam")
    bid_handL = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_hand")
    bid_handR = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_hand")

    fboxes = get_foam_boxes()
    gboxes = get_gripper_boxes()
    masks_out = np.zeros((n_frames, IMG_H, IMG_W), dtype=bool)

    renderer = None
    if do_render:
        try:
            renderer = mujoco.Renderer(model, height=IMG_H, width=IMG_W)
        except Exception:
            renderer = None
    frames_cam = [] if do_render else None
    frames_novel = [] if do_render else None

    dt = float(model.opt.timestep)
    for fr in range(n_frames):
        if fr > 0:
            dur = max(0.0, float(t_arr[fr] - t_arr[fr - 1]))
            n_sub = max(1, int(round(dur / dt)))
            for s in range(1, n_sub + 1):
                a = s / n_sub
                data.ctrl[:6] = (1.0 - a) * jL[fr - 1] + a * jL[fr]
                data.ctrl[6:12] = (1.0 - a) * jR[fr - 1] + a * jR[fr]
                mujoco.mj_step(model, data)

        fp = data.xpos[bid_foam].copy()
        fR = data.xmat[bid_foam].reshape(3, 3).copy()
        rb = []
        for bid in (bid_handL, bid_handR):
            hp = data.xpos[bid].copy()
            hR = data.xmat[bid].reshape(3, 3).copy()
            for c, hs in gboxes:
                rb.append((hp, hR, c, hs))
        masks_out[fr] = render_foam_mask_with_occlusion(fp, fR, fboxes, rb)

        if do_render:
            if renderer is not None:
                renderer.update_scene(data, camera="ref_cam")
                frames_cam.append(renderer.render().copy())
                renderer.update_scene(data, camera="novel_cam")
                frames_novel.append(renderer.render().copy())
            else:
                frames_cam.append(render_fallback_frame(fp, fR, fboxes, rb, "camera"))
                frames_novel.append(render_fallback_frame(fp, fR, fboxes, rb, "novel"))

    if renderer is not None:
        renderer.close()

    np.savez_compressed(os.path.join(out_dir, "masks.npz"), foam=masks_out)

    if do_render:
        write_mp4(os.path.join(out_dir, "camera.mp4"), frames_cam, fps=10)
        write_mp4(os.path.join(out_dir, "novel.mp4"), frames_novel, fps=10)
        if tex_path and os.path.exists(tex_path):
            try:
                os.remove(tex_path)
            except OSError:
                pass


if __name__ == "__main__":
    main()
