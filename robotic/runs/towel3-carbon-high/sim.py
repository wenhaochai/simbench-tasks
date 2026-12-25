import argparse
import os
import cv2
import imageio.v2 as iio
import mujoco
import numpy as np

cv2.setNumThreads(1)

# Calibrated fixed scene geometry (World frame: Z=0 table plane, Y=0 table seam, +X forward, +Y left, +Z up)
CAM_F = 325.4025
CAM_CX = 295.0804
CAM_CY = 305.0000
P_CAM_W = np.array([-0.007381, 0.071597, 0.515214])
R_CW = np.array([
    [-0.010336, -0.999741,  0.020261],
    [-0.928502,  0.002074, -0.371322],
    [ 0.371184, -0.022651, -0.928283],
])

P_BASE_L = np.array([0.000000, 0.337893, 0.014733])
Q_BASE_L = np.array([0.999417, -0.011816, -0.001506, -0.031982])  # w, x, y, z

P_BASE_R = np.array([-0.010589, -0.289600, 0.027006])
Q_BASE_R = np.array([0.998687, -0.039982, 0.021761, -0.023492])  # w, x, y, z

# Physical material & contact parameters
MU_TABLE = 1.20
MU_SELF = 0.60
TOWEL_YOUNG = 4.0e3
TOWEL_THICK = 0.0022
TOWEL_DAMP = 0.024
TOWEL_Z0 = 0.0035
TOWEL_RADIUS = 0.0030
TARGET_SPACING = 0.029
GRIP_MAX_TRAVEL = 0.0455


def project_world(Pw):
    Pc = (Pw - P_CAM_W) @ R_CW.T
    z = np.maximum(Pc[..., 2], 0.02)
    u = CAM_F * Pc[..., 0] / z + CAM_CX
    v = CAM_F * Pc[..., 1] / z + CAM_CY
    return np.stack([u, v], axis=-1), Pc[..., 2]


def pixel_to_plane(uv, z0=TOWEL_Z0):
    rays_c = np.column_stack([
        (uv[:, 0] - CAM_CX) / CAM_F,
        (uv[:, 1] - CAM_CY) / CAM_F,
        np.ones(len(uv)),
    ])
    rays_w = rays_c @ R_CW
    t = (z0 - P_CAM_W[2]) / rays_w[:, 2]
    return P_CAM_W[None, :] + t[:, None] * rays_w


def graded_grid(n, edge_alpha=0.10):
    u = np.linspace(0.0, 1.0, n)
    return (1.0 - edge_alpha) * u + edge_alpha * (0.5 - 0.5 * np.cos(np.pi * u))


def fit_towel_mesh(mask_u8, z0=TOWEL_Z0, target_spacing=TARGET_SPACING):
    if mask_u8 is None or not np.any(mask_u8 > 127):
        # Fallback small patch if degenerate empty mask
        mask_u8 = np.zeros((480, 640), dtype=np.uint8)
        mask_u8[100:220, 200:440] = 255

    m = (mask_u8 > 127).astype(np.uint8)
    num, lbl, stats, _ = cv2.connectedComponentsWithStats(m)
    if num > 1:
        best_k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = (lbl == best_k).astype(np.uint8)

    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)[:, 0, :].astype(float)
    P2 = pixel_to_plane(cnt, z0=z0)[:, :2]

    area2 = np.sum(P2[:, 0] * np.roll(P2[:, 1], -1) - np.roll(P2[:, 0], -1) * P2[:, 1])
    if area2 < 0:
        P2 = P2[::-1].copy()

    rect = cv2.minAreaRect(P2.astype(np.float32))
    box = cv2.boxPoints(rect)
    c_idx = sorted(set(int(np.argmin(np.linalg.norm(P2 - b, axis=1))) for b in box))
    if len(c_idx) < 4:
        M = len(P2)
        c_idx = [0, M // 4, M // 2, (3 * M) // 4]

    chains = []
    for k in range(4):
        i0, i1 = c_idx[k], c_idx[(k + 1) % 4]
        seg = P2[i0:i1 + 1] if i1 > i0 else np.vstack([P2[i0:], P2[:i1 + 1]])
        chains.append(seg)

    def resample_at(seg, u_vals):
        ds = np.linalg.norm(np.diff(seg, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(ds)])
        if s[-1] < 1e-6:
            return np.repeat(seg[:1], len(u_vals), axis=0)
        s /= s[-1]
        return np.column_stack([np.interp(u_vals, s, seg[:, 0]), np.interp(u_vals, s, seg[:, 1])])

    L02 = 0.5 * (np.linalg.norm(P2[c_idx[1]] - P2[c_idx[0]]) + np.linalg.norm(P2[c_idx[2]] - P2[c_idx[3]]))
    L13 = 0.5 * (np.linalg.norm(P2[c_idx[2]] - P2[c_idx[1]]) + np.linalg.norm(P2[c_idx[3]] - P2[c_idx[0]]))
    nc = int(np.clip(round(L02 / target_spacing) + 1, 12, 28))
    nr = int(np.clip(round(L13 / target_spacing) + 1, 12, 28))

    s_vals = graded_grid(nc, edge_alpha=0.10)
    t_vals = graded_grid(nr, edge_alpha=0.10)

    def eval_coons(sv, tv):
        bt = resample_at(chains[0], sv)
        br = resample_at(chains[1], tv)
        bb = resample_at(chains[2][::-1], sv)
        bl = resample_at(chains[3][::-1], tv)
        C0, C1, C2, C3 = bt[0], bt[-1], bb[-1], bb[0]
        S = sv[None, :, None]
        T = tv[:, None, None]
        return (
            (1.0 - T) * bt[None, :, :]
            + T * bb[None, :, :]
            + (1.0 - S) * bl[:, None, :]
            + S * br[:, None, :]
            - ((1.0 - S) * (1.0 - T) * C0 + S * (1.0 - T) * C1 + S * T * C2 + (1.0 - S) * T * C3)
        )

    XY = eval_coons(s_vals, t_vals)
    Z = np.full((nr, nc, 1), z0)
    verts = np.concatenate([XY, Z], axis=-1)
    texcoords = np.stack(np.meshgrid(s_vals, t_vals), axis=-1).reshape(-1, 2)

    ec = verts[0, 1, :2] - verts[0, 0, :2]
    er = verts[1, 0, :2] - verts[0, 0, :2]
    ccw = (ec[0] * er[1] - ec[1] * er[0]) > 0

    faces = []
    for r in range(nr - 1):
        for c in range(nc - 1):
            i00 = r * nc + c
            i01 = i00 + 1
            i10 = (r + 1) * nc + c
            i11 = i10 + 1
            if ccw:
                faces.extend([i00, i01, i11, i00, i11, i10])
            else:
                faces.extend([i00, i11, i01, i00, i10, i11])

    area = L02 * L13
    mass = float(np.clip(0.22 * area, 0.04, 0.14))
    return verts.reshape(-1, 3), np.array(faces, dtype=int), texcoords, eval_coons, mass


def extract_textures(first_bgr, mask_u8, eval_coons, z0=TOWEL_Z0):
    first_rgb = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2RGB)

    # 1. Towel 256x256 texture unwarped directly from first.png
    TW = 256
    su = np.linspace(0.0, 1.0, TW)
    tu = np.linspace(0.0, 1.0, TW)
    xy_towel = eval_coons(su, tu)
    xyz_towel = np.concatenate([xy_towel, np.full((TW, TW, 1), z0)], axis=-1)
    uv_towel, _ = project_world(xyz_towel)
    uv_center = uv_towel.mean(axis=(0, 1), keepdims=True)
    uv_in = uv_center + 0.992 * (uv_towel - uv_center)
    towel_tex = cv2.remap(
        first_rgb,
        uv_in[..., 0].astype(np.float32),
        uv_in[..., 1].astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    towel_tex = np.clip(towel_tex.astype(np.float32) * 1.08, 0, 255).astype(np.uint8)

    # 2. Table 512x512 texture over X in [-0.50, 2.10], Y in [-1.25, 1.25]
    BW = 512
    occ = cv2.dilate((mask_u8 > 127).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    occ[185:, :145] = True
    occ[185:, 510:] = True
    occ[430:, :] = True
    occ[:45, 550:] = True
    inpainted = cv2.inpaint(first_rgb, occ.astype(np.uint8) * 255, 15, cv2.INPAINT_TELEA)

    xs = np.linspace(-0.50, 2.10, BW)
    ys = np.linspace(1.25, -1.25, BW)
    Xg, Yg = np.meshgrid(xs, ys)
    Pw = np.stack([Xg, Yg, np.zeros_like(Xg)], axis=-1)
    uv_tab, zc = project_world(Pw)

    base_rgb = np.median(inpainted[20:160, 180:460].reshape(-1, 3), axis=0)
    proc_tab = np.broadcast_to(base_rgb, (BW, BW, 3)).copy()
    proc_tab[np.abs(Yg) < 0.0025] *= 0.58

    sampled = cv2.remap(
        inpainted,
        uv_tab[..., 0].astype(np.float32),
        uv_tab[..., 1].astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.float32)

    u, v = uv_tab[..., 0], uv_tab[..., 1]
    wx = np.clip(np.minimum(u - 8.0, 632.0 - u) / 45.0, 0.0, 1.0)
    wy = np.clip(np.minimum(v - 8.0, 445.0 - v) / 45.0, 0.0, 1.0)
    w = (wx * wy * (zc > 0.1))[..., None]
    tab_tex = np.clip((w * sampled + (1.0 - w) * proc_tab) * 1.08, 0, 255).astype(np.uint8)
    return towel_tex, tab_tex


def make_arm_xml(side, pos, quat_wxyz):
    p_str = f"{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}"
    q_str = f"{quat_wxyz[0]:.6f} {quat_wxyz[1]:.6f} {quat_wxyz[2]:.6f} {quat_wxyz[3]:.6f}"
    cy_sgn = 1.0 if side == "right" else -1.0
    return f"""
    <body name="{side}_base" pos="{p_str}" quat="{q_str}">
      <geom type="cylinder" pos="0 0 0.030" size="0.042 0.030" contype="0" conaffinity="0" rgba="0.11 0.11 0.12 1"/>
      <body name="{side}_l0" pos="0 0 0">
        <inertial pos="0.01 0 0.07" mass="0.6" diaginertia="2e-3 2e-3 2e-3"/>
        <joint name="{side}_j0" type="hinge" axis="0 0 1" damping="22" armature="0.06"/>
        <geom type="capsule" fromto="0 0 0.035 0.020 0 0.104" size="0.036" contype="0" conaffinity="0" rgba="0.11 0.11 0.12 1"/>
        <geom type="cylinder" fromto="0.020 -0.044 0.104 0.020 0.044 0.104" size="0.040" contype="0" conaffinity="0" rgba="0.11 0.11 0.12 1"/>
        <body name="{side}_l1" pos="0.020 0 0.104">
          <inertial pos="-0.13 0 0" mass="0.8" diaginertia="4e-3 8e-3 8e-3"/>
          <joint name="{side}_j1" type="hinge" axis="0 1 0" damping="28" armature="0.08"/>
          <geom type="box" pos="-0.132 0 0.006" size="0.098 0.027 0.025" contype="0" conaffinity="0" rgba="0.93 0.94 0.96 1"/>
          <geom type="box" pos="-0.256 0 0.004" size="0.040 0.043 0.042" contype="0" conaffinity="0" rgba="0.11 0.11 0.12 1"/>
          <geom type="cylinder" fromto="-0.264 -0.045 0 -0.264 0.045 0" size="0.039" contype="0" conaffinity="0" rgba="0.11 0.11 0.12 1"/>
          <body name="{side}_l2" pos="-0.264 0 0">
            <inertial pos="0.12 0 0.04" mass="0.6" diaginertia="2e-3 5e-3 5e-3"/>
            <joint name="{side}_j2" type="hinge" axis="0 -1 0" damping="24" armature="0.06"/>
            <geom type="capsule" fromto="0 0 0 0.038 0 0.030" size="0.032" contype="0" conaffinity="0" rgba="0.11 0.11 0.12 1"/>
            <geom type="capsule" fromto="0.035 0 0.028 0.095 0 0.056" size="0.026" contype="0" conaffinity="0" rgba="0.93 0.94 0.96 1"/>
            <geom type="box" pos="0.155 0 0.058" size="0.064 0.025 0.022" contype="0" conaffinity="0" rgba="0.93 0.94 0.96 1"/>
            <body name="{side}_l3" pos="0.245 0 0.060">
              <inertial pos="0.04 0 0.02" mass="0.35" diaginertia="8e-4 8e-4 8e-4"/>
              <joint name="{side}_j3" type="hinge" axis="0 -1 0" damping="12" armature="0.03"/>
              <geom type="capsule" fromto="-0.020 0 0 0.065 0 0" size="0.026" contype="0" conaffinity="0" rgba="0.11 0.11 0.12 1"/>
              <geom type="box" pos="0.064 0 0.048" size="0.024 0.024 0.036" contype="0" conaffinity="0" rgba="0.11 0.11 0.12 1"/>
              <geom type="sphere" pos="0.052 {0.024*cy_sgn:.4f} 0.035" size="0.003" contype="0" conaffinity="0" rgba="0.2 0.98 0.35 1"/>
              <body name="{side}_l4" pos="0.074 0 0">
                <inertial pos="0 0 0" mass="0.15" diaginertia="3e-4 3e-4 3e-4"/>
                <joint name="{side}_j4" type="hinge" axis="0 0 -1" damping="8" armature="0.02"/>
                <body name="{side}_l5" pos="0 0 0">
                  <inertial pos="0.08 0 0" mass="0.30" diaginertia="6e-4 6e-4 6e-4"/>
                  <joint name="{side}_j5" type="hinge" axis="1 0 0" damping="6" armature="0.015"/>
                  <geom type="cylinder" fromto="0.008 0 0 0.096 0 0" size="0.025" contype="0" conaffinity="0" rgba="0.12 0.12 0.13 1"/>
                  <geom name="{side}_rail" type="box" pos="0.106 0 0" size="0.012 0.052 0.016" contype="2" conaffinity="0" friction="0.3 0.005 0.001" rgba="0.12 0.12 0.13 1"/>
                  <!-- Wrist camera housing + silver backplate -->
                  <geom type="box" pos="0.100 0 0.044" euler="0 22 0" size="0.017 0.021 0.019" contype="0" conaffinity="0" rgba="0.13 0.13 0.14 1"/>
                  <geom type="box" pos="0.114 0 0.050" euler="0 22 0" size="0.004 0.020 0.018" contype="0" conaffinity="0" rgba="0.82 0.84 0.86 1"/>
                  <!-- USB-C wrist cable loop (visual & camera occlusion only) -->
                  <geom type="capsule" fromto="0.115 0 0.064 0.168 {0.024*cy_sgn:.4f} 0.048" size="0.004" contype="0" conaffinity="0" rgba="0.08 0.08 0.09 1"/>
                  <geom type="capsule" fromto="0.168 {0.024*cy_sgn:.4f} 0.048 0.182 {0.052*cy_sgn:.4f} 0.002" size="0.004" contype="0" conaffinity="0" rgba="0.08 0.08 0.09 1"/>
                  <geom type="capsule" fromto="0.182 {0.052*cy_sgn:.4f} 0.002 0.130 {0.056*cy_sgn:.4f} -0.038" size="0.004" contype="0" conaffinity="0" rgba="0.08 0.08 0.09 1"/>
                  <geom type="capsule" fromto="0.130 {0.056*cy_sgn:.4f} -0.038 0.040 {0.032*cy_sgn:.4f} -0.016" size="0.004" contype="0" conaffinity="0" rgba="0.08 0.08 0.09 1"/>
                  <!-- Slender open-frame triangular visual fingers (group 0) + beveled inner collision pads (group 3) -->
                  <body name="{side}_fL" pos="0 0.040 0">
                    <inertial pos="0.145 0.01 0" mass="0.06" diaginertia="1e-4 1e-4 1e-4"/>
                    <joint name="{side}_gL" type="slide" axis="0 -1 0" damping="15" armature="0.005"/>
                    <geom type="capsule" fromto="0.114 0.004 0.014 0.171 0.002 0.002" size="0.0045" contype="0" conaffinity="0" rgba="0.12 0.12 0.13 1"/>
                    <geom type="capsule" fromto="0.114 0.004 -0.012 0.171 0.002 -0.002" size="0.0045" contype="0" conaffinity="0" rgba="0.12 0.12 0.13 1"/>
                    <geom type="box" pos="0.142 0.003 0.000" size="0.026 0.003 0.008" contype="0" conaffinity="0" rgba="0.12 0.12 0.13 1"/>
                    <geom name="{side}_padL" type="box" group="3" pos="0.155 0.015 -0.004" euler="0 -25 0" size="0.029 0.015 0.023"
                          contype="2" conaffinity="0" priority="2" condim="4" friction="3.8 0.04 0.004"
                          solref="0.004 1" solimp="0.97 0.995 0.0005"/>
                  </body>
                  <body name="{side}_fR" pos="0 -0.040 0">
                    <inertial pos="0.145 -0.01 0" mass="0.06" diaginertia="1e-4 1e-4 1e-4"/>
                    <joint name="{side}_gR" type="slide" axis="0 1 0" damping="15" armature="0.005"/>
                    <geom type="capsule" fromto="0.114 -0.004 0.014 0.171 -0.002 0.002" size="0.0045" contype="0" conaffinity="0" rgba="0.12 0.12 0.13 1"/>
                    <geom type="capsule" fromto="0.114 -0.004 -0.012 0.171 -0.002 -0.002" size="0.0045" contype="0" conaffinity="0" rgba="0.12 0.12 0.13 1"/>
                    <geom type="box" pos="0.142 -0.003 0.000" size="0.026 0.003 0.008" contype="0" conaffinity="0" rgba="0.12 0.12 0.13 1"/>
                    <geom name="{side}_padR" type="box" group="3" pos="0.155 -0.015 -0.004" euler="0 -25 0" size="0.029 0.015 0.023"
                          contype="2" conaffinity="0" priority="2" condim="4" friction="3.8 0.04 0.004"
                          solref="0.004 1" solimp="0.97 0.995 0.0005"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>"""


def build_xml(verts, faces, texcoords, mass, with_textures=False):
    v_str = " ".join(f"{x:.5f}" for x in verts.ravel())
    f_str = " ".join(str(i) for i in faces.ravel())
    tc_str = " ".join(f"{x:.5f}" for x in texcoords.ravel())
    cam_xy = f"{R_CW[0,0]:.6f} {R_CW[0,1]:.6f} {R_CW[0,2]:.6f} {-R_CW[1,0]:.6f} {-R_CW[1,1]:.6f} {-R_CW[1,2]:.6f}"
    cam_pos = f"{P_CAM_W[0]:.6f} {P_CAM_W[1]:.6f} {P_CAM_W[2]:.6f}"
    pp_str = f"{320.0 - CAM_CX:.4f} {240.0 - CAM_CY:.4f}"

    acts_xml = []
    for side in ("left", "right"):
        kps = [5000, 6000, 5000, 2500, 1500, 1200]
        kvs = [120, 150, 120, 55, 30, 22]
        for j in range(6):
            acts_xml.append(f'    <position name="{side}_a{j}" joint="{side}_j{j}" kp="{kps[j]}" kv="{kvs[j]}"/>')
        acts_xml.append(f'    <position name="{side}_agL" joint="{side}_gL" kp="5500" kv="95" ctrlrange="0 0.0490"/>')
        acts_xml.append(f'    <position name="{side}_agR" joint="{side}_gR" kp="5500" kv="95" ctrlrange="0 0.0490"/>')
    acts_str = "\n".join(acts_xml)

    if with_textures:
        asset_xml = """
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.30 0.33 0.37" rgb2="0.14 0.16 0.19" width="128" height="128"/>
    <texture name="towel_tex" type="2d" builtin="flat" rgb1="0.95 0.57 0.23" width="256" height="256"/>
    <material name="towel_mat" texture="towel_tex" specular="0.03" shininess="0.08"/>
    <texture name="table_tex" type="2d" builtin="flat" rgb1="0.62 0.64 0.63" width="512" height="512"/>
    <material name="table_mat" texture="table_tex" specular="0.22" shininess="0.35"/>
    <mesh name="table_quad" inertia="shell" vertex="-0.50 1.25 0.0001  2.10 1.25 0.0001  2.10 -1.25 0.0001  -0.50 -1.25 0.0001"
          texcoord="0 0  1 0  1 1  0 1" face="0 2 1  0 3 2"/>
  </asset>"""
        table_vis_xml = '    <geom name="table_vis" type="mesh" mesh="table_quad" material="table_mat" contype="0" conaffinity="0"/>'
        towel_attr = f'texcoord="{tc_str}" material="towel_mat"'
        table_rgba = "0.62 0.64 0.63 0"
    else:
        asset_xml = ""
        table_vis_xml = ""
        towel_attr = 'rgba="0.96 0.57 0.23 1"'
        table_rgba = "0.62 0.64 0.63 1"

    return f"""
<mujoco model="yam_towel_fold">
  <option timestep="0.00333333" integrator="discrete" solver="Newton" iterations="25" ls_iterations="10"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight ambient="0.38 0.38 0.38" diffuse="0.15 0.15 0.15" specular="0.05 0.05 0.05"/>
    <quality shadowsize="2048"/>
  </visual>{asset_xml}
  <worldbody>
    <light pos="0.42 -0.06 1.15" dir="0 0 -1" diffuse="0.58 0.58 0.57" specular="0.25 0.25 0.25" castshadow="true"/>
    <light pos="0.15 0.35 1.25" dir="0.1 -0.2 -1" diffuse="0.16 0.16 0.17" specular="0.02 0.02 0.02" castshadow="false"/>
    <camera name="recorded_cam" pos="{cam_pos}" xyaxes="{cam_xy}" sensorsize="0.0064 0.0048"
            focalpixel="{CAM_F:.4f} {CAM_F:.4f}" principalpixel="{pp_str}" resolution="640 480"/>
    <camera name="novel_cam" pos="1.10 -0.64 0.58" xyaxes="0.55 0.835 0.0 -0.43 0.28 0.858" fovy="50"/>

    <geom name="table" type="plane" size="1.5 1.5 0.01" contype="1" conaffinity="1" priority="1"
          friction="{MU_TABLE} 0.008 0.0008" solref="0.006 1" rgba="{table_rgba}"/>
{table_vis_xml}
    <geom type="box" pos="-0.025 0.0 0.012" size="0.020 0.56 0.012" contype="0" conaffinity="0" rgba="0.10 0.10 0.11 1"/>

    <flexcomp name="towel" type="direct" point="{v_str}" element="{f_str}"
              radius="{TOWEL_RADIUS}" dim="2" mass="{mass:.4f}" {towel_attr}>
      <contact contype="1" conaffinity="3" condim="4" selfcollide="auto"
               friction="{MU_SELF} 0.01 0.001" solref="0.005 1" solimp="0.95 0.99 0.001"/>
      <elasticity young="{TOWEL_YOUNG}" poisson="0.3" thickness="{TOWEL_THICK}" damping="{TOWEL_DAMP}" elastic2d="both"/>
    </flexcomp>

    {make_arm_xml("left", P_BASE_L, Q_BASE_L)}
    {make_arm_xml("right", P_BASE_R, Q_BASE_R)}
  </worldbody>
  <actuator>
{acts_str}
  </actuator>
</mujoco>
"""


def run_simulation(in_dir, out_dir, do_render=False):
    os.makedirs(out_dir, exist_ok=True)
    mask0 = cv2.imread(os.path.join(in_dir, "mask_towel.png"), cv2.IMREAD_GRAYSCALE)
    robot = np.load(os.path.join(in_dir, "robot.npz"))

    ts = robot["t"]
    JL = robot["joints_left"]
    GL = np.clip(robot["gripper_left"], 0.0, 1.0)
    JR = robot["joints_right"]
    GR = np.clip(robot["gripper_right"], 0.0, 1.0)
    T = len(ts)

    verts, faces, texcoords, eval_coons, mass = fit_towel_mesh(mask0)
    xml = build_xml(verts, faces, texcoords, mass, with_textures=do_render)
    model = mujoco.MjModel.from_xml_string(xml)

    if do_render:
        first_bgr = cv2.imread(os.path.join(in_dir, "first.png"))
        if first_bgr is not None:
            towel_tex, tab_tex = extract_textures(first_bgr, mask0, eval_coons)
            id_towel = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, "towel_tex")
            id_table = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, "table_tex")
            adr0, adr1 = model.tex_adr[id_towel], model.tex_adr[id_table]
            model.tex_data[adr0:adr0 + towel_tex.size] = towel_tex.ravel()
            model.tex_data[adr1:adr1 + tab_tex.size] = tab_tex.ravel()

    data = mujoco.MjData(model)
    q_off = 3 * model.nflexvert
    v_off = 3 * model.nflexvert

    def make_q(i):
        gl = float(GL[i]) * GRIP_MAX_TRAVEL
        gr = float(GR[i]) * GRIP_MAX_TRAVEL
        return np.array([*JL[i], gl, gl, *JR[i], gr, gr])

    q_init = make_q(0)
    data.qpos[q_off:] = q_init
    data.ctrl[:] = q_init
    mujoco.mj_forward(model, data)

    ren_seg = mujoco.Renderer(model, height=480, width=640)
    ren_seg.enable_segmentation_rendering()
    ren_rgb = mujoco.Renderer(model, height=480, width=640) if do_render else None

    cam_writer = None
    nov_writer = None
    if do_render:
        cam_writer = iio.get_writer(
            os.path.join(out_dir, "camera.mp4"), fps=10, codec="libx264",
            pixelformat="yuv420p", macro_block_size=1, quality=8,
        )
        nov_writer = iio.get_writer(
            os.path.join(out_dir, "novel.mp4"), fps=10, codec="libx264",
            pixelformat="yuv420p", macro_block_size=1, quality=8,
        )

    masks = np.zeros((T, 480, 640), dtype=bool)
    dt_mj = model.opt.timestep
    obj_flex = int(mujoco.mjtObj.mjOBJ_FLEX)

    def record_frame(idx):
        ren_seg.update_scene(data, camera="recorded_cam")
        seg = ren_seg.render()
        masks[idx] = seg[:, :, 1] == obj_flex
        if do_render:
            ren_rgb.update_scene(data, camera="recorded_cam")
            cam_writer.append_data(ren_rgb.render())
            ren_rgb.update_scene(data, camera="novel_cam")
            nov_writer.append_data(ren_rgb.render())

    record_frame(0)

    for i in range(1, T):
        dur = max(1e-4, float(ts[i] - ts[i - 1]))
        n_sub = max(1, int(round(dur / dt_mj)))
        q_prev = make_q(i - 1)
        q_curr = make_q(i)

        for s in range(1, n_sub + 1):
            alpha = s / n_sub
            data.ctrl[:] = (1.0 - alpha) * q_prev + alpha * q_curr
            data.qfrc_applied[v_off:] = data.qfrc_bias[v_off:]
            mujoco.mj_step(model, data)

        record_frame(i)

    ren_seg.close()
    if ren_rgb is not None:
        ren_rgb.close()
    if cam_writer is not None:
        cam_writer.close()
    if nov_writer is not None:
        nov_writer.close()

    np.savez_compressed(os.path.join(out_dir, "masks.npz"), towel=masks)


def main():
    parser = argparse.ArgumentParser(description="YAM bimanual towel folding physics simulator")
    parser.add_argument("in_dir", help="Input folder containing first.png, mask_towel.png, robot.npz")
    parser.add_argument("out_dir", help="Output folder for masks.npz (and camera.mp4, novel.mp4 with --render)")
    parser.add_argument("--render", action="store_true", help="Render camera.mp4 and novel.mp4 at 10 fps")
    args = parser.parse_args()
    run_simulation(args.in_dir, args.out_dir, do_render=args.render)


if __name__ == "__main__":
    main()
