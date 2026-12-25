#!/usr/bin/env python
"""Block-grasp simulator.  Usage: python sim.py IN OUT [--render]

IN holds first.png, mask_block.png, robot.npz.  OUT gets masks.npz (and, with
--render, camera.mp4 and novel.mp4).  The object moves only through MuJoCo
contact, friction and gravity: the recorded robot motion drives the hand
(position servos on three slide joints) and the finger opening; nothing else
touches the block.  See NOTES.md for the fitted constants.
"""
import argparse
import os

import cv2
import imageio.v2 as iio
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

# ---------------------------------------------------------------- constants
# Camera (world -> camera, pinhole, metres).  World = robot frame in metres
# (robot.npz xyz * 0.1).  Fitted to the held-block centroids of the dev set.
CAM_ROTVEC = np.array([2.0320812964014348, 0.03302281221491969, -0.02221561422434873])
CAM_T = np.array([-0.4350544805908115, 0.020503320454862625, 1.1515480181734377])
CAM_F = 420.6733479749239
CAM_C = 112.0
IMG = 224

# Scene: table height and block (upright cylinder) size, fitted to frame 0.
ZT = 0.011357585202663787
BLOCK_R = 0.019357253158898274
BLOCK_HB = 0.028162403954562987
BLOCK_MASS = 0.03
MU_BLOCK = 1.0
MU_TABLE = 0.6
DT = 0.001

# Gripper.  Hand reference = robot xyz * 0.1 + GRASP_OFFSET (fingertip centre).
GRASP_OFFSET = np.array([0.015, -0.018, 0.025])
HAND_K = 5000.0      # servo gain of the three hand slide joints
HAND_D = 30.0        # joint damping of the hand slide joints
HAND_MASS = 0.05
FINGER_HT = 0.0015   # pad half thickness (along the closing axis)
FINGER_HW = 0.022    # pad half width (across the closing axis)
FINGER_HL = 0.012    # pad half length (vertical)
FINGER_KP = 2000.0
OPEN_A0 = 0.0077     # pad centre offset from hand = A0 + A1 * opening
OPEN_A1 = 0.004
SQUEEZE = 0.004      # extra closing command so the pads press on the block
PALM_CENTER = np.array([0.0, 0.0, 0.08])   # relative to fingertip centre
PALM_HALF = np.array([0.045, 0.03, 0.03])
ARM_HALF = np.array([0.03, 0.03, 0.30])


# ---------------------------------------------------------------- geometry
def cam_matrix():
    return R.from_rotvec(CAM_ROTVEC).as_matrix(), CAM_T.copy()


def project(Rm, T, X, f=CAM_F, c=CAM_C):
    Xc = X @ Rm.T + T
    z = Xc[:, 2]
    uv = np.stack([f * Xc[:, 0] / z + c, f * Xc[:, 1] / z + c], 1)
    return uv, z


def fill_hull(mask, uv):
    if len(uv) < 3:
        return
    h = cv2.convexHull(np.round(uv * 16).astype(np.int32))
    cv2.fillConvexPoly(mask, h, 1, lineType=cv2.LINE_8, shift=4)


def prism_points(center, Rb, r=BLOCK_R, hb=BLOCK_HB, n=8):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([r * np.cos(a), r * np.sin(a)], 1)
    loc = np.vstack([np.c_[ring, np.full(n, hb)], np.c_[ring, np.full(n, -hb)]])
    return loc @ Rb.T + center


def box_points(center, Rb, half):
    s = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    return (s * half) @ Rb.T + center


def silhouette(Rm, T, pts):
    m = np.zeros((IMG, IMG), np.uint8)
    uv, _ = project(Rm, T, pts)
    fill_hull(m, uv)
    return m.astype(bool)


def ray_to_plane(Rm, T, u, v, z):
    C = -Rm.T @ T
    d = Rm.T @ np.array([(u - CAM_C) / CAM_F, (v - CAM_C) / CAM_F, 1.0])
    s = (z - C[2]) / d[2]
    return C + s * d


def fit_start(mask0, x0, y0, Rm, T):
    """Refine the block's table position so its silhouette matches frame 0."""
    zc = ZT + BLOCK_HB
    best = (-1.0, x0, y0)
    I = np.eye(3)
    for dx in np.arange(-0.008, 0.0081, 0.001):
        for dy in np.arange(-0.008, 0.0081, 0.001):
            c = np.array([x0 + dx, y0 + dy, zc])
            m = silhouette(Rm, T, prism_points(c, I))
            u = (m | mask0).sum()
            iou = (m & mask0).sum() / max(u, 1)
            if iou > best[0]:
                best = (iou, x0 + dx, y0 + dy)
    return best[1], best[2]


# ---------------------------------------------------------------- physics
def build_xml(start_xy):
    return f'''
<mujoco model="grasp">
  <option timestep="{DT}" gravity="0 0 -9.81" integrator="Euler" cone="pyramidal" impratio="1"/>
  <default>
    <geom solref="0.002 1" solimp="0.9 0.95 0.001" condim="3" friction="{MU_BLOCK} 0.01 0.001"/>
  </default>
  <worldbody>
    <geom name="table" type="plane" pos="0 0 {ZT}" size="2 2 0.1" friction="{MU_TABLE} 0.01 0.001" rgba="0.1 0.1 0.1 1"/>
    <body name="hx" pos="0 0 0">
      <inertial pos="0 0 0" mass="{HAND_MASS}" diaginertia="1e-5 1e-5 1e-5"/>
      <joint name="hx" type="slide" axis="1 0 0" damping="{HAND_D}"/>
      <body name="hy" pos="0 0 0">
        <inertial pos="0 0 0" mass="{HAND_MASS}" diaginertia="1e-5 1e-5 1e-5"/>
        <joint name="hy" type="slide" axis="0 1 0" damping="{HAND_D}"/>
        <body name="hand" pos="0 0 0">
          <inertial pos="0 0 0" mass="{HAND_MASS}" diaginertia="1e-5 1e-5 1e-5"/>
          <joint name="hz" type="slide" axis="0 0 1" damping="{HAND_D}"/>
          <geom name="palm" type="box" size="{PALM_HALF[0]} {PALM_HALF[1]} {PALM_HALF[2]}" pos="{PALM_CENTER[0]} {PALM_CENTER[1]} {PALM_CENTER[2]}" contype="0" conaffinity="0" rgba="0.95 0.95 0.95 1"/>
          <body name="fL" pos="0 0 0">
            <inertial pos="0 0 0" mass="0.01" diaginertia="1e-6 1e-6 1e-6"/>
            <joint name="jL" type="slide" axis="1 0 0" range="-0.3 0.3" damping="2"/>
            <geom name="gL" type="box" size="{FINGER_HT} {FINGER_HW} {FINGER_HL}" rgba="0.7 0.7 0.7 1"/>
          </body>
          <body name="fR" pos="0 0 0">
            <inertial pos="0 0 0" mass="0.01" diaginertia="1e-6 1e-6 1e-6"/>
            <joint name="jR" type="slide" axis="1 0 0" range="-0.3 0.3" damping="2"/>
            <geom name="gR" type="box" size="{FINGER_HT} {FINGER_HW} {FINGER_HL}" rgba="0.7 0.7 0.7 1"/>
          </body>
        </body>
      </body>
    </body>
    <body name="block" pos="{start_xy[0]} {start_xy[1]} {ZT + BLOCK_HB}">
      <freejoint name="bj"/>
      <geom name="blk" type="cylinder" size="{BLOCK_R} {BLOCK_HB}" mass="{BLOCK_MASS}" rgba="0.85 0.15 0.12 1"/>
    </body>
  </worldbody>
  <actuator>
    <position name="ax" joint="hx" kp="{HAND_K}" ctrlrange="-1 1"/>
    <position name="ay" joint="hy" kp="{HAND_K}" ctrlrange="-1 1"/>
    <position name="az" joint="hz" kp="{HAND_K}" ctrlrange="-1 1"/>
    <position name="aL" joint="jL" kp="{FINGER_KP}" ctrlrange="-0.3 0.3"/>
    <position name="aR" joint="jR" kp="{FINGER_KP}" ctrlrange="-0.3 0.3"/>
  </actuator>
</mujoco>'''


def run_physics(state, t, start_xy):
    """Simulate the grasp.  Returns per-frame block pose and gripper geometry."""
    N = len(state)
    tS = np.asarray(t, float)
    if N and tS[0] > 0:
        tS = tS - tS[0]
    grasp = np.asarray(GRASP_OFFSET, float)
    m = mujoco.MjModel.from_xml_string(build_xml(start_xy))
    d = mujoco.MjData(m)
    jx = m.joint('hx').qposadr[0]
    jy = m.joint('hy').qposadr[0]
    jz = m.joint('hz').qposadr[0]
    jL = m.joint('jL').qposadr[0]
    jR = m.joint('jR').qposadr[0]
    bid = m.body('block').id
    gids = [m.geom('gL').id, m.geom('gR').id, m.geom('palm').id]

    def hand_at(tt):
        return np.array([np.interp(tt, tS, state[:, j]) for j in range(3)]) * 0.1 + grasp

    def pads_at(tt):
        o = OPEN_A0 + OPEN_A1 * np.interp(tt, tS, state[:, 6]) - SQUEEZE
        return np.array([-o, o])

    h0 = hand_at(tS[0])
    p0 = pads_at(tS[0])
    d.qpos[jx], d.qpos[jy], d.qpos[jz] = h0
    d.qpos[jL], d.qpos[jR] = p0
    d.ctrl[0:3] = h0
    d.ctrl[3:5] = p0
    mujoco.mj_forward(m, d)

    blk_pos = np.zeros((N, 3))
    blk_quat = np.zeros((N, 4))
    geo_pos = np.zeros((N, len(gids), 3))
    geo_mat = np.zeros((N, len(gids), 3, 3))
    tt = 0.0
    for i in range(N):
        while tt < tS[i] - 1e-9:
            d.ctrl[0:3] = hand_at(tt)
            d.ctrl[3:5] = pads_at(tt)
            mujoco.mj_step(m, d)
            tt += DT
        blk_pos[i] = d.xpos[bid]
        blk_quat[i] = d.xquat[bid]
        geo_pos[i] = d.geom_xpos[gids]
        geo_mat[i] = d.geom_xmat[gids].reshape(-1, 3, 3)
    if not (np.isfinite(blk_pos).all() and np.isfinite(blk_quat).all()):
        # numerical blow-up guard only: hold the last finite pose
        for arr in (blk_pos, blk_quat, geo_pos, geo_mat):
            for i in range(1, N):
                if not np.isfinite(arr[i]).all():
                    arr[i] = arr[i - 1]
    return dict(block_pos=blk_pos, block_quat=blk_quat, geo_pos=geo_pos,
                geo_mat=geo_mat, geo_half=[np.array([FINGER_HT, FINGER_HW, FINGER_HL])] * 2
                + [PALM_HALF])


def quat_to_mat(q):
    return R.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def frame_masks(sim, Rm, T):
    """Visible part of the block per frame: silhouette minus nearer gripper parts."""
    N = len(sim['block_pos'])
    out = np.zeros((N, IMG, IMG), bool)
    for i in range(N):
        Rb = quat_to_mat(sim['block_quat'][i])
        bp = sim['block_pos'][i]
        blk = silhouette(Rm, T, prism_points(bp, Rb))
        if not blk.any():
            out[i] = blk
            continue
        _, zb = project(Rm, T, bp[None])
        vis = blk.copy()
        for k in range(len(sim['geo_pos'][i])):
            gp = sim['geo_pos'][i, k]
            _, zg = project(Rm, T, gp[None])
            if zg[0] < zb[0] - 0.005:       # gripper part clearly in front
                occ = silhouette(Rm, T, box_points(gp, sim['geo_mat'][i, k], sim['geo_half'][k]))
                vis &= ~occ
        out[i] = vis
    return out


# ---------------------------------------------------------------- rendering
def make_background(first_rgb, block_mask0):
    """First frame with the block and the bright robot parts painted over."""
    rgb = first_rgb
    mx = rgb.max(2).astype(int)
    mn = rgb.min(2).astype(int)
    bright = (mn > 120) & ((mx - mn) < 60)
    redish = (rgb[..., 0].astype(int) - np.maximum(rgb[..., 1], rgb[..., 2]).astype(int)) > 22
    rm = (bright | redish | cv2.dilate(block_mask0.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    out = cv2.inpaint(bgr, (rm * 255).astype(np.uint8), 5, cv2.INPAINT_TELEA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def look_at(eye, target, up=np.array([0.0, 0.0, 1.0])):
    f = target - eye
    f = f / np.linalg.norm(f)
    x = np.cross(f, up)
    x = x / np.linalg.norm(x)
    y = np.cross(f, x)
    Rm = np.vstack([x, y, f])
    return Rm, -Rm @ eye


def draw_scene(img, sim, i, Rm, T, shade=True):
    """Painter's algorithm: block, pads and palm/arm, far to near."""
    items = []
    Rb = quat_to_mat(sim['block_quat'][i])
    bp = sim['block_pos'][i]
    pts = prism_points(bp, Rb)
    uv, z = project(Rm, T, pts)
    items.append((z.mean(), 'block', uv, (190, 32, 30)))
    top = prism_points(bp, Rb)[:8]
    top_uv, _ = project(Rm, T, top)
    items.append((z.mean() - 1e-4, 'top', top_uv, (236, 104, 92)))
    for k in range(2):
        gp = sim['geo_pos'][i, k]
        pu = box_points(gp, sim['geo_mat'][i, k], sim['geo_half'][k])
        uv, z = project(Rm, T, pu)
        items.append((z.mean(), 'pad', uv, (168, 168, 172)))
    pc = sim['geo_pos'][i, 2]
    pm = sim['geo_mat'][i, 2]
    pu = box_points(pc, pm, PALM_HALF)
    uv, z = project(Rm, T, pu)
    items.append((z.mean(), 'palm', uv, (238, 238, 240)))
    arm_c = pc + np.array([0.0, 0.0, PALM_HALF[2] + ARM_HALF[2]])
    au = box_points(arm_c, np.eye(3), ARM_HALF)
    uv, z = project(Rm, T, au)
    items.append((z.mean() + 0.02, 'arm', uv, (232, 232, 236)))
    items.sort(key=lambda it: -it[0])
    for depth, kind, uv, col in items:
        if len(uv) < 3:
            continue
        h = cv2.convexHull(np.round(uv * 16).astype(np.int32))
        cv2.fillConvexPoly(img, h, col, lineType=cv2.LINE_AA, shift=4)
    return img


def write_video(path, frames, fps=5):
    w = iio.get_writer(path, fps=fps, codec='libx264', quality=8, macro_block_size=1,
                       pixelformat='yuv420p')
    for f in frames:
        w.append_data(np.ascontiguousarray(f))
    w.close()


def render_videos(sim, bg, out_dir, fps):
    Rm, T = cam_matrix()
    cam_frames = []
    for i in range(len(sim['block_pos'])):
        img = bg.copy()
        cam_frames.append(draw_scene(img, sim, i, Rm, T))
    write_video(os.path.join(out_dir, 'camera.mp4'), cam_frames, fps)

    # novel viewpoint: orbit about the block's start, 70 deg round, higher
    target = sim['block_pos'][0] + np.array([0.0, 0.0, 0.03])
    eye0 = -Rm.T @ T
    v = eye0 - target
    ang = np.deg2rad(70.0)
    c, s = np.cos(ang), np.sin(ang)
    vh = np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], 0.0])
    vh = vh / np.linalg.norm(vh)
    el = np.deg2rad(28.0)
    dist = 0.75
    eye = target + dist * (np.cos(el) * vh + np.array([0, 0, np.sin(el)]))
    Rn, Tn = look_at(eye, target)
    base = np.zeros((IMG, IMG, 3), np.uint8)
    yy = np.linspace(0, 1, IMG)[:, None]
    base[:] = (np.array([58, 60, 64]) * (1 - yy[..., None]) + np.array([30, 30, 33]) * yy[..., None]).astype(np.uint8)
    nov_frames = []
    for i in range(len(sim['block_pos'])):
        img = base.copy()
        nov_frames.append(draw_scene(img, sim, i, Rn, Tn))
    write_video(os.path.join(out_dir, 'novel.mp4'), nov_frames, fps)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('inp')
    ap.add_argument('out')
    ap.add_argument('--render', action='store_true')
    args = ap.parse_args()

    first_bgr = cv2.imread(os.path.join(args.inp, 'first.png'), cv2.IMREAD_COLOR)
    first_rgb = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2RGB)
    mask0 = cv2.imread(os.path.join(args.inp, 'mask_block.png'), cv2.IMREAD_GRAYSCALE) > 127
    rob = np.load(os.path.join(args.inp, 'robot.npz'))
    state = np.asarray(rob['state'], float)
    t = np.asarray(rob['t'], float)
    Rm, T = cam_matrix()

    ys, xs = np.nonzero(mask0)
    if len(xs):
        P = ray_to_plane(Rm, T, xs.mean(), ys.mean(), ZT + BLOCK_HB)
        x0, y0 = fit_start(mask0, P[0], P[1], Rm, T)
    else:
        x0, y0 = 0.40, -0.20

    os.makedirs(args.out, exist_ok=True)
    if len(t) == 0:
        np.savez_compressed(os.path.join(args.out, 'masks.npz'), block=np.zeros((0, IMG, IMG), bool))
        return
    sim = run_physics(state, t, (x0, y0))
    masks = frame_masks(sim, Rm, T)
    np.savez_compressed(os.path.join(args.out, 'masks.npz'), block=masks.astype(bool))

    if args.render:
        bg = make_background(first_rgb, mask0)
        fps = 5
        render_videos(sim, bg, args.out, fps)


if __name__ == '__main__':
    main()
