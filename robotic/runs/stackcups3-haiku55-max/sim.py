#!/usr/bin/env python
"""Cup simulator.

Three paper cups (rigid bodies, MuJoCo) stand on a table. A gripper body follows the
recorded hand pose through a stiff weld; its two fingers are slide joints driven by
position servos to the recorded opening. The cups move only through contact and
friction with the fingers and the table, and gravity. Silhouettes are the projected
cup outlines of each simulated frame.

Usage: python sim.py IN OUT [--render]
  IN : first.png, mask_cups.png, robot.npz
  OUT: masks.npz (cups), and with --render camera.mp4 and novel.mp4
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import argparse
import numpy as np
import cv2
cv2.setNumThreads(1)
from scipy.spatial.transform import Rotation as Rot, Slerp
import mujoco

# ---- camera (world = robot base frame, z up), fitted on the dev videos ----
# Pinhole model P = K [R|t] (3x4), focal length 2000 px (see NOTES.md). Fitted from the
# tool points at the cup grasps and the cup blobs of the first frames (about 5 px error).
P = np.array([
    [39.283714358, 1683.112802988, -1126.049768974, 833.875656610],
    [2010.964537855, -65.797900137, -96.396389070, -134.243881399],
    [0.062227060, -0.417753544, -0.906426924, 2.023192437]])
K_CAM = np.array([[2000.0, 0, 320.0], [0, 2000.0, 240.0], [0, 0, 1.0]])
W, H_IMG = 640, 480

# ---- scene constants ----
Z0 = 0.172          # height of the cup centre when standing on the table (base frame)
H_CUP = 0.095       # cup height
R_RIM = 0.032       # cup radius at the rim (open end, on the table); cups are cylinders of mean radius
R_TOP = 0.032       # cup radius at the closed end (up)
CUP_MASS = 0.015
Z_TABLE = Z0 - H_CUP / 2
T_APP = 0.02        # tool point along the hand approach axis (fitted)
THK = 0.006         # finger half thickness
FING_LEN = 0.03     # finger half length along approach
FING_W = 0.02       # finger half width
FING_Y = 0.07       # finger anchor offset along the opening axis
FING_FRIC = 1.0
KP = 150.0          # finger servo gain
FMAX = 2.0          # finger servo force limit (N)
CUP_FRIC = 0.8
CONDIM = 3
ROLL = 0.001
SQUEEZE = 0.003     # finger inner faces close this much past the recorded opening
NRING = 24
DT = 0.001
SUB = 100           # substeps per frame (frames are 0.1 s)
OCCLUDE = False     # hide cup pixels behind the robot: tested, lowered the dev score
ARM_RADIUS = 0.04   # m, half width of the approximate arm


def project(Xw, Pm=None):
    Pm = P if Pm is None else Pm
    q = np.c_[Xw, np.ones(len(Xw))] @ Pm.T
    return q[:, :2] / q[:, 2:3]


def cup_blobs(mask):
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.1)
    _, _, cen = cv2.kmeans(pts, 3, None, crit, 10, cv2.KMEANS_PP_CENTERS)
    return cen.reshape(3, 2)


def back_project(uv):
    """Image points -> table positions (x, y) of the cup centres (plane z = Z0)."""
    Hp = np.c_[P[:, 0], P[:, 1], Z0 * P[:, 2] + P[:, 3]]
    Hi = np.linalg.inv(Hp)
    out = []
    for u, v in uv:
        w = Hi @ np.array([u, v, 1.0])
        out.append(w[:2] / w[2])
    return np.array(out)


def separate(xy, dmin=2 * R_RIM + 0.003):
    """Push apart cups that the first frame shows touching (no overlap at start)."""
    xy = np.array(xy, float)
    for _ in range(50):
        moved = False
        for i in range(len(xy)):
            for j in range(i + 1, len(xy)):
                d = xy[j] - xy[i]
                n = np.linalg.norm(d)
                if n < dmin:
                    e = d / n if n > 1e-9 else np.array([1.0, 0.0])
                    xy[i] -= e * (dmin - n) / 2
                    xy[j] += e * (dmin - n) / 2
                    moved = True
        if not moved:
            break
    return xy


def cup_vertices():
    ang = np.linspace(0, 2 * np.pi, NRING, endpoint=False)
    rim = np.c_[R_RIM * np.cos(ang), R_RIM * np.sin(ang), np.full(NRING, -H_CUP / 2)]
    top = np.c_[R_TOP * np.cos(ang), R_TOP * np.sin(ang), np.full(NRING, H_CUP / 2)]
    return np.r_[rim, top]


VERT = cup_vertices()


def robot_tracks(r, n_sub):
    """Hand pose (position, wxyz quaternion) and opening, on the simulation time grid."""
    t = np.asarray(r['t'], float)
    hand = np.asarray(r['hand'], float)
    rot = Rot.from_euler('xyz', np.asarray(r['hand_rot'], float))
    grip = np.asarray(r['gripper'], float)
    tau = np.clip(np.arange(n_sub) * DT, t[0], t[-1])
    pos = np.stack([np.interp(tau, t, hand[:, k]) for k in range(3)], 1)
    g = np.interp(tau, t, grip)
    sl = Slerp(t, rot)
    q = sl(tau).as_quat()  # x y z w
    quat_wxyz = np.c_[q[:, 3], q[:, 0], q[:, 1], q[:, 2]]
    return pos, quat_wxyz, g


def build_model(cups_xy):
    verts = ' '.join(f'{x:.6f} {y:.6f} {z:.6f}' for x, y, z in VERT)
    cups = ''
    for i, (x, y) in enumerate(cups_xy):
        cups += (f'<body name="cup{i}" pos="{x:.6f} {y:.6f} {Z0:.6f}">'
                 f'<freejoint name="cupj{i}"/>'
                 f'<geom type="mesh" mesh="cup" mass="{CUP_MASS}" condim="{CONDIM}" friction="{CUP_FRIC} 0.01 {ROLL}"/>'
                 f'</body>')
    xml = f'''<mujoco>
  <option timestep="{DT}" gravity="0 0 -9.81" iterations="60"/>
  <asset><mesh name="cup" vertex="{verts}"/></asset>
  <worldbody>
    <geom name="table" type="plane" pos="0 0 {Z_TABLE:.6f}" size="3 3 0.1" friction="0.5 0.01 0.001"/>
    <body name="target" mocap="true" pos="0 0 0"/>
    <body name="hand" pos="0 0 0">
      <freejoint name="handj"/>
      <geom type="box" size="0.02 0.03 0.02" mass="0.05" contype="0" conaffinity="0"/>
      <body name="fl" pos="0 {FING_Y} {T_APP}">
        <joint name="jl" type="slide" axis="0 1 0" range="-0.1 0.1" damping="0.5" armature="0.001"/>
        <geom type="box" size="{FING_W} {THK} {FING_LEN}" mass="0.01" condim="{CONDIM}" friction="{FING_FRIC} 0.01 {ROLL}"/>
      </body>
      <body name="fr" pos="0 -{FING_Y} {T_APP}">
        <joint name="jr" type="slide" axis="0 1 0" range="-0.1 0.1" damping="0.5" armature="0.001"/>
        <geom type="box" size="{FING_W} {THK} {FING_LEN}" mass="0.01" condim="{CONDIM}" friction="{FING_FRIC} 0.01 {ROLL}"/>
      </body>
    </body>
    {cups}
  </worldbody>
  <equality><weld name="grip" body1="target" body2="hand" solref="0.01 1" solimp="0.9 0.95 0.001"/></equality>
  <actuator>
    <position name="al" joint="jl" kp="{KP}" forcerange="-{FMAX} {FMAX}" ctrlrange="-0.1 0.1"/>
    <position name="ar" joint="jr" kp="{KP}" forcerange="-{FMAX} {FMAX}" ctrlrange="-0.1 0.1"/>
  </actuator>
</mujoco>'''
    return mujoco.MjModel.from_xml_string(xml)


def robot_occluder(r, i, shape=(H_IMG, W)):
    """Approximate image region hidden by the robot at frame i (arm, wrist, palm, fingers).

    The arm is a thick line from the base column to above the wrist; the palm and the
    two fingers are their projected convex hulls. Cup pixels under it are not visible.
    """
    occ = np.zeros(shape, np.uint8)
    hand = np.asarray(r['hand'][i], float)
    R = Rot.from_euler('xyz', np.asarray(r['hand_rot'][i], float)).as_matrix()
    gop = float(r['gripper'][i]) - 2 * SQUEEZE
    # forearm / upper arm: base column to the wrist, thick line
    wrist = hand + np.array([0.0, 0.0, 0.06])
    pts3 = np.array([[0.0, 0.0, 0.12], wrist])
    uv = project(pts3).astype(np.int32)
    depth = float(np.mean([(P[2] @ np.r_[p, 1.0]) for p in pts3]))
    thick = max(2, int(round(ARM_RADIUS * K_CAM[0, 0] / max(depth, 1e-3))))
    cv2.line(occ, tuple(uv[0]), tuple(uv[1]), 1, 2 * thick)
    palm = np.array([[sx * 0.02, sy * 0.03, sz * 0.02] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    hp = project(hand + palm @ R.T).astype(np.float32)
    cv2.fillConvexPoly(occ, cv2.convexHull(hp).astype(np.int32), 1)
    for sgn in (1, -1):
        c = hand + R @ np.array([0, sgn * (gop / 2 + THK), T_APP])
        box = np.array([[sx * FING_W, sy * THK, sz * FING_LEN] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        fp = project(c + box @ R.T).astype(np.float32)
        cv2.fillConvexPoly(occ, cv2.convexHull(fp).astype(np.int32), 1)
    return occ.astype(bool)


def simulate(cups_xy, r):
    """Run the physics for the whole robot motion.

    Returns masks (n, H, W) bool, poses (n, cups, 7: xyz + xyzw), the cup geom ids and the
    mesh vertices of a cup. Frame i is recorded at time t_i, before the physics advances.
    """
    n = len(r['t'])
    n_sub = n * SUB
    pos, quat, g = robot_tracks(r, n_sub)
    model = build_model(cups_xy)
    data = mujoco.MjData(model)
    mid = model.body('target').mocapid[0]
    hadr = model.jnt_qposadr[model.joint('handj').id]
    nc = len(cups_xy)
    cup_gid = [int(model.body_geomadr[model.body(f'cup{i}').id]) for i in range(nc)]
    mesh_of = [int(model.geom_dataid[g_]) for g_ in cup_gid]
    poses = np.zeros((n, nc, 7))
    masks = np.zeros((n, H_IMG, W), bool)
    data.qpos[hadr:hadr + 3] = pos[0]
    data.qpos[hadr + 3:hadr + 7] = quat[0]
    data.mocap_pos[mid] = pos[0]
    data.mocap_quat[mid] = quat[0]
    mujoco.mj_forward(model, data)
    for i in range(n):
        for c in range(nc):
            gid = cup_gid[c]
            poses[i, c, :3] = data.geom_xpos[gid]
            poses[i, c, 3:] = Rot.from_matrix(data.geom_xmat[gid].reshape(3, 3)).as_quat()
            mv = model.mesh_vert[model.mesh_vertadr[mesh_of[c]]:model.mesh_vertadr[mesh_of[c]] + model.mesh_vertnum[mesh_of[c]]]
            Xw = mv @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid]
            hull = cv2.convexHull(project(Xw).astype(np.float32))
            cv2.fillConvexPoly(masks[i].view(np.uint8), np.round(hull).astype(np.int32), 1)
        if OCCLUDE:
            masks[i] &= ~robot_occluder(r, i)
        for k in range(SUB):
            s = i * SUB + k
            if s >= n_sub:
                break
            data.mocap_pos[mid] = pos[s]
            data.mocap_quat[mid] = quat[s]
            gg = g[s] - 2 * SQUEEZE
            data.ctrl[0] = (gg / 2 + THK) - FING_Y
            data.ctrl[1] = FING_Y - (gg / 2 + THK)
            mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all():
            # the physics diverged: hold the last valid silhouette for the rest of the run
            for j in range(i + 1, n):
                masks[j] = masks[i]
                poses[j] = poses[i]
            break
    mv0 = model.mesh_vert[model.mesh_vertadr[mesh_of[0]]:model.mesh_vertadr[mesh_of[0]] + model.mesh_vertnum[mesh_of[0]]].copy() if nc else VERT
    return masks, poses, cup_gid, mv0


# ------------------------------------------------------------------ rendering
def look_at_camera(center, azim_deg, dist, height, f):
    """Camera looking at 'center' from azimuth azim_deg, distance dist, height above it."""
    a = np.deg2rad(azim_deg)
    C = center + np.array([dist * np.cos(a), dist * np.sin(a), height])
    fwd = center - C
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    Rm = np.stack([right, down, fwd])
    K = np.array([[f, 0, 320.0], [0, f, 240.0], [0, 0, 1.0]])
    return K @ np.c_[Rm, -Rm @ C]


def draw_robot(img, Pm, r, i):
    """Simple gripper and arm drawing, projected with Pm (approximate)."""
    hand = np.asarray(r['hand'][i], float)
    R = Rot.from_euler('xyz', np.asarray(r['hand_rot'][i], float)).as_matrix()
    gop = float(r['gripper'][i]) - 2 * SQUEEZE
    # arm: from the base column up to the wrist (approximate link)
    base = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.12], hand + np.array([0, 0, 0.05])])
    pts = project(base, Pm).astype(np.int32)
    for a_, b_ in zip(pts[:-1], pts[1:]):
        cv2.line(img, tuple(a_), tuple(b_), (35, 35, 35), 22, cv2.LINE_AA)
    # palm
    palm = np.array([[sx * 0.02, sy * 0.03, sz * 0.02] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    hp = project(hand + palm @ R.T, Pm).astype(np.float32)
    cv2.fillConvexPoly(img, cv2.convexHull(hp).astype(np.int32), (45, 45, 45), cv2.LINE_AA)
    # fingers
    for sgn in (1, -1):
        c = hand + R @ np.array([0, sgn * (gop / 2 + THK), T_APP])
        box = np.array([[sx * FING_W, sy * THK, sz * FING_LEN] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        fp = project(c + box @ R.T, Pm).astype(np.float32)
        cv2.fillConvexPoly(img, cv2.convexHull(fp).astype(np.int32), (25, 25, 25), cv2.LINE_AA)


def draw_cups(img, mask):
    img[mask] = (236, 236, 232)
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, cnts, -1, (150, 150, 150), 1, cv2.LINE_AA)


def render_videos(out, first, cm, r, masks, poses, cup_gid, mv0):
    import imageio.v2 as iio
    inpaint_mask = cv2.dilate(cm.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    bg = cv2.inpaint(first, inpaint_mask.astype(np.uint8), 5, cv2.INPAINT_TELEA)
    bg_rgb = cv2.cvtColor(bg, cv2.COLOR_BGR2RGB)
    centre = np.array([0.33, 0.02, 0.10])
    Pn = look_at_camera(centre, azim_deg=-60.0, dist=0.62, height=0.45, f=430.0)
    w1 = iio.get_writer(os.path.join(out, 'camera.mp4'), fps=10, codec='libx264', pixelformat='yuv420p', macro_block_size=1)
    w2 = iio.get_writer(os.path.join(out, 'novel.mp4'), fps=10, codec='libx264', pixelformat='yuv420p', macro_block_size=1)
    n = len(r['t'])
    for i in range(n):
        img = bg_rgb.copy()
        draw_cups(img, masks[i])
        imgbgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        draw_robot(imgbgr, P, r, i)
        w1.append_data(cv2.cvtColor(imgbgr, cv2.COLOR_BGR2RGB))
        # novel view: cups drawn from the simulated poses with the other camera
        canvas = np.full((H_IMG, W, 3), (150, 150, 150), np.uint8)
        cv2.rectangle(canvas, (0, 300), (W, H_IMG), (140, 140, 140), -1)
        for c, gid in enumerate(cup_gid):
            q = poses[i, c, 3:]
            Rm = Rot.from_quat(q).as_matrix()
            Xw = mv0 @ Rm.T + poses[i, c, :3]
            hull = cv2.convexHull(project(Xw, Pn).astype(np.float32))
            cv2.fillConvexPoly(canvas, np.round(hull).astype(np.int32), (236, 236, 232), cv2.LINE_AA)
        draw_robot(canvas, Pn, r, i)
        w2.append_data(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    w1.close()
    w2.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp')
    ap.add_argument('out')
    ap.add_argument('--render', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    first = cv2.imread(os.path.join(a.inp, 'first.png'))
    cm = cv2.imread(os.path.join(a.inp, 'mask_cups.png'), 0) > 127
    r = dict(np.load(os.path.join(a.inp, 'robot.npz')))
    xy = separate(back_project(cup_blobs(cm)))
    try:
        masks, poses, cup_gid, mv0 = simulate(xy, r)
    except Exception:
        # fall back to the first-frame silhouette if the physics fails
        masks = np.repeat(cm[None], len(r['t']), 0)
        poses = np.zeros((len(r['t']), len(xy), 7))
        cup_gid = list(range(len(xy)))
        mv0 = VERT
    np.savez_compressed(os.path.join(a.out, 'masks.npz'), cups=masks)
    if a.render:
        render_videos(a.out, first, cm, r, masks, poses, cup_gid, mv0)


if __name__ == '__main__':
    main()
