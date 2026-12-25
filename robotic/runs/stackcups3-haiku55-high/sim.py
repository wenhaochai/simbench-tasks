#!/usr/bin/env python
"""Cup-stacking scene simulator.

usage: python sim.py IN OUT [--render]

IN  : first.png, mask_cups.png, robot.npz (t, joints, gripper, hand, hand_rot)
OUT : masks.npz (cups: bool (len(t), 480, 640)); with --render also camera.mp4, novel.mp4

Physics: three upside-down paper cups (surfaces of revolution, rim on the table)
are rigid MuJoCo bodies on a table plane. The robot is a dynamic gripper body
(two finger pads on slide joints) welded to a mocap target that follows the
recorded hand pose; the gripper opening sets the finger position targets. Cups
move only through contact, friction, gravity. The start state (cup x,y) is fitted
to the silhouettes of the first frame. A capsule model of the arm is used only to
remove the occluded part of the cups from the predicted silhouette.
"""
import sys, os
import numpy as np
import cv2
import mujoco
from scipy.spatial.transform import Rotation as Rot, Slerp
from scipy.optimize import minimize

H_IMG, W_IMG = 480, 640
FPS = 10.0

CAM_P = [574.613458, 1.926618, 2.004088, -0.378629, 0.007155, -0.265092, 0.738949]
Z_T = 0.070697
TOOL_O = [-2e-05, -0.000253, 0.0857]
GEO = dict(r_rim=0.03746, r_top=0.026251, h=0.08666)
PHYS = dict(mu_cup=0.488027, mu_table=0.40633, mu_pad=0.618143,
            squeeze=0.002975, kp=394.0038, hand_mass=0.29979,
            density=34.6934)
OCC = dict(base_z=0.120836, r_arm=0.045218, wrist_back=0.080054, r_hand=0.035128)


NR = 24  # ring resolution of the cup surface of revolution

# ---------------------------------------------------------------- camera
CAM = {}


def set_camera(P_vec):
    f = float(P_vec[0])
    R = Rot.from_rotvec(np.asarray(P_vec[1:4], float)).as_matrix()
    t = np.asarray(P_vec[4:7], float)
    CAM.update(f=f, R=R, t=t)


def proj(X):
    X = np.atleast_2d(np.asarray(X, float))
    C = X @ CAM['R'].T + CAM['t']
    return np.c_[CAM['f'] * C[:, 0] / C[:, 2] + 320.0, CAM['f'] * C[:, 1] / C[:, 2] + 240.0]


def hull_mask(pts2d, shape=(H_IMG, W_IMG)):
    m = np.zeros(shape, np.uint8)
    if len(pts2d) < 3:
        return m.astype(bool)
    hull = cv2.convexHull(np.asarray(pts2d, np.float32)).astype(np.int32)
    cv2.fillConvexPoly(m, hull.reshape(-1, 2), 1)
    return m.astype(bool)


# ---------------------------------------------------------------- cups
def cup_vertices(r_rim, r_top, h):
    th = np.linspace(0, 2 * np.pi, NR, endpoint=False)
    ring0 = np.c_[r_rim * np.cos(th), r_rim * np.sin(th), np.zeros(NR)]
    ring1 = np.c_[r_top * np.cos(th), r_top * np.sin(th), np.full(NR, h)]
    return np.vstack([ring0, ring1, [[0, 0, 0], [0, 0, h]]])


def quat_wxyz_from_rot(Rs):
    q = Rot.from_matrix(Rs).as_quat()
    return np.c_[q[:, 3], q[:, 0], q[:, 1], q[:, 2]]


def build_xml(P, cups0):
    V = cup_vertices(P['r_rim'], P['r_top'], P['h'])
    vs = ' '.join(f'{v:.6f}' for v in V.ravel())
    o = P['o']
    s = P['pad_half']
    cups = ''
    for k, (x, y, yaw) in enumerate(cups0):
        q = Rot.from_euler('z', yaw).as_quat()
        cups += f'''
    <body name="cup{k}" pos="{x:.6f} {y:.6f} {P['z_t']:.6f}" quat="{q[3]:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f}">
      <freejoint name="cupj{k}"/>
      <geom type="mesh" mesh="cupmesh" density="{P['density']}" friction="{P['mu_cup']} 0.005 0.0001" solref="0.005 1" solimp="0.9 0.95 0.001" condim="4"/>
    </body>'''
    return f'''<mujoco model="cups">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{P['dt']}" gravity="0 0 -9.81" integrator="Euler" cone="elliptic" impratio="1" iterations="60" tolerance="1e-10"/>
  <asset><mesh name="cupmesh" vertex="{vs}"/></asset>
  <worldbody>
    <geom name="table" type="plane" size="3 3 0.1" pos="0 0 {P['z_t']:.6f}" friction="{P['mu_table']} 0.005 0.0001" solref="0.005 1" solimp="0.9 0.95 0.001" condim="4"/>
    {cups}
    <body name="target" mocap="true" pos="0 0 0.3"/>
    <body name="hand" pos="0 0 0.3">
      <freejoint/>
      <inertial pos="0 0 0" mass="{P['hand_mass']}" diaginertia="0.001 0.001 0.001"/>
      <body name="fingerL" pos="{o[0]:.6f} 0 {o[2]:.6f}">
        <joint name="jL" type="slide" axis="0 1 0" range="-0.02 0.08" armature="0.001" damping="2"/>
        <geom type="box" size="{s[0]:.5f} {s[1]:.5f} {s[2]:.5f}" mass="0.01" friction="{P['mu_pad']} 0.005 0.0001" condim="4" solref="0.005 1"/>
      </body>
      <body name="fingerR" pos="{o[0]:.6f} 0 {o[2]:.6f}">
        <joint name="jR" type="slide" axis="0 1 0" range="-0.08 0.02" armature="0.001" damping="2"/>
        <geom type="box" size="{s[0]:.5f} {s[1]:.5f} {s[2]:.5f}" mass="0.01" friction="{P['mu_pad']} 0.005 0.0001" condim="4" solref="0.005 1"/>
      </body>
    </body>
  </worldbody>
  <equality><weld name="handweld" body1="hand" body2="target" solref="{P['weld_solref']} 1" solimp="0.9 0.95 0.001"/></equality>
  <actuator>
    <position name="aL" joint="jL" kp="{P['kp']}" ctrlrange="-0.02 0.08" forcerange="-{P['fmax']} {P['fmax']}"/>
    <position name="aR" joint="jR" kp="{P['kp']}" ctrlrange="-0.08 0.02" forcerange="-{P['fmax']} {P['fmax']}"/>
  </actuator>
</mujoco>'''


def run_sim(P, robot, cups0, settle=0.4):
    """Simulate; returns per robot frame a list of (NV,3) world vertex arrays, one per cup."""
    m = mujoco.MjModel.from_xml_string(build_xml(P, cups0))
    d = mujoco.MjData(m)
    dt = m.opt.timestep
    tr = np.asarray(robot['t'], float)
    tg = np.arange(-settle, tr[-1] + dt, dt)
    tc = np.clip(tg, tr[0], tr[-1])
    Hp = np.stack([np.interp(tc, tr, robot['hand'][:, k]) for k in range(3)], 1)
    G = np.interp(tc, tr, robot['gripper'])
    sl = Slerp(tr, Rot.from_euler('xyz', robot['hand_rot']))
    qq = sl(tc).as_quat()
    QW = np.c_[qq[:, 3], qq[:, 0], qq[:, 1], qq[:, 2]]
    mid = m.body('target').mocapid[0]
    s1 = P['pad_half'][1]
    sq = P['squeeze']
    oy = P['o'][1]
    jL = m.joint('jL').qposadr[0]
    jR = m.joint('jR').qposadr[0]
    qa = m.jnt_qposadr[m.body('hand').jntadr[0]]
    d.qpos[jL] = s1
    d.qpos[jR] = -s1
    d.qpos[qa:qa + 3] = Hp[0]
    d.qpos[qa + 3:qa + 7] = QW[0]
    d.mocap_pos[mid] = Hp[0]
    d.mocap_quat[mid] = QW[0]
    body_geoms = {}
    for gi in range(m.ngeom):
        body_geoms.setdefault(m.geom_bodyid[gi], []).append(gi)
    cg = []
    for k in range(len(cups0)):
        gi = body_geoms[m.body(f'cup{k}').id][0]
        mo = m.mesh_vertadr[m.geom_dataid[gi]]
        nv = m.mesh_vertnum[m.geom_dataid[gi]]
        cg.append((gi, m.mesh_vert[mo:mo + nv].copy()))
    out = [None] * len(tr)
    ev = 0
    for n in range(len(tg) - 1):
        half = max(G[n] / 2 - sq, 0.0)
        d.mocap_pos[mid] = Hp[n]
        d.mocap_quat[mid] = QW[n]
        d.ctrl[0] = oy + half + s1
        d.ctrl[1] = oy - (half + s1)
        mujoco.mj_step(m, d)
        tn = tg[n + 1]
        while ev < len(tr) and tr[ev] <= tn + 1e-9:
            out[ev] = [vv @ d.geom_xmat[gi].reshape(3, 3).T + d.geom_xpos[gi] for gi, vv in cg]
            ev += 1
        if ev >= len(tr):
            break
    for i in range(len(out)):
        if out[i] is None:
            out[i] = out[i - 1] if i > 0 else [np.zeros((1, 3)) for _ in cups0]
    return out


def masks_from_states(states):
    out = np.zeros((len(states), H_IMG, W_IMG), bool)
    for i, st in enumerate(states):
        for V in st:
            out[i] |= hull_mask(proj(V))
    return out


# ---------------------------------------------------------------- arm occluder
def capsule_mask(A, B, rA, rB):
    f, R, t = CAM['f'], CAM['R'], CAM['t']
    pts = []
    for Pw, r in [(A, rA), (B, rB)]:
        Pw = np.asarray(Pw, float)
        c = proj(Pw[None])[0]
        depth = (R @ Pw + t)[2]
        rp = f * r / depth
        th = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        pts.append(np.c_[c[0] + rp * np.cos(th), c[1] + rp * np.sin(th)])
    return hull_mask(np.vstack(pts))


def occluder_masks(robot, n, occ):
    out = np.zeros((n, H_IMG, W_IMG), bool)
    Rs = Rot.from_euler('xyz', robot['hand_rot']).as_matrix()
    base = (0.0, 0.0, occ['base_z'])
    for i in range(n):
        h = robot['hand'][i]
        Z = Rs[i][:, 2]
        W = h - occ['wrist_back'] * Z
        T = h + TOOL_O_TIP * Z
        out[i] = capsule_mask(base, W, occ['r_arm'], occ['r_arm']) | capsule_mask(W, T, occ['r_hand'], occ['r_hand'])
    return out


TOOL_O_TIP = 0.03


def P_from_constants():
    P = dict(z_t=Z_T, o=tuple(TOOL_O), r_rim=GEO['r_rim'], r_top=GEO['r_top'], h=GEO['h'],
             dt=0.002, pad_half=(0.012, 0.004, 0.02), weld_solref=0.01)
    P.update(PHYS)
    P['fmax'] = max(20.0, P['kp'] * 0.05)
    return P


# ---------------------------------------------------------------- start state
def backproj(u, v, z):
    f, R, t = CAM['f'], CAM['R'], CAM['t']
    C = -R.T @ t
    d = R.T @ np.array([(u - 320) / f, (v - 240) / f, 1.0])
    s = (z - C[2]) / d[2]
    return (C + s * d)[:2]


def cups_union(xy, geo, zt):
    V = cup_vertices(geo['r_rim'], geo['r_top'], geo['h'])
    m = np.zeros((H_IMG, W_IMG), bool)
    for x, y in np.asarray(xy).reshape(3, 2):
        m |= hull_mask(proj(V + np.array([x, y, zt])))
    return m


def fit_start(mask0):
    """Fit the (x, y) of the three cups to the first-frame silhouette (yaw is irrelevant for a surface of revolution)."""
    ys, xs = np.nonzero(mask0)
    pts = np.c_[xs, ys].astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.1)
    _, _, cen = cv2.kmeans(pts, 3, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    zc = Z_T + GEO['h'] / 2
    base = np.array([backproj(u, v, zc) for u, v in cen]).ravel()
    rng = np.random.default_rng(0)

    def cost(q):
        s = cups_union(q, GEO, Z_T)
        iou = (s & mask0).sum() / max((s | mask0).sum(), 1)
        c = q.reshape(3, 2)
        pen = 0.0
        for i in range(3):
            for j in range(i + 1, 3):
                pen += max(0, 2 * GEO['r_rim'] - np.hypot(*(c[i] - c[j]))) * 100
        return -iou + pen

    best = None
    for s in range(4):
        q0 = base + (0 if s == 0 else rng.normal(0, 0.012, 6))
        r = minimize(cost, q0, method='Nelder-Mead', options=dict(maxiter=600, xatol=1e-5, fatol=1e-6, adaptive=True))
        if best is None or r.fun < best.fun:
            best = r
    return best.x.reshape(3, 2)


# ---------------------------------------------------------------- rendering
def inpaint_background(first, mask0):
    m = cv2.dilate(mask0.astype(np.uint8), np.ones((7, 7), np.uint8))
    return cv2.inpaint(first, m, 5, cv2.INPAINT_TELEA)


def shade_cups(sil):
    dt = cv2.distanceTransform(sil.astype(np.uint8), cv2.DIST_L2, 5)
    s = np.clip(dt / 10.0, 0, 1)
    val = (165 + 75 * s).astype(np.uint8)
    img = np.zeros(sil.shape + (3,), np.uint8)
    img[..., 0] = val
    img[..., 1] = val
    img[..., 2] = val
    return img


def compose(bg, cups_sil, occ):
    img = bg.copy()
    if cups_sil.any():
        sh = shade_cups(cups_sil)
        img[cups_sil] = sh[cups_sil]
        ed = cv2.morphologyEx(cups_sil.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        img[ed] = (120, 120, 120)
    if occ is not None and occ.any():
        m = occ.astype(np.uint8)
        edge = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        img[occ] = (35, 35, 38)
        img[edge > 0] = (90, 90, 95)
    return img


def write_video(path, frames_bgr):
    import imageio_ffmpeg
    h, w = frames_bgr[0].shape[:2]
    wr = imageio_ffmpeg.write_frames(path, (w, h), fps=FPS, codec='libx264', pix_fmt_in='bgr24', pix_fmt_out='yuv420p',
                                     macro_block_size=1, quality=7)
    wr.send(None)
    for fr in frames_bgr:
        wr.send(np.ascontiguousarray(fr))
    wr.close()


def novel_camera_params():
    """Clearly different viewpoint: same look-at point, camera moved around the table."""
    f = CAM['f']
    target = np.array([0.30, 0.02, Z_T])
    C0 = -CAM['R'].T @ CAM['t']
    rel = C0 - target
    ang = np.deg2rad(-55.0)
    Rz = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
    C1 = target + Rz @ rel
    C1[2] = C0[2] * 0.9 + 0.1
    z = target - C1
    z /= np.linalg.norm(z)
    x = np.cross(z, np.array([0, 0, 1.0]))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], 0)
    t = -R @ C1
    return f, R, t


# ---------------------------------------------------------------- main
def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    IN, OUT = argv[1], argv[2]
    render = '--render' in argv
    os.makedirs(OUT, exist_ok=True)
    first = cv2.imread(os.path.join(IN, 'first.png'))
    mask0 = cv2.imread(os.path.join(IN, 'mask_cups.png'), 0) > 0
    robot = dict(np.load(os.path.join(IN, 'robot.npz')))
    robot = {k: robot[k] for k in ['t', 'hand', 'hand_rot', 'gripper', 'joints'] if k in robot}
    n = len(robot['t'])

    set_camera(CAM_P)
    P = P_from_constants()
    if mask0.any():
        xy = fit_start(mask0)
    else:
        xy = np.zeros((3, 2))
    cups0 = [(float(x), float(y), 0.0) for x, y in xy]
    states = run_sim(P, robot, cups0)
    cups_sil = masks_from_states(states)
    occ = occluder_masks(robot, n, OCC)
    pred = cups_sil & ~occ
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), cups=pred)

    if render:
        bg = inpaint_background(first, mask0)
        vis = dict(OCC, r_arm=min(OCC['r_arm'], 0.03), r_hand=min(OCC['r_hand'], 0.025))
        occ_vis = occluder_masks(robot, n, vis)
        frames = [compose(bg, cups_sil[i], occ_vis[i]) for i in range(n)]
        write_video(os.path.join(OUT, 'camera.mp4'), frames)
        # novel viewpoint: same motion, other camera; plain table background
        saved = dict(CAM)
        f, R, t = novel_camera_params()
        CAM.update(f=f, R=R, t=t)
        cs2 = masks_from_states(states)
        occ2 = occluder_masks(robot, n, vis)
        rng = np.random.default_rng(1)
        base = np.full((H_IMG, W_IMG, 3), 128, np.uint8)
        base = np.clip(base.astype(int) + rng.normal(0, 4, base.shape[:2])[..., None], 0, 255).astype(np.uint8)
        frames2 = [compose(base, cs2[i], occ2[i]) for i in range(n)]
        write_video(os.path.join(OUT, 'novel.mp4'), frames2)
        CAM.update(saved)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
