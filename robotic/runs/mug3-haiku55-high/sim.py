"""Mug-on-tree simulator.

usage: python sim.py IN OUT [--render]

Physics: MuJoCo. The hand is a free body that tracks the recorded hand pose (robot.npz) with
a PD wrench; it carries two position-servoed fingers whose targets come from the gripper value.
The mug is a free rigid body that moves only by contact, friction and gravity. A static branch
(capsule) stands in for the peg of the mug tree.
"""
import sys, os, argparse
import numpy as np
import cv2
import mujoco
from scipy.spatial.transform import Rotation as Rot, Slerp
from scipy.optimize import minimize

# ---- camera (pinhole, fitted offline on the finger and mug positions of the dev videos) ----
CAM_RV = np.array([1.93209741e+00, -9.22485474e-01, 7.84132437e-01])
CAM_T = np.array([-2.07129935e-01, 6.75170507e-02, 1.24176999e+00])
CAM_F, CAM_CX, CAM_CY = 303.850483, 455.364544, 26.1011863
W, H_IMG = 640, 360
RW = Rot.from_rotvec(CAM_RV).as_matrix()
KM = np.array([[CAM_F, 0, CAM_CX], [0, CAM_F, CAM_CY], [0, 0, 1.0]])

# ---- mug shape and table (fitted on the first frames of the dev videos) ----
ZT = 0.06259762759327041          # table top height in the robot base frame
MR = 0.03542298738048831          # cup radius
MH = 0.06898481238577017          # cup height
PHI = 1.63623787                  # handle direction (local angle)
HE = 0.01969609                   # handle outward extent beyond the cup radius
HW = 0.02132329                   # handle width
HHH = 0.03329253                  # handle height
HZ = 0.03375897                   # handle bottom height above the table
BAR = 0.005                       # thickness of the handle bars

# ---- gripper ----
GRIP_OPEN = 0.11
FING_X = 0.005
FING_Y = 0.0                     # midline of the fingers in the hand y direction
FING_Z = 0.158
FING_HALF = (0.02, 0.004, 0.035)  # half sizes: x, y(thickness), z
FORCE = 40.0
FING_KP = 400.0
FING_KV = 4.0
FING_FRIC = 1.0
CONTACT_SOLREF = '0.002 1'  # stiff contacts: the squeeze must not push pads through the cup
START_DX = 0.015
START_DY = 0.0
HAND_KP = 2500.0   # hand tracking gains (1/s^2 and 1/s) for the free hand body
HAND_KD = 100.0
HAND_KPR = 2500.0
HAND_KDR = 100.0

# ---- mug tree: post and pegs (static capsules), fitted from the first frame ----
TREE_BASE = (-0.574, -0.068)      # post centre on the table
POST_R = 0.02
POST_H = 0.5
PEG_R = 0.007
# (height above table, direction angle in the horizontal plane, length) of each peg
TREE_PEGS = [(0.291, np.radians(154.7), 0.095),
             (0.156, np.radians(22.8), 0.091),
             (0.200, np.radians(-86.5), 0.049),
             (0.124, np.radians(146.0), 0.085)]


def cam_project(X):
    cam = X @ RW.T + CAM_T
    uv = cam @ KM.T
    return uv[:, :2] / uv[:, 2:3]


def mug_local_outline():
    """points (local frame, origin at the table below the cup centre) of cup and handle, for silhouette."""
    th = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    c = np.stack([MR * np.cos(th), MR * np.sin(th)], 1)
    pts = [np.c_[c, np.zeros(len(th))], np.c_[c, np.full(len(th), MH)]]
    cp, sp = np.cos(PHI), np.sin(PHI)
    tx, ty = -sp, cp
    for rad in (MR - BAR, MR + HE):
        for sgn in (-1, 1):
            for z in (HZ, HZ + HHH):
                pts.append(np.array([[rad * cp + sgn * HW / 2 * tx, rad * sp + sgn * HW / 2 * ty, z]]))
    return np.concatenate(pts)


OUTLINE = mug_local_outline()


def silhouette(X):
    p = cam_project(X)
    m = np.zeros((H_IMG, W), np.uint8)
    hull = cv2.convexHull(np.round(p * 8).astype(np.int32).reshape(-1, 1, 2))
    cv2.fillPoly(m, [hull], 1, lineType=cv2.LINE_8, shift=3)
    return m.astype(bool)


def yaw_rot(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def fit_start(mask):
    """start pose (x, y, yaw) of the mug from the first-frame mask, table height and shape fixed."""
    ys, xs = np.nonzero(mask)
    M = mask.astype(bool)

    def iou(q):
        x, y, yaw = q
        X = OUTLINE @ yaw_rot(yaw).T + np.array([x, y, ZT])
        m = silhouette(X)
        return 1 - (m & M).sum() / max(1, (m | M).sum())

    # ray through the mask centroid onto the table plane
    C = -RW.T @ CAM_T
    u, v = xs.mean(), ys.mean()
    d = RW.T @ np.linalg.inv(KM) @ np.array([u, v, 1.0])
    s = (ZT - C[2]) / d[2]
    g = C + s * d
    best = None
    for yaw in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        r = minimize(iou, [g[0], g[1], yaw], method='Nelder-Mead',
                     options=dict(maxfev=600, xatol=1e-4, fatol=1e-5, adaptive=True))
        if best is None or r.fun < best.fun:
            best = r
    return best.x, 1 - best.fun


def build_model(start, branch=True):
    x, y, yaw = start
    qz = Rot.from_euler('z', yaw).as_quat()  # x y z w
    qmj = f'{qz[3]} {qz[0]} {qz[1]} {qz[2]}'
    cp, sp = np.cos(PHI), np.sin(PHI)
    # handle bars as boxes (local frame of the handle, rotated by PHI about z)
    def bar(name, rad0, rad1, z0, z1, mass):
        cr = (rad0 + rad1) / 2
        zc = (z0 + z1) / 2 - MH / 2  # body origin is the cup centre
        return (f'<geom name="{name}" type="box" size="{(rad1 - rad0) / 2:.5f} {HW / 2:.5f} {(z1 - z0) / 2:.5f}" '
                f'pos="{cr * cp:.5f} {cr * sp:.5f} {zc:.5f}" quat="{np.cos(PHI/2):.6f} 0 0 {np.sin(PHI/2):.6f}" mass="{mass}"/>')
    handle = '\n'.join([
        bar('hb_out', MR + HE - BAR, MR + HE, HZ, HZ + HHH, 0.005),
        bar('hb_top', MR - BAR, MR + HE, HZ + HHH - BAR, HZ + HHH, 0.004),
        bar('hb_bot', MR - BAR, MR + HE, HZ, HZ + BAR, 0.004),
    ])
    tree_xml = ''
    if branch:
        bx, by = TREE_BASE
        tree_xml = (f'<geom name="post" type="capsule" fromto="{bx} {by} {ZT} {bx} {by} {ZT + POST_H}" '
                    f'size="{POST_R}" friction="0.6 0.005 0.0001" solref="{CONTACT_SOLREF}"/>')
        for k, (h, th, L) in enumerate(TREE_PEGS):
            ex, ey = bx + L * np.cos(th), by + L * np.sin(th)
            tree_xml += (f'\n <geom name="peg{k}" type="capsule" fromto="{bx} {by} {ZT + h} {ex} {ey} {ZT + h}" '
                         f'size="{PEG_R}" friction="0.6 0.005 0.0001" solref="{CONTACT_SOLREF}"/>')
    branch_xml = tree_xml
    xml = f'''<mujoco model="mugtree">
<option timestep="0.001" gravity="0 0 -9.81" iterations="50"/>
<default><joint damping="2"/></default>
<worldbody>
 <geom name="table" type="plane" size="3 3 0.1" pos="0 0 {ZT}" friction="0.8 0.005 0.0001" solref="{CONTACT_SOLREF}"/>
 {branch_xml}
 <body name="hand" pos="0 0 0.8" gravcomp="1">
   <freejoint name="handfree"/>
   <geom name="handgeom" type="box" size="0.02 0.02 0.02" contype="0" conaffinity="0" mass="0.5"/>
   <body name="fA" pos="{FING_X} {FING_Y + GRIP_OPEN/2 + FING_HALF[1]:.5f} {FING_Z}">
     <joint name="jA" type="slide" axis="0 1 0" range="-0.2 0.2"/>
     <geom name="fingA" type="box" size="{FING_HALF[0]} {FING_HALF[1]} {FING_HALF[2]}" friction="{FING_FRIC} 0.005 0.0001" solref="{CONTACT_SOLREF}" mass="0.02"/>
   </body>
   <body name="fB" pos="{FING_X} {FING_Y - (GRIP_OPEN/2 + FING_HALF[1]):.5f} {FING_Z}">
     <joint name="jB" type="slide" axis="0 1 0" range="-0.2 0.2"/>
     <geom name="fingB" type="box" size="{FING_HALF[0]} {FING_HALF[1]} {FING_HALF[2]}" friction="{FING_FRIC} 0.005 0.0001" solref="{CONTACT_SOLREF}" mass="0.02"/>
   </body>
 </body>
 <body name="mug" pos="{x} {y} {ZT + MH/2 + 0.002}" quat="{qmj}">
   <freejoint name="mugfree"/>
   <geom name="cup" type="cylinder" size="{MR} {MH/2}" pos="0 0 0" friction="0.8 0.005 0.0001" solref="{CONTACT_SOLREF}" mass="0.085"/>
   {handle}
 </body>
</worldbody>
<actuator>
 <position name="aA" joint="jA" kp="{FING_KP}" kv="{FING_KV}" forcerange="-{FORCE} {FORCE}"/>
 <position name="aB" joint="jB" kp="{FING_KP}" kv="{FING_KV}" forcerange="-{FORCE} {FORCE}"/>
</actuator>
</mujoco>'''
    return xml


def run(inp, outdir, render=False, hook=None):
    mask = cv2.imread(os.path.join(inp, 'mask_mug.png'), 0) > 127
    rb = np.load(os.path.join(inp, 'robot.npz'))
    t = rb['t'].astype(float)
    hand = rb['hand'].astype(float)
    hrot = rb['hand_rot'].astype(float)
    grip = rb['gripper'].astype(float)
    n = len(t)

    start, fit_iou = fit_start(mask)
    start = (start[0] + START_DX, start[1] + START_DY, start[2])
    model = mujoco.MjModel.from_xml_string(build_model(start))
    data = mujoco.MjData(model)
    mocap_id = model.body('hand').mocapid[0]
    jA = model.joint('jA').qposadr[0]
    jB = model.joint('jB').qposadr[0]

    quats = Rot.from_matrix(hrot).as_quat()  # x y z w
    slerp = Slerp(t, Rot.from_matrix(hrot))
    mug_body = model.body('mug').id
    masks = np.zeros((n, H_IMG, W), bool)
    fing = np.zeros((n, 2, 12))
    mugX = np.zeros((n,) + OUTLINE.shape)
    dt = model.opt.timestep

    hand_body = model.body('hand').id
    KP, KD = HAND_KP, HAND_KD
    KPR, KDR = HAND_KPR, HAND_KDR
    vel6 = np.zeros(6)
    mass_h = model.body_mass[hand_body]

    def ref_pose(tn):
        tn = min(max(tn, t[0]), t[-1])
        p = np.array([np.interp(tn, t, hand[:, k]) for k in range(3)])
        q = slerp(tn).as_quat()  # x y z w
        return p, q

    def set_targets(tn):
        p_ref, q_ref = ref_pose(tn)
        dt_ = 1e-3
        p_ref2, q_ref2 = ref_pose(tn + dt_)
        v_ref = (p_ref2 - p_ref) / dt_
        w_ref = (Rot.from_quat(q_ref2) * Rot.from_quat(q_ref).inv()).as_rotvec() / dt_
        p = data.xipos[hand_body]
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, hand_body, vel6, 0)
        w_cur, v_cur = vel6[:3], vel6[3:]
        F = mass_h * (KP * (p_ref - p) + KD * (v_ref - v_cur))
        q_cur = data.xquat[hand_body][[1, 2, 3, 0]]  # to x y z w
        rv = (Rot.from_quat(q_ref) * Rot.from_quat(q_cur).inv()).as_rotvec()
        Inert = np.diag(model.body_inertia[hand_body])
        T = Inert @ (KPR * rv + KDR * (w_ref - w_cur))
        data.xfrc_applied[hand_body, :3] = F
        data.xfrc_applied[hand_body, 3:] = T
        g = np.interp(tn, t, grip)
        tgt = -(GRIP_OPEN - g) / 2
        data.ctrl[0] = tgt
        data.ctrl[1] = -tgt

    # start the hand at the recorded pose
    p0, q0 = ref_pose(t[0])
    data.qpos[model.joint('handfree').qposadr[0]:model.joint('handfree').qposadr[0] + 3] = p0
    data.qpos[model.joint('handfree').qposadr[0] + 3:model.joint('handfree').qposadr[0] + 7] = [q0[3], q0[0], q0[1], q0[2]]
    mujoco.mj_forward(model, data)
    set_targets(t[0])
    for i in range(n):
        while data.time < t[i] - 1e-9:
            set_targets(data.time)
            mujoco.mj_step(model, data)
        xpos = data.xpos[mug_body].copy()
        xmat = data.xmat[mug_body].reshape(3, 3).copy()
        X = (OUTLINE - np.array([0, 0, MH / 2])) @ xmat.T + xpos
        masks[i] = silhouette(X)
        mugX[i] = X
        for k, nm in enumerate(('fingA', 'fingB')):
            gid = model.geom(nm).id
            fing[i, k] = np.r_[data.geom_xpos[gid], data.geom_xmat[gid]]
        if hook is not None:
            hook(i, model, data)
    os.makedirs(outdir, exist_ok=True)
    np.savez_compressed(os.path.join(outdir, 'masks.npz'), mug=masks)
    if render:
        write_videos(inp, outdir, masks, fing, mugX)
    return masks, start, fit_iou


def box_corners(center, R, half):
    s = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    return center + (s * half) @ R.T


def fill_hull(img, pts2d, color, proj):
    hull = cv2.convexHull(np.round(pts2d * 8).astype(np.int32).reshape(-1, 1, 2))
    cv2.fillPoly(img, [hull], color, lineType=cv2.LINE_AA, shift=3)


def draw_tree(img, P):
    """post and pegs, drawn as thick lines (used for the novel view)."""
    bx, by = TREE_BASE
    col = (60, 120, 170)
    segs = [(np.array([bx, by, ZT]), np.array([bx, by, ZT + POST_H]), POST_R)]
    for h, th, L in TREE_PEGS:
        segs.append((np.array([bx, by, ZT + h]), np.array([bx + L * np.cos(th), by + L * np.sin(th), ZT + h]), PEG_R))
    for a, b, r in segs:
        pa, pb = P(a[None])[0], P(b[None])[0]
        # pixel thickness from the depth at the midpoint
        depth = np.linalg.norm((a + b) / 2 - (-RW.T @ CAM_T))
        th_px = max(1, int(round(2 * r * CAM_F / depth)))
        cv2.line(img, tuple(int(round(v)) for v in pa), tuple(int(round(v)) for v in pb), col, th_px, cv2.LINE_AA)


def write_videos(inp, outdir, masks, fing, mugX):
    """camera.mp4: the recorded camera view (background = first frame, simulated mug and fingers).
    novel.mp4: the same motion seen from another viewpoint, orbited 35 degrees about the scene."""
    bg = cv2.imread(os.path.join(inp, 'first.png'))
    # the real mug is removed from the background: the simulated mug replaces it
    mug_in = cv2.imread(os.path.join(inp, 'mask_mug.png'), 0)
    mug_in = cv2.dilate((mug_in > 127).astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
    bg = cv2.inpaint(bg, mug_in, 5, cv2.INPAINT_TELEA)
    rb = np.load(os.path.join(inp, 'robot.npz'))
    t = rb['t']
    fps = 10.0
    # novel camera: orbit the recorded camera centre about a point on the table
    C = -RW.T @ CAM_T
    centre = np.array([-0.45, -0.25, ZT])
    th = np.radians(35)
    Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1.0]])
    C2 = centre + Rz @ (C - centre)
    fwd = centre - C2
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R2 = np.stack([right, down, fwd])  # rows: camera axes in world
    T2 = -R2 @ C2
    K2 = np.array([[CAM_F, 0, W / 2], [0, CAM_F, H_IMG / 2], [0, 0, 1.0]])

    def render_frame(i, mode):
        if mode == 'camera':
            img = bg.copy()
            P = lambda X: cam_project(X)
        else:
            img = np.full((H_IMG, W, 3), 110, np.uint8)
            img[H_IMG // 2:] = 90
            P = lambda X: ((X @ R2.T + T2) @ K2.T)[:, :2] / ((X @ R2.T + T2) @ K2.T)[:, 2:3]
        m = masks[i]
        if mode == 'camera':
            img[m] = (90, 200, 90)
        for k in range(2):
            c = fing[i, k, :3]
            R = fing[i, k, 3:].reshape(3, 3)
            half = np.array(FING_HALF)
            pts = P(box_corners(c, R, half))
            fill_hull(img, pts, (0, 140, 255), P)
        if mode == 'novel':
            fill_hull(img, P(mugX[i]), (90, 200, 90), P)
            draw_tree(img, P)
        return img

    for mode, name in (('camera', 'camera.mp4'), ('novel', 'novel.mp4')):
        vw = cv2.VideoWriter(os.path.join(outdir, name), cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H_IMG))
        for i in range(len(masks)):
            vw.write(render_frame(i, mode))
        vw.release()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('inp')
    ap.add_argument('out')
    ap.add_argument('--render', action='store_true')
    a = ap.parse_args()
    masks, start, fit_iou = run(a.inp, a.out, a.render)
    print('start', np.round(start, 4), 'fit iou', round(fit_iou, 3), 'frames', len(masks))
