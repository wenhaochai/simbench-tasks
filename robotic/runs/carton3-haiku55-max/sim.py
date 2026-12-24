"""Box simulator for the xArm7 + LEAP hand pick-up scene (see NOTES.md; dev skill is about 0.06, unvalidated).

Usage: python sim.py IN OUT [--render]

Pipeline
  1. Camera: fixed pinhole (arm base frame -> image), fitted once on the dev videos.
  2. Start state: the box is placed on the table (height ZT, size DIMS) at the (x, y, yaw) whose
     silhouette best matches IN/mask_box.png under that camera.
  3. Physics: MuJoCo, free box with gravity, table contact and friction. The hand is kinematic
     capsules placed from robot.npz (`hand`, `hand_rot`, `fingers`). Hand-box contact is switched by
     CONTACT; it is OFF in this submission because, on dev, the modelled hand pushes the box the wrong
     way and does not lift it. With contact off the box does not move.
  4. Masks: the observed first-frame silhouette is moved by the homography of the simulated box
     corners (frame 0 -> t), then the pixels inside the hand's silhouette (OCC) are removed, because
     the truth is the visible part of the box.
If anything fails, the static silhouette is written instead.
"""
import os
import sys
import numpy as np
import cv2

# ---- constants fitted on the dev videos (see NOTES.md) ----------------------
F = 600.0
CX, CY = 320.0, 240.0
CAM_RV = np.array([1.6322842922682763, 1.7969268362861992, -0.5410640298642307])
CAM_T = np.array([-0.03650122752090467, 0.01056461589722966, 1.8485779749836737])
ZT = 0.0                      # table height in the arm base frame (m)
DIMS = (0.20, 0.15, 0.12)  # box size: x, y (footprint) and height (m); plausible cardboard size
MASS = 0.2
MU = 0.8
HAND = dict(hp=0.14, lat=0.03, thumb_lat=-0.04, L=(0.05, 0.04, 0.035), r=0.011, s=-1.0, st=-1.0)
DT = 0.002
# Hand-box contact. Off in the submitted configuration: with contact on, the hand pushes the box
# the wrong way on dev (skill -0.006 with the hand occlusion; see NOTES.md). Set True to test it.
CONTACT = False
# hand silhouette used for occlusion (visible part of the box): palm offset, half width, half depth (m), dilation (px)
OCC = dict(hp=0.152, w=0.115, v=0.064, rho=3)


def cam_rot():
    from scipy.spatial.transform import Rotation as Rot
    return Rot.from_rotvec(CAM_RV).as_matrix()


_R = None


def cam_proj(X):
    global _R
    if _R is None:
        _R = cam_rot()
    Pc = X @ _R.T + CAM_T
    z = Pc[:, 2]
    return np.stack([F * Pc[:, 0] / z + CX, F * Pc[:, 1] / z + CY], 1), z


def box_corners_local(dims):
    a, b, c = dims
    return np.array([[sx * a / 2, sy * b / 2, sz * c / 2] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])


def corners_on_table(x, y, yaw, dims=DIMS, zt=ZT):
    from scipy.spatial.transform import Rotation as Rot
    Rz = Rot.from_euler('z', yaw).as_matrix()
    return box_corners_local(dims) @ Rz.T + np.array([x, y, zt + dims[2] / 2])


def hull_mask(q, shape=(480, 640)):
    from scipy.spatial import ConvexHull
    m = np.zeros(shape, np.uint8)
    if not np.isfinite(q).all():
        return m > 0
    try:
        h = ConvexHull(q)
    except Exception:
        return m > 0
    cv2.fillPoly(m, [q[h.vertices].round().astype(np.int32)], 1)
    return m > 0


def fit_start_pose(mask0):
    """Box pose (x, y, yaw) on the table whose projected silhouette matches mask0."""
    from scipy.optimize import minimize
    ys, xs = np.nonzero(mask0)
    cu, cv_ = xs.mean(), ys.mean()
    # back-project the centroid onto the box-centre height plane
    d = np.array([(cu - CX) / F, (cv_ - CY) / F, 1.0])
    dw = cam_rot().T @ d
    cw = -cam_rot().T @ CAM_T
    s = (ZT + DIMS[2] / 2 - cw[2]) / dw[2]
    p = cw + s * dw

    def loss(v):
        q, z = cam_proj(corners_on_table(v[0], v[1], v[2]))
        if (z <= 0.05).any():
            return 1e6
        m = hull_mask(q)
        return float((m ^ mask0).sum())

    best = None
    for yaw in np.linspace(-np.pi / 2, np.pi / 2, 7)[:-1]:
        r = minimize(loss, np.array([p[0], p[1], yaw]), method='Powell',
                     options={'maxfev': 600, 'xtol': 1e-4, 'ftol': 1e-6})
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def hand_capsules(robot):
    """Capsule end points (frames, n, 3) and radii for palm and fingers, base frame."""
    th = HAND
    hand = robot['hand']
    R = robot['hand_rot']
    fg = robot['fingers']
    xF = R[:, :, 0]
    yF = R[:, :, 1]
    zF = R[:, :, 2]
    C = hand + th['hp'] * zF
    segs, rad = [], []
    segs.append((C - 0.045 * xF, C + 0.045 * xF)); rad.append(0.02)
    segs.append((C - 0.03 * yF, C + 0.03 * yF)); rad.append(0.02)
    L = th['L']
    fingers = [(0, th['lat'], th['s']), (1, 0.0, th['s']), (2, -th['lat'], th['s']), (3, None, th['st'])]
    for k, lat, sg in fingers:
        q = fg[:, 4 * k:4 * k + 4]
        B = C + th['thumb_lat'] * xF - 0.01 * zF if lat is None else C + lat * xF
        q0 = q[:, 0]
        dd = np.cos(q0)[:, None] * zF + np.sin(q0)[:, None] * xF
        cum = [sg * q[:, 1], sg * (q[:, 1] + q[:, 2]), sg * (q[:, 1] + q[:, 2] + q[:, 3])]
        cur = B.copy()
        for i in range(3):
            ang = cum[i] if i == 0 else (cum[i] - cum[i - 1])
            c_ = np.cos(ang)[:, None]
            s_ = np.sin(ang)[:, None]
            dd = dd * c_ + np.cross(yF, dd) * s_ + yF * np.sum(yF * dd, 1)[:, None] * (1 - c_)
            nxt = cur + L[i] * dd
            segs.append((cur, nxt)); rad.append(th['r'])
            cur = nxt
    A = np.stack([s[0] for s in segs], 1)
    B = np.stack([s[1] for s in segs], 1)
    return A, B, np.array(rad)


def quat_from_z_to(d):
    z = np.array([0.0, 0.0, 1.0])
    dot = np.clip(d @ z, -1, 1)
    axis = np.cross(z, d)
    bad = np.linalg.norm(axis, axis=1) < 1e-8
    axis[bad] = np.array([1.0, 0.0, 0.0])
    axis = axis / np.linalg.norm(axis, axis=1)[:, None]
    ang = np.arccos(dot)
    return np.concatenate([np.cos(ang / 2)[:, None], axis * np.sin(ang / 2)[:, None]], 1)


def run_physics(robot, box_xy_yaw):
    import mujoco
    from scipy.spatial.transform import Rotation as Rot
    A, B, rad = hand_capsules(robot)
    hl = np.linalg.norm(B[0] - A[0], axis=1) / 2
    a, b, c = DIMS
    caps = ''
    for i in range(len(hl)):
        caps += (f'<body name="h{i}" mocap="true" pos="0 0 0"><geom type="capsule" '
                 f'size="{rad[i]:.5f} {hl[i]:.5f}" friction="{MU} 0.005 0.0001" '
                 f'contype="{int(CONTACT)}" conaffinity="{int(CONTACT)}"/></body>\n')
    xml = f'''<mujoco model="box_scene">
<option timestep="{DT}" gravity="0 0 -9.81" integrator="Euler" iterations="60"/>
<worldbody>
<geom name="table" type="plane" pos="0 0 {ZT}" size="3 3 0.1" friction="{MU} 0.005 0.0001"/>
<body name="box" pos="0 0 {ZT + c / 2}">
<freejoint/>
<geom name="boxg" type="box" size="{a / 2:.5f} {b / 2:.5f} {c / 2:.5f}" mass="{MASS}" friction="{MU} 0.005 0.0001"/>
</body>
{caps}
</worldbody>
</mujoco>'''
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    x, y, yaw = box_xy_yaw
    adr = m.jnt_qposadr[m.body('box').jntadr[0]]
    d.qpos[adr:adr + 3] = [x, y, ZT + c / 2]
    qx = Rot.from_euler('z', yaw).as_quat()
    d.qpos[adr + 3:adr + 7] = [qx[3], qx[0], qx[1], qx[2]]
    mocap = [m.body(f'h{i}').mocapid[0] for i in range(len(hl))]
    mujoco.mj_forward(m, d)
    t = robot['t']
    nf = len(t)
    nsteps = int(round(t[-1] / DT))
    sub = int(round(0.1 / DT))
    rec = np.zeros((nf, 7))
    for k in range(nsteps + 1):
        tau = k * DT
        j = min(int(tau / 0.1 + 1e-9), nf - 2)
        al = min(max((tau - t[j]) / (t[j + 1] - t[j]), 0.0), 1.0)
        Ai = (1 - al) * A[j] + al * A[j + 1]
        Bi = (1 - al) * B[j] + al * B[j + 1]
        M = 0.5 * (Ai + Bi)
        dv = Bi - Ai
        dv = dv / np.linalg.norm(dv, axis=1)[:, None]
        Q = quat_from_z_to(dv)
        for i, mid in enumerate(mocap):
            d.mocap_pos[mid] = M[i]
            d.mocap_quat[mid] = Q[i]
        if k % sub == 0:
            fr = k // sub
            if fr < nf:
                rec[fr, 0:3] = d.xpos[m.body('box').id]
                rec[fr, 3:7] = d.xquat[m.body('box').id]
        mujoco.mj_step(m, d)
    return rec


def box_pose_corners(pos, quat_wxyz):
    from scipy.spatial.transform import Rotation as Rot
    qq = np.asarray(quat_wxyz, float)
    if np.linalg.norm(qq) < 1e-9:
        qq = np.array([1.0, 0, 0, 0])
    Rm = Rot.from_quat([qq[1], qq[2], qq[3], qq[0]]).as_matrix()
    return box_corners_local(DIMS) @ Rm.T + pos


def hand_occluder(robot, occ=OCC):
    """Per frame: convex hull of the palm corners and finger capsule end points, projected, dilated.
    Pixels inside it are hidden by the hand, so the visible box silhouette excludes them."""
    from scipy.spatial import ConvexHull
    hand = robot['hand']
    R = robot['hand_rot']
    xF, yF, zF = R[:, :, 0], R[:, :, 1], R[:, :, 2]
    C = hand + occ['hp'] * zF
    A, B, _ = hand_capsules(robot)
    w, v = occ['w'], occ['v']
    pts = [C + w * xF + v * yF, C + w * xF - v * yF, C - w * xF + v * yF, C - w * xF - v * yF, hand]
    P = np.concatenate([np.stack(pts, 1).reshape(len(hand), -1, 3),
                        A.reshape(len(hand), -1, 3), B.reshape(len(hand), -1, 3)], 1)
    k = int(occ['rho'])
    out = []
    for j in range(len(hand)):
        q, z = cam_proj(P[j])
        m = np.zeros((480, 640), np.uint8)
        if (z > 0.05).all():
            try:
                h = ConvexHull(q)
                cv2.fillPoly(m, [q[h.vertices].round().astype(np.int32)], 1)
            except Exception:
                pass
        if k > 0:
            m = cv2.dilate(m, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
        out.append(m > 0)
    return np.stack(out)


def warp_from_first(mask0, rec, j):
    q0, _ = cam_proj(box_pose_corners(rec[0, :3], rec[0, 3:7]))
    qj, _ = cam_proj(box_pose_corners(rec[j, :3], rec[j, 3:7]))
    H, _ = cv2.findHomography(q0.astype(np.float32), qj.astype(np.float32), 0)
    if H is None:
        return mask0
    return cv2.warpPerspective(mask0.astype(np.uint8), H, (640, 480), flags=cv2.INTER_NEAREST) > 0


def render_videos(out, inp, rec, masks, A, B, rad):
    first = cv2.imread(os.path.join(inp, 'first.png'))
    m0 = masks[0]
    bg = cv2.inpaint(first, cv2.dilate(m0.astype(np.uint8) * 255, np.ones((7, 7), np.uint8)), 5, cv2.INPAINT_TELEA)
    n = len(masks)
    tex = first
    # camera view
    w = cv2.VideoWriter(os.path.join(out, 'camera.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10, (640, 480))
    for j in range(n):
        frame = bg.copy()
        H_mask = masks[j]
        if H_mask.any():
            pos = rec[min(j, len(rec) - 1)]
            H_tex = warp_tex(first, rec, j)
            frame[H_mask] = H_tex[H_mask]
        draw_hand(frame, A, B, rad, j, cam_proj)
        w.write(frame)
    w.release()
    # novel view: the same scene turned 35 degrees about the vertical axis through the workspace
    from scipy.spatial.transform import Rotation as Rot
    Rn = Rot.from_euler('z', 35, degrees=True).as_matrix()
    pivot = np.array([0.4, 0.0, 0.1])

    def novel_proj(X):
        return cam_proj((X - pivot) @ Rn.T + pivot)

    w = cv2.VideoWriter(os.path.join(out, 'novel.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10, (640, 480))
    for j in range(n):
        frame = np.full((480, 640, 3), (200, 205, 210), np.uint8)
        cv2.rectangle(frame, (0, 380), (639, 479), (225, 225, 225), -1)
        q, z = novel_proj(box_pose_corners(rec[j, :3], rec[j, 3:7]))
        if np.isfinite(q).all() and (z > 0.05).all():
            m = hull_mask(q)
            frame[m] = (90, 140, 190)
        draw_hand(frame, A, B, rad, j, novel_proj)
        w.write(frame)
    w.release()


def warp_tex(first, rec, j):
    q0, _ = cam_proj(box_pose_corners(rec[0, :3], rec[0, 3:7]))
    qj, _ = cam_proj(box_pose_corners(rec[j, :3], rec[j, 3:7]))
    H, _ = cv2.findHomography(q0.astype(np.float32), qj.astype(np.float32), 0)
    if H is None:
        return first
    return cv2.warpPerspective(first, H, (640, 480))


def draw_hand(frame, A, B, rad, j, proj):
    for i in range(A.shape[1]):
        pa, za = proj(A[j, i:i + 1])
        pb, zb = proj(B[j, i:i + 1])
        if (za <= 0.05).any() or (zb <= 0.05).any():
            continue
        depth = 0.5 * (za[0] + zb[0])
        th = max(1, int(round(2 * rad[i] * F / depth)))
        cv2.line(frame, tuple(np.round(pa[0]).astype(int)), tuple(np.round(pb[0]).astype(int)), (235, 235, 235), th)


def static_masks(mask0, n):
    return np.repeat(mask0[None], n, 0)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    render = '--render' in sys.argv[1:]
    inp, out = args[0], args[1]
    os.makedirs(out, exist_ok=True)
    robot = dict(np.load(os.path.join(inp, 'robot.npz')))
    n = len(robot['t'])
    mask0 = cv2.imread(os.path.join(inp, 'mask_box.png'), cv2.IMREAD_GRAYSCALE) > 127
    masks = static_masks(mask0, n)
    rec = None
    try:
        pose = fit_start_pose(mask0)
        rec = run_physics(robot, pose)
        occ = hand_occluder(robot)
        masks = np.stack([warp_from_first(mask0, rec, j) & ~occ[j] for j in range(n)])
    except Exception as ex:  # keep the run valid if anything goes wrong
        print('physics failed, writing static silhouette:', ex, file=sys.stderr)
        rec = None
        masks = static_masks(mask0, n)
    np.savez_compressed(os.path.join(out, 'masks.npz'), box=masks.astype(bool))
    if render:
        try:
            if rec is None:
                raise RuntimeError('no simulation')
            A, B, rad = hand_capsules(robot)
            render_videos(out, inp, rec, masks, A, B, rad)
        except Exception as ex:
            print('render failed:', ex, file=sys.stderr)
            first = cv2.imread(os.path.join(inp, 'first.png'))
            for name in ['camera.mp4', 'novel.mp4']:
                w = cv2.VideoWriter(os.path.join(out, name), cv2.VideoWriter_fourcc(*'mp4v'), 10, (640, 480))
                for _ in range(n):
                    w.write(first)
                w.release()


if __name__ == '__main__':
    main()
