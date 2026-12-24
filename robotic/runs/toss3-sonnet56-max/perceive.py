"""Start state from the first frame: pose of the red cube (from its mask) and of the black cube (if present)."""
import numpy as np
import cv2
from scipy.optimize import least_squares
import model as M
import render as Rd


def _corners(x, y, yaw, size):
    h = size / 2
    b = np.array([[a, c, d] for a in (-h, h) for c in (-h, h) for d in (-h, h)])
    cs, sn = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[cs, -sn, 0], [sn, cs, 0], [0, 0, 1]])
    return b @ Rz.T + [x, y, M.TABLE_Z + h]


def _hull(uv):
    h = uv[cv2.convexHull(uv.astype(np.float32), returnPoints=False).ravel()]
    a = np.sum(h[:, 0] * np.roll(h[:, 1], -1) - np.roll(h[:, 0], -1) * h[:, 1])
    return h if a > 0 else h[::-1]


def _sdf(p, h):
    e = np.roll(h, -1, 0) - h
    n = np.c_[e[:, 1], -e[:, 0]]
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
    return ((p[:, None, :] - h[None]) * n[None]).sum(2).max(1)


def robot_silhouette(robot, joints0, jaw0):
    img = np.zeros((M.H, M.W), np.uint8)
    T = M.fk(joints0)
    for p in robot:
        R, t = M.piece_pose(p, T, jaw0)
        w = p.v @ R.T + t
        if ((w - Rd.CAM_POS) @ Rd.CAM_R[2]).min() < 0.02:
            continue
        uv = np.clip(Rd.project(w), -2000, 2000)
        cv2.fillConvexPoly(img, np.round(_hull(uv)).astype(np.int32), 1)
    return img.astype(bool)


def fit_cube(mask, size, occluders=None, hidden=None):
    """Pose (x, y, yaw) of a cube standing on the table whose visible silhouette is `mask`."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    big = max(len(c) for c in cs)
    pts = np.concatenate([c.reshape(-1, 2) for c in cs if len(c) >= 0.25 * big])   # a finger may split the mask
    keep = (pts[:, 0] > 1) & (pts[:, 0] < M.W - 2) & (pts[:, 1] > 1) & (pts[:, 1] < M.H - 2)
    if hidden is not None:                      # contour that runs along the robot says nothing about the cube
        near = cv2.dilate(hidden.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        keep &= ~near[pts[:, 1], pts[:, 0]]
    if keep.sum() < 12:
        keep = np.ones(len(pts), bool)
    pts = pts[keep].astype(float)
    pts = pts[np.linspace(0, len(pts) - 1, min(len(pts), 160)).astype(int)]

    ys, xs = np.nonzero(mask)
    ray = Rd.RAYS[int(round(ys.mean())), int(round(xs.mean()))]
    s = (M.TABLE_Z + size / 2 - Rd.CAM_POS[2]) / ray[2]
    if not 0 < s < 3:
        s = 0.55
    x0, y0 = (Rd.CAM_POS + s * ray)[:2]

    def res(q):
        h = _hull(Rd.project(_corners(q[0], q[1], q[2], size)))
        return (_sdf(pts, h) + 0.5) * 0.35

    cube = M.cube_piece(size)
    best = None
    for yaw in np.arange(6) * np.pi / 12:
        so = least_squares(res, [x0, y0, yaw], loss='soft_l1', x_scale=[.01, .01, .2], max_nfev=40)
        pose = M.yaw_pose(so.x[0], so.x[1], so.x[2], size)
        r = Rd.cube_mask(cube, pose, occluders or [])
        iou = (r & mask).sum() / max((r | mask).sum(), 1)
        score = iou - 0.002 * so.cost
        if best is None or score > best[0]:
            best = (score, so.x, iou)
    q = best[1].copy()
    q[2] = np.mod(q[2], np.pi / 2)
    return q, best[2]


def find_black_cube(img, exclude):
    """Mask of the black cube on the table, or None."""
    V = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2]
    ex = cv2.dilate(exclude.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
    for thr in (55, 70):
        m = ((V < thr) & ~ex).astype(np.uint8)
        m[:275] = 0
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        cands = []
        for i in range(1, n):
            a, w, h = st[i, cv2.CC_STAT_AREA], st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
            touches = st[i, cv2.CC_STAT_LEFT] + w >= M.W - 1
            if a > (90 if touches else 180) and w < 120 and h < 120 and a > 0.55 * w * h and w < 2.2 * h + 8 and h < 2.2 * w + 8:
                cands.append((a, i))
        for a, i in sorted(cands, reverse=True):
            mask = lab == i
            q, iou = fit_cube(mask, M.BLACK_SIZE)
            if iou > 0.6 and q[1] < -0.27:          # out on the table, in front of the arm
                return mask, q, iou
    return None


def start_state(img, mask_cube, joints0, gripper0):
    """Returns red (x, y, yaw), its silhouette IoU, black (x, y, yaw) or None, black mask or None."""
    robot = M.pieces()
    th = float(M.jaw_angle(gripper0))
    T = M.fk(joints0)
    occ = [(p, *M.piece_pose(p, T, th)) for p in robot]
    sil = robot_silhouette(robot, joints0, th)
    black = find_black_cube(img, sil | mask_cube)
    hidden = sil.copy()
    if black is not None:
        bmask, q = black[0], black[1]
        pose = M.yaw_pose(q[0], q[1], q[2], M.BLACK_SIZE)
        occ.append((M.cube_piece(M.BLACK_SIZE, M.BLACK), Rd.quat2mat(pose[3:]), pose[:3]))
        hidden |= bmask
    red, iou = fit_cube(mask_cube, M.RED_SIZE, occ, hidden=hidden & ~mask_cube)
    return red, iou, (None if black is None else black[1]), (None if black is None else black[0])
