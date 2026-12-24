#!/usr/bin/env python3
"""Bead simulator (see NOTES.md).

The beads are particles in image coordinates. Each brush is a short, rigid,
moving segment (a capsule) whose tip follows the recorded hand pose through
a per-arm camera projection. Particles collide with each other and with the
brushes, and lose speed to table friction. Nothing is moved by rule.
"""
import os
import sys

import cv2
import numpy as np
from scipy.spatial import cKDTree

# Per-arm projection (arm frame xyz -> image u,v,w), fitted on the dev videos.
# Arm 0 = left, arm 1 = right.
P_ARM = np.array([[[0.19039285054350844, -0.38074025010617846, -0.3761031351699817, 0.030614484658603905], [-0.32644283020235276, 0.19072144263252847, -0.664076623839696, 0.30404925140439376], [0.002149479281076696, 0.0016157069257592804, -0.0020638313551596104, 0.0013489274376300678]], [[0.19418730585703395, -0.5762843330209713, -0.1138660646955546, 0.2640826027576971], [-0.3424661858390787, -0.033618564595259665, -0.6012050707173621, 0.2600256850987886], [0.001739193958065157, -0.0007109915903848371, -0.0018869998932392977, 0.0011289910504193837]]])
# Gripper reference point and brush tip, as offsets in the hand frame (m).
OFF = np.array([[0.007239322931969926, -0.025209886643579697, 0.08873967203898807], [-0.005684956206440326, 0.01638763492501399, 0.11560379599769037]])
TIP = np.array([[0.0389112128540115, -0.009899075423267819, 0.18527168309957157], [0.040733265934840855, 0.012766723997485838, 0.23765249593524188]])
# Table height in each arm's frame (m): the lowest brush-tip height reached.
ZTAB = np.array([0.055, 0.007])

DEF = dict(rb=1.0, rw=1.5, W=22.0, h=0.01, gam=2.0, nsub=8, lag=0.0, af=0.0, iters=3,
           sig=1.3, tau=0.06, xsph=0.0, sh=[[0.0, -12.0], [0.0, -12.0]])
NAMES = ['left', 'right']
N_PX = 224


def project(P, X):
    q = X @ P[:, :3].T + P[:, 3]
    return q[..., :2] / q[..., 2:3]


def interp_rows(t, tq, arr):
    flat = arr.reshape(len(arr), -1)
    out = np.stack([np.interp(tq, t, flat[:, j]) for j in range(flat.shape[1])], axis=-1)
    return out.reshape((len(tq),) + arr.shape[1:])


def brush_segments(robot, tq, prm):
    """Endpoints (image px) of each brush at times tq, and contact flags."""
    t = robot['t'] - robot['t'][0]
    n = len(tq)
    segs = np.zeros((n, 2, 2, 2))
    act = np.zeros((n, 2), bool)
    for k, name in enumerate(NAMES):
        H = interp_rows(t, tq, robot['hand_' + name])
        R = interp_rows(t, tq, robot['hand_rot_' + name])
        tip3 = H + np.einsum('nij,j->ni', R, TIP[k])
        org3 = H + np.einsum('nij,j->ni', R, OFF[k])
        tipimg = project(P_ARM[k], np.c_[tip3[:, :2], np.full(n, ZTAB[k])])
        tipimg = tipimg + np.asarray(prm.get('sh', [[0, 0], [0, 0]]))[k]
        orgimg = project(P_ARM[k], org3)
        a = tipimg - orgimg
        a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
        nrm = np.c_[-a[:, 1], a[:, 0]]
        segs[:, k, 0] = tipimg + 0.5 * prm['W'] * nrm
        segs[:, k, 1] = tipimg - 0.5 * prm['W'] * nrm
        act[:, k] = tip3[:, 2] < ZTAB[k] + prm['h']
    segs = np.clip(np.nan_to_num(segs, nan=0.0, posinf=1e4, neginf=-1e4), -1e4, 1e4)
    return segs, act


def render(pos, sig=1.0, tau=0.12):
    """Silhouette: smoothed bead density (each bead spreads mass 1) thresholded at tau."""
    h = np.zeros((N_PX, N_PX), np.float32)
    xi = np.round(pos[:, 0]).astype(int)
    yi = np.round(pos[:, 1]).astype(int)
    ok = (xi >= 0) & (xi < N_PX) & (yi >= 0) & (yi < N_PX)
    np.add.at(h, (yi[ok], xi[ok]), 1.0)
    d = cv2.GaussianBlur(h, (0, 0), sig)
    return d > tau


def initial_particles(mask):
    ys, xs = np.nonzero(mask)
    keep = (xs % 2 == 0) & (ys % 2 == 0)
    return np.c_[xs[keep], ys[keep]].astype(float)


def simulate(first_mask, robot, prm=DEF):
    """Run the particle simulation; returns bool (len(t), 224, 224)."""
    rb, rw = prm['rb'], prm['rw']
    nsub, gam = prm['nsub'], prm['gam']
    af, iters = prm.get('af', 0.0), prm.get('iters', 3)
    xsph = prm.get('xsph', 0.0)
    t = robot['t'] - robot['t'][0]
    T = len(t)
    # substep times (uniform within each frame interval), evaluated mid-step
    starts = []
    for k in range(T - 1):
        starts.append(t[k] + (t[k + 1] - t[k]) * (np.arange(nsub) + 0.5) / nsub)
    tq = np.concatenate(starts) + prm['lag'] if T > 1 else np.zeros(0)
    segs, act = brush_segments(robot, np.clip(tq, t[0], t[-1]), prm)
    pos = initial_particles(first_mask)
    vel = np.zeros_like(pos)
    out = np.zeros((T, N_PX, N_PX), bool)
    out[0] = render(pos, prm['sig'], prm['tau'])
    dt = (t[1] - t[0]) / nsub if T > 1 else 0.1
    s = 0
    for k in range(T - 1):
        for j in range(nsub):
            pred = pos + vel * dt
            for _ in range(iters):
                if len(pred) > 1:
                    tree = cKDTree(pred)
                    pr = tree.query_pairs(2 * rb, output_type='ndarray')
                    if len(pr):
                        d = pred[pr[:, 1]] - pred[pr[:, 0]]
                        dist = np.linalg.norm(d, axis=1) + 1e-9
                        ov = 2 * rb - dist
                        m = ov > 0
                        if m.any():
                            corr = (0.5 * ov[m] / dist[m])[:, None] * d[m]
                            np.add.at(pred, pr[m, 0], -corr)
                            np.add.at(pred, pr[m, 1], corr)
                for kk in range(2):
                    if not act[s, kk]:
                        continue
                    A, B = segs[s, kk, 0], segs[s, kk, 1]
                    seg = B - A
                    L2 = seg @ seg + 1e-9
                    u = np.clip(((pred - A) @ seg) / L2, 0.0, 1.0)
                    closest = A + u[:, None] * seg
                    d = pred - closest
                    dist = np.linalg.norm(d, axis=1)
                    R_ = rb + rw
                    m = dist < R_
                    if m.any():
                        nn = d[m] / np.maximum(dist[m], 1e-9)[:, None]
                        bad = dist[m] < 1e-9
                        nn[bad] = np.array([-seg[1], seg[0]]) / np.sqrt(L2)
                        pred[m] = closest[m] + nn * R_
            vel = (pred - pos) / dt
            if xsph > 0 and len(pos) > 1:
                rv = 2.5 * rb
                pr = cKDTree(pred).query_pairs(rv, output_type='ndarray')
                if len(pr):
                    r_ = np.linalg.norm(pred[pr[:, 1]] - pred[pr[:, 0]], axis=1)
                    w = np.clip(1.0 - r_ / rv, 0.0, None)
                    dv = (vel[pr[:, 1]] - vel[pr[:, 0]]) * w[:, None]
                    acc = np.zeros_like(vel)
                    np.add.at(acc, pr[:, 0], dv)
                    np.add.at(acc, pr[:, 1], -dv)
                    vel = vel + xsph * acc
            pos = pred
            vel *= np.exp(-gam * dt)
            sp = np.linalg.norm(vel, axis=1)
            vel *= (np.maximum(sp - af * dt, 0.0) / np.maximum(sp, 1e-9))[:, None]
            s += 1
        out[k + 1] = render(pos, prm['sig'], prm['tau'])
    return out


def write_video(path, frames_rgb, fps=10):
    import imageio_ffmpeg
    h, w = frames_rgb[0].shape[:2]
    wr = imageio_ffmpeg.write_frames(path, (w, h), fps=fps, codec='libx264',
                                     pix_fmt_in='rgb24', pix_fmt_out='yuv420p',
                                     macro_block_size=1)
    wr.send(None)
    for f in frames_rgb:
        wr.send(np.ascontiguousarray(f, dtype=np.uint8))
    wr.close()


def draw_camera(bg_bgr, beads, segs, act, orgs):
    """Background (first frame, beads removed) + predicted beads + arms and brushes.

    The arm is a dark stub running out of the frame from the gripper point, the
    gripper is a yellow dot, and the brush shaft is always drawn (the camera sees a
    lifted brush too); the bristle edge is highlighted only while it touches."""
    img = bg_bgr.copy()
    img[beads] = (40, 40, 215)
    for k in range(2):
        org = orgs[k]
        tip = segs[k].mean(0)
        if not (-5 <= org[0] <= N_PX + 5 and -5 <= org[1] <= N_PX + 5):
            continue  # arm out of view (e.g. at home): draw nothing for it
        d = org - tip
        d = d / (np.linalg.norm(d) + 1e-9)
        far = org + 90.0 * d
        cv2.line(img, tuple(int(round(v)) for v in org), tuple(int(round(v)) for v in far),
                 (25, 25, 25), 9)
        cv2.line(img, tuple(int(round(v)) for v in org), tuple(int(round(v)) for v in tip),
                 (235, 240, 245), 6)
        if act[k]:
            cv2.line(img, tuple(int(round(v)) for v in segs[k, 0]),
                     tuple(int(round(v)) for v in segs[k, 1]), (120, 200, 255), 3)
        cv2.circle(img, tuple(int(round(v)) for v in org), 4, (0, 215, 255), -1)
    return img


def write_views(IN, OUT, robot, masks, prm=DEF):
    """camera.mp4: the scene as the camera sees it; novel.mp4: same frames, oblique view."""
    first = cv2.imread(os.path.join(IN, 'first.png'), cv2.IMREAD_COLOR)
    mb = cv2.imread(os.path.join(IN, 'mask_beads.png'), cv2.IMREAD_GRAYSCALE) > 127
    ring = cv2.dilate(mb.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & ~mb
    table_col = np.median(first[ring].reshape(-1, 3), axis=0) if ring.any() else np.array([120, 150, 40])
    bg = first.copy()
    bg[mb] = table_col.astype(np.uint8)
    t = robot['t'] - robot['t'][0]
    segs, act = brush_segments(robot, t, prm)
    orgs = np.zeros((len(t), 2, 2))
    for k, name in enumerate(NAMES):
        H = interp_rows(t, t, robot['hand_' + name])
        R = interp_rows(t, t, robot['hand_rot_' + name])
        orgs[:, k] = project(P_ARM[k], H + np.einsum('nij,j->ni', R, OFF[k]))
    cam, nov = [], []
    # oblique view: the table seen from a different side (a perspective warp)
    src_q = np.float32([[0, 0], [N_PX - 1, 0], [N_PX - 1, N_PX - 1], [0, N_PX - 1]])
    dst_q = np.float32([[28, 34], [200, 12], [N_PX + 14, N_PX - 6], [-6, N_PX - 2]])
    M = cv2.getPerspectiveTransform(src_q, dst_q)
    for i in range(len(t)):
        fr = draw_camera(bg, masks[i], segs[i], act[i], orgs[i])
        cam.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        warped = cv2.warpPerspective(fr, M, (N_PX, N_PX), borderValue=(40, 150, 150))
        nov.append(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB))
    write_video(os.path.join(OUT, 'camera.mp4'), cam)
    write_video(os.path.join(OUT, 'novel.mp4'), nov)


def main(argv):
    args = [a for a in argv if not a.startswith('--')]
    do_render = '--render' in argv
    IN, OUT = args[0], args[1]
    os.makedirs(OUT, exist_ok=True)
    first = cv2.imread(os.path.join(IN, 'mask_beads.png'), cv2.IMREAD_GRAYSCALE) > 127
    r = np.load(os.path.join(IN, 'robot.npz'))
    robot = {k: r[k] for k in r.files}
    masks = simulate(first, robot, DEF)
    np.savez(os.path.join(OUT, 'masks.npz'), beads=masks)
    if do_render:
        write_views(IN, OUT, robot, masks, DEF)


if __name__ == '__main__':
    main(sys.argv[1:])
