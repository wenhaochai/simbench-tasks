#!/usr/bin/env python
"""python sim.py IN OUT [--render] : physics simulation of the racket-and-ball scene (see NOTES.md)."""
import os
for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '1')
import sys
import time
import numpy as np
import cv2
import mujoco
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import model
from model import G, PHYS

W, H = 640, 480
RCAM, CCAM = np.array(G['Rcam']), np.array(G['Ccam'])        # columns: image right, image down, forward
F, CX, CY = G['f'], G['cx'], G['cy']
R0, RT, RB, TZ = G['R'], 0.0088 * G['R'] / 0.1, G['rb'], G['table_z']


def project(X, Rc=RCAM, Cc=CCAM, f=F):
    x = (np.asarray(X) - Cc) @ Rc
    return x[..., :2] / x[..., 2:] * f + [CX, CY], x[..., 2]


# ---------------------------------------------------------------- start state from the first frame
def racket_rest_pose(x, y, yaw):
    """pose of a racket lying on the table; yaw = direction from the handle to the head"""
    t = G['tilt'] * np.clip((G['edge'][1] - (y - 1.53 * R0 * np.sin(yaw))) / 0.01, 0, 1)   # thick grip: tilted when the grip is on the table, flat when it hangs over the edge
    R = model.rot([0, 0, 1], yaw) @ model.rot([0, 1, 0], t)
    return np.array([x, y, TZ + RT + np.sin(t) * R0]), R


def sample(img, u):
    return cv2.remap(img, u[:, 0].astype(np.float32)[None], u[:, 1].astype(np.float32)[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]


def fit_racket(im):
    b = im.astype(np.float32)
    D = np.clip((b[..., 0] - b[..., 2] - 22) / 20, 0, 1)          # pale blue plastic
    th = np.radians(np.arange(0, 360, 6)); rs = np.arange(0.76, 1.24, 0.03)
    rr, aa = [q.ravel() for q in np.meshgrid(rs, th, indexing='ij')]

    def rim(p, yaw):
        c, R = racket_rest_pose(p[0], p[1], yaw)
        loc = np.stack([rr * R0 * np.cos(aa), rr * R0 * np.sin(aa), np.full(len(rr), RT)], -1)
        w = loc @ R.T
        cc = 0.985 - 0.052 * (w[:, 0] / (rr * R0))
        lo, hi = cc - 0.0875, cc + 0.0875
        tmpl = np.clip((rr - lo) / .035 + .5, 0, 1) * np.clip((hi - rr) / .035 + .5, 0, 1)
        near = np.abs(np.angle(np.exp(1j * (aa - np.pi)))) < np.radians(50)
        return project(w + c)[0], tmpl, ~(near & (rr > 0.99))

    yaw0 = -1.33
    D5, D2 = cv2.GaussianBlur(D, (0, 0), 5), cv2.GaussianBlur(D, (0, 0), 1.5)
    best = None
    for x in np.arange(0.52, 0.78, 0.015):
        for y in np.arange(0.02, 0.30, 0.015):
            u, t, ok = rim((x, y), yaw0); e = np.abs(sample(D5, u) - t)[ok].mean()
            if best is None or e < best[0]:
                best = (e, x, y)
    p = np.array(best[1:])
    for Dm in (D5, D2):
        def fun(q):
            u, t, ok = rim(q, yaw0); return ((sample(Dm, u) - t) * ok)
        p = least_squares(fun, p, x_scale=[.01, .01], diff_step=1e-3, loss='soft_l1', f_scale=.3).x
    # heading from the nine screw holes on the rim and from the blue neck
    g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (0, 0), 0.8).astype(np.float32)
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    resp = np.minimum(cv2.GaussianBlur(np.minimum(bh, 40), (0, 0), 1.2), 25)
    da = np.radians(100 - 40 * np.arange(9))
    dots = np.stack([R0 * np.cos(da), R0 * np.sin(da), np.full(9, RT)], -1)
    neck = np.array([[-1.24, .15], [-1.24, -.15], [-1.12, .24], [-1.12, -.24], [-1.4, .05], [-1.4, -.05]]) * R0
    gap = np.array([[-1.2, 0.0], [-1.15, 0.03], [-1.15, -0.03]]) * R0

    def head(q):
        c, R = racket_rest_pose(*q)
        sc = sample(resp, project(dots @ R.T + c)[0]).sum() / 25
        inimg = lambda v: (v[:, 0] > 2)
        u = project(np.c_[neck, 0 * neck[:, 0]] @ R.T + c)[0]; v = sample(D2, u)[inimg(u)]
        u2 = project(np.c_[gap, 0 * gap[:, 0]] @ R.T + c)[0]; v2 = sample(D2, u2)[inimg(u2)]
        return sc + 2.0 * (v.mean() if len(v) else 0.5) - 1.0 * (v2.mean() if len(v2) else 0)
    yaws = np.radians(np.arange(-125, -30, 1.0))
    sc = [head((p[0], p[1], a)) - 0.8 * abs(a - yaw0) for a in yaws]
    q = np.array([p[0], p[1], yaws[int(np.argmax(sc))]])

    def total(q):                                                 # joint polish of x, y, heading
        u, t, ok = rim(q[:2], q[2]); return 25 * np.abs(sample(D2, u) - t)[ok].mean() - head(q)
    step = np.array([.003, .003, np.radians(1.)]); f = total(q)
    while step[0] > 2e-4:
        moved = False
        for k in range(3):
            for sg in (1, -1):
                z = q.copy(); z[k] += sg * step[k]; fz = total(z)
                if fz < f:
                    q, f, moved = z, fz, True
        if not moved:
            step /= 2
    return q


yy, xx = np.mgrid[0:H, 0:W]
DIR = np.stack([(xx - CX) / F, (yy - CY) / F, np.ones((H, W))], -1)
DIRW = DIR @ RCAM.T
DNORM = np.linalg.norm(DIR, axis=-1)


def ball_silhouette(P):
    c = (P - CCAM) @ RCAM; d2 = c @ c
    if c[2] <= RB:
        return np.zeros((H, W), bool)
    return (DIR @ c) / DNORM > np.sqrt(max(d2 - RB ** 2, 0))


def fit_ball(mask):
    """centre of the ball lying on the table whose outline has the centroid of the given mask"""
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    tgt = np.argwhere(m if m.any() else mask).mean(0)[::-1]; uv = tgt.copy()
    for _ in range(6):
        d = RCAM @ np.array([(uv[0] - CX) / F, (uv[1] - CY) / F, 1.]); P = CCAM + d * (TZ + RB - CCAM[2]) / d[2]
        uv = uv + (tgt - np.argwhere(ball_silhouette(P)).mean(0)[::-1])
    return P


# ---------------------------------------------------------------- recorded robot motion
def unsmooth(x, k):
    """optional inverse of a low-pass filter on the recorded robot motion (k in squared frames, one constant for every clip);
    it did not help when the start state was disturbed, so phys.json has k = 0 and the recorded motion is used as it is"""
    x = np.asarray(x, float)
    if len(x) < 3 or k == 0:
        return x
    d = np.zeros_like(x); d[1:-1] = x[2:] - 2 * x[1:-1] + x[:-2]; return x - k * d


class Robot:
    """interpolates the recorded wrist poses and finger angles; wrists are moved exactly, fingers by torque-limited servos"""

    def __init__(self, rob, ph):
        self.t = t = np.asarray(rob['t'], float) - float(rob['t'][0]); A = np.array(G['A']); lag = ph['lag']
        self.end = t[-1]; self.pos, self.rot, self.fin = {}, {}, {}
        self.lag = lag
        tt = t if len(t) > 1 else np.array([0., 1.])
        dup = (lambda a: a if len(t) > 1 else np.repeat(a, 2, 0))
        for sd in ('left', 'right'):
            p = np.asarray(rob['hand_' + sd], float) @ A.T
            Rm = Rotation.from_matrix(A) * Rotation.from_euler('xyz', np.asarray(rob['hand_rot_' + sd], float))
            q = Rm.as_quat()
            for i in range(1, len(q)):
                if q[i] @ q[i - 1] < 0:
                    q[i] *= -1
            k, kf = ph['sharp_' + sd], ph['sharp_f_' + sd]; p, q, fi = unsmooth(p, k), unsmooth(q, k), unsmooth(rob['fingers_' + sd], kf)
            self.pos[sd] = PchipInterpolator(tt, dup(p)); self.rot[sd] = PchipInterpolator(tt, dup(q))
            self.fin[sd] = PchipInterpolator(tt, dup(model.joint_targets(fi, sd, ph)))

    def sample(self, sd, times):
        ts = np.clip(times + self.lag, 0, self.end)
        p = self.pos[sd](ts); q = self.rot[sd](ts); q = q / np.linalg.norm(q, axis=1, keepdims=True)
        R = Rotation.from_quat(q); dt = times[1] - times[0]
        v = np.gradient(p, dt, axis=0); w = np.zeros_like(p)
        w[:-1] = (R[:-1].inv() * R[1:]).as_rotvec() / dt           # body-frame angular velocity (MuJoCo free joint)
        return p, q[:, [3, 0, 1, 2]], v, w, self.fin[sd](ts)


def simulate(rob, racket, ball, ph=PHYS, record_contacts=False):
    m = mujoco.MjModel.from_xml_string(model.build_xml(ph)); d = mujoco.MjData(m)
    rb = Robot(rob, ph); dt = m.opt.timestep; settle = 0.25
    fps_t = rb.t; n = int(round(fps_t[-1] / dt)) + 2; times = np.arange(n) * dt
    tr = {sd: rb.sample(sd, times) for sd in ('left', 'right')}
    jid = lambda nme: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nme)
    adr = {sd: (m.jnt_qposadr[jid(sd[0] + 'H')], m.jnt_dofadr[jid(sd[0] + 'H')]) for sd in tr}
    anames = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
    aidx = {sd: [i for i, a in enumerate(anames) if a[0] == sd[0]] for sd in tr}
    jq = {sd: [m.jnt_qposadr[jid(anames[i])] for i in aidx[sd]] for sd in tr}
    qr, qb = m.jnt_qposadr[jid('racket')], m.jnt_qposadr[jid('ball')]
    c, R = racket_rest_pose(*racket)
    d.qpos[qr:qr + 3] = c; d.qpos[qr + 3:qr + 7] = model.quat(R)
    d.qpos[qb:qb + 3] = ball; d.qpos[qb + 3:qb + 7] = [1, 0, 0, 0]
    for sd in tr:
        d.qpos[jq[sd]] = tr[sd][4][0]

    # one row of prescribed robot state per step: wrist pose and velocity, finger servo targets
    iq = np.concatenate([np.arange(adr[sd][0], adr[sd][0] + 7) for sd in tr]); iv = np.concatenate([np.arange(adr[sd][1], adr[sd][1] + 6) for sd in tr])
    iu = np.concatenate([aidx[sd] for sd in tr])
    QP = np.hstack([np.hstack([tr[sd][0], tr[sd][1]]) for sd in tr]); QV = np.hstack([np.hstack([tr[sd][2], tr[sd][3]]) for sd in tr])
    U = np.hstack([tr[sd][4] for sd in tr]); qpos, qvel, ctrl, step = d.qpos, d.qvel, d.ctrl, mujoco.mj_step

    def drive(k, moving=True):
        qpos[iq] = QP[k]; qvel[iv] = QV[k] if moving else 0; ctrl[iu] = U[k]
    for _ in range(int(settle / dt)):                              # let things come to rest before the clip starts
        drive(0, False); mujoco.mj_step(m, d)
    frames = np.clip(np.round(fps_t / dt).astype(int), 0, n - 1); out = []; con = []; nf = 0
    for k in range(n):
        while nf < len(frames) and frames[nf] == k:
            drive(k); mujoco.mj_forward(m, d); out.append(d.qpos.copy()); nf += 1
            if record_contacts:
                con.append([(mujoco.mj_id2name(m, 5, int(c.geom1)), mujoco.mj_id2name(m, 5, int(c.geom2))) for c in d.contact[:d.ncon]])
        qpos[iq] = QP[k]; qvel[iv] = QV[k]; ctrl[iu] = U[k]; step(m, d)
    while len(out) < len(fps_t):
        out.append(d.qpos.copy())
    return m, d, np.array(out), (con if record_contacts else None)


# ---------------------------------------------------------------- what the camera sees of the ball
def ball_masks(m, d, Q):
    qb = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'ball')]
    gb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'ball'); net = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'net')
    grp = m.geom_group[net]; m.geom_group[net] = 5                 # the net is see-through
    group = np.array([1, 1, 1, 0, 1, 0], np.uint8); out = np.zeros((len(Q), H, W), bool)
    for i, q in enumerate(Q):
        s = ball_silhouette(q[qb:qb + 3])
        if not s.any():
            continue
        d.qpos[:] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        v = DIRW[s]; v = v / np.linalg.norm(v, axis=1, keepdims=True); n = len(v)
        gid = np.full(n, -1, np.int32); dist = np.zeros(n)
        mujoco.mj_multiRay(m, d, CCAM, v.ravel(), group, True, -1, gid, dist, None, n, 10.)
        t = np.zeros((H, W), bool); t[s] = (gid == gb) | (gid == -1); out[i] = t
    m.geom_group[net] = grp
    return out


def main(argv):
    t0 = time.time(); inp, outp = argv[1], argv[2]; os.makedirs(outp, exist_ok=True)
    im = cv2.imread(os.path.join(inp, 'first.png')); mask = cv2.imread(os.path.join(inp, 'mask_ball.png'), 0) > 127
    z = np.load(os.path.join(inp, 'robot.npz')); rob = {k: z[k] for k in z.files}
    racket = fit_racket(im); ball = fit_ball(mask)
    m, d, Q, _ = simulate(rob, racket, ball)
    np.savez_compressed(os.path.join(outp, 'masks.npz'), ball=ball_masks(m, d, Q))
    if '--render' in argv:
        import render
        render.render_all(m, d, Q, im, mask, racket, ball, outp, rob, t0=t0)


if __name__ == '__main__':
    main(sys.argv)
