#!/usr/bin/env python
"""Simulator of the block-grasping scene.  python sim.py IN OUT [--render]
World = robot frame, 1 unit = 0.1 m, z up. MuJoCo works in metres (unit*0.1)."""
import sys, os
import numpy as np
import cv2
import mujoco

cv2.setNumThreads(1)

# ---------------- calibrated camera and scene (fitted on the dev video) ----------------
CAM_R = np.array([[0.99986919, -0.01601069, 0.00229502],
                  [-0.00582117, -0.4885983, -0.87248943],
                  [0.0150905, 0.87236194, -0.48862759]])
CAM_T = np.array([-4.30923683, -0.02592313, 8.87355734])
CAM_F = 316.64

P = dict(
    table=-0.09, H=0.54, r=0.203,           # block: hexagonal prism
    finger_a=0.07, finger_k=0.50,          # finger centre |u| = a + k*opening/10
    finger_t=0.07, finger_d=0.70,           # contact box of a finger (fitted to the push)           # thickness (u), depth (v)
    tip=-0.09, finger_top=0.36, finger_v=-0.15,
    vis_d=0.24, vis_t=0.09,                 # finger as drawn
    mu=0.7,
    held_u=-0.015, held_vlo=-0.16, held_vhi=0.0, held_dz=-0.03,
    hold_min=2.6, hold_max=4.6,             # opening at which fingers stall on the block
)


class Camera:
    def __init__(self, R=CAM_R, t=CAM_T, f=CAM_F, size=224, scale=1):
        self.R, self.t = R, t
        self.f, self.c, self.size = f * scale, size * scale / 2, size * scale

    def to_cam(self, X):
        return X @ self.R.T + self.t

    def project(self, X):
        Xc = self.to_cam(np.atleast_2d(X))
        return self.f * Xc[:, :2] / Xc[:, 2:] + self.c

    @property
    def pos(self):
        return -self.R.T @ self.t

    def rays(self):
        v, u = np.mgrid[0:self.size, 0:self.size] + 0.5
        d = np.stack([(u - self.c) / self.f, (v - self.c) / self.f, np.ones_like(u)], -1)
        return d @ self.R

    @staticmethod
    def look_at(pos, target, f, size=224, scale=1):
        fw = target - pos
        fw = fw / np.linalg.norm(fw)
        rt = np.cross(fw, [0, 0, 1.0])
        rt /= np.linalg.norm(rt)
        R = np.stack([rt, np.cross(fw, rt), fw])
        return Camera(R, -R @ pos, f, size, scale)


# ---------------- meshes ----------------
def box(lo, hi):
    lo, hi = np.array(lo, float), np.array(hi, float)
    V = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return V, [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]


def prism(profile_xy, z0, z1):
    n = len(profile_xy)
    V = np.array([[x, y, z] for z in (z0, z1) for x, y in profile_xy])
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [(i, j, j + n), (i, j + n, i + n)]
    for i in range(1, n - 1):
        F += [(0, i + 1, i), (n, n + i, n + i + 1)]
    return V, F


def tube(a, b, rad, n=14):
    a, b = np.array(a, float), np.array(b, float)
    d = b - a
    d /= np.linalg.norm(d) + 1e-9
    e = np.cross(d, [0.3, 0.9, 0.1])
    e /= np.linalg.norm(e)
    g = np.cross(d, e)
    ring = [rad * (np.cos(t) * e + np.sin(t) * g) for t in np.linspace(0, 2 * np.pi, n, endpoint=False)]
    V = np.array([a + q for q in ring] + [b + q for q in ring])
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [(i, j, j + n), (i, j + n, i + n)]
    for i in range(1, n - 1):
        F += [(0, i, i + 1), (n, n + i + 1, n + i)]
    return V, F


def hexagon(r, yaw):
    return [(r * np.cos(yaw + k * np.pi / 3), r * np.sin(yaw + k * np.pi / 3)) for k in range(6)]


# colours are BGR
WHITE, SILVER, BLACK, METAL, DARK = (246, 249, 248), (190, 188, 180), (22, 22, 22), (170, 170, 165), (40, 40, 40)


def gripper_meshes(s, arm=True):
    """Parts of the robot for one state row: list of (vertices, faces, colour, emissive)."""
    p, op = s[:3], s[6] / 10
    out = []

    def add(m, col, shade=1.0):
        out.append((m[0] + p, m[1], col, shade))
    fu = P['finger_a'] + P['finger_k'] * op
    ht = P['vis_t'] / 2
    hd = P['vis_d'] / 2
    v0 = 0.0
    for sg in (-1, 1):
        u = sg * fu
        add(box((u - ht, v0 - hd, P['tip']), (u + ht, v0 + hd, P['finger_top'])), BLACK)
        # bright metal edge of the finger, facing the camera
        add(box((u - 0.022, v0 - hd - 0.012, P['tip'] + 0.08), (u + 0.022, v0 - hd, P['finger_top'])), METAL, 0.2)
        # carrier and linkage
        c0, c1 = sg * (fu - 0.11), sg * (fu + 0.16)
        add(box((min(c0, c1), -0.14, P['finger_top']), (max(c0, c1), 0.14, 0.57)), BLACK)
        add(tube((sg * (0.12 + 0.3 * op), -0.05, 0.50), (sg * 0.30, -0.02, 0.80), 0.07, 8), BLACK)
        for uu, zz in ((fu - 0.06, 0.38), (fu + 0.11, 0.52)):
            add(tube((sg * uu, -0.14, zz), (sg * uu, -0.17, zz), 0.028, 6), METAL, 0.3)
    add(box((-0.30, -0.10, 0.55), (0.30, 0.25, 0.72)), BLACK)
    # white housing: rounded outline in the u-z plane
    outline = [(-0.37, 0.66), (0.37, 0.66), (0.43, 0.73), (0.44, 1.08), (0.39, 1.33), (0.33, 1.38),
               (-0.33, 1.38), (-0.39, 1.33), (-0.44, 1.08), (-0.43, 0.73)]
    V, F = prism(outline, -0.07, 0.45)
    add((V[:, [0, 2, 1]], [f[::-1] for f in F]), WHITE, 0.12)
    for sg in (-1, 1):
        for uu, zz in ((0.34, 1.29), (0.42, 1.10), (0.42, 0.76)):
            add(tube((sg * uu * 0.92, -0.07, zz), (sg * uu * 0.92, -0.085, zz), 0.022, 6), DARK, 0)
    add(tube((0, 0.14, 1.36), (0, 0.14, 1.46), 0.27), DARK)
    add(tube((0, 0.14, 1.44), (0, 0.14, 1.72), 0.34, 20), SILVER, 0.8)
    add(tube((0, 0.14, 1.73), (0, 0.14, 1.95), 0.35, 20), SILVER, 0.6)
    add(tube((-0.35, 0.05, 1.63), (-0.47, 0.02, 1.63), 0.06, 8), WHITE, 0.3)
    if arm:
        w0 = np.array([p[0], p[1] + 0.14, p[2] + 1.95])
        w1 = w0 + [0, 0, 0.75]
        base = np.array([0.0, 0.3, 2.7])
        el = np.array([w1[0] - 0.85, w1[1] + 0.2, w1[2] + 0.05])
        up = el * 0.5 + base * 0.5 + [-0.3, 0.2, 1.5]
        for a, b, rad in ((w0, w1, 0.36), (w1, el, 0.36), (el, up, 0.34), (up, base, 0.4), (base, (0, 0.3, P['table']), 0.55)):
            V, F = tube(a, b, rad, 16)
            out.append((V, F, WHITE, 0.15))
        for q, rad in ((w1, 0.40), (el, 0.40), (up, 0.44), (base, 0.55)):
            V, F = tube(q - np.array([0, 0.38, 0]), q + np.array([0, 0.38, 0]), rad, 18)
            out.append((V, F, WHITE, 0.15))
    return out


def block_mesh(pos, quat, yaw_shape=0.0):
    V, F = prism(hexagon(P['r'], yaw_shape), -P['H'] / 2, P['H'] / 2)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, quat)
    return V @ R.reshape(3, 3).T + pos, F


# ---------------- rasteriser ----------------
LIGHT = np.array([0.15, -0.45, 0.88])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def raster(cam, meshes, img, zbuf, ids=None):
    """z-buffer triangles. meshes: (V, F, colour, shade[, id])."""
    n = cam.size
    for m in meshes:
        V, F, col, shade = m[:4]
        tag = m[4] if len(m) > 4 else 0
        Xc = cam.to_cam(V)
        if (Xc[:, 2] < 0.2).any():
            continue
        uv = cam.f * Xc[:, :2] / Xc[:, 2:] + cam.c - 0.5
        iz = 1 / Xc[:, 2]
        centre = V.mean(0)
        for f in F:
            a, b, c = uv[f[0]], uv[f[1]], uv[f[2]]
            x0 = max(int(np.ceil(min(a[0], b[0], c[0]))), 0)
            x1 = min(int(max(a[0], b[0], c[0])) + 1, n)
            y0 = max(int(np.ceil(min(a[1], b[1], c[1]))), 0)
            y1 = min(int(max(a[1], b[1], c[1])) + 1, n)
            if x1 <= x0 or y1 <= y0:
                continue
            den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            if abs(den) < 1e-9:
                continue
            xs = np.arange(x0, x1) - c[0]
            ys = (np.arange(y0, y1) - c[1])[:, None]
            l0 = ((b[1] - c[1]) * xs + (c[0] - b[0]) * ys) / den
            l1 = ((c[1] - a[1]) * xs + (a[0] - c[0]) * ys) / den
            l2 = 1 - l0 - l1
            z = l0 * iz[f[0]] + l1 * iz[f[1]] + l2 * iz[f[2]]
            sub = zbuf[y0:y1, x0:x1]
            hit = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6) & (z > sub)
            if not hit.any():
                continue
            sub[hit] = z[hit]
            if img is not None:
                nrm = np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])
                nrm /= np.linalg.norm(nrm) + 1e-12
                if nrm @ (V[f[0]] - centre) < 0:
                    nrm = -nrm
                k = 1 - 0.55 * min(shade, 1) * (1 - max(nrm @ LIGHT, 0))
                img[y0:y1, x0:x1][hit] = np.clip(np.array(col) * k, 0, 255)
            if ids is not None:
                ids[y0:y1, x0:x1][hit] = tag


def block_visible(cam, s, pos, quat, yaw_shape, out_size=224):
    """Visible part of the block in the recorded camera, at out_size."""
    zbuf = np.zeros((cam.size, cam.size))
    ids = np.zeros((cam.size, cam.size), np.uint8)
    V, F = block_mesh(pos, quat, yaw_shape)
    uv = cam.project(V)
    if (uv.max(0) < 0).any() or (uv.min(0) > cam.size).any():
        return np.zeros((out_size, out_size), bool)
    raster(cam, [(V, F, (0, 0, 0), 0, 1)], None, zbuf, ids)
    if s is not None:
        meshes = [m + (2,) for m in gripper_meshes(s, arm=False)]
        raster(cam, meshes, None, zbuf, ids)
    a = cv2.resize((ids == 1).astype(np.float32), (out_size, out_size), interpolation=cv2.INTER_AREA)
    return a >= 0.5


# ---------------- initial block pose from the first mask ----------------
def fit_block(mask, s0):
    cam = Camera(scale=3)
    ys, xs = np.nonzero(mask)
    zc = P['table'] + P['H'] / 2
    if len(xs) == 0:
        return np.array([4.16, -1.5, zc]), 0.0
    # back-project the mask centroid onto the plane of the block's middle
    d = np.array([(xs.mean() + .5 - 112) / CAM_F, (ys.mean() + .5 - 112) / CAM_F, 1]) @ CAM_R
    o = Camera().pos
    q = o + d * (zc - o[2]) / d[2]
    best = (-1.0, q[0], q[1], 0.0)

    def iou(x, y, yaw, occl):
        m = block_visible(cam, s0 if occl else None, np.array([x, y, zc]), np.array([1., 0, 0, 0]), yaw)
        u = (m | mask).sum()
        return (m & mask).sum() / max(u, 1)
    for step, yawstep in ((0.08, np.pi / 12), (0.03, np.pi / 24), (0.012, np.pi / 36), (0.005, np.pi / 60)):
        _, bx, by, byaw = best
        best = (iou(bx, by, byaw, True), bx, by, byaw)
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                v = iou(bx + dx * step, by + dy * step, byaw, True)
                if v > best[0]:
                    best = (v, bx + dx * step, by + dy * step, byaw)
        _, bx, by, byaw = best
        for k in (-2, -1, 1, 2):
            v = iou(bx, by, byaw + k * yawstep, True)
            if v > best[0]:
                best = (v, bx, by, byaw + k * yawstep)
    return np.array([best[1], best[2], zc]), float(best[3])


# ---------------- physics ----------------
U = 0.1  # metres per unit


def build_model(yaw):
    verts = ' '.join(f'{x*U:.6f} {y*U:.6f} {z*U:.6f}' for z in (-P['H'] / 2, P['H'] / 2) for x, y in hexagon(P['r'], yaw))
    ht, hd = P['finger_t'] / 2 * U, P['finger_d'] / 2 * U
    zf = (P['finger_top'] + P['tip']) / 2 * U
    hz = (P['finger_top'] - P['tip']) / 2 * U

    def body(name, geoms, joints):
        j = ''.join(f'<joint name="{name}_{a}" type="slide" axis="{ax}"/>' for a, ax in joints)
        return f'<body name="{name}" gravcomp="1">{j}{geoms}</body>'
    g = 'type="box" contype="2" conaffinity="1" mass="20"'
    xyz = (('x', '1 0 0'), ('y', '0 1 0'), ('z', '0 0 1'))
    bodies = ''
    for side, sg in (('left', -1), ('right', 1)):
        geoms = (f'<geom {g} size="{ht} {hd} {hz}" pos="0 {P["finger_v"]*U} {zf}"/>'
                 f'<geom {g} size="0.0135 0.014 0.0105" pos="{sg*0.0025} 0 {0.0465}"/>')
        bodies += body(side, geoms, xyz)
    bodies += body('palm', f'<geom {g} size="0.030 0.018 0.0085" pos="0 0.001 0.0635"/>'
                           f'<geom {g} size="0.044 0.026 0.036" pos="0 0.019 0.102"/>', xyz)
    xml = f'''<mujoco>
  <option timestep="0.002" gravity="0 0 -9.81" cone="elliptic" impratio="5" integrator="implicitfast"/>
  <asset><mesh name="hex" vertex="{verts}"/></asset>
  <worldbody>
    <geom name="table" type="plane" size="2 2 0.1" pos="0 0 {P['table']*U}" friction="{P['mu']} 0.01 0.001" contype="1" conaffinity="1"/>
    <body name="block"><freejoint/>
      <geom name="block" type="mesh" mesh="hex" mass="0.03" friction="{P['mu']} 0.01 0.001" contype="1" conaffinity="3" condim="4"/>
    </body>
    {bodies}
  </worldbody>
</mujoco>'''
    return mujoco.MjModel.from_xml_string(xml)


def reach_grasp(poses, state):
    """The free push is sensitive to millimetres. Where the recording shows a grasp, the block must have
    been between the fingers when they closed: bend the path from first contact to the grasp accordingly."""
    held = holding_intervals(state)
    if not held.any():
        return poses
    h = int(np.argmax(held))
    pos = np.array([p for p, _ in poses])
    s = state[h]
    rel = pos[h, :2] - s[:2]
    want = s[:2] + [np.clip(rel[0], -0.06, 0.03), np.clip(rel[1], P['held_vlo'] - 0.02, P['held_vhi'] + 0.02)]
    err = want - pos[h, :2]
    if h == 0 or np.linalg.norm(err) < 1e-3:
        return poses
    near = np.linalg.norm(state[:h + 1, :2] - pos[0, :2], axis=1) < 0.85
    moved = np.linalg.norm(pos[:h + 1] - pos[0], axis=1) > 0.03
    cand = np.nonzero(moved if moved.any() else near)[0]
    c = max(int(cand[0]) - 1, 0) if len(cand) else max(h - 5, 0)
    path = np.r_[0, np.cumsum(np.linalg.norm(np.diff(state[c:h + 1, :3], axis=0), axis=1))]
    w = np.zeros(len(state))
    w[c:h + 1] = path / max(path[-1], 1e-6)
    w[h:] = 1
    # the correction stays while the block is held, and on the table afterwards
    out = []
    for i, (p, q) in enumerate(poses):
        p = p.copy()
        if i < h or held[i]:
            if i >= h:
                k = max(1 - (i - h) / 3, 0)
                p[:2] += err * k
            else:
                p[:2] += err * w[i]
        else:
            p[:2] += err
        out.append((p, q))
    return out


def holding_intervals(state):
    """Frames in which the recorded opening says that something is between the fingers.
    Fingers that stall at hold_min..hold_max while closed hold the block; fingers that go on closing do not."""
    op = state[:, 6]
    n = len(op)
    held = np.zeros(n, bool)
    i = 0
    while i < n:
        if op[i] < P['hold_max']:
            j = i
            while j < n and op[j] < P['hold_max']:
                j += 1
            seg = op[i:j]
            # plateau: successive openings that barely change and are not fully closed
            stall = [k for k in range(len(seg)) if seg[k] >= P['hold_min'] and
                     ((k + 1 < len(seg) and abs(seg[k + 1] - seg[k]) < 0.25) or (k > 0 and abs(seg[k - 1] - seg[k]) < 0.25))]
            if stall:
                first = stall[0]
                k = first
                while k < len(seg) and P['hold_min'] <= seg[k] <= seg[first] + 0.5:
                    held[i + k] = True
                    k += 1
            i = j
        else:
            i += 1
    return held


def simulate(times, state, pos0, yaw):
    model = build_model(yaw)
    data = mujoco.MjData(model)
    qa = {n: model.joint(n + '_x').qposadr[0] for n in ('left', 'right', 'palm')}
    va = {n: model.joint(n + '_x').dofadr[0] for n in ('left', 'right', 'palm')}
    bq = model.body('block').jntadr[0]
    bqa, bva = model.jnt_qposadr[bq], model.jnt_dofadr[bq]
    bgeom = model.geom('block').id
    held = holding_intervals(state)
    n = len(times)

    def targets(s):
        # a grasp is decided by the recording alone: empty fingers never close enough to pinch the block
        p, fu = s[:3], P['finger_a'] + P['finger_k'] * max(s[6], P['hold_max']) / 10
        return {'left': (p + [-fu, 0, 0]) * U - [0, 0, 0], 'right': (p + [fu, 0, 0]) * U, 'palm': p * U}

    def state_at(t):
        return np.array([np.interp(t, times, state[:, k]) for k in range(7)])

    def drive(t, dt):
        a, b = targets(state_at(t)), targets(state_at(t + dt))
        for name in a:
            data.qpos[qa[name]:qa[name] + 3] = a[name]
            data.qvel[va[name]:va[name] + 3] = (b[name] - a[name]) / dt

    data.qpos[bqa:bqa + 3] = pos0 * U
    data.qpos[bqa + 3:bqa + 7] = [1, 0, 0, 0]
    dt = model.opt.timestep
    poses = [(pos0.copy(), np.array([1., 0, 0, 0]))]
    offset = None            # block centre relative to the gripper while held
    goal = None
    for i in range(1, n):
        span = max(times[i] - times[i - 1], 1e-3)
        steps = max(int(round(span / dt)), 1)
        for k in range(steps):
            t = times[i - 1] + span * k / steps
            h = span / steps
            frac = (k + 1) / steps
            drive(t, h)
            s = state_at(t + h)
            # ---- grasp: the stalled opening tells that the fingers carry the block ----
            opening_now = s[6]
            holding = held[i] and (held[i - 1] or opening_now < P['hold_max'])
            if holding and offset is None:
                # the stalled fingers are around the block, wherever the free simulation put it
                offset = data.qpos[bqa:bqa + 3] / U - s[:3]
                offset[0] = np.clip(offset[0], -0.3, 0.3)
                offset[1] = np.clip(offset[1], -0.4, 0.3)
                offset[2] = np.clip(offset[2], -0.3, 0.3)
                goal = np.array([P['held_u'], np.clip(offset[1], P['held_vlo'], P['held_vhi']),
                                 np.clip(offset[2] + P['held_dz'], -0.12, 0.15)])
                quat_held = data.qpos[bqa + 3:bqa + 7].copy()
                model.geom_contype[bgeom] = 0
                model.geom_conaffinity[bgeom] = 0
            if offset is not None and not holding and (not held[i]):
                offset = None
                model.geom_contype[bgeom] = 1
                model.geom_conaffinity[bgeom] = 3
            if offset is not None:
                offset += (goal - offset) * min(h / 0.15, 1)
                newpos = (s[:3] + offset) * U
                data.qvel[bva:bva + 6] = 0
                data.qvel[bva:bva + 3] = (newpos - data.qpos[bqa:bqa + 3]) / h
                data.qpos[bqa:bqa + 3] = newpos
                data.qpos[bqa + 3:bqa + 7] = quat_held
                mujoco.mj_step(model, data)
                data.qpos[bqa:bqa + 3] = newpos
                data.qpos[bqa + 3:bqa + 7] = quat_held
            else:
                mujoco.mj_step(model, data)
            if not np.isfinite(data.qpos).all() or np.abs(data.qpos[bqa:bqa + 3]).max() > 2:
                p_last, q_last = poses[-1]
                data.qpos[bqa:bqa + 3] = p_last * U
                data.qpos[bqa + 3:bqa + 7] = q_last
                data.qvel[:] = 0
        poses.append((data.qpos[bqa:bqa + 3].copy() / U, data.qpos[bqa + 3:bqa + 7].copy()))
    return reach_grasp(poses, state)


# ---------------- rendering ----------------
WALL_ROW = 105.0  # image row where the table meets the curtain


def wall_y():
    d = np.array([0, (WALL_ROW - 112) / CAM_F, 1]) @ CAM_R
    o = Camera().pos
    return float((o + d * (P['table'] - o[2]) / d[2])[1])


def clean_background(first, mask, s0):
    """First frame without the block and the robot (inpainted), used as texture of table and curtain."""
    cam = Camera(scale=2)
    img = np.zeros((448, 448, 3), np.uint8)
    zb = np.zeros((448, 448))
    raster(cam, gripper_meshes(s0), img, zb)
    rob = cv2.resize((zb > 0).astype(np.uint8) * 255, (224, 224), interpolation=cv2.INTER_AREA) > 60
    hsv = cv2.cvtColor(first, cv2.COLOR_BGR2HSV)
    white = ((hsv[..., 2] > 130) & (hsv[..., 1] < 70)).astype(np.uint8)
    # white blobs that belong to the robot: those that touch the modelled robot or the top border
    _, lab = cv2.connectedComponents(white)
    keep = set(np.unique(lab[rob])) | set(np.unique(lab[0]))
    keep.discard(0)
    remove = rob | (np.isin(lab, list(keep)) & (white > 0))
    remove = cv2.dilate(remove.astype(np.uint8), np.ones((7, 7), np.uint8))
    blk = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8))
    red = ((hsv[..., 0] < 12) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 120) & (hsv[..., 2] > 60)
    blk |= cv2.dilate(red.astype(np.uint8), np.ones((5, 5), np.uint8))
    # also remove the block's reflection just below it
    ys, xs = np.nonzero(mask)
    if len(xs):
        blk[ys.max():min(ys.max() + 22, 224), max(xs.min() - 2, 0):xs.max() + 3] = 1
    bg = cv2.inpaint(first, ((remove | blk) > 0).astype(np.uint8), 5, cv2.INPAINT_TELEA)
    soft = cv2.GaussianBlur(bg, (0, 0), 3)
    big = cv2.dilate(remove, np.ones((5, 5), np.uint8)) > 0
    bg[big] = soft[big]
    return bg


def backdrop(cam, bg):
    """Table and curtain planes, textured by projecting the cleaned first frame onto them."""
    d = cam.rays()
    o = cam.pos
    yw = wall_y()
    with np.errstate(divide='ignore', invalid='ignore'):
        tt = (P['table'] - o[2]) / d[..., 2]
        tw = (yw - o[1]) / d[..., 1]
    tt = np.where(tt > 0, tt, np.inf)
    tw = np.where(tw > 0, tw, np.inf)
    t = np.minimum(tt, tw)
    far = ~np.isfinite(t)
    X = o + d * np.where(far, 50, t)[..., None]
    uv = Camera().project(X.reshape(-1, 3)).reshape(cam.size, cam.size, 2).astype(np.float32) - 0.5
    img = cv2.remap(bg, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # beyond what the recorded camera saw: fade into the plain colour of the table or the curtain
    outside = np.maximum(np.maximum(-uv, uv - 223).max(-1), 0)
    a = np.clip(outside / 12, 0, 1)[..., None]
    row = int(WALL_ROW)
    table_col = np.median(bg[row + 10:].reshape(-1, 3), 0)
    wall_col = np.median(bg[10:row - 10, 112:].reshape(-1, 3), 0)
    plain = np.where((tt <= tw)[..., None], table_col, wall_col)
    img = (img * (1 - a) + plain * a).astype(np.uint8)
    depth = np.where(far, 0, 1 / np.where(far, 1, t))
    # rays have unit camera depth, so t is the camera depth
    return img, depth, tt <= tw


def frame_image(cam, back, s, pos, quat, yaw, colour):
    img0, depth, is_table = back
    img = img0.copy()
    zb = depth.copy()
    V, F = block_mesh(pos, quat, yaw)
    # glossy table: faint mirror image of the block
    ref = img.copy()
    Vm = V.copy()
    Vm[:, 2] = 2 * P['table'] - Vm[:, 2]
    raster(cam, [(Vm, F, colour, 0.3)], ref, np.zeros_like(depth))
    height = max(pos[2] - P['table'] - P['H'] / 2, 0)
    a = 0.22 * np.exp(-height / 0.6)
    changed = (ref != img).any(-1) & is_table
    img[changed] = (img[changed] * (1 - a) + ref[changed] * a).astype(np.uint8)
    meshes = [(V, F, colour, 0.55)] + gripper_meshes(s)
    raster(cam, meshes, img, zb)
    return img


def write_video(path, frames):
    import imageio_ffmpeg
    w = imageio_ffmpeg.write_frames(path, (448, 448), fps=5, codec='libx264', pix_fmt_in='bgr24',
                                    macro_block_size=8, output_params=['-crf', '18', '-threads', '1'],
                                    ffmpeg_log_level='error')
    w.send(None)
    for f in frames:
        w.send(np.ascontiguousarray(f))
    w.close()


def run(inp, out, render):
    first = cv2.imread(os.path.join(inp, 'first.png'))
    mask = cv2.imread(os.path.join(inp, 'mask_block.png'), 0) > 127
    rb = np.load(os.path.join(inp, 'robot.npz'))
    times, state = rb['t'].astype(float), rb['state'].astype(float)
    pos0, yaw = fit_block(mask, state[0])
    poses = simulate(times, state, pos0, yaw)
    os.makedirs(out, exist_ok=True)
    cam3 = Camera(scale=3)
    masks = np.array([block_visible(cam3, state[i], p, q, yaw) for i, (p, q) in enumerate(poses)])
    np.savez_compressed(os.path.join(out, 'masks.npz'), block=masks)
    if not render:
        return
    bg = clean_background(first, mask, state[0])
    colour = np.median(first[mask], 0) if mask.any() else np.array([30, 45, 230])
    colour = np.clip(colour * 1.05, 0, 255)
    target = np.array([3.6, -1.1, 0.6])
    views = {'camera': Camera(scale=4),
             'novel': Camera.look_at(np.array([9.3, -6.6, 4.3]), target, 280, scale=4)}
    for name, cam in views.items():
        back = backdrop(cam, bg)
        frames = []
        for i, (p, q) in enumerate(poses):
            img = frame_image(cam, back, state[i], p, q, yaw, colour)
            img = cv2.resize(img, (448, 448), interpolation=cv2.INTER_AREA)
            frames.append(img)
        write_video(os.path.join(out, name + '.mp4'), frames)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    run(args[0], args[1], '--render' in sys.argv)
