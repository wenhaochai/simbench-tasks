#!/usr/bin/env python
"""Toy-kitchen simulator: python sim.py IN OUT [--render]
World = robot frame, 1 unit = 0.1 m. MuJoCo (in metres) moves the pot; a numpy rasteriser draws."""
import os, sys
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[v] = '1'
import numpy as np, cv2, mujoco
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R
import scene as sc
cv2.setNumThreads(1)

U = 0.1  # metres per unit
P = dict(tip_z=-0.20, open_off=0.24, closed_off=0.055, finger_w=0.06, finger_t=0.046,
         mu=0.74, mass=0.028, phi_keep=0.4)


# ---------------------------------------------------------------- initial pose from the mask
def silhouette(cam, pos, yaw, S=3):
    im = np.zeros((224 * S, 224 * S), np.uint8)
    Rm = R.from_euler('z', yaw).as_matrix()
    for part in sc.pot_hulls():
        uv = cam.project(part @ Rm.T + pos)[0] * S
        cv2.fillConvexPoly(im, (cv2.convexHull(uv.astype(np.float32)) * 16).astype(np.int32), 255, 8, 4)
    return cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA) / 255.


def fit_pose(cam, mask):
    """x, y, support height and yaw of the pot that best explain its first mask."""
    ys, xs = np.nonzero(mask)
    best = None
    for z in (sc.H_COUNTER, sc.H_SINK):
        c = cam.unproject(xs.mean(), ys.mean(), z + sc.POT['H'] * 0.6)

        def cost(p):
            im = silhouette(cam, np.array([p[0], p[1], z]), p[2])
            if z < sc.H_COUNTER - 0.1:  # in the sink: seen only through the opening
                im = im * sc.opening_mask(cam)
            return ((im - mask) ** 2).sum()
        starts = [np.array([c[0], c[1], a]) for a in np.linspace(-np.pi / 2, np.pi / 2, 8, endpoint=False)]
        starts.sort(key=cost)
        for p0 in starts[:3]:
            o = minimize(cost, p0, method='Nelder-Mead', options=dict(
                initial_simplex=p0 + np.vstack([np.zeros(3), np.diag([0.25, 0.35, 0.3])]),
                maxiter=300, xatol=2e-3, fatol=1e-2))
            # the counter is the usual place; the sink must be clearly better
            score = o.fun * (1.0 if z == sc.H_COUNTER else 1.3)
            if best is None or score < best[0]:
                best = (score, np.array([o.x[0], o.x[1], z]), o.x[2])
    return best[1], best[2]


# ---------------------------------------------------------------- physics
def box(name, size, pos, extra='', quat=None):
    q = f' quat="{" ".join(map(str, quat))}"' if quat is not None else ''
    return (f'<geom name="{name}" type="box" size="{" ".join(str(s * U) for s in size)}" '
            f'pos="{" ".join(str(p * U) for p in pos)}"{q} {extra}/>')


def build_model(pos, yaw):
    rt, H, hl, hw, ht = (sc.POT[k] for k in ('rt', 'H', 'hl', 'hw', 'ht'))
    wall = sc.WALL
    I = P['mass'] * (rt * U) ** 2 / 2
    n = 20
    pot = [f'<geom type="cylinder" size="{(rt - wall) * U} {0.04 * U}" pos="0 0 {0.04 * U}" class="pot"/>']
    for i in range(n):
        a = 2 * np.pi * i / n
        rm = rt - wall / 2
        pot.append(box(f'w{i}', (wall / 2, np.pi * rm / n * 1.05, H / 2), (rm * np.cos(a), rm * np.sin(a), H / 2),
                       'class="pot"', (np.cos(a / 2), 0, 0, np.sin(a / 2))))
    for s in (-1, 1):
        pot.append(box(f'h{s}', ((hl + 0.04) / 2, hw / 2, ht / 2), (s * (rt + (hl - 0.04) / 2), 0, H - ht / 2), 'class="pot"'))
    static = []
    for i, (x0, x1, y0, y1, z0, z1) in enumerate(sc.static_boxes()):
        static.append(box(f's{i}', ((x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2),
                          ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), 'class="fix"'))
    fz = 0.66
    fingers = ''
    for k, s in (('l', -1), ('r', 1)):
        fingers += f'''<body name="f{k}" gravcomp="1"><joint name="j{k}" type="slide" axis="1 0 0" armature="100"/>
          {box('fg' + k, (P['finger_t'] / 2, P['finger_w'] / 2, fz / 2), (0, 0, P['tip_z'] + fz / 2), 'class="grip"')}</body>'''
    xml = f'''<mujoco><option timestep="0.001" cone="elliptic" impratio="5" integrator="implicitfast"/>
    <default>
      <default class="pot"><geom friction="{P['mu']} 0.005 0.0001" condim="4" contype="1" conaffinity="6" solref="0.004 1" mass="0"/></default>
      <default class="fix"><geom friction="{P['mu']} 0.005 0.0001" contype="2" conaffinity="1" solref="0.01 1" priority="1" condim="4"/></default>
      <default class="grip"><geom friction="{P['mu']} 0.005 0.0001" contype="4" conaffinity="1" solref="0.006 1" mass="0.05"/></default>
    </default>
    <worldbody>{''.join(static)}
      <body name="pot" pos="{' '.join(str(v * U) for v in pos)}" quat="{np.cos(yaw / 2)} 0 0 {np.sin(yaw / 2)}">
        <freejoint name="pot"/>
        <inertial pos="0 0 {0.22 * U}" mass="{P['mass']}" diaginertia="{I} {I} {I}"/>
        {''.join(pot)}</body>
      <body name="hand" gravcomp="1">
        <joint name="gx" type="slide" axis="1 0 0" armature="100"/><joint name="gy" type="slide" axis="0 1 0" armature="100"/>
        <joint name="gz" type="slide" axis="0 0 1" armature="100"/><joint name="gr" type="ball" armature="100"/>
        {box('palm', (0.5, 0.42, 0.42), (0, 0, 1.07), 'class="grip"')}
        {fingers}</body>
    </worldbody></mujoco>'''
    return mujoco.MjModel.from_xml_string(xml)


def finger_off(g):
    # never tighter than the pot wall: only a detected grasp (stalled opening) holds anything
    return P['closed_off'] + (np.clip(g, 0.2, 4) - 0.2) / 3.8 * (P['open_off'] - P['closed_off'])


def grasp_intervals(g):
    """Where the measured opening stalls above zero, the fingers hold something (start, holds from, lets go)."""
    out, i, n = [], 0, len(g)
    while i < n:
        if g[i] >= 2.0:
            i += 1
            continue
        j = i
        while j < n and g[j] < 2.0:
            j += 1
        k = i
        while k + 1 < j:
            # a stall: partly open and no longer moving
            if 0.08 < g[k] < 1.0 and abs(g[k + 1] - g[k]) < 0.06:
                end = k + 1
                while end < n and abs(g[end] - g[k + 1]) <= 0.12 and g[end] > 0.08:
                    end += 1
                if end - k >= 3 or end == n:
                    out.append((i, k, end))
                    k = end
                    continue
            k += 1
        i = j
    return out


def simulate(t, state, pos0, yaw0):
    """Returns per-frame pot (position, rotation matrix) and a flag 'held'."""
    m = build_model(pos0, yaw0)
    d = mujoco.MjData(m)
    jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
    qa = {n: m.jnt_qposadr[jid(n)] for n in ('pot', 'gx', 'gy', 'gz', 'gr', 'jl', 'jr')}
    va = {n: m.jnt_dofadr[jid(n)] for n in qa}
    grip_geoms = [i for i in range(m.ngeom) if m.geom_contype[i] == 4]
    tcp = state[:, :3]
    rots = sc.gripper_rotations(state)
    g = state[:, 6]
    grasps = grasp_intervals(g)

    def set_hand(k, a, dt):
        k1 = min(k + 1, len(t) - 1)
        p = tcp[k] * (1 - a) + tcp[k1] * a
        v = (tcp[k1] - tcp[k]) / dt
        for i, n in enumerate(('gx', 'gy', 'gz')):
            d.qpos[qa[n]] = p[i] * U
            d.qvel[va[n]] = v[i] * U
        q = rots[k if a < 0.5 else k1].as_quat()
        d.qpos[qa['gr']:qa['gr'] + 4] = q[[3, 0, 1, 2]]
        d.qvel[va['gr']:va['gr'] + 3] = 0
        o0, o1 = finger_off(g[k]), finger_off(g[k1])
        o = o0 * (1 - a) + o1 * a
        for n, s in (('jl', -1), ('jr', 1)):
            d.qpos[qa[n]] = s * o * U
            d.qvel[va[n]] = s * (o1 - o0) / dt * U

    def get_pot():
        a = qa['pot']
        q = d.qpos[a + 3:a + 7]
        return d.qpos[a:a + 3].copy() / U, R.from_quat(q[[1, 2, 3, 0]])

    def put_pot(p, rot, vel=(0, 0, 0)):
        a = qa['pot']
        d.qpos[a:a + 3] = p * U
        d.qpos[a + 3:a + 7] = rot.as_quat()[[3, 0, 1, 2]]
        b = va['pot']
        d.qvel[b:b + 3] = np.asarray(vel) * U
        d.qvel[b + 3:b + 6] = 0

    def collide(on):
        for i in grip_geoms:
            m.geom_contype[i] = 4 if on else 0
            m.geom_conaffinity[i] = 1 if on else 0

    out, held_flags = [get_pot()], [False]
    set_hand(0, 0, 0.2)
    hold = None        # dict while the pot is being closed on / carried
    released_at = None
    missed = False
    for k in range(len(t) - 1):
        dt = max(t[k + 1] - t[k], 1e-3)
        frame = k + 1
        if hold is None:
            for (i, full, end) in grasps:
                if i <= frame < end:
                    p, rot = get_pot()
                    d_xy = p[:2] - tcp[frame, :2]
                    wall_dist = abs(np.linalg.norm(d_xy) - sc.POT['rt'])
                    dz = tcp[frame, 2] - p[2]
                    if wall_dist < 0.8 and -0.2 < dz < sc.POT['H'] + 0.5:
                        hold = dict(start=frame, full=max(full, frame), end=end, p=p, rot=rot, dz=dz)
                        # closing fingers pull the wall between them and turn the contact towards their axis
                        axis = rots[frame].apply([1, 0, 0])
                        base = np.arctan2(axis[1], axis[0])
                        phi = np.arctan2(d_xy[1], d_xy[0]) - base
                        near = np.round(phi / np.pi) * np.pi
                        phi = base + near + (phi - near) * P['phi_keep']
                        rc = sc.POT['rt'] - 0.015
                        flat = R.from_euler('z', rot.as_euler('zyx')[0])
                        hold.update(off=np.array([rc * np.cos(phi), rc * np.sin(phi), -np.clip(dz, 0.25, 0.6)]),
                                    flat=flat, R0=rots[frame])
                        collide(False)
        if hold is not None and frame >= hold['end']:
            v = (tcp[frame] - tcp[k]) / dt
            p, rot = get_pot()
            x0, x1, y0, y1 = sc.SINK
            if p[2] < sc.H_COUNTER and x0 < p[0] < x1 and y0 < p[1] < y1:
                # let go inside the sink: the walls have already guided the pot clear of the edges
                rr = sc.POT['rt'] + 0.02
                p[:2] = np.clip(p[:2], [x0 + rr, y0 + rr], [x1 - rr, y1 - rr])
            put_pot(p, rot, vel=v)
            hold, released_at = None, frame
        # closed to zero means the fingers met nothing: if the model has the pot between them, let them miss
        if g[frame] <= 0.08 and g[k] > 0.08:
            p, _ = get_pot()
            if abs(np.linalg.norm(p[:2] - tcp[frame, :2]) - sc.POT['rt']) < 0.35 and -0.2 < tcp[frame, 2] - p[2] < 1.0:
                missed = True
                collide(False)
        elif missed and g[frame] > 2.0:
            missed = False
            collide(True)
        n = max(1, int(round(dt / m.opt.timestep)))
        for s in range(n):
            set_hand(k, s / n, dt)
            if hold is not None:
                f0, f1 = hold['start'] - 1, hold['full']
                w = np.clip((k + (s + 1) / n - f0) / max(f1 - f0, 1), 0, 1)
                hand = tcp[k] + (tcp[frame] - tcp[k]) * (s + 1) / n
                rel = rots[frame] * hold['R0'].inv()
                target = hand + rel.apply(hold['off'])
                p = hold['p'] * (1 - w) + target * w
                flat = rel * hold['flat']
                rot = hold['rot'] * R.from_rotvec((hold['rot'].inv() * flat).as_rotvec() * w)
                put_pot(p, rot)
            elif released_at is not None:
                # fingers stay out of the pot's way until the hand has left it
                collide(np.linalg.norm(tcp[frame] - tcp[released_at]) > 0.8 and
                        np.linalg.norm(tcp[frame] - get_pot()[0]) > 1.3)
            mujoco.mj_step(m, d)
            if not np.isfinite(d.qpos).all() or d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
                # never lose the whole run to a bad contact: rest the pot where it last was
                mujoco.mj_resetData(m, d)
                put_pot(*out[-1])
                set_hand(k, s / n, dt)
        out.append(get_pot())
        held_flags.append(hold is not None)
    return out, held_flags


# ---------------------------------------------------------------- main
def main():
    inp, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    rob = np.load(f'{inp}/robot.npz')
    t, state = rob['t'].astype(float), rob['state'].astype(float)
    mask = cv2.imread(f'{inp}/mask_pot.png', 0) > 127
    cam = sc.Camera.recorded()
    if mask.any():
        pos0, yaw0 = fit_pose(cam, mask.astype(float))
    else:
        pos0, yaw0 = np.array([1.6, 2.75, sc.H_COUNTER]), 0.0
    poses, _ = simulate(t, state, pos0, yaw0)
    rots = sc.gripper_rotations(state)
    static = sc.Raster(cam, 2)
    static.add(sc.static_mesh())
    masks = np.zeros((len(t), 224, 224), bool)
    for i, (p, rot) in enumerate(poses):
        r = static.copy()
        r.add(sc.pot_mesh(p, rot.as_matrix()))
        r.add(sc.gripper_mesh(state[i, :3], rots[i], finger_off(state[i, 6])))
        masks[i] = (r.ids == sc.ID_POT).reshape(224, 2, 224, 2).mean((1, 3)) >= 0.5
    np.savez_compressed(f'{outdir}/masks.npz', pot=masks)
    if '--render' in sys.argv:
        import video
        video.render(inp, outdir, state, poses, finger_off)


if __name__ == '__main__':
    main()
