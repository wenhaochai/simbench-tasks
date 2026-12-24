"""Moss pulls open the upper door of a tea box.  usage: python sim.py IN OUT [--render]"""
import os, sys
import numpy as np
import cv2
import mujoco
from scipy.optimize import minimize
from scipy.spatial import ConvexHull

# ---------------------------------------------------------------- calibration (fitted on dev/)
CAL = dict(a=0.00859, h=0.07883, L1=0.12059, L2=0.12129, o0=0.80000, o1=-0.11759, o2=-0.05442, o3=0.37385,
           o4=-0.10259, p1=-0.00482, p2=-0.00739, g0=0.98607, g1=1.06065, g2=1.01249, g3=1.01716, g4=0.82517,
           tx=0.12556, t1u=-0.00464, t2u=0.00471, t3=0.00178, px=0.04603, pu=0.02526, kg=-0.81581,
           lag=-0.68308)          # video frame k shows the recorded robot state k+lag
FOCAL, RVEC, TVEC = 624.04, np.array([0.88651, 1.62376, -1.59764]), np.array([0.11491, 0.08389, 0.51839])
SROLL = -1
# box (m): outer width, height, door width, door height, hinge height, door inset, table height
BW, BH, DW, DH, Z0, INS, ZT = 0.2128, 0.21556, 0.20921, 0.0931, 0.1133, -0.00235, -0.00462
BD = 0.15                         # box depth (mostly outside the image)
DT = 0.009                        # door thickness
POSE_PRIOR, POSE_SIG = np.array([0.170, -0.186, 2.12]), np.array([0.015, 0.01, 0.045])

PHYS = dict(open_max=1.1363057942197992,  # door stop (rad)
            latch=0.014214770769860002,     # magnet torque at closed (Nm)
            latch_w=0.19269931143272093,   # its angular reach (rad)
            box_mass=0.6862, table_mu=0.45734975103892483, door_mass=0.07407154304269681,
            hinge_fric=0.002, hinge_damp=0.0005,
            rope_k=0.0492,    # stiffness of the rope handle joints (Nm/rad)
            rope_r=0.0024, loop_len=0.0441, loop_w=0.017412374532518815,
            loop_drop=0.004, loop_y=-0.0018, loop_z=0.08424139375813931,
            finger_mu=1.0005, dt=0.001)

R = cv2.Rodrigues(RVEC)[0]
CAMPOS = -R.T @ TVEC
W_, H_ = 640, 480


# ---------------------------------------------------------------- robot kinematics
def frame(o, x, y, z):
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, o
    return T


def fk(q, grip):
    """poses of the robot links; q in degrees as recorded"""
    C, d = CAL, np.pi / 180
    ps = -(C['g0'] * (q[0] * d - C['o0']) + C['o0'])
    f = np.array([np.cos(ps), np.sin(ps), 0.]); n = np.array([-np.sin(ps), np.cos(ps), 0.]); z = np.array([0, 0, 1.])
    D = lambda t: f * np.cos(t) + z * np.sin(t)
    U = lambda t: -f * np.sin(t) + z * np.cos(t)
    th1 = C['g1'] * q[1] * d + C['o1']
    th2 = th1 - C['g2'] * q[2] * d + C['o2']
    th3 = th2 - C['g3'] * q[3] * d + C['o3']
    ph = SROLL * C['g4'] * q[4] * d + C['o4']
    S = f * C['a'] + z * C['h']
    E = S + C['L1'] * D(th1) + C['p1'] * U(th1)
    W = E + C['L2'] * D(th2) + C['p2'] * U(th2)
    u = U(th3) * np.cos(ph) + n * np.sin(ph); v = -U(th3) * np.sin(ph) + n * np.cos(ph); x = D(th3)
    dirs = lambda a, b: ((b - a) / np.linalg.norm(b - a))
    out = {'base': np.eye(4), 'turret': frame((0, 0, 0), f, n, z)}
    for name, a, b in (('upper', S, E), ('fore', E, W)):
        e = dirs(a, b)
        out[name] = frame(a, e, n, np.cross(e, n))
    out['hand'] = frame(W, x, u, -v)          # right-handed
    # moving jaw: rotates about the pivot (px, pu) in the hand's x-u plane
    an = -grip * d * C['kg']
    c, s = np.cos(an), np.sin(an)
    piv = W + C['px'] * x + C['pu'] * u
    out['jaw'] = frame(piv, c * x + s * u, -s * x + c * u, -v)
    return out


def box_hull(lo, hi):
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)


def finger(sections):
    """convex pieces of a finger from cross-sections (x, u, half height, half width)"""
    out = []
    for a, b in zip(sections[:-1], sections[1:]):
        pts = [[x, u + i * hu, j * hw] for x, u, hu, hw in (a, b) for i in (-1, 1) for j in (-1, 1)]
        out.append(np.array(pts))
    return out


BLACK, ORANGE, SILVER = (30, 28, 28), (30, 75, 190), (170, 170, 170)   # BGR


def robot_parts():
    """link -> list of (vertices, colour) in the link frame"""
    C = CAL
    P = {k: [] for k in ('base', 'turret', 'upper', 'fore', 'hand', 'jaw')}
    add = lambda k, v, c=BLACK: P[k].append((v, c))
    add('base', box_hull((-.028, -.035, ZT), (.028, .035, .022)))
    add('base', box_hull((-.012, -.062, ZT), (.012, -.035, .012)))
    add('turret', box_hull((-.022, -.02, .022), (.022, .02, .048)))
    add('turret', box_hull((C['a'] - .019, -.022, .045), (C['a'] + .019, .022, C['h'] + .015)))
    for k, L in (('upper', C['L1']), ('fore', C['L2'])):
        add(k, box_hull((-.012, -.022, -.012), (.03, .022, .012)))
        for side in (-1, 1):
            add(k, box_hull((0, side * .020 - .003, -.014), (L, side * .020 + .003, .014)))
        add(k, box_hull((L * .62, -.018, -.015), (L - .008, .018, .015)))
        add(k, box_hull((-.004, .023, -.008), (.008, .027, .008)), SILVER)
        add(k, box_hull((L - .006, .023, -.008), (L + .006, .027, .008)), SILVER)
    # hand: motor block, orange frame and fixed finger (on the -u side)
    add('hand', box_hull((-.012, -.020, -.022), (.018, .022, .022)))
    add('hand', box_hull((.012, -.026, -.019), (.052, .030, .019)), ORANGE)
    t = C['tx']
    for v in finger([(.045, -.020, .012, .014), (.078, -.020, .0095, .010), (t - .004, C['t1u'] - .001, .0048, .0055)]):
        add('hand', v, ORANGE)
    # jaw: coordinates relative to the pivot
    rel = np.array([t + C['t3'] - C['px'], C['t2u'] - C['pu']])
    for v in finger([(.0, .0, .010, .014), (.034, -.001, .0095, .010),
                     (rel[0] - .004, rel[1] + .001, .0048, .0055)]):
        add('jaw', v, ORANGE)
    return P


# ---------------------------------------------------------------- box geometry (box frame: +x out of the front)
def box_parts():
    wood, dwood, blue = (105, 140, 172), (60, 90, 120), (175, 155, 75)
    w = BW / 2 + .004
    iw = DW / 2 + .0006
    P = [(box_hull((-BD, -w, 0), (0, -iw, BH)), wood), (box_hull((-BD, iw, 0), (0, w, BH)), wood),
         (box_hull((-BD, -iw, Z0 + DH + .001), (0, iw, BH)), wood),
         (box_hull((-BD, -iw, Z0 - .014), (-DT - .004, iw, Z0 - .002)), wood),
         (box_hull((-.012, -iw, Z0 - .014), (-.004, iw, Z0 - .001)), wood),
         (box_hull((-BD, -iw, 0), (0, iw, .012)), wood),
         (box_hull((-BD, -iw, .012), (-BD + .006, iw, Z0 + DH)), dwood),
         (box_hull((-.014, -iw, .012), (-.005, iw, Z0 - .014)), blue)]
    return P


def door_parts():
    """door frame: origin on the hinge (front, bottom), +x out, +z up when closed"""
    return [(box_hull((-DT, -DW / 2, .0005), (0, DW / 2, DH)), (110, 130, 145))]


def flap_parts():
    """the two curved side cheeks of the door (drawn only)"""
    out = []
    ang = np.linspace(0, np.pi / 2, 9)
    r = DH - .006
    for y in (-DW / 2 + .004, DW / 2 - .004):
        prof = [(-DT, .004)] + [(-DT - r * np.sin(a), .004 + r * np.cos(a)) for a in ang]
        pts = np.array([[x, y + s, z] for x, z in prof for s in (-.0015, .0015)])
        out.append((pts, (40, 70, 110)))
    return out


def loop_points():
    """rope loop, relative to its attachment on the door front"""
    L, w, dz = PHYS['loop_len'], PHYS['loop_w'], PHYS['loop_drop']
    xy = [(0, -.005), (.35, -.8), (.65, -1), (.9, -.75), (1, 0), (.9, .75), (.65, 1), (.35, .8), (0, .005)]
    return np.array([[x * L, y * w if abs(y) > .1 else y, -dz * x] for x, y in xy])


# ---------------------------------------------------------------- MuJoCo model
def quat(Rm):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(Rm).ravel())
    return q


def build(pose, P=PHYS):
    px, py, psi = pose
    s = mujoco.MjSpec()
    s.compiler.degree = False
    s.option.timestep = P['dt']
    s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    s.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    s.option.impratio = 4
    nmesh = [0]

    def mesh(body, v, **kw):
        nmesh[0] += 1
        m = s.add_mesh(name=f'm{nmesh[0]}')
        m.uservert = np.asarray(v, float).ravel()
        return body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=m.name, **kw)

    wb = s.worldbody
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, .1], pos=[0, 0, ZT],
                contype=4, conaffinity=2, friction=[P['table_mu'], .005, .0001])
    # collision bits: 1 robot, 2 box, 4 table, 8 door/rope
    rob = robot_parts()
    for name, parts in rob.items():
        b = wb.add_body(name=name, gravcomp=1)
        b.add_freejoint()
        b.explicitinertial = True
        b.mass, b.inertia = 50., [1., 1., 1.]
        if name in ('hand', 'jaw', 'fore'):
            for v, col in parts:
                mesh(b, v, contype=1, conaffinity=2 | 8, mass=0, friction=[P['finger_mu'], .01, .001],
                     condim=4, solref=[.004, 1], solimp=[.9, .97, .001, .5, 2])
    box = wb.add_body(name='box', pos=[px, py, ZT + .0002], quat=[np.cos(psi / 2), 0, 0, np.sin(psi / 2)])
    box.add_freejoint()
    box.explicitinertial = True
    m = P['box_mass']
    box.mass = m
    box.ipos = [-BD / 2, 0, BH * .46]
    box.inertia = [m * (BW ** 2 + BH ** 2) / 12, m * (BD ** 2 + BH ** 2) / 12, m * (BD ** 2 + BW ** 2) / 12]
    for v, col in box_parts():
        mesh(box, v, contype=2, conaffinity=1 | 4, mass=0, friction=[P['table_mu'], .005, .0001])
    door = box.add_body(name='door', pos=[-INS, 0, Z0])
    door.add_joint(name='hinge', type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0], range=[-.002, P['open_max']],
                   limited=True, damping=P['hinge_damp'], frictionloss=P['hinge_fric'], solref_limit=[.012, 1], armature=1e-5)
    door.explicitinertial = True
    dm = P['door_mass']
    door.mass = dm
    door.ipos = [-DT / 2, 0, DH * .5]
    door.inertia = [dm * (DW ** 2 + DH ** 2) / 12, dm * (DH ** 2 + DT ** 2) / 12, dm * (DW ** 2 + DT ** 2) / 12]
    for v, col in door_parts():
        mesh(door, v, contype=8, conaffinity=1, mass=0, friction=[.5, .005, .0001])
    # rope loop: a ring of capsules on two sprung joints (vertical swing and sideways swing)
    rope = door.add_body(name='rope', pos=[0, P['loop_y'], P['loop_z']])
    for nm, ax, rng in (('rope_y', [0, 1, 0], 1.3), ('rope_z', [0, 0, 1], .9)):
        rope.add_joint(name=nm, type=mujoco.mjtJoint.mjJNT_HINGE, axis=ax, range=[-rng, rng], limited=True,
                       stiffness=P['rope_k'], damping=.0008, armature=2e-5)
    rope.explicitinertial = True
    rope.mass, rope.ipos, rope.inertia = .004, [.015, 0, 0], [1e-6, 1e-6, 1e-6]
    lp = loop_points()
    for a, b in zip(lp[:-1], lp[1:]):
        rope.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[*a, *b], size=[P['rope_r'], 0, 0], mass=0,
                      contype=8, conaffinity=1, friction=[P['finger_mu'], .01, .001], condim=4,
                      solref=[.004, 1], solimp=[.9, .97, .001, .5, 2])
    return s.compile()


class Track:
    """recorded robot motion, evaluated at a simulation time"""
    def __init__(self, t, joints, grip):
        self.t, self.q, self.g = np.asarray(t, float), np.asarray(joints, float), np.asarray(grip, float)

    def at(self, tm):
        n = len(self.t)
        k = np.interp(tm, self.t, np.arange(n))
        k = np.clip(k + CAL['lag'], 0, n - 1)
        i = min(int(k), n - 2) if n > 1 else 0
        a = k - i
        j = min(i + 1, n - 1)
        return self.q[i] * (1 - a) + self.q[j] * a, self.g[i] * (1 - a) + self.g[j] * a


_traj = {}


def robot_trajectory(track, t0, h, n, links):
    """poses (n+1, links, 7) and velocities (n, links, 6) of the robot links, from the recording only"""
    key = (track.t.tobytes(), track.q.tobytes(), track.g.tobytes(), h, n)
    if key not in _traj:
        P = np.zeros((n + 1, len(links), 7))
        for j in range(n + 1):
            T = fk(*track.at(t0 + j * h))
            for i, k in enumerate(links):
                P[j, i] = np.r_[T[k][:3, 3], quat(T[k][:3, :3])]
        V = np.zeros((n, len(links), 6))
        for j in range(n):
            for i in range(len(links)):
                if P[j, i, 3:] @ P[j + 1, i, 3:] < 0:
                    P[j + 1, i, 3:] *= -1
                dq = np.zeros(3)
                mujoco.mju_subQuat(dq, P[j + 1, i, 3:], P[j, i, 3:])      # body-frame rotation
                V[j, i] = np.r_[(P[j + 1, i, :3] - P[j, i, :3]) / h, dq / h]
        _traj[key] = P, V
    return _traj[key]


def simulate(pose, track, P=PHYS):
    """one run; returns per frame the poses of box, door, rope (4x4) and the door angle"""
    m = build(pose, P)
    d = mujoco.MjData(m)
    links = ['base', 'turret', 'upper', 'fore', 'hand', 'jaw']
    qa, va = [], []
    for k in links:
        jid = m.body(k).jntadr[0]
        qa.append(m.jnt_qposadr[jid]); va.append(m.jnt_dofadr[jid])
    hq, hv = m.joint('hinge').qposadr[0], m.joint('hinge').dofadr[0]
    dt = P['dt']
    ctrl = 0.002                      # robot pose update period
    every = max(1, int(round(ctrl / dt)))

    t0 = float(track.t[0])
    nctrl = int(np.ceil((float(track.t[-1]) - t0) / (every * dt))) + 2
    traj = robot_trajectory(track, t0, every * dt, nctrl, links)      # pose and velocity of every link
    out = []
    tm = t0
    step = 0
    for k, tk in enumerate(track.t):
        while tm < tk - 1e-9:
            j = step // every
            base, nxt, vel = traj[0][j], traj[0][j + 1], traj[1][j]
            s = (step % every) / every
            for i in range(len(links)):
                p = base[i] * (1 - s) + nxt[i] * s
                p[3:] /= np.linalg.norm(p[3:])
                d.qpos[qa[i]:qa[i] + 7] = p
                d.qvel[va[i]:va[i] + 6] = vel[i]
            th = d.qpos[hq]
            # magnetic catch between box and door
            d.qfrc_applied[hv] = -P['latch'] * np.exp(-(max(th, 0) / P['latch_w']) ** 2)
            mujoco.mj_step(m, d)
            step += 1
            tm = float(track.t[0]) + step * dt
        mujoco.mj_kinematics(m, d)
        st = {}
        for nm in ('box', 'door', 'rope'):
            b = m.body(nm).id
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = d.xmat[b].reshape(3, 3), d.xpos[b]
            st[nm] = T
        st['theta'] = float(d.qpos[hq])
        out.append(st)
    return out


# ---------------------------------------------------------------- rasteriser (z-buffer, no GL)
class Cam:
    def __init__(self, Rm, t, f=FOCAL):
        self.R, self.t, self.f = Rm, t, f

    def project(self, X):
        Y = X @ self.R.T + self.t
        z = np.maximum(Y[:, 2], 1e-3)
        return np.c_[self.f * Y[:, 0] / z + 320, self.f * Y[:, 1] / z + 240], Y[:, 2]


CAM0 = Cam(R, TVEC)


def hull_faces(v):
    h = ConvexHull(v)
    return h.simplices, h.equations[:, :3]


_cache = {}


def faces_of(v):
    key = v.tobytes()
    if key not in _cache:
        _cache[key] = hull_faces(v)
    return _cache[key]


class Raster:
    def __init__(self, cam, image=None):
        self.cam = cam
        self.z = np.zeros((H_, W_))                  # inverse depth
        self.id = np.zeros((H_, W_), np.uint8)
        self.img = image.copy() if image is not None else None

    def mesh(self, v, T, color, ident=1, tex=None, T0=None, light=True):
        tri, nrm = faces_of(v)
        X = v @ T[:3, :3].T + T[:3, 3]
        uv, z = self.cam.project(X)
        if (z < .02).any():
            return
        nw = nrm @ T[:3, :3].T
        campos = -self.cam.R.T @ self.cam.t
        uv0 = None
        if tex is not None:
            X0 = v @ T0[:3, :3].T + T0[:3, 3]
            uv0, _ = CAM0.project(X0)
            n0 = nrm @ T0[:3, :3].T
        for k, t in enumerate(tri):
            if nw[k] @ (campos - X[t[0]]) <= 0:
                continue
            col = color
            if self.img is not None and light:
                sh = .72 + .28 * max(0., nw[k] @ np.array([.35, .45, .82]))
                col = np.clip(np.array(color) * sh * 1.05 + 30 * max(0., nw[k] @ np.array([.2, .7, .68])) ** 2, 0, 255)
            use = tex is not None and n0[k] @ (CAMPOS - X0[t[0]]) > 0.04 * np.linalg.norm(CAMPOS - X0[t[0]])
            self.tri(uv[t], 1 / z[t], col, ident, tex if use else None, uv0[t] if use else None)

    def tri(self, p, iz, col, ident, tex, uv0):
        x0, y0 = np.maximum(np.floor(p.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(p.max(0)).astype(int), (W_ - 1, H_ - 1))
        if x1 < x0 or y1 < y0:
            return
        a, b, c = p
        area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(area) < 1e-6:
            return
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        l1 = ((gx - a[0]) * (c[1] - a[1]) - (gy - a[1]) * (c[0] - a[0])) / area
        l2 = ((b[0] - a[0]) * (gy - a[1]) - (b[1] - a[1]) * (gx - a[0])) / area
        l0 = 1 - l1 - l2
        inside = (l0 >= -1e-7) & (l1 >= -1e-7) & (l2 >= -1e-7)
        w = l0 * iz[0] + l1 * iz[1] + l2 * iz[2]
        sub = self.z[y0:y1 + 1, x0:x1 + 1]
        m = inside & (w > sub)
        if not m.any():
            return
        sub[m] = w[m]
        self.id[y0:y1 + 1, x0:x1 + 1][m] = ident
        if self.img is None:
            return
        view = self.img[y0:y1 + 1, x0:x1 + 1]
        if tex is not None:
            q = (l0[m, None] * uv0[0] * iz[0] + l1[m, None] * uv0[1] * iz[1] + l2[m, None] * uv0[2] * iz[2]) / w[m, None]
            qi = np.clip(np.round(q).astype(int), 0, (W_ - 1, H_ - 1))
            good = ((q > -2) & (q < (W_ + 1, H_ + 1))).all(1)
            view[m] = np.where(good[:, None], tex[qi[:, 1], qi[:, 0]], np.array(col, np.uint8))
        else:
            view[m] = col


# ---------------------------------------------------------------- start state from the first frame
def closed_state(pose):
    px, py, psi = pose
    c, s = np.cos(psi), np.sin(psi)
    B = frame((px, py, ZT), (c, s, 0), (-s, c, 0), (0, 0, 1))
    Dm = B @ frame((-INS, 0, Z0), (1, 0, 0), (0, 1, 0), (0, 0, 1))
    Rp = Dm @ frame((0, PHYS['loop_y'], PHYS['loop_z']), (1, 0, 0), (0, 1, 0), (0, 0, 1))
    return {'box': B, 'door': Dm, 'rope': Rp, 'theta': 0.}


def fit_pose(mask):
    real = mask > 0
    verts = door_parts()[0][0]
    # pixels around the handle (holes and notches of the mask) are not evidence
    cnt = max(cv2.findContours(real.astype(np.uint8), 0, 2)[0], key=cv2.contourArea)
    hull = np.zeros(real.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(cnt), 1)
    ignore = cv2.dilate(((hull > 0) & ~real).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    def loss(x):
        T = closed_state(x)['door']
        uv, _ = CAM0.project(verts @ T[:3, :3].T + T[:3, 3])
        im = np.zeros(real.shape, np.uint8)
        h = cv2.convexHull((uv * 16).astype(np.int32))
        cv2.fillConvexPoly(im, h, 1, cv2.LINE_8, 4)
        mis = ((im > 0) ^ real) & ~ignore
        return mis.sum() / 250. + np.sum(((x - POSE_PRIOR) / POSE_SIG) ** 2)

    best = None
    for start in (POSE_PRIOR, POSE_PRIOR + [0.012, 0, -.04], POSE_PRIOR + [-.012, 0, .04]):
        r = minimize(loss, start, method='Nelder-Mead',
                     options={'initial_simplex': np.vstack([start, start + np.diag([.012, .008, .04])]),
                              'xatol': 1e-4, 'fatol': 1e-3, 'maxiter': 300})
        if best is None or r.fun < best.fun:
            best = r
    return best.x


# ---------------------------------------------------------------- outputs
def draw(ras, state, state0, tex, q, g, parts):
    rob, box, door, flap = parts
    T = fk(q, g)
    for v, col in box:
        ras.mesh(v, state['box'], col, 3, tex, state0['box'])
    for v, col in door:
        ras.mesh(v, state['door'], col, 1, None if tex is None else tex, state0['door'])
    for v, col in flap:
        ras.mesh(v, state['door'], col, 3)
    lp = loop_points()
    for a, b in zip(lp[:-1], lp[1:]):
        e = (b - a) / np.linalg.norm(b - a)
        s1 = np.cross(e, [0, 0, 1.]); s1 /= np.linalg.norm(s1); s2 = np.cross(e, s1)
        r = PHYS['rope_r']
        v = np.array([p + r * (i * s1 + j * s2) for p in (a, b) for i in (-1, 1) for j in (-1, 1)])
        ras.mesh(v, state['rope'], (185, 195, 200), 4)
    # the lower drawer's handle (static part of the box)
    for a, b in zip(lp[:-1], lp[1:]):
        o = np.array([-.005, 0, Z0 - .03])
        e = (b - a) / np.linalg.norm(b - a)
        s1 = np.cross(e, [0, 0, 1.]); s1 /= np.linalg.norm(s1); s2 = np.cross(e, s1)
        v = np.array([o + p + .0022 * (i * s1 + j * s2) for p in (a, b) for i in (-1, 1) for j in (-1, 1)])
        ras.mesh(v, state['box'], (185, 195, 200), 3)
    for k, lst in rob.items():
        for v, col in lst:
            ras.mesh(v, T[k], col, 2)


def door_mask(state, state0, q, g, parts):
    ras = Raster(CAM0)
    draw(ras, state, state0, None, q, g, parts)
    return ras.id == 1


def background(first, state0, q, g, parts):
    """first frame with box and robot painted out"""
    ras = Raster(CAM0)
    draw(ras, state0, state0, None, q, g, parts)
    m = cv2.dilate((ras.id > 0).astype(np.uint8), np.ones((9, 9), np.uint8))
    hsv = cv2.cvtColor(first, cv2.COLOR_BGR2HSV)
    # whatever is orange or dark on the wall in the robot's half of the picture is robot too
    gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    xx, yy = np.meshgrid(np.arange(W_), np.arange(H_))
    right = xx > 370
    orange = ((hsv[..., 0] < 18) | (hsv[..., 0] > 172)) & (hsv[..., 1] > 110)
    dark = (gray < 85) & (yy < 318 + .17 * (xx - 300))          # above the far table edge
    extra = (right & (orange | dark)).astype(np.uint8)
    m |= cv2.dilate(extra, np.ones((13, 13), np.uint8))
    # fill row-wise (wall and table are smooth horizontally), then soften
    out = first.astype(float)
    xs = np.arange(W_)
    for y in range(H_):
        bad = m[y] > 0
        if bad.any() and (~bad).sum() > 2:
            for c in range(3):
                out[y, bad, c] = np.interp(xs[bad], xs[~bad], out[y, ~bad, c])
        if bad[0]:                  # behind the box, at the picture's edge: take the wall/table further right
            end = np.argmin(bad)
            out[y, :end] = first[y, 335:375].mean(0)
    out = out.astype(np.uint8)
    left = out[:, :180].copy()
    out[:, :180] = np.where(m[:, :180, None] > 0, cv2.blur(left, (1, 9)), left)
    blur = cv2.GaussianBlur(out, (9, 9), 0)
    m[:, :150] = 0
    out[m > 0] = blur[m > 0]
    return out


def scenery():
    """simple set for the novel view: table, wall and the shelf with the plant"""
    right, fwd = R[0], np.array([R[2, 0], R[2, 1], 0.]) / np.linalg.norm(R[2, :2])

    def at(u, v, depth):          # world point seen at pixel (u, v) of the real camera at this depth
        ray = R.T @ np.array([(u - 320) / FOCAL, (v - 240) / FOCAL, 1.])
        return CAMPOS + ray * depth

    def slab(c, a, b, t):
        n = np.cross(a, b); n = n / np.linalg.norm(n) * t
        return np.array([c + i * a + j * b + k * n for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])

    out = []
    centre = np.array([0.06, -0.09, ZT - .006])
    out.append((slab(centre, np.array([.30, 0, 0]), np.array([0, .30, 0]), .004), (34, 30, 28)))
    wall_c = centre + fwd * .36 + np.array([0, 0, .18])
    out.append((slab(wall_c, right * .55, np.array([0, 0, .24]), .004), (188, 178, 170)))
    d = np.dot(wall_c - CAMPOS, fwd) - .05
    p = at(222, 142, d)
    out.append((slab(p, right * .045, fwd * .04, .006), (120, 150, 180)))
    out.append((slab(at(210, 106, d), right * .022, fwd * .022, .001) + np.array([0, 0, 0]), (30, 28, 28)))
    out.append((slab(at(210, 108, d), right * .022, np.array([0, 0, .022]), .022), (30, 28, 28)))
    for du, dv in ((195, 74), (208, 68), (222, 76), (212, 80), (232, 82)):
        out.append((slab(at(du, dv, d), right * .010, np.array([0, 0, .006]), .006), (45, 90, 55)))
    return out


def novel_cam():
    target = np.array([0.08, -0.11, 0.11])
    a = np.deg2rad(40)
    v = CAMPOS - target
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    cands = []
    for M in (Rz, Rz.T):          # swing toward the front of the box
        c = target + M @ v * 1.05 + np.array([0, 0, .16])
        front = np.array([np.cos(POSE_PRIOR[2]), np.sin(POSE_PRIOR[2]), 0])
        cands.append((np.dot((c - target) / np.linalg.norm(c - target), front), c))
    c = max(cands, key=lambda x: x[0])[1]
    z = target - c; z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    Rm = np.vstack([x, y, z])
    return Cam(Rm, -Rm @ c, 600.)


def writer(path):
    import imageio_ffmpeg
    w = imageio_ffmpeg.write_frames(path, (W_, H_), fps=10, macro_block_size=8, codec='libx264',
                                    output_params=['-threads', '1'])
    w.send(None)
    return w


def render(out, first, mask, states, state0, track, parts):
    tex = first.copy()
    hole = (cv2.dilate((mask > 0).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & ~(mask > 0)
    cnt = max(cv2.findContours((mask > 0).astype(np.uint8), 0, 2)[0], key=cv2.contourArea)
    hull = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(cnt), 1)
    tex = cv2.inpaint(tex, (hole & (hull > 0)).astype(np.uint8), 5, cv2.INPAINT_TELEA)
    q0, g0 = track.at(track.t[0])
    bg = background(first, state0, q0, g0, parts)
    cam2 = novel_cam()
    set_ = scenery()
    base2 = Raster(cam2, np.full((H_, W_, 3), (150, 140, 135), np.uint8))
    for v, col in set_:
        base2.mesh(v, np.eye(4), col, 3)
    w1, w2 = writer(os.path.join(out, 'camera.mp4')), writer(os.path.join(out, 'novel.mp4'))
    for st, tm in zip(states, track.t):
        q, g = track.at(tm)
        ras = Raster(CAM0, bg)
        draw(ras, st, state0, tex, q, g, parts)
        w1.send(np.ascontiguousarray(ras.img[..., ::-1]))
        r2 = Raster(cam2, base2.img)
        r2.z, r2.id = base2.z.copy(), base2.id.copy()
        draw(r2, st, state0, tex, q, g, parts)
        w2.send(np.ascontiguousarray(r2.img[..., ::-1]))
    w1.close(); w2.close()


def main(inp, out, do_render):
    cv2.setNumThreads(1)
    os.makedirs(out, exist_ok=True)
    first = cv2.imread(os.path.join(inp, 'first.png'))
    mask = cv2.imread(os.path.join(inp, 'mask_door.png'), 0)
    rec = np.load(os.path.join(inp, 'robot.npz'))
    track = Track(rec['t'], rec['joints'], rec['gripper'])
    pose = fit_pose(mask)
    states = simulate(pose, track)
    state0 = closed_state(pose)
    parts = (robot_parts(), box_parts(), door_parts(), flap_parts())
    masks = np.zeros((len(track.t), H_, W_), bool)
    for k, (st, tm) in enumerate(zip(states, track.t)):
        q, g = track.at(tm)
        masks[k] = door_mask(st, state0, q, g, parts)
    np.savez_compressed(os.path.join(out, 'masks.npz'), door=masks)
    if do_render:
        render(out, first, mask, states, state0, track, parts)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--render']
    main(args[0], args[1], '--render' in sys.argv)
